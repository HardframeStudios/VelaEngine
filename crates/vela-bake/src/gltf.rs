//! Static glTF 2.0 scene import. No filesystem access unless a base directory
//! is supplied; relative resources must stay inside that directory.
#[cfg(feature = "scene")]
use crate::LightUnits;
use crate::{
    Bake, BakeOptions, Warning, WarningKind,
    weld::{Weld, compact, gather},
};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use gltf::{
    Document, Primitive,
    accessor::{DataType as D, Dimensions as Dim},
    mesh::{Mode, Semantic},
};
use std::{borrow::Cow, collections::HashMap, path::Path, sync::Arc};
use vela::{
    asset::{Node, Surface},
    geometry::{Geometry, Vertex, VertexAttributes},
    glam::Vec3,
};

#[path = "gltf_channels.rs"]
pub mod channels;
#[path = "gltf_materials.rs"]
pub mod materials;
#[cfg(feature = "meshopt")]
#[path = "gltf_meshopt.rs"]
pub mod meshopt;
#[path = "gltf_node.rs"]
pub mod node;
#[path = "gltf_quantized.rs"]
pub mod quantized;
#[path = "gltf_read.rs"]
pub mod read;
#[path = "gltf_uv.rs"]
pub mod uv;
pub use node::{node_rotation, node_transform, node_transform_with_warnings};
use read::column;
pub use uv::{MapKind, MaterialMaps, MaterialUv, material_uv_transform};

pub fn resource(uri: &str, root: Option<&Path>) -> Result<Vec<u8>> {
    if let Some(data) = uri.strip_prefix("data:") {
        let (_, payload) = data
            .split_once(";base64,")
            .context("expected base64 data URI")?;
        return Ok(STANDARD.decode(payload)?);
    }
    let base = root.context("external glTF resource requires a base directory")?;
    let base = if base.as_os_str().is_empty() {
        Path::new(".")
    } else {
        base
    }
    .canonicalize()?;
    let name = urlencoding::decode(uri)?;
    ensure!(
        !name.contains(':') && !Path::new(name.as_ref()).is_absolute(),
        "expected relative glTF resource"
    );
    let path = base.join(name.as_ref()).canonicalize()?;
    ensure!(path.starts_with(base), "resource outside glTF directory");
    Ok(std::fs::read(path)?)
}

pub fn import(bytes: &[u8], root: Option<&Path>) -> Result<Bake> {
    import_profile(bytes, root, vela::asset::Profile::Bc)
}
pub fn import_profile(
    bytes: &[u8],
    root: Option<&Path>,
    profile: vela::asset::Profile,
) -> Result<Bake> {
    let opts = BakeOptions {
        profile,
        ..BakeOptions::default()
    };
    import_with_options(bytes, root, &opts)
}

pub fn import_with_options(bytes: &[u8], root: Option<&Path>, opts: &BakeOptions) -> Result<Bake> {
    let (doc, buffers) = document_with_options(bytes, root, opts)?;
    static_scene_with_options(&doc, &buffers, root, opts)
}

pub type Buffers<'a> = Vec<Cow<'a, [u8]>>;

/// [`document_with_options`] with the default ones. It does not tell of unsupported extensions
/// either: ask [`unsupported_extensions`].
pub fn document<'a>(bytes: &'a [u8], root: Option<&Path>) -> Result<(Document, Buffers<'a>)> {
    document_with_options(bytes, root, &BakeOptions::default())
}

/// Parse and check a document, and load its buffers.
///
/// Compressed buffer views come out decoded: the document points to the decoded
/// data, and extensions with nothing left to read are gone from the required ones.
///
/// So are the [`is_dispensable`] ones, and this function says nothing of them: an importer of
/// your own asks [`unsupported_extensions`] with the document. Animation channels that are left
/// out are told only by [`document_with_warnings`].
pub fn document_with_options<'a>(
    bytes: &'a [u8],
    root: Option<&Path>,
    opts: &BakeOptions,
) -> Result<(Document, Buffers<'a>)> {
    document_with_warnings(bytes, root, opts, &mut Vec::new())
}

/// [`document_with_options`] that adds the animation channels it leaves out to `warnings`.
pub fn document_with_warnings<'a>(
    bytes: &'a [u8],
    root: Option<&Path>,
    opts: &BakeOptions,
    warnings: &mut Vec<Warning>,
) -> Result<(Document, Buffers<'a>)> {
    // Preserve the borrowed BIN chunk. Gltf::from_slice otherwise duplicates
    // the entire binary payload just to attach it to the owned document.
    let (json, mut blob) = if bytes.starts_with(b"glTF") {
        let len = bytes.get(8..12).context("truncated GLB header")?;
        ensure!(
            u32::from_le_bytes(len.try_into()?) as usize == bytes.len(),
            "invalid GLB length"
        );
        let glb = gltf::binary::Glb::from_slice(bytes)?;
        (glb.json, glb.bin)
    } else {
        (Cow::Borrowed(bytes), None)
    };
    let mut model = channels::parse(&json, warnings)?;
    // gltf-json's POSITION validator indexes the accessor table itself.
    for primitive in model.meshes.iter().flat_map(|m| &m.primitives) {
        ensure!(
            primitive
                .attributes
                .values()
                .all(|i| i.value() < model.accessors.len()),
            "invalid vertex accessor"
        );
    }
    for a in &model.accessors {
        // A tiny sparse accessor can otherwise expand to gigabytes before
        // the reader sees its first element. Bound decompressed inputs too.
        ensure!(
            a.count.0 <= u32::MAX as u64 && (a.sparse.is_none() || a.count.0 <= 1 << 24),
            "excessive accessor count"
        );
    }
    for ext in &model.extensions_required {
        ensure!(
            supported(ext) || is_dispensable(ext),
            "unsupported required extension: {ext}"
        );
        // The warning about it comes from the used ones, where a file may have forgotten it.
        if !supported(ext) && !model.extensions_used.contains(ext) {
            model.extensions_used.push(ext.clone());
        }
    }
    // The gltf crate rejects the ones it does not read itself.
    model
        .extensions_required
        .retain(|ext| !is_unpacked(ext) && !is_dispensable(ext));
    #[cfg(feature = "meshopt")]
    let packed = meshopt::Streams::detach(&mut model, opts.max_decompressed_size)?;
    let doc = Document::from_json(model)?;
    ensure!(doc.as_json().asset.version == "2.0", "expected glTF 2.0");
    for image in &doc.as_json().images {
        ensure!(
            matches!(
                (&image.uri, &image.buffer_view, &image.mime_type),
                (Some(_), None, _) | (None, Some(_), Some(_))
            ),
            "expected image URI or typed buffer view"
        );
    }
    let mut buffers = Vec::with_capacity(doc.buffers().len());
    for b in doc.buffers() {
        #[cfg(feature = "meshopt")]
        if packed.empty[b.index()] {
            buffers.push(Cow::Borrowed(&[][..]));
            continue;
        }
        let data = match b.source() {
            gltf::buffer::Source::Bin => blob.take().context("missing GLB BIN chunk")?,
            gltf::buffer::Source::Uri(uri) => Cow::Owned(resource(uri, root)?),
        };
        ensure!(data.len() >= b.length(), "truncated buffer");
        buffers.push(data);
    }
    #[cfg(feature = "meshopt")]
    packed.decode(&mut buffers)?;
    #[cfg(not(feature = "meshopt"))]
    let _ = opts;
    for v in doc.views() {
        ensure!(
            v.offset()
                .checked_add(v.length())
                .is_some_and(|end| end <= v.buffer().length()),
            "invalid buffer view"
        );
    }
    for a in doc.accessors() {
        read::check(&a, &buffers)?;
    }
    Ok((doc, buffers))
}

/// Extensions about the storage of data. [`document`] and the attribute readers
/// undo them, so nothing behind them has to know.
pub fn is_unpacked(extension: &str) -> bool {
    extension == "KHR_mesh_quantization"
        || (cfg!(feature = "meshopt")
            && matches!(
                extension,
                "KHR_meshopt_compression" | "EXT_meshopt_compression"
            ))
}

/// Extensions that change only the look of a material, such as `KHR_materials_unlit`, by their
/// names. The geometry and the basic material can be read without them.
pub fn is_material_look(extension: &str) -> bool {
    !supported(extension)
        && extension
            .split_once('_')
            .is_some_and(|(_, name)| name.starts_with("materials_"))
}

/// Unsupported extensions without which the whole model can still be read: a warning even where the
/// file requires them. The channels of `KHR_animation_pointer` are left out, see [`channels`].
pub fn is_dispensable(extension: &str) -> bool {
    is_material_look(extension) || matches!(extension, "KHR_animation_pointer" | "KHR_xmp_json_ld")
}

pub fn supported(extension: &str) -> bool {
    is_unpacked(extension)
        || matches!(
            extension,
            "KHR_materials_emissive_strength" | "KHR_texture_transform"
        )
        || (cfg!(feature = "scene") && extension == "KHR_lights_punctual")
}

/// Extensions the import ignores: optional ones and [`is_dispensable`].
pub fn unsupported_extensions(doc: &Document) -> impl Iterator<Item = Warning> {
    doc.extensions_used().filter(|e| !supported(e)).map(|e| {
        Warning::new(
            WarningKind::Extension,
            e,
            "not supported, its data is ignored",
        )
    })
}

pub fn is_triangles(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::Triangles | Mode::TriangleFan | Mode::TriangleStrip
    )
}

pub fn static_scene(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    profile: vela::asset::Profile,
) -> Result<Bake> {
    let opts = BakeOptions {
        profile,
        ..BakeOptions::default()
    };
    static_scene_with_options(doc, buffers, root, &opts)
}

pub fn static_scene_with_options(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    opts: &BakeOptions,
) -> Result<Bake> {
    // Determine the selected scene's mesh/material closure before decoding
    // images or expanding geometry. A mesh-only document has no scene roots.
    let mut used_mesh = vec![doc.nodes().len() == 0; doc.meshes().len()];
    let mut used_material = vec![false; doc.materials().len()];
    let mut reached = vec![false; doc.nodes().len()];
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        let mut pending = Vec::with_capacity(reached.len());
        pending.extend(scene.nodes());
        while let Some(n) = pending.pop() {
            ensure!(
                !std::mem::replace(&mut reached[n.index()], true),
                "cycle or shared child node"
            );
            if let Some(mesh) = n.mesh() {
                used_mesh[mesh.index()] = true;
            }
            pending.extend(n.children());
        }
    } else {
        for mesh in doc.nodes().filter_map(|n| n.mesh()) {
            used_mesh[mesh.index()] = true;
        }
    }
    for mesh in doc.meshes().filter(|m| used_mesh[m.index()]) {
        for p in mesh.primitives() {
            if let Some(i) = p.material().index() {
                used_material[i] = true;
            }
        }
    }
    let mut bake =
        materials::import_selected_with_options(doc, buffers, root, opts, &used_material)?;
    bake.warnings.extend(unsupported_extensions(doc));
    if doc.scenes().len() > 1 {
        bake.warnings.push(Warning::new(
            WarningKind::Scene,
            "glTF",
            format!(
                "only the default one of {} scenes is baked",
                doc.scenes().len()
            ),
        ));
    }
    if !cfg!(feature = "scene") && doc.cameras().len() != 0 {
        bake.warnings.push(Warning::new(
            WarningKind::Camera,
            "glTF",
            "cameras are left out without the `scene` feature",
        ));
    }
    if doc.animations().len() != 0 {
        bake.warnings.push(Warning::new(
            WarningKind::Animation,
            "glTF",
            format!(
                "{} animations are left out, bake them to .vanim",
                doc.animations().len()
            ),
        ));
    }
    let mut remap = vec![0u32; used_material.len()];
    for (new, (old, _)) in used_material
        .iter()
        .enumerate()
        .filter(|(_, v)| **v)
        .enumerate()
    {
        remap[old] = u32::try_from(new + 1)?;
    }
    let mut meshes = Vec::with_capacity(doc.meshes().len());
    let mut default = None;
    // Geometries by position and index accessor, then by the whole key.
    let mut known: HashMap<_, Vec<(GeometryKey, u32)>> =
        HashMap::with_capacity(doc.meshes().map(|m| m.primitives().len()).sum());
    #[cfg(feature = "baked-light")]
    let mut lit = crate::light::Attach::new(doc.meshes().len());
    let mut colored = (0usize, String::new());
    for mesh in doc.meshes() {
        if !used_mesh[mesh.index()] {
            meshes.push(Vec::new());
            continue;
        }
        let mut parts = Vec::with_capacity(mesh.primitives().len());
        for p in mesh.primitives() {
            let place = || format!("mesh {} primitive {}", mesh.index(), p.index());
            if !is_triangles(p.mode()) {
                bake.warnings.push(Warning::new(
                    WarningKind::Topology,
                    place(),
                    format!("{:?} are not supported and left out", p.mode()),
                ));
                continue;
            }
            if p.get(&Semantic::Colors(0)).is_some() {
                if colored.0 == 0 {
                    colored.1 = place();
                }
                colored.0 += 1;
            }
            let material = match p.material().index() {
                Some(i) => remap[i],
                None => *default.get_or_insert_with(|| {
                    bake.materials.push(Surface {
                        metallic: 1.,
                        roughness: 1.,
                        ..Surface::default()
                    });
                    bake.material_names.push("DefaultMaterial".into());
                    bake.materials.len() as u32
                }),
            };
            let key = GeometryKey::new(&p, opts).with_context(place)?;
            let accessors = (p.get(&Semantic::Positions).map(|a| a.index()), key.indices);
            let twins = known.entry(accessors).or_default();
            let geometry = if let Some((_, id)) = twins.iter().find(|(k, _)| *k == key) {
                *id
            } else {
                let id = u32::try_from(bake.geometries.len())? + 1;
                #[cfg(feature = "baked-light")]
                let g = lit.geometry(&p, id, buffers, opts);
                #[cfg(not(feature = "baked-light"))]
                let g = primitive_with_options(&p, buffers, opts);
                bake.geometries.push(g.with_context(place)?);
                twins.push((key, id));
                id
            };
            ensure!(
                bake.geometries[geometry as usize - 1].uvs().is_some()
                    || bake.materials[material as usize - 1].maps == [0; 4],
                "mapped primitive lacks the selected TEXCOORD attribute"
            );
            parts.push((geometry, material));
            #[cfg(feature = "baked-light")]
            lit.parts[mesh.index()].push(p.index());
        }
        meshes.push(parts);
    }
    if colored.0 != 0 {
        bake.warnings.push(Warning::new(
            WarningKind::VertexColor,
            colored.1,
            format!(
                "COLOR_0 is stored; enable vertex-colors for opaque forward rendering ({} primitives)",
                colored.0
            ),
        ));
    }
    let mut visited = reached;
    visited.fill(false);
    let mut stack = Vec::with_capacity(visited.len());
    #[cfg(feature = "scene")]
    let identity = vela::glam::Affine3A::IDENTITY;
    #[cfg(not(feature = "scene"))]
    let identity = ();
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        stack.extend(scene.nodes().map(|n| (n, 0, identity)));
    } else {
        for n in doc.nodes() {
            for c in n.children() {
                visited[c.index()] = true;
            }
        }
        stack.extend(
            doc.nodes()
                .filter(|n| !visited[n.index()])
                .map(|n| (n, 0, identity)),
        );
        visited.fill(false);
    }
    stack.reverse();
    while let Some((n, parent, world)) = stack.pop() {
        ensure!(
            !std::mem::replace(&mut visited[n.index()], true),
            "cycle or shared child node"
        );
        ensure!(n.skin().is_none(), "skinning requires a static pose export");
        let (translation, rot, scale) = node_transform_with_warnings(&n, &mut bake.warnings)
            .with_context(|| format!("node {}", n.index()))?;
        let mut node = Node {
            parent,
            translation: translation.to_array(),
            rotation: rot.to_array(),
            scale: scale.to_array(),
            ..Node::default()
        };
        let parts = n.mesh().map_or(&[][..], |m| meshes[m.index()].as_slice());
        if let &[(g, m)] = parts {
            node.geometry = g;
            node.material = m;
        }
        bake.nodes.push((node, n.name().unwrap_or_default().into()));
        let id = u32::try_from(bake.nodes.len())?;
        if parts.len() > 1 {
            append_parts(&mut bake, parts, id);
        }
        #[cfg(feature = "baked-light")]
        lit.place(&n, id, opts);
        #[cfg(feature = "scene")]
        let world = {
            let local =
                vela::glam::Affine3A::from_scale_rotation_translation(scale, rot, translation);
            let world = world * local;
            append_node_components(&mut bake, &n, id, world, opts)?;
            world
        };
        let start = stack.len();
        stack.extend(n.children().map(|c| (c, id, world)));
        stack[start..].reverse();
    }
    if doc.nodes().len() == 0 {
        for parts in &meshes {
            append_parts(&mut bake, parts, 0);
        }
    }
    #[cfg(feature = "scene")]
    {
        if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next())
            && let Some(raw) = scene.extras().as_ref()
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.get())
            && let Some(vela_scene) = val.get("VELA_scene")
        {
            import_vela_scene_json(&mut bake, vela_scene)?;
        }
        if let Some(sidecar) = &opts.scene_sidecar {
            let text = std::fs::read_to_string(sidecar)
                .with_context(|| format!("reading sidecar {}", sidecar.display()))?;
            let val: serde_json::Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing sidecar {}", sidecar.display()))?;
            let root_val = val.get("VELA_scene").unwrap_or(&val);
            import_vela_scene_json(&mut bake, root_val)?;
        }
    }
    #[cfg(feature = "baked-light")]
    lit.finish(opts, &mut bake)?;
    ensure!(!bake.nodes.is_empty(), "empty glTF scene");
    bake.report_levels();
    if opts.strict {
        crate::warning::deny(&bake.warnings)?;
    }
    Ok(bake)
}

/// Whether every light gets a geometry of its own.
pub fn inside(_opts: &BakeOptions) -> bool {
    #[cfg(feature = "baked-light")]
    return _opts.light.as_ref().is_some_and(|l| l.inside);
    #[cfg(not(feature = "baked-light"))]
    false
}

/// Which light belongs to which geometry and node while a document is read.
#[cfg(feature = "baked-light")]
pub struct Lit {
    /// Lit places of every geometry: glTF node and primitive.
    pub users: HashMap<(Option<usize>, Option<usize>), Vec<(GeometryKey, Vec<(usize, usize)>)>>,
    pub streams: HashMap<(usize, usize), u32>,
    /// Primitive of every part, by mesh.
    pub parts: Vec<Vec<usize>>,
    pub nodes: Vec<Vec<usize>>,
}
#[cfg(feature = "baked-light")]
impl Lit {
    pub fn new(doc: &Document, opts: &BakeOptions, used: &[bool]) -> Result<Self> {
        let mut nodes = vec![Vec::new(); used.len()];
        for n in doc.nodes() {
            if let Some(mesh) = n.mesh() {
                nodes[mesh.index()].push(n.index());
            }
        }
        let mut users: HashMap<_, Vec<(GeometryKey, Vec<_>)>> = HashMap::new();
        if let Some(light) = &opts.light {
            for mesh in doc.meshes().filter(|m| used[m.index()]) {
                for p in mesh.primitives().filter(|p| is_triangles(p.mode())) {
                    let key = GeometryKey::new(&p, opts)?;
                    let at = (p.get(&Semantic::Positions).map(|a| a.index()), key.indices);
                    let lit = (nodes[mesh.index()].iter().map(|&n| (n, p.index())))
                        .filter(|place| light.by_vertex.contains_key(place));
                    let twins = users.entry(at).or_default();
                    if let Some((_, all)) = twins.iter_mut().find(|(k, _)| *k == key) {
                        all.extend(lit);
                    } else {
                        let lit = lit.collect();
                        twins.push((key, lit));
                    }
                }
            }
        }
        let parts = vec![Vec::new(); used.len()];
        Ok(Self {
            users,
            streams: HashMap::new(),
            parts,
            nodes,
        })
    }

    pub fn geometry(
        &mut self,
        bake: &mut Bake,
        p: &Primitive<'_>,
        key: &GeometryKey,
        buffers: &[Cow<'_, [u8]>],
        opts: &BakeOptions,
    ) -> Result<()> {
        let at = (p.get(&Semantic::Positions).map(|a| a.index()), key.indices);
        let users = (self.users.get(&at).into_iter().flatten()).find(|(k, _)| k == key);
        let (Some((_, users)), Some(light)) = (users, &opts.light) else {
            bake.geometries
                .push(primitive_with_options(p, buffers, opts)?);
            return Ok(());
        };
        // Lights of twins come in document order, as the twins themselves do.
        let next = || {
            users
                .iter()
                .find(|u| !self.streams.contains_key(u))
                .copied()
        };
        let users: Vec<_> = if light.inside {
            next().into_iter().collect()
        } else {
            users.clone()
        };
        if users.is_empty() {
            bake.geometries
                .push(primitive_with_options(p, buffers, opts)?);
            return Ok(());
        }
        let mut elements = Vec::new();
        let g = geometry_with_options(p, buffers, Some(&mut elements), opts)?;
        let count = p.get(&Semantic::Positions).map_or(0, |a| a.count());
        let lights: Vec<_> = users.iter().map(|place| &light.by_vertex[place]).collect();
        for l in &lights {
            ensure!(
                l.planes.len() == light.layers.len() && l.planes.iter().all(|p| p.len() == count),
                "light does not match the vertices of the primitive"
            );
        }
        let (g, planes) = crate::light::weld(&g, &elements, &lights)?;
        bake.geometries.push(g);
        let geometry = u32::try_from(bake.geometries.len())?;
        for (place, planes) in users.iter().zip(planes) {
            bake.light
                .streams
                .push(vela::asset::light::LightStream { geometry, planes });
            self.streams
                .insert(*place, u32::try_from(bake.light.streams.len())?);
        }
        if bake.light.layers.is_empty() {
            bake.light.layers.clone_from(&light.layers);
            bake.light.groups.clone_from(&light.groups);
        }
        Ok(())
    }

    /// Light the baked nodes `id..` that came from the parts of `n`.
    pub fn place(&self, bake: &mut Bake, n: &gltf::Node<'_>, id: u32) {
        let Some(mesh) = n.mesh() else { return };
        let parts = &self.parts[mesh.index()];
        for (i, primitive) in (1..).zip(parts) {
            if let Some(&stream) = self.streams.get(&(n.index(), *primitive)) {
                let node = if parts.len() == 1 { id } else { id + i };
                bake.light
                    .surfaces
                    .push(crate::light::by_vertex(node, 1, stream));
            }
        }
    }
}

pub fn append_parts(bake: &mut Bake, parts: &[(u32, u32)], parent: u32) {
    bake.nodes.reserve(parts.len());
    for &(geometry, material) in parts {
        bake.nodes.push((
            Node {
                parent,
                geometry,
                material,
                ..Node::default()
            },
            String::new(),
        ));
    }
}

pub fn check_span(
    v: &gltf::buffer::View<'_>,
    offset: usize,
    size: usize,
    count: usize,
) -> Result<()> {
    let stride = v.stride().unwrap_or(size);
    let end = count
        .checked_sub(1)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| n.checked_add(offset))
        .and_then(|n| n.checked_add(size));
    ensure!(
        stride >= size && end.is_some_and(|n| n <= v.length()),
        "invalid accessor extent"
    );
    Ok(())
}

pub fn primitive(p: &Primitive<'_>, buffers: &[Cow<'_, [u8]>]) -> Result<Geometry> {
    primitive_with_options(p, buffers, &BakeOptions::default())
}

pub fn primitive_with_options(
    p: &Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    opts: &BakeOptions,
) -> Result<Geometry> {
    ensure!(
        p.morph_targets().next().is_none(),
        "morph targets require a static export"
    );
    geometry_with_options(p, buffers, None, opts)
}

/// Decode one primitive for a caller with vertex streams of its own.
///
/// Vertices the primitive does not draw are dropped, and missing normals split
/// every corner. `corner_map` receives the accessor element of each resulting
/// vertex. With a map, equal vertices are not merged, because their skin weights
/// or morph deltas may differ: gather those streams through the map, then
/// [`Weld`] all of them together. Without a map equal vertices are merged here.
pub fn geometry(
    p: &Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    corner_map: Option<&mut Vec<u32>>,
) -> Result<Geometry> {
    geometry_with_options(p, buffers, corner_map, &BakeOptions::default())
}

/// Attributes that end up in a geometry. Validation and [`GeometryKey`] use the
/// same list, so no stream is read without being part of the key.
pub fn is_read(semantic: &Semantic, uv: &MaterialUv) -> bool {
    match semantic {
        Semantic::Positions | Semantic::Normals | Semantic::Tangents | Semantic::Colors(0) => true,
        Semantic::TexCoords(set) => *set == uv.set,
        _ => false,
    }
}

/// Everything the result of [`geometry_with_options`] depends on within one
/// document. The resolved UV mapping counts, not the material it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct GeometryKey {
    /// Accessor of every attribute that is read.
    pub attributes: Vec<(Semantic, usize)>,
    pub indices: Option<usize>,
    pub mode: Mode,
    pub uv: MaterialUv,
    pub morph_targets: usize,
    pub strip_tangents: bool,
    /// Accessor of the UV set for light maps.
    pub light_uv: Option<usize>,
}

impl GeometryKey {
    pub fn new(p: &Primitive<'_>, opts: &BakeOptions) -> Result<Self> {
        let uv = material_uv_transform(&p.material())?;
        let mut attributes = Vec::with_capacity(p.attributes().len());
        attributes.extend(
            p.attributes()
                .filter(|(semantic, _)| is_read(semantic, &uv))
                .map(|(semantic, a)| (semantic, a.index())),
        );
        Ok(Self {
            attributes,
            indices: p.indices().map(|a| a.index()),
            mode: p.mode(),
            uv,
            morph_targets: p.morph_targets().len(),
            strip_tangents: opts.strip_tangents,
            #[cfg(feature = "baked-light")]
            light_uv: opts
                .light_uv
                .and_then(|set| p.get(&Semantic::TexCoords(set)))
                .map(|a| a.index()),
            #[cfg(not(feature = "baked-light"))]
            light_uv: None,
        })
    }
}

pub fn geometry_with_options(
    p: &Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    corner_map: Option<&mut Vec<u32>>,
    opts: &BakeOptions,
) -> Result<Geometry> {
    let n = p
        .get(&Semantic::Positions)
        .context("missing POSITION")?
        .count();
    let uv = material_uv_transform(&p.material())?;
    for (semantic, a) in p.attributes().filter(|(s, _)| is_read(s, &uv)) {
        ensure!(
            quantized::is_valid(&semantic, &a) && a.count() == n,
            "invalid vertex attribute"
        );
        read::check(&a, buffers)?;
    }
    if let Some(a) = p.indices() {
        ensure!(
            a.dimensions() == Dim::Scalar && matches!(a.data_type(), D::U8 | D::U16 | D::U32),
            "invalid indices"
        );
    }
    let reader = p.reader(|b| buffers.get(b.index()).map(AsRef::as_ref));
    let mut indices: Vec<u32> = match p.indices() {
        Some(a) if a.data_type() == D::U32 => column(&a, buffers, 0, a.count())?.into_owned(),
        Some(a) if a.data_type() == D::U16 => {
            let short = column::<u16>(&a, buffers, 0, a.count())?;
            short.iter().map(|&i| i.into()).collect()
        }
        Some(a) => {
            let byte = column::<u8>(&a, buffers, 0, a.count())?;
            byte.iter().map(|&i| i.into()).collect()
        }
        None => (0..u32::try_from(n)?).collect(),
    };
    // Read only the part of a shared buffer that this primitive refers to.
    let (first, last) = indices
        .iter()
        .fold((u32::MAX, 0), |(lo, hi), &i| (lo.min(i), hi.max(i)));
    ensure!(
        indices.len() >= 3 && (last as usize) < n,
        "invalid triangle index"
    );
    let (skip, count) = (first as usize, (last - first) as usize + 1);
    if first != 0 {
        for i in &mut indices {
            *i -= first;
        }
    }
    let positions = p.get(&Semantic::Positions).context("missing POSITION")?;
    let positions = quantized::vectors::<3>(&positions, buffers, skip, count)?;
    match p.mode() {
        Mode::Triangles => ensure!(indices.len().is_multiple_of(3), "incomplete triangle"),
        Mode::TriangleFan | Mode::TriangleStrip => {
            let mut list = Vec::with_capacity((indices.len() - 2) * 3);
            for (i, t) in indices.windows(3).enumerate() {
                let a = if p.mode() == Mode::TriangleFan {
                    indices[0]
                } else {
                    t[0]
                };
                if p.mode() == Mode::TriangleStrip && i % 2 != 0 {
                    list.extend([t[1], a, t[2]]);
                } else {
                    list.extend([a, t[1], t[2]]);
                }
            }
            indices = list;
        }
        _ => bail!("only triangle primitives are supported"),
    }
    let place = |v: [f32; 2]| uv.transform.transform_point2(v.into()).to_array();
    let identity = uv.transform == vela::glam::Affine2::IDENTITY;
    let uvs = p.get(&Semantic::TexCoords(uv.set)).map(|a| {
        let v = quantized::vectors::<2>(&a, buffers, skip, count)?;
        Ok::<Arc<[_]>, anyhow::Error>(if identity {
            Arc::from(&*v)
        } else {
            v.iter().map(|&v| place(v)).collect()
        })
    });
    let mut attrs = VertexAttributes {
        uvs: uvs.transpose()?,
        colors: reader
            .read_colors(0)
            .map(|v| v.into_rgba_f32().skip(skip).take(count).collect()),
        ..VertexAttributes::default()
    };
    if !opts.strip_tangents {
        attrs.tangents = p
            .get(&Semantic::Tangents)
            .map(|a| quantized::directions::<4>(&a, buffers, skip, count))
            .transpose()?
            .map(|v| Arc::from(&*v));
    }
    // Element of every split corner, relative to `first`.
    let mut corners = None;
    let mut vertices: Vec<_> = if let Some(normals) = p.get(&Semantic::Normals) {
        let normals = quantized::directions::<3>(&normals, buffers, skip, count)?;
        positions
            .iter()
            .zip(&*normals)
            .map(|(&position, &normal)| Vertex { position, normal })
            .collect()
    } else {
        // glTF requires flat normals here. Split corners so hard edges survive.
        let mut vertices = Vec::with_capacity(indices.len());
        for tri in indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|i| Vec3::from(positions[i as usize]));
            let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
            vertices.extend([a, b, c].map(|v| Vertex::new(v, normal)));
        }
        attrs.uvs = expand(attrs.uvs, &indices);
        attrs.colors = expand(attrs.colors, &indices);
        attrs.tangents = None;
        #[cfg(feature = "baked-light")]
        {
            attrs.light_uvs = expand(attrs.light_uvs, &indices);
        }
        let split = (0..u32::try_from(indices.len())?).collect();
        corners = Some(std::mem::replace(&mut indices, split));
        vertices
    };
    let kept = if corner_map.is_some() {
        compact(&mut indices, vertices.len())
    } else {
        let mut weld = Weld::new(vertices.len()).stream(&vertices)?;
        if let Some(uvs) = &attrs.uvs {
            weld = weld.stream(uvs)?;
        }
        if let Some(colors) = &attrs.colors {
            weld = weld.stream(colors)?;
        }
        if let Some(tangents) = &attrs.tangents {
            weld = weld.stream(tangents)?;
        }
        #[cfg(feature = "baked-light")]
        if let Some(uvs) = &attrs.light_uvs {
            weld = weld.stream(uvs)?;
        }
        weld.run(&mut indices)
    };
    if let Some(kept) = &kept {
        gather(&mut vertices, kept);
        attrs.uvs = expand(attrs.uvs, kept);
        attrs.colors = expand(attrs.colors, kept);
        attrs.tangents = expand(attrs.tangents, kept);
        #[cfg(feature = "baked-light")]
        {
            attrs.light_uvs = expand(attrs.light_uvs, kept);
        }
    }
    if let Some(map) = corner_map {
        let element = |i: usize| {
            let vertex = kept.as_ref().map_or(i, |k| k[i] as usize);
            first + corners.as_ref().map_or(vertex as u32, |c| c[vertex])
        };
        map.extend((0..vertices.len()).map(element));
    }
    Ok(Geometry::new_with_attributes(vertices, indices, attrs)?)
}

pub fn expand<T: Copy>(stream: Option<Arc<[T]>>, indices: &[u32]) -> Option<Arc<[T]>> {
    stream.map(|v| indices.iter().map(|&i| v[i as usize]).collect())
}

#[cfg(feature = "scene")]
pub fn append_node_components(
    bake: &mut Bake,
    n: &gltf::Node<'_>,
    node_id: u32,
    world: vela::glam::Affine3A,
    opts: &BakeOptions,
) -> Result<()> {
    use std::f32::consts::{FRAC_PI_2, PI};
    use vela::asset::components::{CAMERA, Component, POINT, SPOT, SUN};

    let has_camera = n.camera().is_some();
    let has_light = n.light().is_some();
    if !has_camera && !has_light {
        return Ok(());
    }
    let axes = [
        world.matrix3.x_axis,
        world.matrix3.y_axis,
        world.matrix3.z_axis,
    ]
    .map(Vec3::from);
    let world_rot = if node::is_flat(axes) {
        node::decompose(axes)?.0
    } else {
        world.to_scale_rotation_translation().1
    };
    let world_pos = Vec3::from(world.translation);
    let base_node = Node {
        translation: world_pos.to_array(),
        rotation: world_rot.normalize().to_array(),
        ..Node::default()
    };
    let name = n.name().unwrap_or_default();
    let mut reusable_root = {
        let existing = &bake.nodes[node_id as usize - 1].0;
        existing.parent == 0 && existing.geometry == 0 && existing.scale == [1.0, 1.0, 1.0]
    };

    let mut alloc_node = |bake: &mut Bake, label: &str| -> Result<(u32, Node)> {
        if reusable_root {
            reusable_root = false;
            let entry = &mut bake.nodes[node_id as usize - 1];
            entry.0.translation = base_node.translation;
            entry.0.rotation = base_node.rotation;
            if entry.1.is_empty() && !label.is_empty() {
                entry.1 = label.into();
            }
            Ok((node_id, entry.0))
        } else {
            let new_id = u32::try_from(bake.nodes.len() + 1)?;
            bake.nodes.push((base_node, label.into()));
            Ok((new_id, base_node))
        }
    };

    if let Some(cam) = n.camera()
        && let gltf::camera::Projection::Orthographic(_) = cam.projection()
    {
        bake.warnings.push(Warning::new(
            WarningKind::Camera,
            format!("camera {:?}", cam.name().unwrap_or(name)),
            "orthographic cameras are not supported and left out",
        ));
    }
    if let Some(cam) = n.camera()
        && let gltf::camera::Projection::Perspective(p) = cam.projection()
    {
        let yfov_deg = p.yfov().to_degrees();
        let near = p.znear();
        let far = p.zfar().unwrap_or(opts.open_far.max(near * 1000.0));
        let aspect = p.aspect_ratio().unwrap_or(16.0 / 9.0);
        let (target_node, node_val) = alloc_node(bake, cam.name().unwrap_or(name))?;
        let comp = Component {
            node: target_node,
            kind: vela::asset::components::ComponentKind::from_code(CAMERA),
            color: [0.0; 3],
            value: yfov_deg,
            params: [near, far],
            aspect,
        };
        comp.validate(&node_val)
            .with_context(|| format!("glTF camera {name}"))?;
        bake.components.push(comp);
        bake.name_component(target_node, [n.name(), cam.name()]);
    }

    if let Some(light) = n.light() {
        let color = light.color();
        let unit_scale = match opts.light_units {
            LightUnits::Compat => 1.0,
            LightUnits::Photometric => 1.0 / 683.0,
        };
        let intensity = light.intensity() * unit_scale;
        let range = light.range().unwrap_or(0.0).max(0.0);
        let (kind, value, params, aspect) = match light.kind() {
            gltf::khr_lights_punctual::Kind::Directional => (
                SUN,
                intensity,
                [
                    vela::lights::DirectionalLight::new(Vec3::ONE, 1.0).source_radius,
                    0.0,
                ],
                0.0,
            ),
            gltf::khr_lights_punctual::Kind::Point => {
                (POINT, intensity * 4.0 * PI, [0.0, 0.0], range)
            }
            gltf::khr_lights_punctual::Kind::Spot {
                inner_cone_angle,
                outer_cone_angle,
            } => {
                let outer = outer_cone_angle.clamp(0.01, FRAC_PI_2);
                let inner = inner_cone_angle.clamp(0.0, outer);
                let penumbra = if outer > 0.0 {
                    (1.0 - inner / outer).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (SPOT, intensity * 4.0 * PI, [outer, penumbra], range)
            }
        };
        let (target_node, node_val) = alloc_node(bake, light.name().unwrap_or(name))?;
        let comp = Component {
            node: target_node,
            kind: vela::asset::components::ComponentKind::from_code(kind),
            color,
            value,
            params,
            aspect,
        };
        comp.validate(&node_val)
            .with_context(|| format!("glTF light {name}"))?;
        bake.components.push(comp);
        bake.name_component(target_node, [n.name(), light.name()]);
    }
    Ok(())
}

#[cfg(feature = "scene")]
pub use crate::gltf_scene::import_vela_scene_json;
