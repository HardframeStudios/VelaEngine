//! Static glTF 2.0 scene import. No filesystem access unless a base directory
//! is supplied; relative resources must stay inside that directory.
#[cfg(feature = "scene")]
use crate::LightUnits;
use crate::{
    Bake, BakeOptions,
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

#[path = "gltf_materials.rs"]
pub mod materials;
#[path = "gltf_read.rs"]
pub mod read;
use read::column;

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
    let (doc, buffers) = document(bytes, root)?;
    static_scene_with_options(&doc, &buffers, root, opts)
}

pub type Buffers<'a> = Vec<Cow<'a, [u8]>>;
pub fn document<'a>(bytes: &'a [u8], root: Option<&Path>) -> Result<(Document, Buffers<'a>)> {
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
    let model: gltf::json::Root = gltf::json::deserialize::from_slice(&json)?;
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
    for ext in doc.extensions_required() {
        let supported = matches!(
            ext,
            "KHR_materials_emissive_strength" | "KHR_texture_transform"
        ) || (cfg!(feature = "scene") && ext == "KHR_lights_punctual");
        ensure!(supported, "unsupported required extension: {ext}");
    }
    let mut buffers = Vec::with_capacity(doc.buffers().len());
    for b in doc.buffers() {
        let data = match b.source() {
            gltf::buffer::Source::Bin => blob.take().context("missing GLB BIN chunk")?,
            gltf::buffer::Source::Uri(uri) => Cow::Owned(resource(uri, root)?),
        };
        ensure!(data.len() >= b.length(), "truncated buffer");
        buffers.push(data);
    }
    for v in doc.views() {
        ensure!(
            v.offset()
                .checked_add(v.length())
                .is_some_and(|end| end <= v.buffer().length()),
            "invalid buffer view"
        );
    }
    for a in doc.accessors() {
        ensure!(
            (1..=u32::MAX as usize).contains(&a.count()),
            "invalid accessor count"
        );
        if let Some(v) = a.view() {
            check_span(&v, a.offset(), a.size(), a.count())?;
        }
        if let Some(s) = a.sparse() {
            ensure!((1..=a.count()).contains(&s.count()), "invalid sparse count");
            let i = s.indices();
            check_span(&i.view(), i.offset(), i.index_type().size(), s.count())?;
            check_span(&s.values().view(), s.values().offset(), a.size(), s.count())?;
        }
    }
    Ok((doc, buffers))
}

pub fn node_rotation(q: [f32; 4]) -> Result<vela::glam::Quat> {
    let q = vela::glam::Quat::from_array(q);
    ensure!(
        (q.length_squared() - 1.).abs() <= 0.016,
        "invalid node rotation"
    );
    Ok(q.normalize())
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
    for mesh in doc.meshes() {
        if !used_mesh[mesh.index()] {
            meshes.push(Vec::new());
            continue;
        }
        let mut parts = Vec::with_capacity(mesh.primitives().len());
        for p in mesh.primitives() {
            if !matches!(
                p.mode(),
                Mode::Triangles | Mode::TriangleFan | Mode::TriangleStrip
            ) {
                eprintln!(
                    "mesh {} primitive {}: skipping unsupported {:?} topology",
                    mesh.index(),
                    p.index(),
                    p.mode()
                );
                continue;
            }
            if p.get(&Semantic::Colors(0)).is_some() {
                eprintln!(
                    "mesh {} primitive {}: COLOR_0 is preserved but not used by the standard renderer",
                    mesh.index(),
                    p.index()
                );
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
            let place = || format!("mesh {} primitive {}", mesh.index(), p.index());
            let key = GeometryKey::new(&p, opts).with_context(place)?;
            let accessors = (p.get(&Semantic::Positions).map(|a| a.index()), key.indices);
            let twins = known.entry(accessors).or_default();
            let geometry = if let Some((_, id)) = twins.iter().find(|(k, _)| *k == key) {
                *id
            } else {
                let g = primitive_with_options(&p, buffers, opts).with_context(place)?;
                bake.geometries.push(g);
                let id = u32::try_from(bake.geometries.len())?;
                twins.push((key, id));
                id
            };
            ensure!(
                bake.geometries[geometry as usize - 1].uvs().is_some()
                    || bake.materials[material as usize - 1].maps == [0; 4],
                "mapped primitive lacks the selected TEXCOORD attribute"
            );
            parts.push((geometry, material));
        }
        meshes.push(parts);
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
    while let Some((n, parent, parent_world)) = stack.pop() {
        ensure!(
            !std::mem::replace(&mut visited[n.index()], true),
            "cycle or shared child node"
        );
        ensure!(n.skin().is_none(), "skinning requires a static pose export");
        let (translation, rotation, scale) = n.transform().decomposed();
        let rot = node_rotation(rotation)?;
        let mut node = Node {
            parent,
            translation,
            rotation: rot.to_array(),
            scale,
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
        #[cfg(feature = "scene")]
        let parent_world = {
            let local = vela::glam::Affine3A::from_scale_rotation_translation(
                Vec3::from(scale),
                rot,
                Vec3::from(translation),
            );
            let world = parent_world * local;
            append_node_components(&mut bake, &n, id, world, opts)?;
            world
        };
        let start = stack.len();
        stack.extend(n.children().map(|c| (c, id, parent_world)));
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
    ensure!(!bake.nodes.is_empty(), "empty glTF scene");
    Ok(bake)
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

/// Vela stores one UV stream per primitive. Resolve overrides before comparing
/// maps, including the identity mapping of slots without the extension.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MaterialUv {
    pub set: u32,
    pub transform: vela::glam::Affine2,
}

pub fn material_uv_transform(m: &gltf::Material<'_>) -> Result<MaterialUv> {
    use gltf::json::{deserialize, extensions::texture::TextureTransform};
    use vela::glam::Affine2;

    let mut selected = None;
    let mut select = |set, offset: [f32; 2], rotation, scale: [f32; 2]| -> Result<()> {
        let transform =
            Affine2::from_scale_angle_translation(scale.into(), rotation, offset.into());
        ensure!(transform.is_finite(), "non-finite KHR_texture_transform");
        let uv = MaterialUv { set, transform };
        ensure!(
            selected.is_none_or(|other| other == uv),
            "material {:?} requires different UV sets or transforms; Vela stores one UV stream",
            m.index()
        );
        selected = Some(uv);
        Ok(())
    };
    let pbr = m.pbr_metallic_roughness();
    for t in [
        pbr.base_color_texture(),
        pbr.metallic_roughness_texture(),
        m.emissive_texture(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(xf) = t.texture_transform() {
            select(
                xf.tex_coord().unwrap_or(t.tex_coord()),
                xf.offset(),
                xf.rotation(),
                xf.scale(),
            )?;
        } else {
            select(t.tex_coord(), [0.; 2], 0., [1.; 2])?;
        }
    }
    // gltf exposes normal and occlusion transforms as untyped extensions.
    let normal = m.normal_texture();
    let ao = m.occlusion_texture();
    let extension = "KHR_texture_transform";
    for (set, value) in [
        normal
            .as_ref()
            .map(|t| (t.tex_coord(), t.extension_value(extension))),
        ao.as_ref()
            .map(|t| (t.tex_coord(), t.extension_value(extension))),
    ]
    .into_iter()
    .flatten()
    {
        let xf: TextureTransform = value
            .cloned()
            .map(deserialize::from_value)
            .transpose()
            .context("invalid KHR_texture_transform")?
            .unwrap_or_default();
        select(
            xf.tex_coord.unwrap_or(set),
            xf.offset.0,
            xf.rotation.0,
            xf.scale.0,
        )?;
    }
    Ok(selected.unwrap_or_default())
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
        let kind = (a.data_type(), a.dimensions());
        let valid = match semantic {
            Semantic::Positions | Semantic::Normals => kind == (D::F32, Dim::Vec3),
            Semantic::Tangents => kind == (D::F32, Dim::Vec4),
            Semantic::TexCoords(_) => {
                matches!(kind, (D::F32 | D::U8 | D::U16, Dim::Vec2))
            }
            _ => matches!(kind, (D::F32 | D::U8 | D::U16, Dim::Vec3 | Dim::Vec4)),
        };
        ensure!(valid && a.count() == n, "invalid vertex attribute");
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
    let vectors = |semantic| {
        p.get(&semantic)
            .map(|a| column::<[f32; 3]>(&a, buffers, skip, count))
            .transpose()
    };
    let positions = vectors(Semantic::Positions)?.context("invalid positions")?;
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
    let uvs: Option<Arc<[[f32; 2]]>> = match p.get(&Semantic::TexCoords(uv.set)) {
        Some(a) if a.data_type() == D::F32 => {
            let v = column::<[f32; 2]>(&a, buffers, skip, count)?;
            Some(if identity {
                Arc::from(&*v)
            } else {
                v.iter().map(|&v| place(v)).collect()
            })
        }
        _ => reader.read_tex_coords(uv.set).map(|v| {
            let v = v.into_f32().skip(skip).take(count);
            if identity {
                v.collect()
            } else {
                v.map(place).collect()
            }
        }),
    };
    let mut attrs = VertexAttributes {
        uvs,
        colors: reader
            .read_colors(0)
            .map(|v| v.into_rgba_f32().skip(skip).take(count).collect()),
        tangents: if opts.strip_tangents {
            None
        } else {
            p.get(&Semantic::Tangents)
                .map(|a| column(&a, buffers, skip, count))
                .transpose()?
                .map(|v| Arc::from(&*v))
        },
    };
    // Element of every split corner, relative to `first`.
    let mut corners = None;
    let mut vertices: Vec<_> = if let Some(normals) = vectors(Semantic::Normals)? {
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
        weld.run(&mut indices)
    };
    if let Some(kept) = &kept {
        gather(&mut vertices, kept);
        attrs.uvs = expand(attrs.uvs, kept);
        attrs.colors = expand(attrs.colors, kept);
        attrs.tangents = expand(attrs.tangents, kept);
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
    let (_, world_rot, world_pos) = world.to_scale_rotation_translation();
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
        && let gltf::camera::Projection::Perspective(p) = cam.projection()
    {
        let yfov_deg = p.yfov().to_degrees();
        let near = p.znear();
        let far = p.zfar().unwrap_or((near * 1000.0).max(1000.0));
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
    }
    Ok(())
}

#[cfg(feature = "scene")]
pub use crate::gltf_scene::import_vela_scene_json;
