//! Baked light that comes beside a glTF. It is given in the vertex order of the source and
//! attached before vertices are welded: after that, neighbours with other light are one.
use crate::{
    Bake, BakeOptions, Warning, WarningKind,
    gltf::{expand, geometry_with_options, primitive_with_options, quantized},
    mesh::Written,
    weld::{Weld, gather},
};
use anyhow::{Context, Result, ensure};
use gltf::{Primitive, mesh::Semantic};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};
use vela::{
    asset::light::{
        BakedSurface, LightGroup, LightLayer, LightStream, LightSurface, LitGeometry,
        RECT_TOLERANCE,
    },
    geometry::{Geometry, VertexAttributes},
};

/// RGB9E5 by vertex for every layer, `None` where a layer has no light.
pub type Planes = Vec<Option<Vec<u32>>>;

/// Where the light of a source surface comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceSurface {
    /// See [`BakedSurface::Maps`]. The primitive has the `TEXCOORD` set
    /// [`BakeOptions::light_uv`].
    Maps {
        rect: [f32; 4],
        texels_per_metre: f32,
    },
    /// Light of every element of the vertex accessors, used by a triangle or
    /// not. `None` and a black plane take no room in the file.
    Vertices(Planes),
}

/// Light of one primitive of one node.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceLight {
    /// One-based, in [`LightInput::groups`].
    pub group: u32,
    pub light: SourceSurface,
}

#[derive(Clone, Debug, Default)]
pub struct LightInput {
    pub layers: Vec<LightLayer>,
    pub groups: Vec<LightGroup>,
    /// By glTF node and primitive, both counted from zero.
    pub surfaces: HashMap<(usize, usize), SourceLight>,
}

/// A geometry that waits for the light of its nodes before it is welded.
pub struct Pending {
    /// Accessor element of every vertex.
    pub elements: Vec<u32>,
    /// Length of the vertex accessors.
    pub count: usize,
    pub light_uvs: Option<Arc<[[u16; 2]]>>,
}

/// A baked node and the light that belongs to it.
pub struct Placed {
    pub node: u32,
    /// Node and primitive of the source.
    pub source: (usize, usize),
}

/// Collects light while a document is read.
#[derive(Default)]
pub struct Attach {
    /// By one-based geometry.
    pub pending: BTreeMap<u32, Pending>,
    /// Source primitive of every baked part, by mesh.
    pub parts: Vec<Vec<usize>>,
    pub placed: Vec<Placed>,
}

impl Attach {
    pub fn new(meshes: usize) -> Self {
        Self {
            parts: vec![Vec::new(); meshes],
            ..Self::default()
        }
    }

    /// Decode a primitive that becomes geometry `id`. With light around it is not welded yet.
    pub fn geometry(
        &mut self,
        p: &Primitive<'_>,
        id: u32,
        buffers: &[Cow<'_, [u8]>],
        opts: &BakeOptions,
    ) -> Result<Geometry> {
        if active(opts).is_none() {
            return primitive_with_options(p, buffers, opts);
        }
        ensure!(
            p.morph_targets().next().is_none(),
            "morph targets require a static export"
        );
        let mut elements = Vec::new();
        let g = geometry_with_options(p, buffers, Some(&mut elements), opts)?;
        let pending = Pending {
            count: p.get(&Semantic::Positions).map_or(0, |a| a.count()),
            light_uvs: match opts.light_uv {
                Some(set) => light_uvs(p, set, buffers, &elements)?,
                None => None,
            },
            elements,
        };
        self.pending.insert(id, pending);
        Ok(g)
    }

    /// Node `n` was baked as `id`, or as `id` and a child for each part.
    pub fn place(&mut self, n: &gltf::Node<'_>, id: u32, opts: &BakeOptions) {
        let (Some(input), Some(mesh)) = (active(opts), n.mesh()) else {
            return;
        };
        let parts = &self.parts[mesh.index()];
        let first = if parts.len() == 1 { id } else { id + 1 };
        for (node, &primitive) in (first..).zip(parts) {
            let source = (n.index(), primitive);
            if input.surfaces.contains_key(&source) {
                self.placed.push(Placed { node, source });
            }
        }
    }

    /// Weld what was put off and fill [`Bake::light`].
    pub fn finish(self, opts: &BakeOptions, bake: &mut Bake) -> Result<()> {
        let Some(input) = active(opts) else {
            return Ok(());
        };
        self.report(input, bake);
        let mut users: HashMap<u32, Vec<&Placed>> = HashMap::with_capacity(self.pending.len());
        for placed in &self.placed {
            let geometry = bake.nodes[placed.node as usize - 1].0.geometry;
            users.entry(geometry).or_default().push(placed);
        }
        let mut stream_of = HashMap::with_capacity(self.placed.len());
        for (&id, pending) in &self.pending {
            let users = users.get(&id).map_or(&[][..], Vec::as_slice);
            let mut own = Vec::with_capacity(users.len());
            let mut mapped = false;
            for user in users {
                let (node, primitive) = user.source;
                match &input.surfaces[&user.source].light {
                    SourceSurface::Maps { .. } => mapped = true,
                    SourceSurface::Vertices(planes) => {
                        own.push(pending.planes(planes, input.layers.len()).with_context(
                            || format!("light of node {node} primitive {primitive}"),
                        )?);
                        stream_of.insert(user.node, bake.light.streams.len() + own.len());
                    }
                }
            }
            if mapped {
                ensure!(
                    pending.light_uvs.is_some(),
                    "a surface lit by map lacks the TEXCOORD set {:?} for its light",
                    opts.light_uv
                );
            }
            let geometry = &mut bake.geometries[id as usize - 1];
            let light_uvs = pending.light_uvs.clone().filter(|_| mapped);
            *geometry = weld(geometry, light_uvs, &mut own)?;
            let streams = own.into_iter().map(|planes| LightStream {
                geometry: id,
                planes: planes.into_iter().map(|p| p.map(Arc::from)).collect(),
            });
            bake.light.streams.extend(streams);
        }
        if self.placed.is_empty() {
            return Ok(());
        }
        bake.light.layers.clone_from(&input.layers);
        bake.light.groups.clone_from(&input.groups);
        bake.light.surfaces.reserve(self.placed.len());
        for placed in &self.placed {
            let source = &input.surfaces[&placed.source];
            let light = match source.light {
                SourceSurface::Maps {
                    rect,
                    texels_per_metre,
                } => BakedSurface::Maps {
                    rect,
                    texels_per_metre,
                },
                SourceSurface::Vertices(_) => BakedSurface::Vertices {
                    stream: u32::try_from(stream_of[&placed.node])?,
                },
            };
            bake.light.surfaces.push(LightSurface {
                node: placed.node,
                group: source.group,
                light,
            });
        }
        let (nodes, geometries) = shape(bake, bake.geometries.iter().map(LitGeometry::from));
        (bake.light.check(&nodes, &geometries)).context("layers, groups or places of the light")
    }

    /// Warn about light that found no surface.
    pub fn report(&self, input: &LightInput, bake: &mut Bake) {
        let placed: HashSet<_> = self.placed.iter().map(|p| p.source).collect();
        let mut lost: Vec<_> = (input.surfaces.keys())
            .filter(|source| !placed.contains(source))
            .collect();
        lost.sort_unstable();
        bake.warnings.extend(lost.iter().map(|(node, primitive)| {
            Warning::new(
                WarningKind::Light,
                format!("node {node} primitive {primitive}"),
                "has baked light but no surface in the baked scene",
            )
        }));
    }
}

/// The light of a bake. Without layers there is none.
pub fn active(opts: &BakeOptions) -> Option<&LightInput> {
    opts.light.as_deref().filter(|l| !l.layers.is_empty())
}

impl Pending {
    /// Light of every vertex from that of the accessor elements.
    pub fn planes(&self, source: &Planes, layers: usize) -> Result<Planes> {
        ensure!(
            source.len() == layers,
            "{} planes for {layers} layers",
            source.len()
        );
        let mut planes = Vec::with_capacity(layers);
        for plane in source {
            let Some(plane) = plane else {
                planes.push(None);
                continue;
            };
            ensure!(
                plane.len() == self.count,
                "{} values for {} vertices",
                plane.len(),
                self.count
            );
            let taken: Vec<_> = self.elements.iter().map(|&e| plane[e as usize]).collect();
            // The top five bits are the exponent, black has no other bit.
            planes.push(taken.iter().any(|w| w << 5 != 0).then_some(taken));
        }
        Ok(planes)
    }
}

/// The light UV set of every vertex.
pub fn light_uvs(
    p: &Primitive<'_>,
    set: u32,
    buffers: &[Cow<'_, [u8]>],
    elements: &[u32],
) -> Result<Option<Arc<[[u16; 2]]>>> {
    let Some(a) = p.get(&Semantic::TexCoords(set)) else {
        return Ok(None);
    };
    let count = p.get(&Semantic::Positions).map_or(0, |a| a.count());
    ensure!(
        quantized::is_valid(&Semantic::TexCoords(set), &a) && a.count() == count,
        "invalid light UV accessor"
    );
    let inside = -RECT_TOLERANCE..=1. + RECT_TOLERANCE;
    let unorm = |x: f32| {
        let value = (x.clamp(0., 1.) * 65535.).round() as u16;
        inside.contains(&x).then_some(value)
    };
    let all: Vec<[u16; 2]> = quantized::vectors::<2>(&a, buffers, 0, count)?
        .iter()
        .map(|&[u, v]| Some([unorm(u)?, unorm(v)?]))
        .collect::<Option<_>>()
        .context("the light UV set leaves its map")?;
    Ok(Some(elements.iter().map(|&e| all[e as usize]).collect()))
}

/// Merge vertices that are equal in every stream and under every light.
pub fn weld(
    g: &Geometry,
    light_uvs: Option<Arc<[[u16; 2]]>>,
    lights: &mut [Planes],
) -> Result<Geometry> {
    let source = VertexAttributes {
        light_uvs,
        ..g.attributes().clone()
    };
    let mut weld = Weld::new(g.vertices().len()).stream(g.vertices())?;
    if let Some(uvs) = &source.uvs {
        weld = weld.stream(uvs)?;
    }
    if let Some(colors) = &source.colors {
        weld = weld.stream(colors)?;
    }
    if let Some(tangents) = &source.tangents {
        weld = weld.stream(tangents)?;
    }
    if let Some(uvs) = &source.light_uvs {
        weld = weld.stream(uvs)?;
    }
    for plane in lights.iter().flatten().flatten() {
        weld = weld.stream(plane)?;
    }
    let mut indices = g.indices().to_vec();
    let Some(kept) = weld.run(&mut indices) else {
        return Ok(g.replace_attributes(source));
    };
    for plane in lights.iter_mut().flatten().flatten() {
        gather(plane, &kept);
    }
    let mut vertices = g.vertices().to_vec();
    gather(&mut vertices, &kept);
    let attributes = VertexAttributes {
        uvs: expand(source.uvs, &kept),
        colors: expand(source.colors, &kept),
        tangents: expand(source.tangents, &kept),
        light_uvs: expand(source.light_uvs, &kept),
        ..Default::default()
    };
    Ok(Geometry::new_with_attributes(
        vertices, indices, attributes,
    )?)
}

/// What the light of a bake is checked against.
pub fn shape(
    bake: &Bake,
    geometries: impl Iterator<Item = LitGeometry>,
) -> (Vec<u32>, Vec<LitGeometry>) {
    let nodes = bake.nodes.iter().map(|(n, _)| n.geometry).collect();
    (nodes, geometries.collect())
}

/// Every plane of light of a one-based geometry, stream by stream.
pub fn planes_of(bake: &Bake, geometry: u32) -> Vec<&[u32]> {
    let streams = bake.light.streams.iter();
    let own = streams.filter(|stream| stream.geometry == geometry);
    own.flat_map(|stream| stream.planes.iter().flatten().map(|plane| &**plane))
        .collect()
}

/// Append the light of `bake`. `written` holds what [`crate::mesh::write_with_dag`] returned
/// for every geometry, with the planes in the order of [`planes_of`].
pub fn write(bake: &Bake, written: &[Written], out: &mut Vec<u8>) -> Result<()> {
    let (nodes, given) = shape(bake, bake.geometries.iter().map(LitGeometry::from));
    bake.light.check(&nodes, &given)?;
    let mut stored = bake.light.clone();
    let mut next = vec![0; written.len()];
    for stream in &mut stored.streams {
        let geometry = stream.geometry as usize - 1;
        let Written {
            order,
            cluster_light,
            ..
        } = &written[geometry];
        let vertices = given[geometry].vertices as usize;
        for plane in stream.planes.iter_mut().flatten() {
            // A hierarchy the geometry came with has its light behind that of the vertices.
            let clusters = match cluster_light.get(next[geometry]) {
                Some(built) => built,
                None => &plane[vertices..],
            };
            next[geometry] += 1;
            let mut all = Vec::with_capacity(order.len() + clusters.len());
            all.extend(order.iter().map(|&i| plane[i]));
            all.extend_from_slice(clusters);
            *plane = all.into();
        }
    }
    let kept = given.iter().zip(written);
    let kept = kept.map(|(g, written)| LitGeometry {
        vertices: written.order.len() as u32,
        cluster_vertices: written.cluster_vertices as u32,
        ..*g
    });
    let (nodes, kept) = shape(bake, kept);
    Ok(stored.write(out, &nodes, &kept)?)
}
