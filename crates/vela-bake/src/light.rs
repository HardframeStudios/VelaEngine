//! Baked light that comes beside a glTF: attached by source vertex before vertices are welded.
use crate::weld::{Weld, gather};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::Arc};
use vela::{
    asset::light::{AssetLight, LightGroup, LightLayer, LightStream, LightSurface},
    geometry::{Geometry, VertexAttributes},
};

/// Largest value RGB9E5 can hold.
pub const RGB9E5_MAX: f32 = 65408.;

/// Shared-exponent colour, rounded to the nearest. Negative and NaN become zero.
pub fn pack_rgb9e5(light: [f32; 3]) -> u32 {
    let c = light.map(|x| if x > 0. { x.min(RGB9E5_MAX) } else { 0. });
    let top = c[0].max(c[1]).max(c[2]);
    let mut e = ((top.to_bits() >> 23) as i32 - 127).max(-16) + 1;
    let q = |e: i32| (f64::from(top) / 2f64.powi(e - 9)).round();
    if q(e) >= 512. {
        e += 1;
    }
    let [r, g, b] = c.map(|x| (f64::from(x) / 2f64.powi(e - 9)).round() as u32);
    r | g << 9 | b << 18 | ((e + 15) as u32) << 27
}

/// Light of one primitive of one node, one plane per layer, in the order of its accessors.
#[derive(Clone, Debug, Default)]
pub struct SourceLight {
    pub planes: Vec<Vec<u32>>,
    pub group: u32,
}

/// Light by glTF node and primitive.
#[derive(Clone, Debug, Default)]
pub struct LightInput {
    pub layers: Vec<LightLayer>,
    pub groups: Vec<LightGroup>,
    pub by_vertex: HashMap<(usize, usize), SourceLight>,
    /// Keep one geometry for every light, as if the light were a vertex attribute.
    pub inside: bool,
}

/// Weld vertices that are equal in every stream and under every light. Returns the light
/// of the kept vertices. `elements` holds the source element of every vertex.
pub fn weld(
    g: &Geometry,
    elements: &[u32],
    lights: &[&SourceLight],
) -> Result<(Geometry, Vec<Vec<Arc<[u32]>>>)> {
    let source = g.attributes();
    let mut planes = Vec::with_capacity(lights.len());
    for l in lights {
        let mut own: Vec<Vec<u32>> = Vec::with_capacity(l.planes.len());
        for p in &l.planes {
            let taken = elements.iter().map(|&e| p.get(e as usize).copied());
            own.push(
                taken
                    .collect::<Option<_>>()
                    .context("light is shorter than its primitive")?,
            );
        }
        planes.push(own);
    }
    let mut weld = Weld::new(g.vertices().len()).stream(g.vertices())?;
    macro_rules! streams { ($($s:expr),*) => { $(if let Some(s) = &$s { weld = weld.stream(s)?; })* } }
    streams!(source.uvs, source.colors, source.tangents, source.light_uvs);
    for p in planes.iter().flatten() {
        weld = weld.stream(p)?;
    }
    let mut indices = g.indices().to_vec();
    let kept = weld.run(&mut indices);
    let Some(kept) = kept else {
        return Ok((g.clone(), share(planes)));
    };
    let mut vertices = g.vertices().to_vec();
    gather(&mut vertices, &kept);
    for p in planes.iter_mut().flatten() {
        gather(p, &kept);
    }
    use crate::gltf::expand;
    let attributes = VertexAttributes {
        uvs: expand(source.uvs.clone(), &kept),
        colors: expand(source.colors.clone(), &kept),
        tangents: expand(source.tangents.clone(), &kept),
        light_uvs: expand(source.light_uvs.clone(), &kept),
    };
    let g = Geometry::new_with_attributes(vertices, indices, attributes)?;
    Ok((g, share(planes)))
}

fn share(planes: Vec<Vec<Vec<u32>>>) -> Vec<Vec<Arc<[u32]>>> {
    let own = |l: Vec<Vec<u32>>| l.into_iter().map(Arc::from).collect();
    planes.into_iter().map(own).collect()
}

/// Put every stream into the vertex order [`crate::mesh::write_with_dag`] stores.
pub fn stored(light: &AssetLight, orders: &[Vec<usize>]) -> Result<AssetLight> {
    let mut out = AssetLight {
        streams: Vec::with_capacity(light.streams.len()),
        ..light.clone()
    };
    for s in &light.streams {
        let order = orders
            .get((s.geometry as usize).wrapping_sub(1))
            .context("light geometry")?;
        let mut planes = Vec::with_capacity(s.planes.len());
        for p in &s.planes {
            ensure!(
                order.iter().all(|&i| i < p.len()),
                "light is shorter than its geometry"
            );
            planes.push(order.iter().map(|&i| p[i]).collect());
        }
        out.streams.push(LightStream {
            geometry: s.geometry,
            planes,
        });
    }
    Ok(out)
}

/// The surface of a node lit by vertex.
pub fn by_vertex(node: u32, group: u32, stream: u32) -> LightSurface {
    LightSurface {
        node,
        group,
        stream,
        ..LightSurface::default()
    }
}
