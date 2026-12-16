use anyhow::{Context, Result};
use bytemuck::Pod;
use vela::{
    asset::{COLOR, MeshHeader, TANGENT, UV},
    dag::{DagBuildConfig, build_lod0_meshlets},
    geometry::Geometry,
};

/// Keep all vertex streams in the same first-use order. Unreferenced vertices
/// disappear, but seams remain distinct and picking retains original face IDs.
pub fn write(out: &mut Vec<u8>, g: &Geometry) -> Result<()> {
    let (_, _, mut clusters) = build_lod0_meshlets(
        g.vertices(),
        g.indices(),
        g.bounds(),
        DagBuildConfig::default(),
    );
    let mut remap = vec![None; g.vertices().len()];
    let mut order = Vec::with_capacity(remap.len());
    for index in &mut clusters.local_verts {
        let original = *index as usize;
        *index = *remap[original].get_or_insert_with(|| {
            let next = order.len() as u32;
            order.push(original);
            next
        });
    }
    let attrs = (u32::from(g.uvs().is_some()) * UV)
        | (u32::from(g.colors().is_some()) * COLOR)
        | (u32::from(g.tangents().is_some()) * TANGENT);
    let h = MeshHeader {
        vertices: order.len().try_into()?,
        attributes: attrs,
        clusters: clusters.len().try_into()?,
        local_vertices: clusters.local_verts.len().try_into()?,
        triangles: clusters.local_tris.len().try_into()?,
        center: g.bounds().center.to_array(),
        half: g.bounds().half_size.to_array(),
    };
    out.extend_from_slice(bytemuck::bytes_of(&h));
    reordered(out, g.vertices(), &order);
    if let Some(stream) = g.uvs() {
        reordered(out, stream, &order);
    }
    if let Some(stream) = g.colors() {
        reordered(out, stream, &order);
    }
    if let Some(stream) = g.tangents() {
        reordered(out, stream, &order);
    }
    let source = clusters
        .source_triangles
        .as_deref()
        .context("missing source triangles")?;
    let streams: [&[u8]; 4] = [
        bytemuck::cast_slice(&clusters.gpu_clusters),
        bytemuck::cast_slice(&clusters.local_verts),
        bytemuck::cast_slice(&clusters.local_tris),
        bytemuck::cast_slice(source),
    ];
    out.reserve(streams.iter().map(|s| s.len()).sum());
    for s in streams {
        out.extend_from_slice(s);
    }
    Ok(())
}

pub fn reordered<T: Pod>(out: &mut Vec<u8>, data: &[T], order: &[usize]) {
    out.reserve(size_of::<T>() * order.len());
    for &i in order {
        out.extend_from_slice(bytemuck::bytes_of(&data[i]));
    }
}
