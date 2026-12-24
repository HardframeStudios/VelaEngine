use anyhow::{Context, Result};
use bytemuck::Pod;
use vela::{
    asset::{COLOR, DAG, DagClusterRecord, DagGroupRecord, DagHeader, MeshHeader, TANGENT, UV},
    dag::{ClusterDag, DagBuildConfig, build_lod0_meshlets},
    geometry::{Bounds, Geometry},
    glam::Vec3,
};

/// Keep all vertex streams in the same first-use order. Unreferenced vertices
/// disappear, but seams remain distinct and picking retains original face IDs.
pub fn write(out: &mut Vec<u8>, g: &Geometry) -> Result<()> {
    write_with_dag(out, g, false, false)?;
    Ok(())
}

/// Write a meshlet-packed geometry, optionally embedding an offline-built
/// Stage 3/4 [`ClusterDag`] (VELA V5). Returns the source of every stored vertex.
pub fn write_with_dag(
    out: &mut Vec<u8>,
    g: &Geometry,
    build_dag: bool,
    dag_quality: bool,
) -> Result<Vec<usize>> {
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
    let built_dag: Option<Geometry> = if g.dag().is_none() && build_dag {
        let cfg = if dag_quality {
            DagBuildConfig::default()
        } else {
            DagBuildConfig::fast(128)
        };
        Some(g.virtualized_with(cfg)?)
    } else {
        None
    };
    let dag: Option<&ClusterDag> = g
        .dag()
        .or_else(|| built_dag.as_ref().and_then(Geometry::dag));
    let attrs = (u32::from(g.uvs().is_some()) * UV)
        | (u32::from(g.colors().is_some()) * COLOR)
        | (u32::from(g.tangents().is_some()) * TANGENT)
        | (u32::from(dag.is_some()) * DAG);
    #[cfg(feature = "baked-light")]
    let attrs = attrs | (u32::from(g.light_uvs().is_some()) * vela::asset::LIGHT_UV);
    let bounds = written_bounds(g, &order);
    let h = MeshHeader {
        vertices: order.len().try_into()?,
        attributes: attrs,
        clusters: clusters.len().try_into()?,
        local_vertices: clusters.local_verts.len().try_into()?,
        triangles: clusters.local_tris.len().try_into()?,
        center: bounds.center.to_array(),
        half: bounds.half_size.to_array(),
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
    #[cfg(feature = "baked-light")]
    if let Some(stream) = g.light_uvs() {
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
    if let Some(dag) = dag {
        write_dag(out, dag)?;
    }
    Ok(order)
}

/// Box of the vertices that reach the file. A geometry may hold vertices no
/// triangle uses; its own box covers them, and culling by that box draws a mesh
/// that is out of view. A box that was widened on purpose stays as it is.
pub fn written_bounds(g: &Geometry, order: &[usize]) -> Bounds {
    let (vertices, whole) = (g.vertices(), g.bounds());
    if order.len() == vertices.len() {
        return whole;
    }
    let grow = |(lo, hi): (Vec3, Vec3), p: [f32; 3]| (lo.min(p.into()), hi.max(p.into()));
    let empty = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (lo, hi) = vertices.iter().map(|v| v.position).fold(empty, grow);
    let all = Bounds::from_min_max(lo, hi);
    if (all.center, all.half_size) != (whole.center, whole.half_size) {
        return whole;
    }
    let used = order.iter().map(|&i| vertices[i].position);
    let (lo, hi) = used.fold(empty, grow);
    Bounds::from_min_max(lo, hi)
}

fn write_dag(out: &mut Vec<u8>, dag: &ClusterDag) -> Result<()> {
    let dh = DagHeader {
        origin: dag.lattice.origin,
        exp: dag.lattice.exp,
        max_child_error: dag.max_child_error,
        max_lod: u32::from(dag.max_lod),
        leaf_clusters: dag.leaf_clusters,
        leaf_triangles: dag.leaf_triangles,
        clusters: dag.clusters.len().try_into()?,
        groups: dag.groups.len().try_into()?,
        vert_words: dag.vert_words.len().try_into()?,
        local_tris: dag.local_tris.len().try_into()?,
    };
    let payload = usize::try_from(dh.payload_bytes().context("dag payload overflow")?)?;
    out.reserve(size_of::<DagHeader>() + payload);
    out.extend_from_slice(bytemuck::bytes_of(&dh));
    for c in &dag.clusters {
        let rec = DagClusterRecord {
            center: c.center,
            radius: c.radius,
            half: c.half,
            sphere_center: c.sphere.center,
            sphere_radius: c.sphere.radius,
            cone: c.cone,
            storage_group: c.storage_group,
            generating_group: c.generating_group,
            lod_level: c.lod_level,
            tri_count: c.tri_count,
            vert_count: c.vert_count,
            quantized: u16::from(c.quantized),
            vert_word_offset: c.vert_word_offset,
            vert_word_count: c.vert_word_count,
            tri_offset: c.tri_offset,
        };
        out.extend_from_slice(bytemuck::bytes_of(&rec));
    }
    for g in &dag.groups {
        let rec = DagGroupRecord {
            sphere_center: g.sphere.center,
            sphere_radius: g.sphere.radius,
            error: g.error,
            lod_level: g.lod_level,
            cluster_count: g.cluster_count,
            first_cluster: g.first_cluster,
            vert_word_offset: g.vert_word_offset,
            vert_word_count: g.vert_word_count,
            tri_offset: g.tri_offset,
            tri_count: g.tri_count,
            parents: g.parents,
            parent_count: u32::from(g.parent_count),
        };
        out.extend_from_slice(bytemuck::bytes_of(&rec));
    }
    out.extend_from_slice(bytemuck::cast_slice(&dag.vert_words));
    out.extend_from_slice(bytemuck::cast_slice(&dag.local_tris));
    Ok(())
}

pub fn reordered<T: Pod>(out: &mut Vec<u8>, data: &[T], order: &[usize]) {
    out.reserve(size_of::<T>() * order.len());
    for &i in order {
        out.extend_from_slice(bytemuck::bytes_of(&data[i]));
    }
}
