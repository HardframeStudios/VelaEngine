use anyhow::{Context, Result};
use bytemuck::Pod;
use vela::{
    asset::{COLOR, DAG, DagClusterRecord, DagGroupRecord, DagHeader, MeshHeader, TANGENT, UV},
    dag::{ClusterDag, DagBuildConfig, DagCluster, build_lod0_meshlets},
    geometry::{Bounds, Geometry},
    glam::Vec3,
};

/// Keep all vertex streams in the same first-use order. Unreferenced vertices
/// disappear, but seams remain distinct and picking retains original face IDs.
pub fn write(out: &mut Vec<u8>, g: &Geometry) -> Result<()> {
    write_with_dag(out, g, None)?;
    Ok(())
}

/// What [`write_with_dag`] put into the file.
#[derive(Clone, Debug, Default)]
pub struct Written {
    /// The source of every stored vertex.
    pub order: Vec<usize>,
    /// Vertices of the clusters of the hierarchy.
    pub cluster_vertices: usize,
    /// Of every given plane of light the values at those vertices, if the hierarchy was
    /// built here.
    pub cluster_light: Vec<Vec<u32>>,
    /// Uncompressed geometry payload bytes (excluding [`MeshHeader`]).
    pub decoded_bytes: usize,
    /// Stored geometry payload bytes (excluding [`MeshHeader`]; equals `decoded_bytes` unless compressed).
    pub packed_bytes: usize,
}

/// Hierarchy that [`write_with_dag`] builds for a geometry without one.
#[derive(Clone, Copy, Debug)]
pub struct DagInput<'a> {
    pub config: DagBuildConfig,
    /// Every plane of light by vertex of the geometry.
    pub light: &'a [&'a [u32]],
}

/// Write a meshlet-packed geometry with its hierarchy, or with one that is built as `build`
/// says (VELA V5).
pub fn write_with_dag(
    out: &mut Vec<u8>,
    g: &Geometry,
    build: Option<DagInput<'_>>,
) -> Result<Written> {
    write_with_options(out, g, build, false)
}

/// Like [`write_with_dag`], optionally compressing the mesh payload with 4-byte SIMD shuffle + DEFLATE.
pub fn write_with_options(
    out: &mut Vec<u8>,
    g: &Geometry,
    build: Option<DagInput<'_>>,
    compress: bool,
) -> Result<Written> {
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
    let build = build.filter(|_| g.dag().is_none());
    #[cfg(feature = "baked-light")]
    let built = build
        .map(|input| g.virtualized_lit(input.config, input.light))
        .transpose()?;
    #[cfg(not(feature = "baked-light"))]
    let built = build
        .map(|input| g.virtualized_with(input.config))
        .transpose()?
        .map(|geometry| (geometry, Vec::new()));
    let (built, cluster_light) = built.unzip();
    let dag = built.as_ref().unwrap_or(g).dag();
    let attrs = (u32::from(g.uvs().is_some()) * UV)
        | (u32::from(g.colors().is_some()) * COLOR)
        | (u32::from(g.tangents().is_some()) * TANGENT)
        | (u32::from(dag.is_some()) * DAG);
    #[cfg(feature = "baked-light")]
    let attrs = attrs | (u32::from(g.light_uvs().is_some()) * vela::asset::LIGHT_UV);
    #[cfg(feature = "volume")]
    let remapped_volume = g
        .volume()
        .map(|vol| remap_volume(g.vertices(), vol, &remap, order.len()))
        .transpose()?;
    #[cfg(feature = "volume")]
    let attrs = attrs | (u32::from(remapped_volume.is_some()) * vela::asset::VOLUME);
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
    let write_body = |dst: &mut Vec<u8>| -> Result<()> {
        reordered(dst, g.vertices(), &order);
        if let Some(stream) = g.uvs() {
            reordered(dst, stream, &order);
        }
        if let Some(stream) = g.colors() {
            reordered(dst, stream, &order);
        }
        if let Some(stream) = g.tangents() {
            reordered(dst, stream, &order);
        }
        #[cfg(feature = "baked-light")]
        if let Some(stream) = g.light_uvs() {
            reordered(dst, stream, &order);
        }
        dst.reserve(streams.iter().map(|s| s.len()).sum());
        for s in streams {
            dst.extend_from_slice(s);
        }
        if let Some(dag) = dag {
            write_dag(dst, dag)?;
        }
        #[cfg(feature = "volume")]
        if let Some(vol) = remapped_volume.as_ref() {
            write_volume(dst, vol)?;
        }
        Ok(())
    };
    let (decoded_bytes, packed_bytes) = {
        #[cfg(feature = "compress-geometry")]
        if compress {
            let mut raw = Vec::new();
            write_body(&mut raw)?;
            let decoded_bytes = raw.len();
            let packed = vela::asset::compress::compress_mesh_payload(&raw, 8)?;
            let ch_size = size_of::<vela::asset::CompressedMeshHeader>();
            if packed.len().saturating_add(ch_size) < decoded_bytes {
                let h = MeshHeader {
                    attributes: h.attributes | vela::asset::COMPRESSED,
                    ..h
                };
                let ch = vela::asset::CompressedMeshHeader {
                    codec: vela::asset::COMPRESS_SHUFFLE4_DEFLATE,
                    decoded_bytes: u32::try_from(decoded_bytes)?,
                    packed_bytes: u32::try_from(packed.len())?,
                    flags: 0,
                };
                out.reserve(size_of::<MeshHeader>() + ch_size + packed.len());
                out.extend_from_slice(bytemuck::bytes_of(&h));
                out.extend_from_slice(bytemuck::bytes_of(&ch));
                out.extend_from_slice(&packed);
                (decoded_bytes, ch_size + packed.len())
            } else {
                out.reserve(size_of::<MeshHeader>() + decoded_bytes);
                out.extend_from_slice(bytemuck::bytes_of(&h));
                out.extend_from_slice(&raw);
                (decoded_bytes, decoded_bytes)
            }
        } else {
            out.extend_from_slice(bytemuck::bytes_of(&h));
            let before = out.len();
            write_body(out)?;
            let len = out.len() - before;
            (len, len)
        }
        #[cfg(not(feature = "compress-geometry"))]
        {
            anyhow::ensure!(
                !compress,
                "geometry compression requires building vela-bake with `--features compress-geometry`"
            );
            out.extend_from_slice(bytemuck::bytes_of(&h));
            let before = out.len();
            write_body(out)?;
            let len = out.len() - before;
            (len, len)
        }
    };
    Ok(Written {
        cluster_vertices: dag.map_or(0, vertices_of),
        order,
        cluster_light: cluster_light.unwrap_or_default(),
        decoded_bytes,
        packed_bytes,
    })
}

fn vertices_of(dag: &ClusterDag) -> usize {
    let count = |c: &DagCluster| usize::from(c.vert_count);
    dag.clusters.iter().map(count).sum()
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

#[cfg(feature = "volume")]
pub fn remap_volume(
    mesh_vertices: &[vela::geometry::Vertex],
    vol: &vela::geometry::TetraVolume,
    remap: &[Option<u32>],
    written_vertices: usize,
) -> Result<vela::geometry::TetraVolume> {
    let mut extra_positions = vol.extra_positions.clone();
    let mut unref_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut map_index = |orig: u32| -> Result<u32> {
        let i = orig as usize;
        if i < mesh_vertices.len() {
            if let Some(mapped) = remap[i] {
                Ok(mapped)
            } else {
                let slot = *unref_map.entry(orig).or_insert_with(|| {
                    let next = (written_vertices + extra_positions.len()) as u32;
                    extra_positions.push(mesh_vertices[i].position);
                    next
                });
                Ok(slot)
            }
        } else {
            let extra_idx = i - mesh_vertices.len();
            anyhow::ensure!(
                extra_idx < vol.extra_positions.len(),
                "volume vertex index {orig} out of bounds"
            );
            Ok(u32::try_from(written_vertices + extra_idx)?)
        }
    };
    let mut tets = Vec::with_capacity(vol.tetrahedra.len());
    for &t in &vol.tetrahedra {
        tets.push([
            map_index(t[0])?,
            map_index(t[1])?,
            map_index(t[2])?,
            map_index(t[3])?,
        ]);
    }
    Ok(vela::geometry::TetraVolume::new(extra_positions, tets))
}

#[cfg(feature = "volume")]
pub fn write_volume(out: &mut Vec<u8>, vol: &vela::geometry::TetraVolume) -> Result<()> {
    let vh = vela::asset::VolumeHeader {
        tetrahedra: u32::try_from(vol.tetrahedra.len())?,
        extra_vertices: u32::try_from(vol.extra_positions.len())?,
        flags: 0,
        reserved: 0,
    };
    out.reserve(
        size_of::<vela::asset::VolumeHeader>()
            + vol.extra_positions.len() * size_of::<[f32; 3]>()
            + vol.tetrahedra.len() * size_of::<[u32; 4]>(),
    );
    out.extend_from_slice(bytemuck::bytes_of(&vh));
    out.extend_from_slice(bytemuck::cast_slice(&vol.extra_positions));
    out.extend_from_slice(bytemuck::cast_slice(&vol.tetrahedra));
    Ok(())
}
