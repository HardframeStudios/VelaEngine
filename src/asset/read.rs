use super::*;
use crate::{
    clusters::{Clusters, GpuClusterDesc},
    geometry::{Bounds, Data, Vertex, VertexAttributes},
    simd::BoundingSphere,
};
use AssetError::{Geometry as BadMesh, Size, Truncated};
use std::sync::Arc;

#[cfg(feature = "asset-volume")]
pub type ParsedVolume = Option<crate::geometry::volume::VolumeMesh>;
#[cfg(not(feature = "asset-volume"))]
pub type ParsedVolume = ();

/// Attribute bits this build reads.
pub const KNOWN_ATTRIBUTES: u32 = UV
    | COLOR
    | TANGENT
    | DAG
    | if cfg!(feature = "asset-light") {
        LIGHT_UV
    } else {
        0
    }
    | if cfg!(feature = "asset-compress") {
        COMPRESSED
    } else {
        0
    }
    | if cfg!(feature = "asset-volume") {
        VOLUME
    } else {
        0
    };

/// Image slots a file of `version` may use, or an error when this build cannot read it.
pub fn image_slots(version: u32) -> Result<usize, AssetError> {
    match version {
        VERSION => Ok(5),
        PROFILE_VERSION | DAG_VERSION => Ok(IMAGE_SLOTS),
        #[cfg(feature = "asset-scene")]
        components::SCENE_VERSION => Ok(IMAGE_SLOTS),
        BUCKET_VERSION if cfg!(feature = "texture-buckets") => Ok(IMAGE_SLOTS),
        LIGHT_VERSION if cfg!(feature = "asset-light") => Ok(IMAGE_SLOTS),
        _ => Err(AssetError::UnsupportedVersion(version)),
    }
}

pub struct Reader<'a>(pub &'a [u8]);
impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], AssetError> {
        let (bytes, rest) = self.0.split_at_checked(n).ok_or(Truncated)?;
        self.0 = rest;
        Ok(bytes)
    }
    pub fn pod<T: Pod>(&mut self) -> Result<T, AssetError> {
        Ok(bytemuck::pod_read_unaligned(self.take(size_of::<T>())?))
    }
    pub fn array<T: Pod>(&mut self, count: u32) -> Result<Vec<T>, AssetError> {
        let bytes = self.take((count as usize).checked_mul(size_of::<T>()).ok_or(Size)?)?;
        Ok(bytemuck::pod_collect_to_vec(bytes))
    }
    pub fn shared<T: Pod>(&mut self, count: u32) -> Result<Arc<[T]>, AssetError> {
        let bytes = self.take((count as usize).checked_mul(size_of::<T>()).ok_or(Size)?)?;
        Ok(match bytemuck::try_cast_slice(bytes) {
            Ok(values) => Arc::from(values),
            Err(_) => Arc::from(bytemuck::pod_collect_to_vec::<u8, T>(bytes)),
        })
    }
    pub fn attribute<const N: usize>(
        &mut self,
        count: u32,
        present: bool,
    ) -> Result<Option<Arc<[[f32; N]]>>, AssetError>
    where
        [f32; N]: Pod,
    {
        if !present {
            return Ok(None);
        }
        let data = self.shared::<[f32; N]>(count)?;
        if !data.iter().flatten().all(|x| x.is_finite()) {
            return Err(BadMesh);
        }
        Ok(Some(data))
    }
    pub fn geometry(&mut self) -> Result<Geometry, AssetError> {
        self.geometry_with_limit(MAX_DECODED_MESH_BYTES as usize)
    }

    pub fn geometry_with_limit(&mut self, max_decoded: usize) -> Result<Geometry, AssetError> {
        Ok(self.geometry_and_volume_with_limit(max_decoded)?.0)
    }

    pub fn geometry_and_volume_with_limit(
        &mut self,
        max_decoded: usize,
    ) -> Result<(Geometry, ParsedVolume), AssetError> {
        let h: MeshHeader = self.pod()?;
        if h.vertices == 0
            || h.triangles == 0
            || h.triangles > u32::MAX / 3
            || h.attributes & !KNOWN_ATTRIBUTES != 0
            || !valid_box(h.center, h.half)
            || h.clusters > h.triangles
            || h.local_vertices >= crate::dag::FULL_VERT_FLAG
        {
            return Err(BadMesh);
        }
        #[cfg(feature = "asset-compress")]
        if h.attributes & COMPRESSED != 0 {
            let ch: CompressedMeshHeader = self.pod()?;
            let packed = self.take(ch.packed_bytes as usize)?;
            let min_decoded = expected_mesh_payload_bytes(h).ok_or(Size)?;
            let decoded = compress::decompress_mesh_payload(
                ch,
                packed,
                min_decoded,
                h.attributes & (DAG | VOLUME) == 0,
                max_decoded,
            )?;
            let mut sub = Reader(&decoded);
            let geom_vol = sub.mesh_body_with_volume(h)?;
            if !sub.0.is_empty() {
                return Err(Size);
            }
            return Ok(geom_vol);
        }
        #[cfg(not(feature = "asset-compress"))]
        let _ = max_decoded;
        self.mesh_body_with_volume(h)
    }

    pub fn mesh_body(&mut self, h: MeshHeader) -> Result<Geometry, AssetError> {
        Ok(self.mesh_body_with_volume(h)?.0)
    }

    pub fn mesh_body_with_volume(
        &mut self,
        h: MeshHeader,
    ) -> Result<(Geometry, ParsedVolume), AssetError> {
        let n = h.vertices;
        let vertices = self.shared::<Vertex>(n)?;
        if vertices.iter().any(|v| {
            !Vec3::from(v.position).is_finite() || Vec3::from(v.normal).try_normalize().is_none()
        }) {
            return Err(BadMesh);
        }
        let attributes = VertexAttributes {
            uvs: self.attribute(n, h.attributes & UV != 0)?,
            colors: self.attribute(n, h.attributes & COLOR != 0)?,
            tangents: self.attribute(n, h.attributes & TANGENT != 0)?,
            #[cfg(feature = "asset-light")]
            light_uvs: if h.attributes & LIGHT_UV == 0 {
                None
            } else {
                Some(self.shared(n)?)
            },
        };
        let descriptors = self.array::<GpuClusterDesc>(h.clusters)?;
        let verts = self.array::<u32>(h.local_vertices)?;
        let tris = self.array::<u32>(h.triangles)?;
        let source = self.shared::<u32>(h.triangles)?;
        if !indices_valid(&verts, n) || !indices_valid(&source, h.triangles) {
            return Err(BadMesh);
        }
        let mut c = Clusters::with_capacity(descriptors.len());
        // The CPU fallback shares the final allocation with every mesh instance.
        let mut indices = Arc::<[u32]>::new_uninit_slice(tris.len().checked_mul(3).ok_or(Size)?);
        let mut corners = Arc::get_mut(&mut indices)
            .ok_or(Size)?
            .as_chunks_mut::<3>()
            .0
            .iter_mut();
        let (mut v, mut t) = (0u32, 0u32);
        for d in &descriptors {
            if d.vert_offset != v
                || d.tri_offset != t
                || !(1..=crate::dag::MAX_CLUSTER_VERTICES as u32).contains(&d.vert_count)
                || !(1..=crate::clusters::MAX_GPU_CLUSTER_TRIANGLES as u32).contains(&d.tri_count)
                || !valid_box(d.center, d.half)
                || !d.radius.is_finite()
                || d.radius < 0.
            {
                return Err(BadMesh);
            }
            v = v.checked_add(d.vert_count).ok_or(Size)?;
            t = t.checked_add(d.tri_count).ok_or(Size)?;
            let local = verts
                .get(d.vert_offset as usize..v as usize)
                .ok_or(BadMesh)?;
            for &tri in tris.get(d.tri_offset as usize..t as usize).ok_or(BadMesh)? {
                let [a, b, c] = corners.next().ok_or(BadMesh)?;
                a.write(*local.get((tri & 511) as usize).ok_or(BadMesh)?);
                b.write(*local.get(((tri >> 9) & 511) as usize).ok_or(BadMesh)?);
                c.write(*local.get((tri >> 18) as usize).ok_or(BadMesh)?);
            }
            c.ranges.push([d.tri_offset * 3, d.tri_count * 3]);
            c.cx.push(d.center[0]);
            c.cy.push(d.center[1]);
            c.cz.push(d.center[2]);
            c.hx.push(d.half[0]);
            c.hy.push(d.half[1]);
            c.hz.push(d.half[2]);
            c.spheres.push(BoundingSphere {
                center: d.center,
                radius: d.radius,
            });
            c.cones.push(d.cone);
        }
        if v != h.local_vertices || t != h.triangles || !corners.as_slice().is_empty() {
            return Err(BadMesh);
        }
        // SAFETY: length is a checked multiple of three. The iterator exhausted
        // every triple, and any missing corner returned before reaching here.
        let indices = unsafe { indices.assume_init() };
        c.gpu_clusters = descriptors;
        c.local_verts = verts;
        c.local_tris = tris;
        c.source_triangles = Some(source);
        if h.attributes & DAG != 0 {
            c.dag = Some(Arc::new(self.dag(h.attributes & LIGHT_UV != 0)?));
        }
        #[cfg(feature = "asset-volume")]
        let volume = if h.attributes & VOLUME != 0 {
            let vh: VolumeHeader = self.pod()?;
            if vh.tetrahedra == 0 {
                return Err(BadMesh);
            }
            let extra_positions = self.array::<[f32; 3]>(vh.extra_positions)?;
            let tetrahedra = self.array::<[u32; 4]>(vh.tetrahedra)?;
            let surf_pos: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
            let vol = crate::geometry::volume::VolumeMesh {
                extra_positions,
                tetrahedra,
            };
            vol.validate(&surf_pos).map_err(|_| BadMesh)?;
            Some(vol)
        } else {
            None
        };
        #[cfg(not(feature = "asset-volume"))]
        let volume = ();
        Ok((
            Geometry(Arc::new(Data {
                #[cfg(feature = "gpu-skinning")]
                pose_bounds: None,
                vertices,
                indices,
                attributes,
                clusters: Some(c),
                bounds: Bounds {
                    center: h.center.into(),
                    half_size: h.half.into(),
                },
            })),
            volume,
        ))
    }

    /// `light_uvs`: every page ends with the UV set of the light maps.
    pub fn dag(&mut self, light_uvs: bool) -> Result<crate::dag::ClusterDag, AssetError> {
        use crate::dag::{ClusterDag, DagCluster, DagGroup, DyadicLattice, INVALID_GROUP};
        let dh: DagHeader = self.pod()?;
        if !Vec3::from(dh.origin).is_finite()
            || !dh.max_child_error.is_finite()
            || dh.max_lod > u32::from(u16::MAX)
            || dh.clusters == 0
            || dh.groups == 0
        {
            return Err(BadMesh);
        }
        let quantum = 2.0_f32.powi(dh.exp);
        let inv_quantum = 2.0_f32.powi(dh.exp.checked_neg().ok_or(BadMesh)?);
        if !(quantum.is_finite() && quantum > 0.0 && inv_quantum.is_finite()) {
            return Err(BadMesh);
        }
        let c_recs = self.array::<DagClusterRecord>(dh.clusters)?;
        let g_recs = self.array::<DagGroupRecord>(dh.groups)?;
        let vert_words = self.array::<u32>(dh.vert_words)?;
        let local_tris = self.array::<u32>(dh.local_tris)?;
        let mut clusters = Vec::with_capacity(c_recs.len());
        for r in c_recs {
            let vw_end = r
                .vert_word_offset
                .checked_add(r.vert_word_count)
                .ok_or(Size)?;
            let tri_end = r
                .tri_offset
                .checked_add(u32::from(r.tri_count))
                .ok_or(Size)?;
            let n = u32::from(r.vert_count);
            let own = if light_uvs { n } else { 0 };
            let words = r.vert_word_count.checked_sub(own).ok_or(BadMesh)?;
            let valid_stride = if r.quantized == 1 {
                words == 4 + 3 * n || words == 4 + 4 * n || words == 4 + 5 * n
            } else {
                words == 6 * n || words == 8 * n
            };
            if !valid_stride
                || !(3..=crate::dag::MAX_CLUSTER_VERTICES).contains(&usize::from(r.vert_count))
                || !(1..=crate::clusters::MAX_GPU_CLUSTER_TRIANGLES)
                    .contains(&usize::from(r.tri_count))
                || !valid_box(r.center, r.half)
                || !Vec3::from(r.sphere_center).is_finite()
                || !(r.radius.is_finite() && r.radius >= 0.0)
                || !(r.sphere_radius.is_finite() && r.sphere_radius >= 0.0)
                || r.storage_group >= dh.groups
                || (r.generating_group != INVALID_GROUP
                    && (r.generating_group >= dh.groups || r.generating_group <= r.storage_group))
                || r.quantized > 1
                || vw_end > dh.vert_words
                || tri_end > dh.local_tris
            {
                return Err(BadMesh);
            }
            if local_tris[r.tri_offset as usize..tri_end as usize]
                .iter()
                .any(|&tri| tri & 511 >= n || (tri >> 9) & 511 >= n || tri >> 18 >= n)
            {
                return Err(BadMesh);
            }
            clusters.push(DagCluster {
                center: r.center,
                radius: r.radius,
                half: r.half,
                sphere: BoundingSphere {
                    center: r.sphere_center,
                    radius: r.sphere_radius,
                },
                cone: r.cone,
                storage_group: r.storage_group,
                generating_group: r.generating_group,
                lod_level: r.lod_level,
                tri_count: r.tri_count,
                vert_count: r.vert_count,
                quantized: r.quantized != 0,
                light_uvs,
                vert_word_offset: r.vert_word_offset,
                vert_word_count: r.vert_word_count,
                tri_offset: r.tri_offset,
            });
        }
        let mut groups = Vec::with_capacity(g_recs.len());
        for (gid, r) in (0u32..).zip(g_recs) {
            let c_end = r
                .first_cluster
                .checked_add(u32::from(r.cluster_count))
                .ok_or(Size)?;
            let vw_end = r
                .vert_word_offset
                .checked_add(r.vert_word_count)
                .ok_or(Size)?;
            let tri_end = r.tri_offset.checked_add(r.tri_count).ok_or(Size)?;
            if !Vec3::from(r.sphere_center).is_finite()
                || !(r.sphere_radius.is_finite() && r.sphere_radius >= 0.0)
                || !r.error.is_finite()
                || !(1..=crate::dag::DAG_GROUP_SIZE).contains(&usize::from(r.cluster_count))
                || r.error < 0.0
                || c_end > dh.clusters
                || vw_end > dh.vert_words
                || tri_end > dh.local_tris
                || r.parent_count > 16
                || r.parents[..r.parent_count as usize]
                    .iter()
                    .any(|&p| p >= gid)
                // Streaming patches cluster offsets relative to this group.
                || clusters[r.first_cluster as usize..c_end as usize].iter().any(|c| {
                    c.storage_group != gid || c.vert_word_offset < r.vert_word_offset
                        || c.vert_word_offset + c.vert_word_count > vw_end
                        || c.tri_offset < r.tri_offset || c.tri_offset + u32::from(c.tri_count) > tri_end
                })
            {
                return Err(BadMesh);
            }
            groups.push(DagGroup {
                sphere: BoundingSphere {
                    center: r.sphere_center,
                    radius: r.sphere_radius,
                },
                error: r.error,
                lod_level: r.lod_level,
                cluster_count: r.cluster_count,
                first_cluster: r.first_cluster,
                vert_word_offset: r.vert_word_offset,
                vert_word_count: r.vert_word_count,
                tri_offset: r.tri_offset,
                tri_count: r.tri_count,
                parents: r.parents,
                parent_count: r.parent_count as u8,
            });
        }
        let tiles = crate::dag::build_dag_tiles(&groups, &clusters);
        let mut dag = ClusterDag {
            lattice: DyadicLattice {
                origin: dh.origin,
                exp: dh.exp,
                quantum,
                inv_quantum,
            },
            clusters,
            groups,
            tiles,
            vert_words,
            local_tris,
            max_child_error: dh.max_child_error,
            max_lod: dh.max_lod as u16,
            leaf_clusters: dh.leaf_clusters,
            leaf_triangles: dh.leaf_triangles,
            ..ClusterDag::default()
        };
        dag.build_cut_table();
        Ok(dag)
    }
}

pub fn valid_box(center: [f32; 3], half: [f32; 3]) -> bool {
    center.into_iter().all(f32::is_finite) && half.into_iter().all(|x| x.is_finite() && x >= 0.)
}

/// Check eight unsigned indices at a time, reducing only once per stream.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn indices_valid_avx2(words: &[u32], limit: u32) -> bool {
    use core::arch::x86_64::{_mm256_loadu_si256, _mm256_max_epu32, _mm256_setzero_si256};
    let (blocks, tail) = words.as_chunks::<8>();
    let mut max = _mm256_setzero_si256();
    for block in blocks {
        // SAFETY: each chunk contains exactly 32 readable bytes; no alignment required.
        let values = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
        max = _mm256_max_epu32(max, values);
    }
    // SAFETY: both types are 32 bytes and every bit pattern is valid for u32.
    let lanes: [u32; 8] = unsafe { std::mem::transmute(max) };
    (blocks.is_empty() || lanes.into_iter().all(|i| i < limit)) && tail.iter().all(|&i| i < limit)
}

/// Validate meshlet references before either CPU expansion or GPU upload.
pub fn indices_valid(words: &[u32], limit: u32) -> bool {
    #[cfg(target_arch = "x86_64")]
    if words.len() >= 8 && crate::simd::avx2() {
        // SAFETY: runtime detection above establishes AVX2 support.
        return unsafe { indices_valid_avx2(words, limit) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let (blocks, tail) = words.as_chunks::<4>();
        // SAFETY: compile-time NEON; every unaligned load reads exactly one complete four-word chunk.
        unsafe {
            let mut max = vdupq_n_u32(0);
            for block in blocks {
                max = vmaxq_u32(max, vld1q_u32(block.as_ptr()));
            }
            (blocks.is_empty() || vmaxvq_u32(max) < limit) && tail.iter().all(|&i| i < limit)
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        words.iter().all(|&i| i < limit)
    }
}

impl<'a> Asset<'a> {
    pub fn read(bytes: &'a [u8]) -> Result<Self, AssetError> {
        Self::parse_with_limit(bytes, false, MAX_DECODED_MESH_BYTES as usize)
    }
    /// Like [`Self::read`], bounding each compressed mesh payload's decoded size before allocation.
    pub fn read_with_limit(
        bytes: &'a [u8],
        max_decoded_mesh_bytes: usize,
    ) -> Result<Self, AssetError> {
        Self::parse_with_limit(bytes, false, max_decoded_mesh_bytes)
    }
    /// With separate payloads the input contains only records, image headers and SH.
    pub fn parse(bytes: &'a [u8], separate_payloads: bool) -> Result<Self, AssetError> {
        Self::parse_with_limit(bytes, separate_payloads, MAX_DECODED_MESH_BYTES as usize)
    }
    /// Like [`Self::parse`], bounding each compressed mesh payload's decoded size before allocation.
    pub fn parse_with_limit(
        bytes: &'a [u8],
        separate_payloads: bool,
        max_decoded_mesh_bytes: usize,
    ) -> Result<Self, AssetError> {
        let mut r = Reader(bytes);
        let h: Header = r.pod()?;
        if h.magic != MAGIC || cfg!(target_endian = "big") {
            return Err(AssetError::Header);
        }
        let slots = image_slots(h.version)?;
        if h.textures as usize > slots {
            return Err(AssetError::Header);
        }
        let materials = r.array::<Surface>(h.materials)?;
        if h.geometries as usize > r.0.len() / size_of::<MeshHeader>() {
            return Err(Truncated);
        }
        let mut geometries = Vec::with_capacity(h.geometries as usize);
        #[cfg(feature = "asset-volume")]
        let mut volumes = Vec::with_capacity(h.geometries as usize);
        for _ in 0..h.geometries {
            let (geom, _vol) = r.geometry_and_volume_with_limit(max_decoded_mesh_bytes)?;
            geometries.push(geom);
            #[cfg(feature = "asset-volume")]
            volumes.push(_vol);
        }
        #[cfg(feature = "asset-light")]
        if h.version < LIGHT_VERSION && geometries.iter().any(|g| g.light_uvs().is_some()) {
            return Err(BadMesh);
        }
        if h.nodes as usize > r.0.len() / size_of::<Node>() {
            return Err(Truncated);
        }
        let mut nodes = Vec::with_capacity(h.nodes as usize);
        for i in 0..h.nodes {
            let n: Node = r.pod()?;
            if n.parent > i
                || n.geometry > h.geometries
                || n.material > h.materials
                || (n.geometry == 0) != (n.material == 0)
                || !Vec3::from(n.translation).is_finite()
                || !Vec3::from(n.scale).is_finite()
                || !Quat::from_array(n.rotation).is_normalized()
            {
                return Err(AssetError::Node);
            }
            let name =
                std::str::from_utf8(r.take(n.name_len as usize)?).map_err(|_| AssetError::Node)?;
            nodes.push((n, name));
        }
        #[cfg(not(feature = "asset-scene"))]
        if h.version >= DAG_VERSION {
            let count: u32 = r.pod()?;
            if count != 0 {
                return Err(AssetError::UnsupportedVersion(h.version));
            }
        }
        #[cfg(feature = "asset-scene")]
        let components = if h.version >= components::SCENE_VERSION {
            let count: u32 = r.pod()?;
            if count > h.nodes {
                return Err(AssetError::Node);
            }
            let records = r.array::<components::Component>(count)?;
            let mut last = 0;
            for record in &records {
                if record.node <= last || record.node > h.nodes {
                    return Err(AssetError::Node);
                }
                record.validate(&nodes[(record.node - 1) as usize].0)?;
                last = record.node;
            }
            records
        } else {
            Vec::default()
        };
        #[cfg(feature = "asset-light")]
        let light = if h.version == LIGHT_VERSION {
            let mut lit = Vec::with_capacity(geometries.len());
            lit.extend(geometries.iter().map(light::LitGeometry::from));
            let light = light::AssetLight::read(&mut r, &lit)?;
            let placed: Vec<_> = nodes.iter().map(|(n, _)| n.geometry).collect();
            light.check(&placed, &lit)?;
            light
        } else {
            light::AssetLight::default()
        };
        let mut images = [const { None }; IMAGE_SLOTS];
        let mut diffuse = None;
        for _ in 0..h.textures {
            let header: ImageHeader = r.pod()?;
            let index = header.binding();
            let Some(profile) = header.profile() else {
                return Err(AssetError::Texture);
            };
            let Some(codec) = header.codec() else {
                return Err(AssetError::Texture);
            };
            if (h.version < PROFILE_VERSION && header.slot >= 256)
                || (codec != ImageCodec::Default && profile != Profile::Bc)
            {
                return Err(AssetError::Texture);
            }
            let slot = Slot::semantic(index).ok_or(AssetError::Texture)?;
            if index >= slots
                || images[index].is_some()
                || header.layers >= BUCKET_LIMIT
                || header.layers == 0
                || [header.width, header.height]
                    .iter()
                    .any(|n| *n == 0 || !n.is_multiple_of(4))
            {
                return Err(AssetError::Texture);
            }
            if slot == Slot::Environment && codec != ImageCodec::Default {
                return Err(AssetError::Texture);
            }
            if slot == Slot::Environment {
                if header.width != header.height
                    || !header.width.is_power_of_two()
                    || header.layers != 6
                {
                    return Err(AssetError::Texture);
                }
                let sh: [[f32; 4]; 9] = r.pod()?;
                if !sh.iter().flatten().all(|x| x.is_finite()) {
                    return Err(AssetError::Texture);
                }
                diffuse = Some(sh);
            }
            let mut levels = Vec::with_capacity(header.mip_count() as usize);
            if !separate_payloads {
                for mip in 0..header.mip_count() {
                    levels.push(r.take(header.level_bytes(mip).ok_or(Size)?)?);
                }
            }
            images[index] = Some(Image { header, levels });
        }
        for s in &materials {
            if s.maps.iter().enumerate().any(|(slot, &id)| {
                if id == 0 {
                    return false;
                }
                let index = slot + 5 * bucket_tier(id);
                let layer = id & !BUCKET_MASK;
                layer == 0
                    || images
                        .get(index)
                        .and_then(Option::as_ref)
                        .is_none_or(|image| layer > image.header.layers)
            }) || s.alpha > 3
                || s.double_sided > 1
                || s.wrap.iter().any(|&code| code > 2)
                || !s
                    .base
                    .into_iter()
                    .chain(s.emissive)
                    .chain([
                        s.roughness,
                        s.metallic,
                        s.normal_scale,
                        s.occlusion_strength,
                        s.cutoff,
                    ])
                    .all(f32::is_finite)
            {
                return Err(AssetError::Material);
            }
        }
        if !r.0.is_empty() {
            return Err(Size);
        }
        Ok(Self {
            materials,
            geometries,
            #[cfg(feature = "asset-volume")]
            volumes,
            nodes,
            #[cfg(feature = "asset-scene")]
            components,
            images,
            #[cfg(feature = "asset-light")]
            light,
            diffuse,
        })
    }
}
