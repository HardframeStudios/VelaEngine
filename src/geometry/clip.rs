//! Reusable SIMD-accelerated indexed surface clipper with conforming tetrahedral cross-section
//! capping and an interior material callback.
//!
//! Preserves exact inner/outer material submeshes and UV seams (edge crossings are cached per
//! vertex-index pair and vertices are never welded across seams). Designed so tools can export
//! the exact same cut mesh handed to `Mesh::set_geometry`.

use super::{Geometry, GeometryError, Vertex, VertexAttributes, volume::TetraVolume};
use glam::Vec3;
use std::collections::HashMap;

/// Half-space plane keeping points with `dot(p, normal) >= offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipPlane {
    pub normal: Vec3,
    pub offset: f32,
}

impl ClipPlane {
    /// Create a normalized clip plane keeping `dot(p, normal) >= offset`.
    pub fn new(normal: Vec3, offset: f32) -> Self {
        let len = normal.length();
        if len > 1e-12 && len.is_finite() {
            Self {
                normal: normal / len,
                offset: offset / len,
            }
        } else {
            Self {
                normal: Vec3::Y,
                offset: 0.0,
            }
        }
    }

    /// Create a clip plane passing through `point` keeping the side `normal` points into.
    pub fn from_point_normal(point: Vec3, normal: Vec3) -> Self {
        let n = normal.normalize_or(Vec3::Y);
        Self {
            normal: n,
            offset: point.dot(n),
        }
    }

    #[inline]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        point.dot(self.normal) - self.offset
    }
}

/// Triangle index stream belonging to a single surface material ID (e.g. inner glaze vs outer matte).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SurfaceSubmesh {
    pub material_id: Option<u32>,
    pub indices: Vec<u32>,
}

/// Multi-material indexed triangle surface preserving exact UV seams and material boundaries.
#[derive(Clone, Debug, Default)]
pub struct IndexedSurface {
    pub vertices: Vec<Vertex>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub submeshes: Vec<SurfaceSubmesh>,
}

impl IndexedSurface {
    pub fn from_geometry(geometry: &Geometry, material_id: Option<u32>) -> Self {
        Self {
            vertices: geometry.vertices().to_vec(),
            uvs: geometry.uvs().map(<[[f32; 2]]>::to_vec),
            submeshes: vec![SurfaceSubmesh {
                material_id,
                indices: geometry.indices().to_vec(),
            }],
        }
    }

    pub fn from_submeshes(
        vertices: Vec<Vertex>,
        uvs: Option<Vec<[f32; 2]>>,
        submeshes: Vec<SurfaceSubmesh>,
    ) -> Self {
        Self {
            vertices,
            uvs,
            submeshes,
        }
    }

    /// Merge all non-empty submeshes into a single runtime [`Geometry`] (for single-material draws).
    pub fn to_merged_geometry(&self) -> Result<Geometry, GeometryError> {
        let total: usize = self.submeshes.iter().map(|s| s.indices.len()).sum();
        let mut indices = Vec::with_capacity(total);
        for sub in &self.submeshes {
            indices.extend_from_slice(&sub.indices);
        }
        let mut attrs = VertexAttributes::default();
        if let Some(uvs) = &self.uvs {
            attrs.uvs = Some(uvs.clone().into());
        }
        Geometry::new_with_attributes(self.vertices.clone(), indices, attrs)
    }

    /// Split each non-empty submesh into its own compacted `(material_id, Geometry)` pair,
    /// ready for `Mesh::set_geometry` or multi-material OBJ/glTF export.
    pub fn to_geometries(&self) -> Result<Vec<(Option<u32>, Geometry)>, GeometryError> {
        let mut out = Vec::with_capacity(self.submeshes.len());
        let mut remap = vec![u32::MAX; self.vertices.len()];
        let mut touched = Vec::with_capacity(self.vertices.len().min(1024));
        for sub in &self.submeshes {
            if sub.indices.is_empty() {
                continue;
            }
            let mut verts = Vec::with_capacity(sub.indices.len().min(self.vertices.len()));
            let mut uvs = self
                .uvs
                .as_ref()
                .map(|_| Vec::with_capacity(sub.indices.len().min(self.vertices.len())));
            let mut indices = Vec::with_capacity(sub.indices.len());
            for &idx in &sub.indices {
                let old = idx as usize;
                let mut mapped = remap[old];
                if mapped == u32::MAX {
                    mapped = verts.len() as u32;
                    remap[old] = mapped;
                    touched.push(old);
                    verts.push(self.vertices[old]);
                    if let (Some(dst), Some(src)) = (&mut uvs, &self.uvs) {
                        dst.push(src[old]);
                    }
                }
                indices.push(mapped);
            }
            for &old in &touched {
                remap[old] = u32::MAX;
            }
            touched.clear();
            let mut attrs = VertexAttributes::default();
            if let Some(u) = uvs {
                attrs.uvs = Some(u.into());
            }
            out.push((
                sub.material_id,
                Geometry::new_with_attributes(verts, indices, attrs)?,
            ));
        }
        Ok(out)
    }
}

/// Geometry context passed to the interior cut-cap material callback for each cross-section triangle.
#[derive(Clone, Copy, Debug)]
pub struct CutCapContext {
    pub plane_index: usize,
    /// Outward-facing normal of the cut cap (`-plane.normal`).
    pub cap_normal: Vec3,
    pub centroid: Vec3,
    pub triangle: [Vec3; 3],
    pub tetrahedron: usize,
}

impl CutCapContext {
    /// Orthonormal planar UV projection onto the cut plane scaled by `uv_scale`.
    pub fn planar_uvs(&self, uv_scale: f32) -> [[f32; 2]; 3] {
        let n = self.cap_normal.normalize_or(Vec3::Y);
        let up = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let u = up.cross(n).normalize_or(Vec3::X);
        let v = n.cross(u);
        self.triangle
            .map(|p| [p.dot(u) * uv_scale, p.dot(v) * uv_scale])
    }
}

/// Material assignment returned by the caller's interior cut-cap callback.
#[derive(Clone, Copy, Debug)]
pub struct CutCapMaterial {
    pub material_id: Option<u32>,
    pub uvs: [[f32; 2]; 3],
}

/// Evaluate signed plane distances `d[i] = dot(p[i], n) - w` and L1-compact side flags
/// (`1` iff `d[i] < 0.0`, `0` otherwise) using SIMD (`aarch64` NEON / `x86_64` AVX2 & SSE2).
pub fn eval_plane_and_side(
    positions: &[[f32; 3]],
    normal: [f32; 3],
    offset: f32,
    dist: &mut [f32],
    side: &mut [u8],
) {
    let n = positions.len().min(dist.len()).min(side.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; slices have length >= n.
        unsafe {
            eval_plane_and_side_neon(positions, normal, offset, dist, side, n);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; slices have length >= n.
            unsafe {
                eval_plane_and_side_avx2(positions, normal, offset, dist, side, n);
            }
        } else {
            // SAFETY: SSE2 is mandatory on x86_64; slices have length >= n.
            unsafe {
                eval_plane_and_side_sse2(positions, normal, offset, dist, side, n);
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    eval_plane_and_side_scalar(positions, normal, offset, dist, side, 0, n);
}

#[inline]
pub fn eval_plane_and_side_scalar(
    positions: &[[f32; 3]],
    normal: [f32; 3],
    offset: f32,
    dist: &mut [f32],
    side: &mut [u8],
    mut i: usize,
    n: usize,
) {
    let [nx, ny, nz] = normal;
    while i < n {
        let [x, y, z] = positions[i];
        let d = x.mul_add(nx, y.mul_add(ny, z.mul_add(nz, -offset)));
        dist[i] = d;
        side[i] = u8::from(d < 0.0);
        i += 1;
    }
}

/// SIMD (`neon`) plane-distance and side evaluation kernel.
///
/// # Safety
/// Caller must ensure `positions.len() >= n`, `dist.len() >= n`, `side.len() >= n`,
/// and that target CPU supports `neon`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn eval_plane_and_side_neon(
    positions: &[[f32; 3]],
    normal: [f32; 3],
    offset: f32,
    dist: &mut [f32],
    side: &mut [u8],
    n: usize,
) {
    use std::arch::aarch64::*;
    let vnx = vdupq_n_f32(normal[0]);
    let vny = vdupq_n_f32(normal[1]);
    let vnz = vdupq_n_f32(normal[2]);
    let vneg_w = vdupq_n_f32(-offset);
    let zero = vdupq_n_f32(0.0);
    let one_u8 = vdup_n_u8(1);
    let src = positions.as_ptr().cast::<f32>();
    let dp = dist.as_mut_ptr();
    let sp = side.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, so `(i + 8) * 3` floats and `i + 8` outputs are in bounds.
        unsafe {
            let p0 = vld3q_f32(src.add(i * 3));
            let p1 = vld3q_f32(src.add((i + 4) * 3));
            let d0 = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(vneg_w, p0.0, vnx), p0.1, vny),
                p0.2,
                vnz,
            );
            let d1 = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(vneg_w, p1.0, vnx), p1.1, vny),
                p1.2,
                vnz,
            );
            vst1q_f32(dp.add(i), d0);
            vst1q_f32(dp.add(i + 4), d1);
            let m0 = vcltq_f32(d0, zero);
            let m1 = vcltq_f32(d1, zero);
            let narrow16 = vcombine_u16(vmovn_u32(m0), vmovn_u32(m1));
            let narrow8 = vand_u8(vmovn_u16(narrow16), one_u8);
            vst1_u8(sp.add(i), narrow8);
        }
        i += 8;
    }
    eval_plane_and_side_scalar(positions, normal, offset, dist, side, i, n);
}

/// SIMD (`avx2`) plane-distance and side evaluation kernel.
///
/// # Safety
/// Caller must ensure `positions.len() >= n`, `dist.len() >= n`, `side.len() >= n`,
/// and that target CPU supports `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn eval_plane_and_side_avx2(
    positions: &[[f32; 3]],
    normal: [f32; 3],
    offset: f32,
    dist: &mut [f32],
    side: &mut [u8],
    n: usize,
) {
    use std::arch::x86_64::*;
    let vnx = _mm256_set1_ps(normal[0]);
    let vny = _mm256_set1_ps(normal[1]);
    let vnz = _mm256_set1_ps(normal[2]);
    let vw = _mm256_set1_ps(offset);
    let zero = _mm256_setzero_ps();
    let dp = dist.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees all 8 positions and output slots are valid.
        unsafe {
            let p = positions.as_ptr().add(i);
            let vx = _mm256_set_ps(
                (*p.add(7))[0],
                (*p.add(6))[0],
                (*p.add(5))[0],
                (*p.add(4))[0],
                (*p.add(3))[0],
                (*p.add(2))[0],
                (*p.add(1))[0],
                (*p)[0],
            );
            let vy = _mm256_set_ps(
                (*p.add(7))[1],
                (*p.add(6))[1],
                (*p.add(5))[1],
                (*p.add(4))[1],
                (*p.add(3))[1],
                (*p.add(2))[1],
                (*p.add(1))[1],
                (*p)[1],
            );
            let vz = _mm256_set_ps(
                (*p.add(7))[2],
                (*p.add(6))[2],
                (*p.add(5))[2],
                (*p.add(4))[2],
                (*p.add(3))[2],
                (*p.add(2))[2],
                (*p.add(1))[2],
                (*p)[2],
            );
            let d = _mm256_sub_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(vx, vnx), _mm256_mul_ps(vy, vny)),
                    _mm256_mul_ps(vz, vnz),
                ),
                vw,
            );
            _mm256_storeu_ps(dp.add(i), d);
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d, zero)) as u32;
            for k in 0..8 {
                *side.get_unchecked_mut(i + k) = ((mask >> k) & 1) as u8;
            }
        }
        i += 8;
    }
    eval_plane_and_side_scalar(positions, normal, offset, dist, side, i, n);
}

/// SIMD (`sse2`) plane-distance and side evaluation kernel.
///
/// # Safety
/// Caller must ensure `positions.len() >= n`, `dist.len() >= n`, `side.len() >= n`,
/// and that target CPU supports `sse2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
pub unsafe fn eval_plane_and_side_sse2(
    positions: &[[f32; 3]],
    normal: [f32; 3],
    offset: f32,
    dist: &mut [f32],
    side: &mut [u8],
    n: usize,
) {
    use std::arch::x86_64::*;
    let vnx = _mm_set1_ps(normal[0]);
    let vny = _mm_set1_ps(normal[1]);
    let vnz = _mm_set1_ps(normal[2]);
    let vw = _mm_set1_ps(offset);
    let zero = _mm_setzero_ps();
    let dp = dist.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees all 4 positions and output slots are valid.
        unsafe {
            let p = positions.as_ptr().add(i);
            let vx = _mm_set_ps((*p.add(3))[0], (*p.add(2))[0], (*p.add(1))[0], (*p)[0]);
            let vy = _mm_set_ps((*p.add(3))[1], (*p.add(2))[1], (*p.add(1))[1], (*p)[1]);
            let vz = _mm_set_ps((*p.add(3))[2], (*p.add(2))[2], (*p.add(1))[2], (*p)[2]);
            let d = _mm_sub_ps(
                _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(vx, vnx), _mm_mul_ps(vy, vny)),
                    _mm_mul_ps(vz, vnz),
                ),
                vw,
            );
            _mm_storeu_ps(dp.add(i), d);
            let mask = _mm_movemask_ps(_mm_cmplt_ps(d, zero)) as u32;
            for k in 0..4 {
                *side.get_unchecked_mut(i + k) = ((mask >> k) & 1) as u8;
            }
        }
        i += 4;
    }
    eval_plane_and_side_scalar(positions, normal, offset, dist, side, i, n);
}

/// Partition triangle triples into fully kept (`side == 0`) and plane-crossed (`1..=2`), skipping
/// fully clipped triangles (`side == 3`) in 4-triangle unrolled blocks over the L1-compact `side` table.
pub fn cull_tris_by_side(
    indices: &[u32],
    side: &[u8],
    kept: &mut Vec<[u32; 3]>,
    crossed: &mut Vec<[u32; 3]>,
) {
    kept.clear();
    crossed.clear();
    let (tris, _) = indices.as_chunks::<3>();
    let n = tris.len();
    let max_idx = side.len();
    if tris.iter().any(|t| {
        (t[0] as usize) >= max_idx || (t[1] as usize) >= max_idx || (t[2] as usize) >= max_idx
    }) {
        return;
    }
    let mut i = 0usize;
    let sp = side.as_ptr();
    let tp = tris.as_ptr();
    while i + 4 <= n {
        // SAFETY: bounds checked above (`t[*] < side.len()`, `i + 4 <= tris.len()`).
        unsafe {
            let t0 = *tp.add(i);
            let t1 = *tp.add(i + 1);
            let t2 = *tp.add(i + 2);
            let t3 = *tp.add(i + 3);
            let s0 = *sp.add(t0[0] as usize) + *sp.add(t0[1] as usize) + *sp.add(t0[2] as usize);
            let s1 = *sp.add(t1[0] as usize) + *sp.add(t1[1] as usize) + *sp.add(t1[2] as usize);
            let s2 = *sp.add(t2[0] as usize) + *sp.add(t2[1] as usize) + *sp.add(t2[2] as usize);
            let s3 = *sp.add(t3[0] as usize) + *sp.add(t3[1] as usize) + *sp.add(t3[2] as usize);
            let sum = s0 + s1 + s2 + s3;
            if sum == 0 {
                kept.extend_from_slice(&tris[i..i + 4]);
            } else if sum != 12 {
                for (t, s) in [(t0, s0), (t1, s1), (t2, s2), (t3, s3)] {
                    if s == 0 {
                        kept.push(t);
                    } else if s != 3 {
                        crossed.push(t);
                    }
                }
            }
        }
        i += 4;
    }
    while i < n {
        let t = tris[i];
        let s = side[t[0] as usize] + side[t[1] as usize] + side[t[2] as usize];
        if s == 0 {
            kept.push(t);
        } else if s != 3 {
            crossed.push(t);
        }
        i += 1;
    }
}

/// Extract indices of tetrahedra straddling the cut plane (`0 < sum(side) < 4`) in 4-tet blocks.
pub fn cull_tets_by_side(tets: &[[u32; 4]], side: &[u8], crossed: &mut Vec<u32>) {
    crossed.clear();
    let n = tets.len();
    let max_idx = side.len();
    if tets.iter().any(|t| {
        (t[0] as usize) >= max_idx
            || (t[1] as usize) >= max_idx
            || (t[2] as usize) >= max_idx
            || (t[3] as usize) >= max_idx
    }) {
        return;
    }
    let mut i = 0usize;
    let sp = side.as_ptr();
    let tp = tets.as_ptr();
    while i + 4 <= n {
        // SAFETY: bounds checked above (`t[*] < side.len()`, `i + 4 <= tets.len()`).
        unsafe {
            let t0 = *tp.add(i);
            let t1 = *tp.add(i + 1);
            let t2 = *tp.add(i + 2);
            let t3 = *tp.add(i + 3);
            let s0 = *sp.add(t0[0] as usize)
                + *sp.add(t0[1] as usize)
                + *sp.add(t0[2] as usize)
                + *sp.add(t0[3] as usize);
            let s1 = *sp.add(t1[0] as usize)
                + *sp.add(t1[1] as usize)
                + *sp.add(t1[2] as usize)
                + *sp.add(t1[3] as usize);
            let s2 = *sp.add(t2[0] as usize)
                + *sp.add(t2[1] as usize)
                + *sp.add(t2[2] as usize)
                + *sp.add(t2[3] as usize);
            let s3 = *sp.add(t3[0] as usize)
                + *sp.add(t3[1] as usize)
                + *sp.add(t3[2] as usize)
                + *sp.add(t3[3] as usize);
            if ((s0 & 3) | (s1 & 3) | (s2 & 3) | (s3 & 3)) != 0 {
                if (s0 & 3) != 0 {
                    crossed.push(i as u32);
                }
                if (s1 & 3) != 0 {
                    crossed.push((i + 1) as u32);
                }
                if (s2 & 3) != 0 {
                    crossed.push((i + 2) as u32);
                }
                if (s3 & 3) != 0 {
                    crossed.push((i + 3) as u32);
                }
            }
        }
        i += 4;
    }
    while i < n {
        let t = tets[i];
        let s =
            side[t[0] as usize] + side[t[1] as usize] + side[t[2] as usize] + side[t[3] as usize];
        if (s & 3) != 0 {
            crossed.push(i as u32);
        }
        i += 1;
    }
}

/// Reusable scratch buffers for zero-churn interactive surface + volume plane clipping.
#[derive(Default)]
pub struct IndexedSurfaceClipper {
    pub positions: Vec<[f32; 3]>,
    pub distances: Vec<f32>,
    pub sides: Vec<u8>,
    pub remap: Vec<u32>,
    pub edge_cache: HashMap<(u32, u32), u32>,
    pub kept_tris: Vec<[u32; 3]>,
    pub crossed_tris: Vec<[u32; 3]>,
    pub crossed_tets: Vec<u32>,
}

impl IndexedSurfaceClipper {
    pub fn with_capacity(vertices: usize, triangles: usize) -> Self {
        Self {
            positions: Vec::with_capacity(vertices),
            distances: Vec::with_capacity(vertices),
            sides: Vec::with_capacity(vertices),
            remap: Vec::with_capacity(vertices),
            edge_cache: HashMap::with_capacity(triangles / 8 + 64),
            kept_tris: Vec::with_capacity(triangles),
            crossed_tris: Vec::with_capacity(triangles / 8 + 32),
            crossed_tets: Vec::with_capacity(triangles / 8 + 32),
        }
    }

    /// Clip `surface` by a single `plane` (keeping `dot(p, normal) >= offset`).
    /// When `volume` is `Some`, extracts exact watertight marching-tetrahedra cross-section
    /// cap triangles and queries `cap_material` for each cap triangle's material ID and UVs.
    pub fn clip_plane<F>(
        &mut self,
        surface: &IndexedSurface,
        volume: Option<&TetraVolume>,
        plane: ClipPlane,
        cap_material: F,
    ) -> IndexedSurface
    where
        F: FnMut(CutCapContext) -> CutCapMaterial,
    {
        self.clip_planes(surface, volume, &[plane], cap_material)
    }

    /// Clip `surface` sequentially by every plane in `planes` (keeping the intersection of all
    /// half-spaces `dot(p, n_k) >= offset_k`). Preserves inner/outer material submeshes and UV seams,
    /// and extracts watertight cross-section caps from `volume` for every plane.
    pub fn clip_planes<F>(
        &mut self,
        surface: &IndexedSurface,
        volume: Option<&TetraVolume>,
        planes: &[ClipPlane],
        mut cap_material: F,
    ) -> IndexedSurface
    where
        F: FnMut(CutCapContext) -> CutCapMaterial,
    {
        if planes.is_empty() {
            return surface.clone();
        }
        // 1. Clip original surface sequentially by all planes (seam- & submesh-preserving).
        let mut cur = self.clip_surface_only(surface, planes[0]);
        for (i, &plane) in planes.iter().enumerate().skip(1) {
            if !planes[..i].contains(&plane) {
                cur = self.clip_surface_only(&cur, plane);
            }
        }

        // 2. For each plane k, extract cross-section cap triangles from the original conforming
        //    volume and clip them against all other planes j != k, then merge into submeshes.
        if let Some(vol) = volume
            && !vol.is_empty()
        {
            let base_len = surface.vertices.len();
            let total_pos = base_len + vol.extra_positions.len();
            self.positions.clear();
            self.positions.reserve(total_pos);
            self.positions
                .extend(surface.vertices.iter().map(|v| v.position));
            self.positions.extend_from_slice(&vol.extra_positions);
            self.distances.resize(total_pos, 0.0);
            self.sides.resize(total_pos, 0);
            let scratch = if planes.len() == 1 { 0 } else { 8 };
            let mut clipped_poly = Vec::with_capacity(scratch);
            let mut next_poly = Vec::with_capacity(scratch);
            let mut others = Vec::with_capacity(planes.len() - 1);
            let mut raw_tris = Vec::with_capacity(self.crossed_tets.len() * 2);
            for (plane_index, &plane) in planes.iter().enumerate() {
                if planes[..plane_index].contains(&plane) {
                    continue;
                }
                eval_plane_and_side(
                    &self.positions,
                    plane.normal.to_array(),
                    plane.offset,
                    &mut self.distances,
                    &mut self.sides,
                );
                cull_tets_by_side(&vol.tetrahedra, &self.sides, &mut self.crossed_tets);
                if self.crossed_tets.is_empty() {
                    continue;
                }
                let cap_normal = -plane.normal;
                raw_tris.clear();
                raw_tris.reserve(self.crossed_tets.len() * 2);
                for &tet_idx in &self.crossed_tets {
                    let tet = vol.tetrahedra[tet_idx as usize];
                    extract_tet_cap_tris(
                        tet,
                        &self.positions,
                        &self.distances,
                        cap_normal,
                        tet_idx as usize,
                        &mut raw_tris,
                    );
                }
                // Clip cap triangles against all other planes j != plane_index (polygon clip in 3D).
                let cap_vertices = raw_tris.len() * 3;
                cur.vertices.reserve(cap_vertices);
                if let Some(uvs) = &mut cur.uvs {
                    uvs.reserve(cap_vertices);
                }
                others.clear();
                others.extend(planes.iter().copied().filter(|&p| p != plane));
                for &(tri, tet_idx) in &raw_tris {
                    if others
                        .iter()
                        .all(|p| tri.iter().all(|&v| p.signed_distance(v) >= 0.))
                    {
                        append_cap_tri(
                            &mut cur,
                            plane_index,
                            cap_normal,
                            tri,
                            tet_idx,
                            &mut cap_material,
                        );
                    } else {
                        clipped_poly.clear();
                        clipped_poly.extend_from_slice(&tri);
                        for &other in &others {
                            if clipped_poly.len() < 3 {
                                break;
                            }
                            clip_polygon_3d(&clipped_poly, other, &mut next_poly);
                            std::mem::swap(&mut clipped_poly, &mut next_poly);
                        }
                        if clipped_poly.len() >= 3 {
                            let v0 = clipped_poly[0];
                            for k in 1..clipped_poly.len() - 1 {
                                let sub_tri = [v0, clipped_poly[k], clipped_poly[k + 1]];
                                if let Some(sub_tri) = orient_cap_tri(sub_tri, cap_normal) {
                                    append_cap_tri(
                                        &mut cur,
                                        plane_index,
                                        cap_normal,
                                        sub_tri,
                                        tet_idx,
                                        &mut cap_material,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        cur
    }

    pub fn clip_surface_only(
        &mut self,
        surface: &IndexedSurface,
        plane: ClipPlane,
    ) -> IndexedSurface {
        let vcount = surface.vertices.len();
        self.positions.clear();
        self.positions.reserve(vcount);
        self.positions
            .extend(surface.vertices.iter().map(|v| v.position));
        self.distances.resize(vcount, 0.0);
        self.sides.resize(vcount, 0);
        eval_plane_and_side(
            &self.positions,
            plane.normal.to_array(),
            plane.offset,
            &mut self.distances,
            &mut self.sides,
        );

        self.remap.clear();
        self.remap.resize(vcount, u32::MAX);
        self.edge_cache.clear();

        let has_uvs = surface.uvs.is_some();
        let mut out_verts = Vec::with_capacity(vcount);
        let mut out_uvs = has_uvs.then(|| Vec::with_capacity(vcount));
        let mut out_submeshes = Vec::with_capacity(surface.submeshes.len());

        let emit_old = |old: u32,
                        remap: &mut [u32],
                        verts: &mut Vec<Vertex>,
                        uvs: &mut Option<Vec<[f32; 2]>>|
         -> u32 {
            let idx = old as usize;
            let mapped = remap[idx];
            if mapped != u32::MAX {
                return mapped;
            }
            let new_idx = verts.len() as u32;
            remap[idx] = new_idx;
            verts.push(surface.vertices[idx]);
            if let (Some(dst), Some(src)) = (uvs, &surface.uvs) {
                dst.push(src[idx]);
            }
            new_idx
        };

        for sub in &surface.submeshes {
            cull_tris_by_side(
                &sub.indices,
                &self.sides,
                &mut self.kept_tris,
                &mut self.crossed_tris,
            );
            let mut out_idx =
                Vec::with_capacity(self.kept_tris.len() * 3 + self.crossed_tris.len() * 6);
            for &[a, b, c] in &self.kept_tris {
                out_idx.push(emit_old(a, &mut self.remap, &mut out_verts, &mut out_uvs));
                out_idx.push(emit_old(b, &mut self.remap, &mut out_verts, &mut out_uvs));
                out_idx.push(emit_old(c, &mut self.remap, &mut out_verts, &mut out_uvs));
            }
            for &[i0, i1, i2] in &self.crossed_tris {
                let tri = [i0, i1, i2];
                let d = [
                    self.distances[i0 as usize],
                    self.distances[i1 as usize],
                    self.distances[i2 as usize],
                ];
                let mut poly = [0u32; 4];
                let mut plen = 0usize;
                for e in 0..3 {
                    let a = tri[e];
                    let b = tri[(e + 1) % 3];
                    let da = d[e];
                    let db = d[(e + 1) % 3];
                    let a_in = da >= 0.0;
                    let b_in = db >= 0.0;
                    if a_in {
                        poly[plen] = emit_old(a, &mut self.remap, &mut out_verts, &mut out_uvs);
                        plen += 1;
                    }
                    if a_in != b_in {
                        let key = if a < b { (a, b) } else { (b, a) };
                        let cross_v = *self.edge_cache.entry(key).or_insert_with(|| {
                            let denom = da - db;
                            let t = if denom.abs() > 1e-12 {
                                (da / denom).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let va = surface.vertices[a as usize];
                            let vb = surface.vertices[b as usize];
                            let pos = Vec3::from(va.position).lerp(Vec3::from(vb.position), t);
                            let nrm = Vec3::from(va.normal)
                                .lerp(Vec3::from(vb.normal), t)
                                .normalize_or(Vec3::from(va.normal));
                            let id = out_verts.len() as u32;
                            out_verts.push(Vertex::new(pos, nrm));
                            if let (Some(dst), Some(src)) = (&mut out_uvs, &surface.uvs) {
                                let ua = src[a as usize];
                                let ub = src[b as usize];
                                dst.push([
                                    ua[0] + (ub[0] - ua[0]) * t,
                                    ua[1] + (ub[1] - ua[1]) * t,
                                ]);
                            }
                            id
                        });
                        poly[plen] = cross_v;
                        plen += 1;
                    }
                }
                if plen >= 3 {
                    out_idx.push(poly[0]);
                    out_idx.push(poly[1]);
                    out_idx.push(poly[2]);
                }
                if plen == 4 {
                    out_idx.push(poly[0]);
                    out_idx.push(poly[2]);
                    out_idx.push(poly[3]);
                }
            }
            out_submeshes.push(SurfaceSubmesh {
                material_id: sub.material_id,
                indices: out_idx,
            });
        }

        IndexedSurface {
            vertices: out_verts,
            uvs: out_uvs,
            submeshes: out_submeshes,
        }
    }
}

#[inline]
pub fn lerp_edge(positions: &[[f32; 3]], distances: &[f32], a: u32, b: u32) -> Vec3 {
    let da = distances[a as usize];
    let db = distances[b as usize];
    let denom = da - db;
    let t = if denom.abs() > 1e-12 {
        (da / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    Vec3::from(positions[a as usize]).lerp(Vec3::from(positions[b as usize]), t)
}

#[inline]
pub fn orient_cap_tri(mut tri: [Vec3; 3], cap_normal: Vec3) -> Option<[Vec3; 3]> {
    let (a, b) = (tri[1] - tri[0], tri[2] - tri[0]);
    let n = a.cross(b);
    // Compare the squared sine of the angle, independent of model units.
    if n.length_squared() <= f32::EPSILON * f32::EPSILON * a.length_squared() * b.length_squared() {
        return None;
    }
    if n.dot(cap_normal) < 0.0 {
        tri.swap(1, 2);
    }
    Some(tri)
}

/// Exact 16-case marching-tetrahedra cross-section extraction for a single crossed tetrahedron.
/// - 1-vs-3 split emits 1 triangle; 2-vs-2 split emits 2 triangles forming a planar convex quad.
pub fn extract_tet_cap_tris(
    tet: [u32; 4],
    positions: &[[f32; 3]],
    distances: &[f32],
    cap_normal: Vec3,
    tet_idx: usize,
    out: &mut Vec<([Vec3; 3], usize)>,
) {
    let mut kept = [0u32; 4];
    let mut kn = 0usize;
    let mut cut = [0u32; 4];
    let mut cn = 0usize;
    for v in tet {
        if distances[v as usize] >= 0.0 {
            kept[kn] = v;
            kn += 1;
        } else {
            cut[cn] = v;
            cn += 1;
        }
    }
    match (kn, cn) {
        (1, 3) => {
            let p0 = lerp_edge(positions, distances, kept[0], cut[0]);
            let p1 = lerp_edge(positions, distances, kept[0], cut[1]);
            let p2 = lerp_edge(positions, distances, kept[0], cut[2]);
            if let Some(tri) = orient_cap_tri([p0, p1, p2], cap_normal) {
                out.push((tri, tet_idx));
            }
        }
        (3, 1) => {
            let p0 = lerp_edge(positions, distances, kept[0], cut[0]);
            let p1 = lerp_edge(positions, distances, kept[1], cut[0]);
            let p2 = lerp_edge(positions, distances, kept[2], cut[0]);
            if let Some(tri) = orient_cap_tri([p0, p1, p2], cap_normal) {
                out.push((tri, tet_idx));
            }
        }
        (2, 2) => {
            // Quad vertices in cyclic order around the plane intersection:
            // (k0,c0) -- (k0,c1) -- (k1,c1) -- (k1,c0)
            let p00 = lerp_edge(positions, distances, kept[0], cut[0]);
            let p01 = lerp_edge(positions, distances, kept[0], cut[1]);
            let p11 = lerp_edge(positions, distances, kept[1], cut[1]);
            let p10 = lerp_edge(positions, distances, kept[1], cut[0]);
            if let Some(t0) = orient_cap_tri([p00, p01, p11], cap_normal) {
                out.push((t0, tet_idx));
            }
            if let Some(t1) = orient_cap_tri([p00, p11, p10], cap_normal) {
                out.push((t1, tet_idx));
            }
        }
        _ => {}
    }
}

#[inline]
pub fn clip_polygon_3d(poly: &[Vec3], plane: ClipPlane, out: &mut Vec<Vec3>) {
    out.clear();
    if poly.len() < 3 {
        return;
    }
    let mut a = poly[0];
    let mut da = plane.signed_distance(a);
    for &b in poly[1..].iter().chain(&poly[..1]) {
        let db = plane.signed_distance(b);
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;
        if a_in {
            out.push(a);
        }
        if a_in != b_in && da != 0. && db != 0. {
            let denom = da - db;
            let t = if denom.abs() > 1e-12 {
                (da / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push(a.lerp(b, t));
        }
        (a, da) = (b, db);
    }
}

pub fn append_cap_tri<F>(
    surface: &mut IndexedSurface,
    plane_index: usize,
    cap_normal: Vec3,
    tri: [Vec3; 3],
    tet_idx: usize,
    cap_material: &mut F,
) where
    F: FnMut(CutCapContext) -> CutCapMaterial,
{
    let centroid = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
    let mat = cap_material(CutCapContext {
        plane_index,
        cap_normal,
        centroid,
        triangle: tri,
        tetrahedron: tet_idx,
    });
    let base = surface.vertices.len() as u32;
    for p in tri {
        surface.vertices.push(Vertex::new(p, cap_normal));
    }
    let uvs = surface.uvs.get_or_insert_with(|| {
        let mut uvs = Vec::with_capacity(surface.vertices.capacity());
        uvs.resize(base as usize, [0.; 2]);
        uvs
    });
    uvs.extend_from_slice(&mat.uvs);
    if let Some(sub) = surface
        .submeshes
        .iter_mut()
        .find(|s| s.material_id == mat.material_id)
    {
        sub.indices.extend_from_slice(&[base, base + 1, base + 2]);
    } else {
        surface.submeshes.push(SurfaceSubmesh {
            material_id: mat.material_id,
            indices: vec![base, base + 1, base + 2],
        });
    }
}
