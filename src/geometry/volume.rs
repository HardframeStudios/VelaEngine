//! Clip planes, SIMD plane-distance evaluation, and conforming positive-tetrahedra [`VolumeMesh`].

use super::{Geometry, GeometryError, Vertex};
use glam::Vec3;

/// Half-space clip plane: points with `normal.dot(p) - offset <= 0.0` are kept;
/// points with `normal.dot(p) - offset > 0.0` are clipped away.
/// The exposed cut-cap normal points along `normal`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipPlane {
    pub normal: Vec3,
    pub offset: f32,
}

impl ClipPlane {
    /// Construct a normalized clip plane from a point on the cut and the outward normal
    /// pointing toward the removed side (which is also the outward normal of the cut cap).
    pub fn from_point_normal(point: Vec3, outward_normal: Vec3) -> Result<Self, GeometryError> {
        if !point.is_finite() || !outward_normal.is_finite() {
            return Err(GeometryError::InvalidVertex);
        }
        let normal = outward_normal
            .try_normalize()
            .ok_or(GeometryError::InvalidVertex)?;
        let offset = normal.dot(point);
        if !offset.is_finite() {
            return Err(GeometryError::InvalidVertex);
        }
        Ok(Self { normal, offset })
    }

    #[inline]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        self.normal.dot(p) - self.offset
    }

    /// Deterministic right-handed orthonormal tangent frame `(u, v)` on the plane (`u × v == normal`).
    pub fn tangent_basis(&self) -> (Vec3, Vec3) {
        let up = if self.normal.y.abs() < 0.99 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let u = up.cross(self.normal).normalize_or(Vec3::X);
        let v = self.normal.cross(u);
        (u, v)
    }
}

/// Conforming positive-orientation tetrahedral volume mesh sharing a surface mesh's positions.
///
/// Indices `0..surface_positions.len()` address the surface mesh's vertex positions directly;
/// indices `surface_positions.len()..` address [`Self::extra_positions`] (optional Steiner points).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VolumeMesh {
    pub extra_positions: Vec<[f32; 3]>,
    pub tetrahedra: Vec<[u32; 4]>,
}

/// Signed `6 * volume` determinant `det(p1 - p0, p2 - p0, p3 - p0)` computed in `f64` for stability.
#[inline]
pub fn tet_signed_det(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f64 {
    let ax = f64::from(p1[0]) - f64::from(p0[0]);
    let ay = f64::from(p1[1]) - f64::from(p0[1]);
    let az = f64::from(p1[2]) - f64::from(p0[2]);
    let bx = f64::from(p2[0]) - f64::from(p0[0]);
    let by = f64::from(p2[1]) - f64::from(p0[1]);
    let bz = f64::from(p2[2]) - f64::from(p0[2]);
    let cx = f64::from(p3[0]) - f64::from(p0[0]);
    let cy = f64::from(p3[1]) - f64::from(p0[1]);
    let cz = f64::from(p3[2]) - f64::from(p0[2]);
    (ay * bz - az * by) * cx + (az * bx - ax * bz) * cy + (ax * by - ay * bx) * cz
}

/// Dompierre (1999) conforming 3-tetrahedron decomposition of a triangular prism `(b, t)`
/// where `det(b1 - b0, b2 - b0, t0 - b0) > 0`. Chooses shared quad diagonals deterministically
/// by minimum global vertex index so adjacent prisms conform with zero cracks.
pub fn split_prism_conforming(
    mut b: [u32; 3],
    mut t: [u32; 3],
    pos: impl Fn(u32) -> [f32; 3],
) -> Option<[[u32; 4]; 3]> {
    let all = [b[0], b[1], b[2], t[0], t[1], t[2]];
    let mut min_slot = 0usize;
    for k in 1..6 {
        if all[k] < all[min_slot] {
            min_slot = k;
        }
    }
    if min_slot >= 3 {
        std::mem::swap(&mut b, &mut t);
        b.swap(1, 2);
        t.swap(1, 2);
        min_slot = match min_slot - 3 {
            0 => 0,
            1 => 2,
            _ => 1,
        };
    }
    b.rotate_left(min_slot);
    t.rotate_left(min_slot);
    let tets = if b[1].min(t[2]) < b[2].min(t[1]) {
        [
            [b[0], b[1], b[2], t[2]],
            [b[0], b[1], t[2], t[1]],
            [b[0], t[1], t[2], t[0]],
        ]
    } else {
        [
            [b[0], b[1], b[2], t[1]],
            [b[0], b[2], t[2], t[1]],
            [b[0], t[1], t[2], t[0]],
        ]
    };
    tets.iter()
        .all(|&tet| tet_signed_det(pos(tet[0]), pos(tet[1]), pos(tet[2]), pos(tet[3])) > 1e-12)
        .then_some(tets)
}

impl VolumeMesh {
    /// Validate indices and strictly positive orientation (`det > 0`) against `surface_positions`.
    pub fn validate(&self, surface_positions: &[[f32; 3]]) -> Result<(), GeometryError> {
        if self.tetrahedra.is_empty() {
            return Err(GeometryError::Empty);
        }
        for &p in &self.extra_positions {
            if !Vec3::from(p).is_finite() {
                return Err(GeometryError::InvalidVertex);
            }
        }
        let total = surface_positions
            .len()
            .checked_add(self.extra_positions.len())
            .ok_or(GeometryError::IndexOutOfRange)?;
        let pos = |idx: u32| -> Result<[f32; 3], GeometryError> {
            let i = idx as usize;
            if i < surface_positions.len() {
                Ok(surface_positions[i])
            } else if i < total {
                Ok(self.extra_positions[i - surface_positions.len()])
            } else {
                Err(GeometryError::IndexOutOfRange)
            }
        };
        for &tet in &self.tetrahedra {
            let p0 = pos(tet[0])?;
            let p1 = pos(tet[1])?;
            let p2 = pos(tet[2])?;
            let p3 = pos(tet[3])?;
            let det = tet_signed_det(p0, p1, p2, p3);
            if !det.is_finite() || det <= 0.0 {
                return Err(GeometryError::InvalidDimension);
            }
        }
        Ok(())
    }

    #[inline]
    pub fn position(&self, surface_positions: &[[f32; 3]], idx: u32) -> Option<[f32; 3]> {
        let i = idx as usize;
        if i < surface_positions.len() {
            Some(surface_positions[i])
        } else {
            self.extra_positions
                .get(i - surface_positions.len())
                .copied()
        }
    }

    /// Fast star-shaped / convex tetrahedralization using 1 interior centroid Steiner point.
    pub fn from_convex_geometry(geometry: &Geometry) -> Result<Self, GeometryError> {
        let verts = geometry.vertices();
        let indices = geometry.indices();
        if verts.is_empty() || indices.len() < 3 {
            return Err(GeometryError::Empty);
        }
        let mut sum = [0.0_f64; 3];
        for v in verts {
            sum[0] += f64::from(v.position[0]);
            sum[1] += f64::from(v.position[1]);
            sum[2] += f64::from(v.position[2]);
        }
        let inv = 1.0 / (verts.len() as f64);
        let center = [
            (sum[0] * inv) as f32,
            (sum[1] * inv) as f32,
            (sum[2] * inv) as f32,
        ];
        let c_idx = u32::try_from(verts.len()).map_err(|_| GeometryError::IndexOutOfRange)?;
        let mut tets = Vec::with_capacity(indices.len() / 3);
        for tri in indices.as_chunks::<3>().0 {
            let p0 = verts[tri[0] as usize].position;
            let p1 = verts[tri[1] as usize].position;
            let p2 = verts[tri[2] as usize].position;
            // Outward tri (p0,p1,p2) has (p1-p0)x(p2-p0) pointing away from center, so det(p0,p2,p1,center) > 0.
            let det = tet_signed_det(p0, p2, p1, center);
            if det > 1e-12 {
                tets.push([tri[0], tri[2], tri[1], c_idx]);
            } else if det < -1e-12 {
                return Err(GeometryError::InvalidDimension);
            }
        }
        if tets.is_empty() {
            return Err(GeometryError::Empty);
        }
        Ok(Self {
            extra_positions: vec![center],
            tetrahedra: tets,
        })
    }

    /// Build a conforming positive volume from paired `(bottom, top)` triangular shell prisms.
    pub fn from_shell_prisms(
        surface_positions: &[[f32; 3]],
        prisms: &[([u32; 3], [u32; 3])],
    ) -> Result<Self, GeometryError> {
        let mut extra_positions = Vec::new();
        let mut tetrahedra = Vec::with_capacity(prisms.len() * 3);
        for &(b, t) in prisms {
            for idx in b.into_iter().chain(t) {
                if (idx as usize) >= surface_positions.len() {
                    return Err(GeometryError::IndexOutOfRange);
                }
            }
            let det_dir = tet_signed_det(
                surface_positions[b[0] as usize],
                surface_positions[b[1] as usize],
                surface_positions[b[2] as usize],
                surface_positions[t[0] as usize],
            );
            let (b_pos, t_pos) = if det_dir > 0.0 {
                (b, t)
            } else {
                ([b[0], b[2], b[1]], [t[0], t[2], t[1]])
            };
            if let Some(split) =
                split_prism_conforming(b_pos, t_pos, |i| surface_positions[i as usize])
            {
                tetrahedra.extend_from_slice(&split);
            } else {
                let mut sum = [0.0_f64; 3];
                for idx in b_pos.into_iter().chain(t_pos) {
                    let p = surface_positions[idx as usize];
                    sum[0] += f64::from(p[0]);
                    sum[1] += f64::from(p[1]);
                    sum[2] += f64::from(p[2]);
                }
                let c = [
                    (sum[0] / 6.0) as f32,
                    (sum[1] / 6.0) as f32,
                    (sum[2] / 6.0) as f32,
                ];
                let cid = u32::try_from(surface_positions.len() + extra_positions.len())
                    .map_err(|_| GeometryError::IndexOutOfRange)?;
                extra_positions.push(c);
                let faces = [
                    [b_pos[0], b_pos[1], b_pos[2]],
                    [t_pos[0], t_pos[2], t_pos[1]],
                    [b_pos[0], t_pos[0], t_pos[1]],
                    [b_pos[0], t_pos[1], b_pos[1]],
                    [b_pos[1], t_pos[1], t_pos[2]],
                    [b_pos[1], t_pos[2], b_pos[2]],
                    [b_pos[2], t_pos[2], t_pos[0]],
                    [b_pos[2], t_pos[0], b_pos[0]],
                ];
                for f in faces {
                    let d = tet_signed_det(
                        surface_positions[f[0] as usize],
                        surface_positions[f[1] as usize],
                        surface_positions[f[2] as usize],
                        c,
                    );
                    if d > 1e-12 {
                        tetrahedra.push([f[0], f[1], f[2], cid]);
                    } else if d < -1e-12 {
                        tetrahedra.push([f[0], f[2], f[1], cid]);
                    }
                }
            }
        }
        let vol = Self {
            extra_positions,
            tetrahedra,
        };
        vol.validate(surface_positions)?;
        Ok(vol)
    }
}

/// Evaluate `plane.signed_distance(p)` across tightly packed `[f32; 3]` positions using SIMD.
pub fn eval_position_plane_distances(positions: &[[f32; 3]], plane: ClipPlane, out: &mut Vec<f32>) {
    out.clear();
    out.resize(positions.len(), 0.0);
    let n = positions.len();
    let nx = plane.normal.x;
    let ny = plane.normal.y;
    let nz = plane.normal.z;
    let off = plane.offset;
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: `positions` is tightly packed `[f32; 3]` (12 bytes/elem) and `i + 4 <= n`
        // guarantees 12 contiguous `f32` loads and 4 contiguous `f32` stores are in bounds.
        unsafe {
            let vnx = vdupq_n_f32(nx);
            let vny = vdupq_n_f32(ny);
            let vnz = vdupq_n_f32(nz);
            let voff = vdupq_n_f32(off);
            let p_ptr = positions.as_ptr() as *const f32;
            let o_ptr = out.as_mut_ptr();
            while i + 4 <= n {
                let xyz = vld3q_f32(p_ptr.add(i * 3));
                let dot = vfmaq_f32(vfmaq_f32(vmulq_f32(xyz.0, vnx), xyz.1, vny), xyz.2, vnz);
                vst1q_f32(o_ptr.add(i), vsubq_f32(dot, voff));
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64; stack buffers hold 4 elements, store is in bounds.
        unsafe {
            let vnx = _mm_set1_ps(nx);
            let vny = _mm_set1_ps(ny);
            let vnz = _mm_set1_ps(nz);
            let voff = _mm_set1_ps(off);
            let o_ptr = out.as_mut_ptr();
            while i + 4 <= n {
                let xs = [
                    positions[i][0],
                    positions[i + 1][0],
                    positions[i + 2][0],
                    positions[i + 3][0],
                ];
                let ys = [
                    positions[i][1],
                    positions[i + 1][1],
                    positions[i + 2][1],
                    positions[i + 3][1],
                ];
                let zs = [
                    positions[i][2],
                    positions[i + 1][2],
                    positions[i + 2][2],
                    positions[i + 3][2],
                ];
                let dx = _mm_mul_ps(_mm_loadu_ps(xs.as_ptr()), vnx);
                let dy = _mm_mul_ps(_mm_loadu_ps(ys.as_ptr()), vny);
                let dz = _mm_mul_ps(_mm_loadu_ps(zs.as_ptr()), vnz);
                let d = _mm_sub_ps(_mm_add_ps(_mm_add_ps(dx, dy), dz), voff);
                _mm_storeu_ps(o_ptr.add(i), d);
                i += 4;
            }
        }
    }
    while i < n {
        let p = positions[i];
        out[i] = nx * p[0] + ny * p[1] + nz * p[2] - off;
        i += 1;
    }
}

/// Evaluate `plane.signed_distance(v.position)` across a [`Vertex`] slice using SIMD.
pub fn eval_vertex_plane_distances(vertices: &[Vertex], plane: ClipPlane, out: &mut Vec<f32>) {
    out.clear();
    out.resize(vertices.len(), 0.0);
    let n = vertices.len();
    let nx = plane.normal.x;
    let ny = plane.normal.y;
    let nz = plane.normal.z;
    let off = plane.offset;
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; stack `[f32; 4]` loads and `i + 4 <= n` stores are in bounds.
        unsafe {
            let vnx = vdupq_n_f32(nx);
            let vny = vdupq_n_f32(ny);
            let vnz = vdupq_n_f32(nz);
            let voff = vdupq_n_f32(off);
            let o_ptr = out.as_mut_ptr();
            while i + 4 <= n {
                let xs = [
                    vertices[i].position[0],
                    vertices[i + 1].position[0],
                    vertices[i + 2].position[0],
                    vertices[i + 3].position[0],
                ];
                let ys = [
                    vertices[i].position[1],
                    vertices[i + 1].position[1],
                    vertices[i + 2].position[1],
                    vertices[i + 3].position[1],
                ];
                let zs = [
                    vertices[i].position[2],
                    vertices[i + 1].position[2],
                    vertices[i + 2].position[2],
                    vertices[i + 3].position[2],
                ];
                let dot = vfmaq_f32(
                    vfmaq_f32(
                        vmulq_f32(vld1q_f32(xs.as_ptr()), vnx),
                        vld1q_f32(ys.as_ptr()),
                        vny,
                    ),
                    vld1q_f32(zs.as_ptr()),
                    vnz,
                );
                vst1q_f32(o_ptr.add(i), vsubq_f32(dot, voff));
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64; stack `[f32; 4]` loads and `i + 4 <= n` stores are in bounds.
        unsafe {
            let vnx = _mm_set1_ps(nx);
            let vny = _mm_set1_ps(ny);
            let vnz = _mm_set1_ps(nz);
            let voff = _mm_set1_ps(off);
            let o_ptr = out.as_mut_ptr();
            while i + 4 <= n {
                let xs = [
                    vertices[i].position[0],
                    vertices[i + 1].position[0],
                    vertices[i + 2].position[0],
                    vertices[i + 3].position[0],
                ];
                let ys = [
                    vertices[i].position[1],
                    vertices[i + 1].position[1],
                    vertices[i + 2].position[1],
                    vertices[i + 3].position[1],
                ];
                let zs = [
                    vertices[i].position[2],
                    vertices[i + 1].position[2],
                    vertices[i + 2].position[2],
                    vertices[i + 3].position[2],
                ];
                let dx = _mm_mul_ps(_mm_loadu_ps(xs.as_ptr()), vnx);
                let dy = _mm_mul_ps(_mm_loadu_ps(ys.as_ptr()), vny);
                let dz = _mm_mul_ps(_mm_loadu_ps(zs.as_ptr()), vnz);
                _mm_storeu_ps(
                    o_ptr.add(i),
                    _mm_sub_ps(_mm_add_ps(_mm_add_ps(dx, dy), dz), voff),
                );
                i += 4;
            }
        }
    }
    while i < n {
        let p = vertices[i].position;
        out[i] = nx * p[0] + ny * p[1] + nz * p[2] - off;
        i += 1;
    }
}
