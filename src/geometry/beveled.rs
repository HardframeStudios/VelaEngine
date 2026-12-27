//! Single-pass parametric surfaces with custom UVs, beveled rectangular stock with
//! continuous normals across UV seams, and SIMD/unsafe geometry validation & index kernels.

use super::grid::{all_finite_f32_simd, push_grid_indices_simd};
use super::{Bounds, Data, Geometry, GeometryError, Vertex, VertexAttributes};
use glam::Vec3;
use std::{f32::consts::FRAC_PI_4, sync::Arc};

/// Face axis identifier for [`Geometry::beveled_box_with_uvs`], matching [`Geometry::box_geometry`]'s
/// six faces and right-handed `(tangent_u, tangent_v, normal)` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoxFace {
    PosX,
    NegX,
    PosY,
    NegY,
    PosZ,
    NegZ,
}

impl BoxFace {
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Outward unit face normal.
    #[inline]
    pub const fn normal(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }

    /// Face-local `+U` axis (satisfies `tangent_u × tangent_v = normal`).
    #[inline]
    pub const fn tangent_u(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::NEG_Z,
            Self::NegX => Vec3::Z,
            Self::PosY => Vec3::X,
            Self::NegY => Vec3::X,
            Self::PosZ => Vec3::X,
            Self::NegZ => Vec3::NEG_X,
        }
    }

    /// Face-local `+V` axis (satisfies `tangent_u × tangent_v = normal`).
    #[inline]
    pub const fn tangent_v(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::Y,
            Self::NegX => Vec3::Y,
            Self::PosY => Vec3::NEG_Z,
            Self::NegY => Vec3::Z,
            Self::PosZ => Vec3::Y,
            Self::NegZ => Vec3::Y,
        }
    }

    /// Primary axis index (`0` = X, `1` = Y, `2` = Z).
    #[inline]
    pub const fn axis(self) -> usize {
        match self {
            Self::PosX | Self::NegX => 0,
            Self::PosY | Self::NegY => 1,
            Self::PosZ | Self::NegZ => 2,
        }
    }

    /// Sign along [`Self::axis`] (`+1.0` or `-1.0`).
    #[inline]
    pub const fn sign(self) -> f32 {
        match self {
            Self::PosX | Self::PosY | Self::PosZ => 1.0,
            Self::NegX | Self::NegY | Self::NegZ => -1.0,
        }
    }
}

/// Options for [`Geometry::beveled_box_with_uvs`].
///
/// With the default `segments = 1`, each face is a `4×4` grid (`96` vertices, `108` triangles
/// across all six faces) with continuous analytical normals across UV seams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeveledBoxOptions {
    /// Bevel radius in object units (e.g. `0.002`–`0.003` m for stock highlights).
    /// Set to `0.0` for a crisp 24-vertex sharp box using the same per-face UV callback.
    pub bevel: f32,
    /// Subdivisions per half-bevel on each face edge (`1..=128`; default `1` -> `4×4` grid/face).
    pub segments: u32,
}

impl Default for BeveledBoxOptions {
    fn default() -> Self {
        Self {
            bevel: 0.003,
            segments: 1,
        }
    }
}

impl BeveledBoxOptions {
    #[inline]
    pub fn new(bevel: f32) -> Self {
        Self { bevel, segments: 1 }
    }

    #[inline]
    pub fn with_segments(mut self, segments: u32) -> Self {
        self.segments = segments;
        self
    }
}

/// Project a batch of outer-box surface coordinates `(px, py, pz)` onto a rounded box with
/// inner half-extents `inner` and bevel radius `radius`, writing beveled [`Vertex`] positions
/// and continuous analytical normals into `dst` (4-wide SIMD on NEON/SSE2/wasm128 + scalar tail).
pub fn project_beveled_vertices_simd(
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    inner: Vec3,
    radius: f32,
    dst: &mut [Vertex],
) {
    let n = dst.len().min(px.len()).min(py.len()).min(pz.len());
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` guarantees all loads/stores are in-bounds.
        unsafe {
            let ix = vdupq_n_f32(inner.x);
            let iy = vdupq_n_f32(inner.y);
            let iz = vdupq_n_f32(inner.z);
            let nix = vdupq_n_f32(-inner.x);
            let niy = vdupq_n_f32(-inner.y);
            let niz = vdupq_n_f32(-inner.z);
            let vr = vdupq_n_f32(radius);
            let one = vdupq_n_f32(1.0);
            while i + 4 <= n {
                let x = vld1q_f32(px.as_ptr().add(i));
                let y = vld1q_f32(py.as_ptr().add(i));
                let z = vld1q_f32(pz.as_ptr().add(i));
                let cx = vminq_f32(vmaxq_f32(x, nix), ix);
                let cy = vminq_f32(vmaxq_f32(y, niy), iy);
                let cz = vminq_f32(vmaxq_f32(z, niz), iz);
                let dx = vsubq_f32(x, cx);
                let dy = vsubq_f32(y, cy);
                let dz = vsubq_f32(z, cz);
                let len2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                let inv = vdivq_f32(one, vsqrtq_f32(len2));
                let nx = vmulq_f32(dx, inv);
                let ny = vmulq_f32(dy, inv);
                let nz = vmulq_f32(dz, inv);
                let ox = vfmaq_f32(cx, nx, vr);
                let oy = vfmaq_f32(cy, ny, vr);
                let oz = vfmaq_f32(cz, nz, vr);
                let mut oxa = [0.0f32; 4];
                let mut oya = [0.0f32; 4];
                let mut oza = [0.0f32; 4];
                let mut nxa = [0.0f32; 4];
                let mut nya = [0.0f32; 4];
                let mut nza = [0.0f32; 4];
                vst1q_f32(oxa.as_mut_ptr(), ox);
                vst1q_f32(oya.as_mut_ptr(), oy);
                vst1q_f32(oza.as_mut_ptr(), oz);
                vst1q_f32(nxa.as_mut_ptr(), nx);
                vst1q_f32(nya.as_mut_ptr(), ny);
                vst1q_f32(nza.as_mut_ptr(), nz);
                for k in 0..4 {
                    *dst.get_unchecked_mut(i + k) = Vertex {
                        position: [oxa[k], oya[k], oza[k]],
                        normal: [nxa[k], nya[k], nza[k]],
                    };
                }
                i += 4;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= n` keeps all loads and stores in-bounds.
        unsafe {
            let ix = _mm_set1_ps(inner.x);
            let iy = _mm_set1_ps(inner.y);
            let iz = _mm_set1_ps(inner.z);
            let nix = _mm_set1_ps(-inner.x);
            let niy = _mm_set1_ps(-inner.y);
            let niz = _mm_set1_ps(-inner.z);
            let vr = _mm_set1_ps(radius);
            let one = _mm_set1_ps(1.0);
            while i + 4 <= n {
                let x = _mm_loadu_ps(px.as_ptr().add(i));
                let y = _mm_loadu_ps(py.as_ptr().add(i));
                let z = _mm_loadu_ps(pz.as_ptr().add(i));
                let cx = _mm_min_ps(_mm_max_ps(x, nix), ix);
                let cy = _mm_min_ps(_mm_max_ps(y, niy), iy);
                let cz = _mm_min_ps(_mm_max_ps(z, niz), iz);
                let dx = _mm_sub_ps(x, cx);
                let dy = _mm_sub_ps(y, cy);
                let dz = _mm_sub_ps(z, cz);
                let len2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                    _mm_mul_ps(dz, dz),
                );
                let inv = _mm_div_ps(one, _mm_sqrt_ps(len2));
                let nx = _mm_mul_ps(dx, inv);
                let ny = _mm_mul_ps(dy, inv);
                let nz = _mm_mul_ps(dz, inv);
                let ox = _mm_add_ps(cx, _mm_mul_ps(nx, vr));
                let oy = _mm_add_ps(cy, _mm_mul_ps(ny, vr));
                let oz = _mm_add_ps(cz, _mm_mul_ps(nz, vr));
                let mut oxa = [0.0f32; 4];
                let mut oya = [0.0f32; 4];
                let mut oza = [0.0f32; 4];
                let mut nxa = [0.0f32; 4];
                let mut nya = [0.0f32; 4];
                let mut nza = [0.0f32; 4];
                _mm_storeu_ps(oxa.as_mut_ptr(), ox);
                _mm_storeu_ps(oya.as_mut_ptr(), oy);
                _mm_storeu_ps(oza.as_mut_ptr(), oz);
                _mm_storeu_ps(nxa.as_mut_ptr(), nx);
                _mm_storeu_ps(nya.as_mut_ptr(), ny);
                _mm_storeu_ps(nza.as_mut_ptr(), nz);
                for k in 0..4 {
                    *dst.get_unchecked_mut(i + k) = Vertex {
                        position: [oxa[k], oya[k], oza[k]],
                        normal: [nxa[k], nya[k], nza[k]],
                    };
                }
                i += 4;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let ix = f32x4_splat(inner.x);
        let iy = f32x4_splat(inner.y);
        let iz = f32x4_splat(inner.z);
        let nix = f32x4_splat(-inner.x);
        let niy = f32x4_splat(-inner.y);
        let niz = f32x4_splat(-inner.z);
        let vr = f32x4_splat(radius);
        let one = f32x4_splat(1.0);
        while i + 4 <= n {
            // SAFETY: `simd128` is enabled; `i + 4 <= n` guarantees all loads/stores are in-bounds.
            unsafe {
                let x = v128_load(px.as_ptr().add(i).cast());
                let y = v128_load(py.as_ptr().add(i).cast());
                let z = v128_load(pz.as_ptr().add(i).cast());
                let cx = f32x4_pmin(f32x4_pmax(x, nix), ix);
                let cy = f32x4_pmin(f32x4_pmax(y, niy), iy);
                let cz = f32x4_pmin(f32x4_pmax(z, niz), iz);
                let dx = f32x4_sub(x, cx);
                let dy = f32x4_sub(y, cy);
                let dz = f32x4_sub(z, cz);
                let len2 = f32x4_add(
                    f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy)),
                    f32x4_mul(dz, dz),
                );
                let inv = f32x4_div(one, f32x4_sqrt(len2));
                let nx = f32x4_mul(dx, inv);
                let ny = f32x4_mul(dy, inv);
                let nz = f32x4_mul(dz, inv);
                let ox = f32x4_add(cx, f32x4_mul(nx, vr));
                let oy = f32x4_add(cy, f32x4_mul(ny, vr));
                let oz = f32x4_add(cz, f32x4_mul(nz, vr));
                let mut oxa = [0.0f32; 4];
                let mut oya = [0.0f32; 4];
                let mut oza = [0.0f32; 4];
                let mut nxa = [0.0f32; 4];
                let mut nya = [0.0f32; 4];
                let mut nza = [0.0f32; 4];
                v128_store(oxa.as_mut_ptr().cast(), ox);
                v128_store(oya.as_mut_ptr().cast(), oy);
                v128_store(oza.as_mut_ptr().cast(), oz);
                v128_store(nxa.as_mut_ptr().cast(), nx);
                v128_store(nya.as_mut_ptr().cast(), ny);
                v128_store(nza.as_mut_ptr().cast(), nz);
                for k in 0..4 {
                    *dst.get_unchecked_mut(i + k) = Vertex {
                        position: [oxa[k], oya[k], oza[k]],
                        normal: [nxa[k], nya[k], nza[k]],
                    };
                }
            }
            i += 4;
        }
    }

    while i < n {
        let p = Vec3::new(px[i], py[i], pz[i]);
        let c = p.clamp(-inner, inner);
        let d = p - c;
        let normal = d / d.length();
        dst[i] = Vertex::new(c + normal * radius, normal);
        i += 1;
    }
}

/// Scalar reference for [`project_beveled_vertices_simd`].
pub fn project_beveled_vertices_scalar(
    px: &[f32],
    py: &[f32],
    pz: &[f32],
    inner: Vec3,
    radius: f32,
    dst: &mut [Vertex],
) {
    let n = dst.len().min(px.len()).min(py.len()).min(pz.len());
    for i in 0..n {
        let p = Vec3::new(px[i], py[i], pz[i]);
        let c = p.clamp(-inner, inner);
        let d = p - c;
        let normal = d / d.length();
        dst[i] = Vertex::new(c + normal * radius, normal);
    }
}

/// Fill `out` (`out.len() == 2 * segments + 2`) with symmetric outer-box face stations.
pub fn write_bevel_stations(half: f32, radius: f32, segments: usize, out: &mut [f32]) {
    let inner = half - radius;
    for (i, slot) in out[..segments].iter_mut().enumerate() {
        let off = if i == 0 {
            half
        } else {
            let frac = ((segments - i) as f32 / segments as f32 * FRAC_PI_4).tan();
            inner + radius * frac
        };
        *slot = -off;
    }
    out[segments] = -inner;
    out[segments + 1] = inner;
    for (k, slot) in out[segments + 2..2 * segments + 2].iter_mut().enumerate() {
        let step = k + 1;
        let off = if step == segments {
            half
        } else {
            let frac = (step as f32 / segments as f32 * FRAC_PI_4).tan();
            inner + radius * frac
        };
        *slot = off;
    }
}

/// Build symmetric outer-box face stations for one axis (`len == 2 * segments + 2`).
pub fn build_bevel_stations(half: f32, radius: f32, segments: usize, out: &mut Vec<f32>) {
    let inner = half - radius;
    let count = 2 * segments + 2;
    out.clear();
    out.reserve(count);
    for i in 0..segments {
        let off = if i == 0 {
            half
        } else {
            let frac = ((segments - i) as f32 / segments as f32 * FRAC_PI_4).tan();
            inner + radius * frac
        };
        out.push(-off);
    }
    out.push(-inner);
    out.push(inner);
    for i in 1..=segments {
        let off = if i == segments {
            half
        } else {
            let frac = (i as f32 / segments as f32 * FRAC_PI_4).tan();
            inner + radius * frac
        };
        out.push(off);
    }
}

impl Geometry {
    /// A centered rectangular box with uniform bevels (`segments = 1`: 96 vertices, 108 triangles)
    /// and standard per-face `[0, 1]` UVs matching [`Self::box_geometry`].
    pub fn beveled_box(
        width: f32,
        height: f32,
        depth: f32,
        bevel: f32,
    ) -> Result<Self, GeometryError> {
        let inv_size = Vec3::new(1.0 / width, 1.0 / height, 1.0 / depth);
        Self::beveled_box_with_uvs(
            width,
            height,
            depth,
            BeveledBoxOptions::new(bevel),
            |face, pos| {
                let u_ax = face.tangent_u();
                let v_ax = face.tangent_v();
                [
                    pos.dot(u_ax) * u_ax.abs().dot(inv_size) + 0.5,
                    pos.dot(v_ax) * v_ax.abs().dot(inv_size) + 0.5,
                ]
            },
        )
    }

    /// A centered rectangular box with optional small bevels and a per-face UV callback
    /// `(face, local_position) -> [u, v]`.
    ///
    /// Vertices along shared edges and corners clamp to the same inner box and normalize their
    /// offset identically across adjacent faces, yielding watertight geometry and continuous
    /// normals across UV seams on the CPU (identical for preview and OBJ export).
    pub fn beveled_box_with_uvs(
        width: f32,
        height: f32,
        depth: f32,
        options: BeveledBoxOptions,
        mut uv: impl FnMut(BoxFace, Vec3) -> [f32; 2],
    ) -> Result<Self, GeometryError> {
        let half = Vec3::new(width, height, depth) * 0.5;
        if !(half.is_finite()
            && half.min_element() > 0.0
            && options.bevel.is_finite()
            && options.bevel >= 0.0)
        {
            return Err(GeometryError::InvalidDimension);
        }
        if options.bevel == 0.0 {
            let mut vertices = Vec::with_capacity(24);
            let mut uvs = Vec::with_capacity(24);
            let mut indices = Vec::with_capacity(36);
            for face in BoxFace::ALL {
                let n = face.normal();
                let a = face.tangent_u();
                let b = face.tangent_v();
                let k = vertices.len() as u32;
                for dir in [n - a - b, n + a - b, n + a + b, n - a + b] {
                    let pos = dir * half;
                    let tc = uv(face, pos);
                    if !tc[0].is_finite() || !tc[1].is_finite() {
                        return Err(GeometryError::InvalidVertex);
                    }
                    vertices.push(Vertex::new(pos, n));
                    uvs.push(tc);
                }
                indices.extend_from_slice(&[k, k + 1, k + 2, k, k + 2, k + 3]);
            }
            return Ok(Self(Arc::new(Data {
                #[cfg(feature = "gpu-skinning")]
                pose_bounds: None,
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                bounds: Bounds {
                    center: Vec3::ZERO,
                    half_size: half,
                },
                attributes: VertexAttributes {
                    uvs: Some(Arc::from(uvs)),
                    ..Default::default()
                },
                #[cfg(feature = "virtual-geometry")]
                clusters: None,
            })));
        }

        let r = options.bevel;
        if r >= half.min_element() || !(1..=128).contains(&options.segments) {
            return Err(GeometryError::InvalidDimension);
        }
        let segs = options.segments as usize;
        let pts = 2 * segs + 2;
        let quads = (pts - 1) as u32;
        let face_verts = pts * pts;
        let total_verts = face_verts * 6;
        let total_indices = (quads as usize) * (quads as usize) * 6 * 6;

        let mut vertices = vec![
            Vertex {
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
            };
            total_verts
        ];
        let mut uvs = Vec::with_capacity(total_verts);
        let mut indices = Vec::with_capacity(total_indices);

        let mut st_stack = [[0.0f32; 8]; 3];
        let mut st_heap = [Vec::new(), Vec::new(), Vec::new()];
        let (st_x, st_y, st_z): (&[f32], &[f32], &[f32]) = if pts <= 8 {
            write_bevel_stations(half.x, r, segs, &mut st_stack[0][..pts]);
            write_bevel_stations(half.y, r, segs, &mut st_stack[1][..pts]);
            write_bevel_stations(half.z, r, segs, &mut st_stack[2][..pts]);
            (
                &st_stack[0][..pts],
                &st_stack[1][..pts],
                &st_stack[2][..pts],
            )
        } else {
            for (slot, h) in st_heap.iter_mut().zip([half.x, half.y, half.z]) {
                build_bevel_stations(h, r, segs, slot);
            }
            (&st_heap[0], &st_heap[1], &st_heap[2])
        };
        let axes = [st_x, st_y, st_z];

        let mut p_stack = [[0.0f32; 64]; 3];
        let mut p_heap = [Vec::new(), Vec::new(), Vec::new()];
        let (px, py, pz): (&mut [f32], &mut [f32], &mut [f32]) = if face_verts <= 64 {
            let [sx, sy, sz] = &mut p_stack;
            (
                &mut sx[..face_verts],
                &mut sy[..face_verts],
                &mut sz[..face_verts],
            )
        } else {
            for slot in &mut p_heap {
                slot.resize(face_verts, 0.0);
            }
            let [hx, hy, hz] = &mut p_heap;
            (hx.as_mut_slice(), hy.as_mut_slice(), hz.as_mut_slice())
        };
        let inner = half - Vec3::splat(r);

        for (face_idx, face) in BoxFace::ALL.into_iter().enumerate() {
            let n = face.normal();
            let a = face.tangent_u();
            let b = face.tangent_v();
            let u_axis = if a.x != 0.0 {
                0
            } else if a.y != 0.0 {
                1
            } else {
                2
            };
            let v_axis = if b.x != 0.0 {
                0
            } else if b.y != 0.0 {
                1
            } else {
                2
            };
            let u_sign = a[u_axis];
            let v_sign = b[v_axis];
            let fixed = n * half;
            let u_st = axes[u_axis];
            let v_st = axes[v_axis];

            let mut k = 0usize;
            for &vc in v_st {
                let mut row_base = fixed;
                row_base[v_axis] = vc * v_sign;
                for &uc in u_st {
                    // Exact axis assignment keeps seam coordinates bit-identical across faces.
                    let mut p = row_base;
                    p[u_axis] = uc * u_sign;
                    px[k] = p.x;
                    py[k] = p.y;
                    pz[k] = p.z;
                    k += 1;
                }
            }

            let base_vert = face_idx * face_verts;
            let slice = &mut vertices[base_vert..base_vert + face_verts];
            project_beveled_vertices_simd(px, py, pz, inner, r, slice);
            for v in slice.iter() {
                let tc = uv(face, Vec3::from(v.position));
                uvs.push(tc);
            }
            push_grid_indices_simd(&mut indices, base_vert as u32, quads, quads);
        }

        if !all_finite_f32_simd(uvs.as_flattened()) {
            return Err(GeometryError::InvalidVertex);
        }

        Ok(Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::from(vertices),
            indices: Arc::from(indices),
            bounds: Bounds {
                center: Vec3::ZERO,
                half_size: half,
            },
            attributes: VertexAttributes {
                uvs: Some(Arc::from(uvs)),
                ..Default::default()
            },
            #[cfg(feature = "virtual-geometry")]
            clusters: None,
        })))
    }
}
