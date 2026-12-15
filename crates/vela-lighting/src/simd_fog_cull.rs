//! Filament-inspired 3-stage `Z -> Y -> X-span` SIMD Local-Fog-Volume tile culler with 2D
//! RLE + Y-neighbor record deduplication, plus SIMD CPU 3D Froxel Scattering Grid (`SoftwareFroxelGrid`).

use crate::{
    CameraSliceInput, SunLight,
    simd_fog::{eval_phase_simd_x4, fast_exp_x4, phi1_neg_x4},
    volumetric::{
        FogSettings, FroxelFogConfig, LocalFogVolume, PrecomputedPhase, froxel_depth_from_slice,
        froxel_slice_from_depth, lfv_sort_key,
    },
};
use glam::{Affine3A, Mat4, Vec3, Vec4};

/// Maximum active sorted Local Fog Volumes tracked per frame (`4 * 64 = 256` bitset bits).
pub const MAX_LOCAL_FOG_VOLUMES: usize = 256;

/// Extracted Local Fog Volume entry ready for SIMD tile culling and GPU packing.
#[derive(Clone, Copy, Debug)]
pub struct ExtractedFogVolume {
    pub volume: LocalFogVolume,
    pub world: Affine3A,
    pub inv_world: Affine3A,
    pub center_world: Vec3,
    pub bounding_radius: f32,
    pub uniform_scale: f32,
    pub sort_key: u64,
}

impl ExtractedFogVolume {
    pub fn from_transform(volume: LocalFogVolume, world: Affine3A, eye: Vec3, index: u16) -> Self {
        let sx = Vec3::from(world.matrix3.x_axis).length().max(1e-4);
        let sy = Vec3::from(world.matrix3.y_axis).length().max(1e-4);
        let sz = Vec3::from(world.matrix3.z_axis).length().max(1e-4);
        let uniform_scale = sx.max(sy).max(sz);
        let bounding_radius = match volume.shape {
            crate::volumetric::LocalFogShape::OrientedBox => (sx * sx + sy * sy + sz * sz).sqrt(),
            _ => uniform_scale,
        };
        let center_world = Vec3::from(world.translation);
        let dist = (center_world - eye).length();
        Self {
            volume,
            world,
            inv_world: world.inverse(),
            center_world,
            bounding_radius,
            uniform_scale,
            sort_key: lfv_sort_key(volume.priority, dist, index),
        }
    }
}

/// Preallocated Filament-style 3-stage (`Z/Frustum -> Y -> X-span`) SIMD Local Fog Volume culler.
///
/// Packs all tile headers `(offset << 16) | count` followed by packed `u16` volume indices
/// into a single `packed_tiles: Vec<u32>` storage buffer with horizontal RLE and vertical
/// Y-neighbor (`tile - tiles_x`) record deduplication.
pub struct FogVolumeTileCuller {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_shift: u32,
    /// Precomputed inward vertical tile boundary planes in view space (`N_x + 1`).
    pub planes_x: Vec<Vec4>,
    /// Precomputed inward horizontal tile boundary planes in view space (`N_y + 1`).
    pub planes_y: Vec<Vec4>,
    /// Preallocated SoA view-space bounding spheres for sorted volumes (`<= 256`).
    pub view_x: Vec<f32>,
    pub view_y: Vec<f32>,
    pub view_z: Vec<f32>,
    pub view_r: Vec<f32>,
    /// Per-tile 256-bit visibility masks (`[u64; 4]`) reused across frames.
    pub tile_masks: Vec<[u64; 4]>,
    /// Single compact GPU buffer: `packed_tiles[0..tiles_x*tiles_y]` = `(offset << 16) | count`,
    /// followed by packed `u16` indices (two per `u32`).
    pub packed_tiles: Vec<u32>,
    pub dedup_hits: u32,
}

impl Default for FogVolumeTileCuller {
    fn default() -> Self {
        Self::new()
    }
}

impl FogVolumeTileCuller {
    pub fn new() -> Self {
        Self {
            tiles_x: 0,
            tiles_y: 0,
            tile_shift: 5,
            planes_x: Vec::with_capacity(129),
            planes_y: Vec::with_capacity(129),
            view_x: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_y: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_z: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_r: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            tile_masks: Vec::with_capacity(4096),
            packed_tiles: Vec::with_capacity(8192),
            dedup_hits: 0,
        }
    }

    /// Recompute tile boundary frustum planes via `projection.transpose()` (zero matrix inverse).
    pub fn prepare_frustum(&mut self, projection: Mat4, width: u32, height: u32, tile_shift: u32) {
        self.tile_shift = tile_shift.clamp(4, 6);
        let tile_px = 1u32 << self.tile_shift;
        self.tiles_x = width.max(1).div_ceil(tile_px).max(1);
        self.tiles_y = height.max(1).div_ceil(tile_px).max(1);

        let tr = projection.transpose();
        let inv_w = 2.0 * (tile_px as f32) / (width.max(1) as f32);
        let inv_h = 2.0 * (tile_px as f32) / (height.max(1) as f32);

        self.planes_x.clear();
        for ix in 0..=self.tiles_x {
            let ndc_x = (ix as f32 * inv_w - 1.0).min(1.0);
            // Clip plane `x_clip - ndc_x * w_clip >= 0` points rightward (+X).
            let raw = tr * Vec4::new(1.0, 0.0, 0.0, -ndc_x);
            let n = raw.truncate();
            let len = n.length().max(1e-7);
            self.planes_x.push(raw / len);
        }

        self.planes_y.clear();
        for iy in 0..=self.tiles_y {
            // Screen Y goes top (+1 NDC) down to bottom (-1 NDC).
            let ndc_y = (1.0 - iy as f32 * inv_h).max(-1.0);
            // Clip plane `ndc_y * w_clip - y_clip >= 0` points downward (-Y in view space).
            let raw = tr * Vec4::new(0.0, -1.0, 0.0, ndc_y);
            let n = raw.truncate();
            let len = n.length().max(1e-7);
            self.planes_y.push(raw / len);
        }

        let total_tiles = (self.tiles_x as usize) * (self.tiles_y as usize);
        self.tile_masks.clear();
        self.tile_masks.resize(total_tiles, [0u64; 4]);
    }

    /// Transform sorted volumes into SoA view-space spheres (`<= MAX_LOCAL_FOG_VOLUMES`).
    pub fn load_volumes(
        &mut self,
        view: &Affine3A,
        sorted_volumes: &[ExtractedFogVolume],
    ) -> usize {
        let count = sorted_volumes.len().min(MAX_LOCAL_FOG_VOLUMES);
        self.view_x.clear();
        self.view_y.clear();
        self.view_z.clear();
        self.view_r.clear();
        for v in &sorted_volumes[..count] {
            let vp = view.transform_point3(v.center_world);
            self.view_x.push(vp.x);
            self.view_y.push(vp.y);
            self.view_z.push(vp.z);
            self.view_r.push(v.bounding_radius);
        }
        count
    }

    /// Filament 3-stage `Z -> Y -> X-span` analytical sphere-plane slicing (scalar reference).
    pub fn cull_tiles_scalar(
        &mut self,
        camera: &CameraSliceInput,
        width: u32,
        height: u32,
        tile_shift: u32,
        sorted_volumes: &[ExtractedFogVolume],
    ) {
        self.prepare_frustum(camera.projection, width, height, tile_shift);
        let count = self.load_volumes(&camera.view, sorted_volumes);
        let nx = self.tiles_x as usize;
        let ny = self.tiles_y as usize;
        let near = camera.near.max(1e-4);
        let far = camera.far.max(near + 1.0);

        for idx in 0..count {
            let c = Vec3::new(self.view_x[idx], self.view_y[idx], self.view_z[idx]);
            let r = self.view_r[idx];
            // Right-handed view space: visible depth is `-c.z in [near, far]`.
            if -c.z + r < near || -c.z - r > far {
                continue;
            }
            let r2 = r * r;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);

            // Stage 2: find participating Y rows via exact sphere-plane slicing.
            for iy in 0..ny {
                let top = self.planes_y[iy];
                let bot = self.planes_y[iy + 1];
                let d_top = c.dot(top.truncate()) + top.w;
                let d_bot = c.dot(bot.truncate()) + bot.w;
                if d_top < -r || d_bot > r {
                    continue;
                }
                // Analytically slice the sphere onto the closest boundary plane if center lies outside [iy, iy+1].
                let (cy, cy_r2) = if d_top < 0.0 {
                    (c - top.truncate() * d_top, r2 - d_top * d_top)
                } else if d_bot > 0.0 {
                    (c - bot.truncate() * d_bot, r2 - d_bot * d_bot)
                } else {
                    (c, r2)
                };
                if cy_r2 <= 0.0 {
                    continue;
                }
                let cy_r = cy_r2.sqrt();

                // Stage 3: convex X-span scan.
                let mut bx = nx;
                let mut ex = 0usize;
                for ix in 0..nx {
                    let left = self.planes_x[ix];
                    let right = self.planes_x[ix + 1];
                    let d_l = cy.dot(left.truncate()) + left.w;
                    let d_r = cy.dot(right.truncate()) + right.w;
                    if d_l >= -cy_r && d_r <= cy_r {
                        bx = bx.min(ix);
                        ex = ex.max(ix + 1);
                    }
                }
                let row_base = iy * nx;
                for ix in bx..ex {
                    self.tile_masks[row_base + ix][word] |= bit;
                }
            }
        }
        self.pack_with_2d_dedup();
    }

    /// Hardware SIMD-accelerated 3-stage `Z -> Y -> X-span` analytical sphere-plane slicing
    /// (explicit `aarch64` NEON / `x86_64` AVX2 & SSE2 plane tests + contiguous mask writes).
    pub fn cull_tiles_simd(
        &mut self,
        camera: &CameraSliceInput,
        width: u32,
        height: u32,
        tile_shift: u32,
        sorted_volumes: &[ExtractedFogVolume],
    ) {
        self.prepare_frustum(camera.projection, width, height, tile_shift);
        let count = self.load_volumes(&camera.view, sorted_volumes);
        let nx = self.tiles_x as usize;
        let ny = self.tiles_y as usize;
        let near = camera.near.max(1e-4);
        let far = camera.far.max(near + 1.0);

        for idx in 0..count {
            let c = Vec3::new(self.view_x[idx], self.view_y[idx], self.view_z[idx]);
            let r = self.view_r[idx];
            if -c.z + r < near || -c.z - r > far {
                continue;
            }
            let r2 = r * r;
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);

            // Compute signed distances to all `ny + 1` horizontal tile planes in SIMD batches of 4.
            let mut y_dists = [0.0f32; 129];
            eval_plane_dots_simd(&self.planes_y, c, &mut y_dists[..=ny]);

            for iy in 0..ny {
                let d_top = y_dists[iy];
                let d_bot = y_dists[iy + 1];
                if d_top < -r || d_bot > r {
                    continue;
                }
                let (cy, cy_r2) = if d_top < 0.0 {
                    let n = self.planes_y[iy].truncate();
                    (c - n * d_top, r2 - d_top * d_top)
                } else if d_bot > 0.0 {
                    let n = self.planes_y[iy + 1].truncate();
                    (c - n * d_bot, r2 - d_bot * d_bot)
                } else {
                    (c, r2)
                };
                if cy_r2 <= 0.0 {
                    continue;
                }
                let cy_r = cy_r2.sqrt();

                let mut x_dists = [0.0f32; 129];
                eval_plane_dots_simd(&self.planes_x, cy, &mut x_dists[..=nx]);

                let (bx, ex) = find_convex_x_span_simd(&x_dists[..=nx], cy_r);
                if bx < ex {
                    let row = &mut self.tile_masks[iy * nx + bx..iy * nx + ex];
                    for mask in row {
                        mask[word] |= bit;
                    }
                }
            }
        }
        self.pack_with_2d_dedup();
    }

    /// Filament-style 2D horizontal RLE + vertical Y-neighbor (`i - tiles_x`) record deduplication.
    /// Packs `headers[0..total_tiles]` (`(word_offset << 16) | count`) + `u16` pairs into `packed_tiles`.
    pub fn pack_with_2d_dedup(&mut self) {
        let nx = self.tiles_x as usize;
        let total_tiles = (self.tiles_x as usize) * (self.tiles_y as usize);
        self.packed_tiles.clear();
        self.packed_tiles.resize(total_tiles.max(1), 0u32);
        self.dedup_hits = 0;

        let mut prev_mask = [0u64; 4];
        let mut prev_header = 0u32;

        for tile_idx in 0..total_tiles {
            let mask = self.tile_masks[tile_idx];
            if mask == [0u64; 4] {
                self.packed_tiles[tile_idx] = 0;
                prev_mask = mask;
                prev_header = 0;
                continue;
            }
            // Horizontal RLE reuse.
            if tile_idx > 0 && mask == prev_mask {
                self.packed_tiles[tile_idx] = prev_header;
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                continue;
            }
            // Vertical Y-neighbor reuse (Filament `records[i - froxelCountX]`).
            if tile_idx >= nx && mask == self.tile_masks[tile_idx - nx] {
                let header = self.packed_tiles[tile_idx - nx];
                self.packed_tiles[tile_idx] = header;
                prev_mask = mask;
                prev_header = header;
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                continue;
            }

            let word_offset = self.packed_tiles.len();
            if word_offset > u16::MAX as usize {
                self.packed_tiles[tile_idx] = 0;
                continue;
            }
            let mut count = 0u32;
            let mut half_buf = 0u32;
            let mut have_low = false;
            for (w_idx, &bits_raw) in mask.iter().enumerate() {
                let mut bits = bits_raw;
                while bits != 0 {
                    let tz = bits.trailing_zeros();
                    bits &= bits - 1;
                    let vol_idx = ((w_idx as u32) << 6) | tz;
                    if !have_low {
                        half_buf = vol_idx & 0xFFFF;
                        have_low = true;
                    } else {
                        half_buf |= (vol_idx & 0xFFFF) << 16;
                        self.packed_tiles.push(half_buf);
                        half_buf = 0;
                        have_low = false;
                    }
                    count += 1;
                }
            }
            if have_low {
                self.packed_tiles.push(half_buf);
            }
            let header = ((word_offset as u32) << 16) | (count & 0xFFFF);
            self.packed_tiles[tile_idx] = header;
            prev_mask = mask;
            prev_header = header;
        }
    }

    /// Unpack the active sorted volume indices for a tile `(tx, ty)` into `out`.
    pub fn decode_tile_indices(&self, tx: u32, ty: u32, out: &mut Vec<usize>) {
        out.clear();
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return;
        }
        let tile_idx = (ty * self.tiles_x + tx) as usize;
        let Some(&header) = self.packed_tiles.get(tile_idx) else {
            return;
        };
        let count = (header & 0xFFFF) as usize;
        let word_offset = (header >> 16) as usize;
        for k in 0..count {
            let Some(&word) = self.packed_tiles.get(word_offset + (k >> 1)) else {
                break;
            };
            let idx = if (k & 1) == 0 {
                (word & 0xFFFF) as usize
            } else {
                (word >> 16) as usize
            };
            out.push(idx);
        }
    }
}

/// Vectorized plane dot-product evaluator `out[k] = dot(planes[k].xyz, p) + planes[k].w`.
#[inline]
pub fn eval_plane_dots_simd(planes: &[Vec4], p: Vec3, out: &mut [f32]) {
    let n = planes.len().min(out.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` verified.
        unsafe {
            use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
            let vx = vdupq_n_f32(p.x);
            let vy = vdupq_n_f32(p.y);
            let vz = vdupq_n_f32(p.z);
            while i + 4 <= n {
                let p0 = *planes.get_unchecked(i);
                let p1 = *planes.get_unchecked(i + 1);
                let p2 = *planes.get_unchecked(i + 2);
                let p3 = *planes.get_unchecked(i + 3);
                let nx = [p0.x, p1.x, p2.x, p3.x];
                let ny = [p0.y, p1.y, p2.y, p3.y];
                let nz = [p0.z, p1.z, p2.z, p3.z];
                let nw = [p0.w, p1.w, p2.w, p3.w];
                let mut d = vfmaq_f32(vld1q_f32(nw.as_ptr()), vld1q_f32(nx.as_ptr()), vx);
                d = vfmaq_f32(d, vld1q_f32(ny.as_ptr()), vy);
                d = vfmaq_f32(d, vld1q_f32(nz.as_ptr()), vz);
                vst1q_f32(out.as_mut_ptr().add(i), d);
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= n` verified.
        unsafe {
            use core::arch::x86_64::{
                _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_storeu_ps,
            };
            let vx = _mm_set1_ps(p.x);
            let vy = _mm_set1_ps(p.y);
            let vz = _mm_set1_ps(p.z);
            while i + 4 <= n {
                let p0 = *planes.get_unchecked(i);
                let p1 = *planes.get_unchecked(i + 1);
                let p2 = *planes.get_unchecked(i + 2);
                let p3 = *planes.get_unchecked(i + 3);
                let nx = [p0.x, p1.x, p2.x, p3.x];
                let ny = [p0.y, p1.y, p2.y, p3.y];
                let nz = [p0.z, p1.z, p2.z, p3.z];
                let nw = [p0.w, p1.w, p2.w, p3.w];
                let d = _mm_add_ps(
                    _mm_add_ps(
                        _mm_mul_ps(_mm_loadu_ps(nx.as_ptr()), vx),
                        _mm_mul_ps(_mm_loadu_ps(ny.as_ptr()), vy),
                    ),
                    _mm_add_ps(
                        _mm_mul_ps(_mm_loadu_ps(nz.as_ptr()), vz),
                        _mm_loadu_ps(nw.as_ptr()),
                    ),
                );
                _mm_storeu_ps(out.as_mut_ptr().add(i), d);
                i += 4;
            }
        }
    }
    while i < n {
        let pl = planes[i];
        out[i] = pl.x * p.x + pl.y * p.y + pl.z * p.z + pl.w;
        i += 1;
    }
}

/// Find contiguous convex tile range `[bx, ex)` where `x_dists[ix] >= -r && x_dists[ix+1] <= r`.
#[inline]
pub fn find_convex_x_span_simd(x_dists: &[f32], r: f32) -> (usize, usize) {
    let nx = x_dists.len().saturating_sub(1);
    let mut bx = nx;
    let mut ex = 0usize;
    let neg_r = -r;
    let mut ix = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `ix + 4 <= nx` implies `ix + 5 <= x_dists.len()`.
        unsafe {
            use core::arch::aarch64::{
                vandq_u32, vcgeq_f32, vcleq_f32, vdupq_n_f32, vld1q_f32, vmaxvq_u32,
            };
            let v_neg = vdupq_n_f32(neg_r);
            let v_pos = vdupq_n_f32(r);
            while ix + 4 <= nx {
                let dl = vld1q_f32(x_dists.as_ptr().add(ix));
                let dr = vld1q_f32(x_dists.as_ptr().add(ix + 1));
                let mask = vandq_u32(vcgeq_f32(dl, v_neg), vcleq_f32(dr, v_pos));
                if vmaxvq_u32(mask) != 0 {
                    for lane in 0..4 {
                        if x_dists[ix + lane] >= neg_r && x_dists[ix + lane + 1] <= r {
                            bx = bx.min(ix + lane);
                            ex = ex.max(ix + lane + 1);
                        }
                    }
                }
                ix += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `ix + 4 <= nx`.
        unsafe {
            use core::arch::x86_64::{
                _mm_and_ps, _mm_cmpge_ps, _mm_cmple_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_set1_ps,
            };
            let v_neg = _mm_set1_ps(neg_r);
            let v_pos = _mm_set1_ps(r);
            while ix + 4 <= nx {
                let dl = _mm_loadu_ps(x_dists.as_ptr().add(ix));
                let dr = _mm_loadu_ps(x_dists.as_ptr().add(ix + 1));
                let bits =
                    _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(dl, v_neg), _mm_cmple_ps(dr, v_pos)))
                        as u32;
                if bits != 0 {
                    let first = bits.trailing_zeros() as usize;
                    let last = 31 - bits.leading_zeros() as usize;
                    bx = bx.min(ix + first);
                    ex = ex.max(ix + last + 1);
                }
                ix += 4;
            }
        }
    }
    while ix < nx {
        if x_dists[ix] >= neg_r && x_dists[ix + 1] <= r {
            bx = bx.min(ix);
            ex = ex.max(ix + 1);
        }
        ix += 1;
    }
    (bx, ex)
}

/// CPU SoA 3D Froxel Scattering & Integration Grid (SIMD parity for Implementation 5).
pub struct SoftwareFroxelGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub z_params: Vec4,
    pub scatter_r: Vec<f32>,
    pub scatter_g: Vec<f32>,
    pub scatter_b: Vec<f32>,
    pub extinction: Vec<f32>,
    pub integ_r: Vec<f32>,
    pub integ_g: Vec<f32>,
    pub integ_b: Vec<f32>,
    pub integ_t: Vec<f32>,
    /// Precomputed per-column `1 / |v_z|` corner-FOV path-length scale (`nx * ny`).
    pub col_inv_cos: Vec<f32>,
}

impl Default for SoftwareFroxelGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareFroxelGrid {
    pub fn new() -> Self {
        Self {
            nx: 0,
            ny: 0,
            nz: 0,
            z_params: Vec4::ZERO,
            scatter_r: Vec::with_capacity(0),
            scatter_g: Vec::with_capacity(0),
            scatter_b: Vec::with_capacity(0),
            extinction: Vec::with_capacity(0),
            integ_r: Vec::with_capacity(0),
            integ_g: Vec::with_capacity(0),
            integ_b: Vec::with_capacity(0),
            integ_t: Vec::with_capacity(0),
            col_inv_cos: Vec::with_capacity(0),
        }
    }

    pub fn resize(&mut self, nx: usize, ny: usize, nz: usize, z_params: Vec4) {
        self.nx = nx.max(1);
        self.ny = ny.max(1);
        self.nz = nz.max(1);
        self.z_params = z_params;
        let total = self.nx * self.ny * self.nz;
        let cols = self.nx * self.ny;
        for buf in [
            &mut self.scatter_r,
            &mut self.scatter_g,
            &mut self.scatter_b,
            &mut self.extinction,
            &mut self.integ_r,
            &mut self.integ_g,
            &mut self.integ_b,
            &mut self.integ_t,
        ] {
            buf.clear();
            buf.resize(total, 0.0);
        }
        self.col_inv_cos.clear();
        self.col_inv_cos.resize(cols, 1.0);
    }

    /// Populate SoA froxel scattering & extinction from global height fog + sun/sky lighting.
    pub fn scatter_from_settings(
        &mut self,
        camera: &CameraSliceInput,
        sun: &SunLight,
        fog: &FogSettings,
        cfg: &FroxelFogConfig,
        width: u32,
        height: u32,
    ) {
        let dims = cfg.grid_dims(width, height);
        self.resize(
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            cfg.z_params(),
        );
        let phase = PrecomputedPhase::from_model(fog.phase);
        let inv_proj = camera.projection.inverse();
        let inv_view = camera.view.inverse();
        let cols = self.nx * self.ny;

        // Precompute column world directions and `1 / |v_z|`.
        let mut dir_x = Vec::with_capacity(cols);
        let mut dir_y = Vec::with_capacity(cols);
        let mut dir_z = Vec::with_capacity(cols);
        for iy in 0..self.ny {
            let v_ndc = 1.0 - ((iy as f32 + 0.5) / self.ny as f32) * 2.0;
            for ix in 0..self.nx {
                let u_ndc = ((ix as f32 + 0.5) / self.nx as f32) * 2.0 - 1.0;
                let view_h = inv_proj * Vec4::new(u_ndc, v_ndc, 0.5, 1.0);
                let view_dir = (view_h.truncate() / view_h.w.max(1e-6)).normalize_or_zero();
                let inv_cos = (1.0 / (-view_dir.z).max(0.15)).min(3.5);
                let col_idx = iy * self.nx + ix;
                self.col_inv_cos[col_idx] = inv_cos;
                let wdir = inv_view.transform_vector3(view_dir).normalize_or_zero();
                dir_x.push(wdir.x);
                dir_y.push(wdir.y);
                dir_z.push(wdir.z);
            }
        }

        let sun_dir = sun.direction.normalize_or_zero();
        for iz in 0..self.nz {
            let z_mid = 0.5
                * (froxel_depth_from_slice(self.z_params, iz as f32)
                    + froxel_depth_from_slice(self.z_params, (iz + 1) as f32));
            let slice_base = iz * cols;
            let mut c = 0usize;
            while c + 4 <= cols {
                let mu = [
                    dir_x[c] * sun_dir.x + dir_y[c] * sun_dir.y + dir_z[c] * sun_dir.z,
                    dir_x[c + 1] * sun_dir.x + dir_y[c + 1] * sun_dir.y + dir_z[c + 1] * sun_dir.z,
                    dir_x[c + 2] * sun_dir.x + dir_y[c + 2] * sun_dir.y + dir_z[c + 2] * sun_dir.z,
                    dir_x[c + 3] * sun_dir.x + dir_y[c + 3] * sun_dir.y + dir_z[c + 3] * sun_dir.z,
                ];
                let ph = eval_phase_simd_x4(&phase, mu);
                let y = [
                    camera.eye.y + dir_y[c] * z_mid * self.col_inv_cos[c],
                    camera.eye.y + dir_y[c + 1] * z_mid * self.col_inv_cos[c + 1],
                    camera.eye.y + dir_y[c + 2] * z_mid * self.col_inv_cos[c + 2],
                    camera.eye.y + dir_y[c + 3] * z_mid * self.col_inv_cos[c + 3],
                ];
                let mut sigma_t = [0.0f32; 4];
                for layer in &fog.layers {
                    if layer.density <= 0.0 {
                        continue;
                    }
                    let b = layer.falloff.max(0.0);
                    let e = fast_exp_x4([
                        (-b * (y[0] - layer.height)).clamp(-85.0, 40.0),
                        (-b * (y[1] - layer.height)).clamp(-85.0, 40.0),
                        (-b * (y[2] - layer.height)).clamp(-85.0, 40.0),
                        (-b * (y[3] - layer.height)).clamp(-85.0, 40.0),
                    ]);
                    for lane in 0..4 {
                        sigma_t[lane] += (layer.density * e[lane]).max(0.0);
                    }
                }
                for lane in 0..4 {
                    let idx = slice_base + c + lane;
                    let st = sigma_t[lane];
                    let direct = sun.radiance * (fog.sun_inscatter_intensity * ph[lane]);
                    let hemi = fog.inscatter_color;
                    let s_rgb = (hemi + direct) * st;
                    self.scatter_r[idx] = s_rgb.x;
                    self.scatter_g[idx] = s_rgb.y;
                    self.scatter_b[idx] = s_rgb.z;
                    self.extinction[idx] = st;
                }
                c += 4;
            }
            while c < cols {
                let mu = dir_x[c] * sun_dir.x + dir_y[c] * sun_dir.y + dir_z[c] * sun_dir.z;
                let ph = phase.evaluate_scalar(mu);
                let y = camera.eye.y + dir_y[c] * z_mid * self.col_inv_cos[c];
                let mut st = 0.0f32;
                for layer in &fog.layers {
                    if layer.density > 0.0 {
                        st += layer.density
                            * (-layer.falloff.max(0.0) * (y - layer.height))
                                .clamp(-85.0, 40.0)
                                .exp();
                    }
                }
                let idx = slice_base + c;
                let s_rgb =
                    (fog.inscatter_color + sun.radiance * (fog.sun_inscatter_intensity * ph)) * st;
                self.scatter_r[idx] = s_rgb.x;
                self.scatter_g[idx] = s_rgb.y;
                self.scatter_b[idx] = s_rgb.z;
                self.extinction[idx] = st;
                c += 1;
            }
        }
    }

    /// SIMD 4-column front-to-back Hillaire `phi1(-u)` energy-conserving slice integration.
    pub fn integrate_simd(&mut self) {
        let cols = self.nx * self.ny;
        let mut z_edges = Vec::with_capacity(self.nz + 1);
        for iz in 0..=self.nz {
            z_edges.push(froxel_depth_from_slice(self.z_params, iz as f32));
        }

        let mut c = 0usize;
        while c + 4 <= cols {
            let mut acc_r = [0.0f32; 4];
            let mut acc_g = [0.0f32; 4];
            let mut acc_b = [0.0f32; 4];
            let mut acc_t = [1.0f32; 4];
            let inv_cos = [
                self.col_inv_cos[c],
                self.col_inv_cos[c + 1],
                self.col_inv_cos[c + 2],
                self.col_inv_cos[c + 3],
            ];
            for iz in 0..self.nz {
                let dz = (z_edges[iz + 1] - z_edges[iz]).max(1e-5);
                let base = iz * cols + c;
                let ds = [
                    dz * inv_cos[0],
                    dz * inv_cos[1],
                    dz * inv_cos[2],
                    dz * inv_cos[3],
                ];
                let st = [
                    self.extinction[base],
                    self.extinction[base + 1],
                    self.extinction[base + 2],
                    self.extinction[base + 3],
                ];
                let u = [st[0] * ds[0], st[1] * ds[1], st[2] * ds[2], st[3] * ds[3]];
                let p1 = phi1_neg_x4(u);
                let t_slice = fast_exp_x4([-u[0], -u[1], -u[2], -u[3]]);
                for lane in 0..4 {
                    let idx = base + lane;
                    let step_w = acc_t[lane] * ds[lane] * p1[lane];
                    acc_r[lane] += self.scatter_r[idx] * step_w;
                    acc_g[lane] += self.scatter_g[idx] * step_w;
                    acc_b[lane] += self.scatter_b[idx] * step_w;
                    acc_t[lane] *= t_slice[lane];
                    self.integ_r[idx] = acc_r[lane];
                    self.integ_g[idx] = acc_g[lane];
                    self.integ_b[idx] = acc_b[lane];
                    self.integ_t[idx] = acc_t[lane];
                }
            }
            c += 4;
        }
        while c < cols {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_t = 1.0f32;
            let inv_cos = self.col_inv_cos[c];
            for iz in 0..self.nz {
                let ds = (z_edges[iz + 1] - z_edges[iz]).max(1e-5) * inv_cos;
                let idx = iz * cols + c;
                let st = self.extinction[idx];
                let u = st * ds;
                let step_w = acc_t * ds * crate::volumetric::phi1_neg_scalar(u);
                acc_r += self.scatter_r[idx] * step_w;
                acc_g += self.scatter_g[idx] * step_w;
                acc_b += self.scatter_b[idx] * step_w;
                acc_t *= (-u).exp();
                self.integ_r[idx] = acc_r;
                self.integ_g[idx] = acc_g;
                self.integ_b[idx] = acc_b;
                self.integ_t[idx] = acc_t;
            }
            c += 1;
        }
    }

    /// Scalar reference integration for parity and SIMD speedup measurement.
    pub fn integrate_scalar(&mut self) {
        let cols = self.nx * self.ny;
        let mut z_edges = Vec::with_capacity(self.nz + 1);
        for iz in 0..=self.nz {
            z_edges.push(froxel_depth_from_slice(self.z_params, iz as f32));
        }
        for c in 0..cols {
            let mut acc_r = 0.0f32;
            let mut acc_g = 0.0f32;
            let mut acc_b = 0.0f32;
            let mut acc_t = 1.0f32;
            let inv_cos = self.col_inv_cos[c];
            for iz in 0..self.nz {
                let ds = (z_edges[iz + 1] - z_edges[iz]).max(1e-5) * inv_cos;
                let idx = iz * cols + c;
                let st = self.extinction[idx];
                let u = st * ds;
                let step_w = acc_t * ds * crate::volumetric::phi1_neg_scalar(u);
                acc_r += self.scatter_r[idx] * step_w;
                acc_g += self.scatter_g[idx] * step_w;
                acc_b += self.scatter_b[idx] * step_w;
                acc_t *= (-u).exp();
                self.integ_r[idx] = acc_r;
                self.integ_g[idx] = acc_g;
                self.integ_b[idx] = acc_b;
                self.integ_t[idx] = acc_t;
            }
        }
    }

    /// Trilinear sample of integrated `(inscatter_rgb, transmittance)` at screen UV + linear view depth.
    #[inline]
    pub fn sample_trilinear(&self, uv_x: f32, uv_y: f32, view_depth: f32) -> (Vec3, f32) {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return (Vec3::ZERO, 1.0);
        }
        let fx = (uv_x.clamp(0.0, 1.0) * self.nx as f32 - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let fy = (uv_y.clamp(0.0, 1.0) * self.ny as f32 - 0.5).clamp(0.0, (self.ny - 1) as f32);
        let fz = (froxel_slice_from_depth(self.z_params, view_depth) - 0.5)
            .clamp(0.0, (self.nz - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(self.nx - 1);
        let y1 = (y0 + 1).min(self.ny - 1);
        let z1 = (z0 + 1).min(self.nz - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let cols = self.nx * self.ny;
        let fetch = |x: usize, y: usize, z: usize| -> Vec4 {
            let idx = z * cols + y * self.nx + x;
            Vec4::new(
                self.integ_r[idx],
                self.integ_g[idx],
                self.integ_b[idx],
                self.integ_t[idx],
            )
        };
        let c00 = fetch(x0, y0, z0).lerp(fetch(x1, y0, z0), tx);
        let c10 = fetch(x0, y1, z0).lerp(fetch(x1, y1, z0), tx);
        let c01 = fetch(x0, y0, z1).lerp(fetch(x1, y0, z1), tx);
        let c11 = fetch(x0, y1, z1).lerp(fetch(x1, y1, z1), tx);
        let v = c00.lerp(c10, ty).lerp(c01.lerp(c11, ty), tz);
        (v.truncate(), v.w.clamp(0.0, 1.0))
    }
}
