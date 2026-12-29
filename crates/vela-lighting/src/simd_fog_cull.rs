//! Three-stage `Z -> Y -> X-span` SIMD local fog volume tile culler with 2D
//! RLE + Y-neighbor record deduplication, plus SIMD CPU 3D Froxel Scattering Grid (`SoftwareFroxelGrid`).

use crate::{
    CameraSliceInput, SunLight,
    simd_fog::{SoftwareFogLighting, phi1_and_exp_neg_x4},
    volumetric::{
        FogSettings, FroxelFogConfig, LocalFogVolume, froxel_depth_from_slice,
        froxel_slice_from_depth, lfv_sort_key, volume_inverse,
    },
};
use glam::{Affine3A, Mat4, Vec3, Vec4};

/// Maximum active sorted Local Fog Volumes tracked per frame (`4 * 64 = 256` bitset bits).
pub const MAX_LOCAL_FOG_VOLUMES: usize = 256;
/// Low bits of a tile header, for the number of volumes. The offset of the list in words takes
/// the other 23. `forward_lit.glsl` and `froxel_scatter.glsl` read the same layout.
pub const TILE_COUNT_BITS: u32 = 9;
/// The farthest word where a list can start.
pub const MAX_TILE_OFFSET: usize = (1 << (32 - TILE_COUNT_BITS)) - 1;
const _: () = assert!(MAX_LOCAL_FOG_VOLUMES < 1 << TILE_COUNT_BITS);

/// Extracted Local Fog Volume entry ready for SIMD tile culling and GPU packing.
#[derive(Clone, Copy, Debug)]
pub struct ExtractedFogVolume {
    pub volume: LocalFogVolume,
    pub world: Affine3A,
    pub inv_world: Affine3A,
    pub center_world: Vec3,
    pub bounding_radius: f32,
    /// Maximum axis length for culling/legacy callers; not an optical path scale.
    pub uniform_scale: f32,
    pub sort_key: u64,
}

impl ExtractedFogVolume {
    pub fn from_transform(volume: LocalFogVolume, world: Affine3A, eye: Vec3, index: u16) -> Self {
        let volume = volume.bounded();
        let Some(inv_world) = volume_inverse(world) else {
            // Keep the packed data finite and optically empty even when used without culling.
            return Self {
                volume: LocalFogVolume {
                    radial_density: 0.0,
                    height_density: 0.0,
                    ..volume
                },
                world,
                inv_world: Affine3A::IDENTITY,
                center_world: Vec3::ZERO,
                bounding_radius: 0.0,
                uniform_scale: 0.0,
                sort_key: lfv_sort_key(volume.priority, 0.0, index),
            };
        };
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
            inv_world,
            center_world,
            bounding_radius,
            uniform_scale,
            sort_key: lfv_sort_key(volume.priority, dist, index),
        }
    }
}

/// Preallocated SIMD local fog volume culler (`Z/frustum -> Y -> X-span`).
///
/// Packs all tile headers `(offset << 9) | count` followed by packed `u16` volume indices
/// into a single `packed_tiles: Vec<u32>` storage buffer with horizontal RLE and vertical
/// Y-neighbor (`tile - tiles_x`) record deduplication.
#[derive(Default)]
pub struct FogVolumeTileCuller {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub tile_shift: u32,
    /// Precomputed inward vertical tile boundary planes in view space (`N_x + 1`).
    pub planes_x: Vec<Vec4>,
    /// Precomputed inward horizontal tile boundary planes in view space (`N_y + 1`).
    pub planes_y: Vec<Vec4>,
    /// Reused X and Y signed distances, one float per tile boundary.
    pub plane_distances: Vec<f32>,
    /// Preallocated SoA view-space bounding spheres for sorted volumes (`<= 256`).
    pub view_x: Vec<f32>,
    pub view_y: Vec<f32>,
    pub view_z: Vec<f32>,
    pub view_r: Vec<f32>,
    /// Per-tile 256-bit visibility masks (`[u64; 4]`) reused across frames.
    pub tile_masks: Vec<[u64; 4]>,
    /// Single compact GPU buffer: `packed_tiles[0..tiles_x*tiles_y]` = `(offset << 9) | count`,
    /// followed by packed `u16` indices (two per `u32`).
    pub packed_tiles: Vec<u32>,
    pub dedup_hits: u32,
    /// Lists beyond [`MAX_TILE_OFFSET`], replaced by one of all volumes in view: the picture is
    /// the same, the tiles cost more. Always zero up to 8K with tiles of 32 px.
    pub shared_lists: u32,
}

impl FogVolumeTileCuller {
    pub fn new() -> Self {
        Self {
            tiles_x: 0,
            tiles_y: 0,
            tile_shift: 5,
            planes_x: Vec::with_capacity(129),
            planes_y: Vec::with_capacity(129),
            plane_distances: Vec::with_capacity(258),
            view_x: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_y: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_z: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            view_r: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            tile_masks: Vec::with_capacity(4096),
            packed_tiles: Vec::with_capacity(8192),
            dedup_hits: 0,
            shared_lists: 0,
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

    /// Whether the bounding sphere of `volume` reaches into the view given to
    /// [`Self::prepare_frustum`].
    pub fn in_view(&self, camera: &CameraSliceInput, volume: &ExtractedFogVolume) -> bool {
        let c = camera.view.transform_point3(volume.center_world);
        let r = volume.bounding_radius;
        let near = camera.near.max(1e-4);
        let far = camera.far.max(near + 1.0);
        // The planes point right and down: the first of each bounds from below, the last from above.
        let [x, y] = [&self.planes_x, &self.planes_y].map(|planes| {
            let side = |p: &Vec4| c.dot(p.truncate()) + p.w;
            planes.first().is_none_or(|p| side(p) >= -r)
                && planes.last().is_none_or(|p| side(p) <= r)
        });
        x && y && -c.z + r >= near && -c.z - r <= far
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

    /// Scalar sphere-plane slicing in three stages: `Z -> Y -> X-span`.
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
        self.plane_distances.resize(nx + ny + 2, 0.0);
        let (x_dists, y_dists) = self.plane_distances.split_at_mut(nx + 1);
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

            eval_plane_dots_simd(&self.planes_y, c, y_dists);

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

                eval_plane_dots_simd(&self.planes_x, cy, x_dists);
                let (bx, ex) = find_convex_x_span_simd(x_dists, cy_r);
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

    /// Deduplicate tile records across horizontal runs and adjacent rows.
    /// Packs `headers[0..total_tiles]` (`(word_offset << 9) | count`) + `u16` pairs into `packed_tiles`.
    pub fn pack_with_2d_dedup(&mut self) {
        let nx = self.tiles_x as usize;
        let total_tiles = (self.tiles_x as usize) * (self.tiles_y as usize);
        self.packed_tiles.clear();
        self.packed_tiles.resize(total_tiles.max(1), 0u32);
        self.dedup_hits = 0;
        self.shared_lists = 0;

        let mut prev_mask = &[0u64; 4];
        let mut prev_header = 0u32;
        let mut shared_header = 0u32;

        for (tile_idx, mask) in self.tile_masks[..total_tiles].iter().enumerate() {
            if *mask == [0u64; 4] {
                // Empty headers are already zero.
                prev_mask = mask;
                continue;
            }
            // Horizontal RLE reuse.
            if mask == prev_mask {
                self.packed_tiles[tile_idx] = prev_header;
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                continue;
            }
            // Reuse the tile directly above when its mask matches.
            if tile_idx >= nx && *mask == self.tile_masks[tile_idx - nx] {
                let header = self.packed_tiles[tile_idx - nx];
                self.packed_tiles[tile_idx] = header;
                prev_mask = mask;
                prev_header = header;
                self.dedup_hits = self.dedup_hits.saturating_add(1);
                continue;
            }

            let word_offset = self.packed_tiles.len();
            let mut list = *mask;
            // Keep room for one more full list before the offsets run out.
            if word_offset + MAX_LOCAL_FOG_VOLUMES / 2 > MAX_TILE_OFFSET {
                self.shared_lists += 1;
                if shared_header != 0 {
                    self.packed_tiles[tile_idx] = shared_header;
                    prev_mask = mask;
                    prev_header = shared_header;
                    continue;
                }
                for tile in &self.tile_masks {
                    list = std::array::from_fn(|i| list[i] | tile[i]);
                }
            }
            let mut count = 0u32;
            let mut half_buf = 0u32;
            let mut have_low = false;
            for (w_idx, &bits_raw) in list.iter().enumerate() {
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
            let header = ((word_offset as u32) << TILE_COUNT_BITS) | count;
            self.packed_tiles[tile_idx] = header;
            if self.shared_lists > 0 {
                shared_header = header;
            }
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
        let count = (header & ((1 << TILE_COUNT_BITS) - 1)) as usize;
        let word_offset = (header >> TILE_COUNT_BITS) as usize;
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
/// Match the scalar sum order, including on planes with a nonzero offset.
#[inline]
pub fn eval_plane_dots_simd(planes: &[Vec4], p: Vec3, out: &mut [f32]) {
    let n = planes.len().min(out.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` verified.
        unsafe {
            use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld4q_f32, vmulq_f32, vst1q_f32};
            let vx = vdupq_n_f32(p.x);
            let vy = vdupq_n_f32(p.y);
            let vz = vdupq_n_f32(p.z);
            let ptr = planes.as_ptr().cast::<f32>();
            while i + 4 <= n {
                let pl = vld4q_f32(ptr.add(i * 4));
                let xy = vaddq_f32(vmulq_f32(pl.0, vx), vmulq_f32(pl.1, vy));
                let d = vaddq_f32(vaddq_f32(xy, vmulq_f32(pl.2, vz)), pl.3);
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
                let xy = _mm_add_ps(
                    _mm_mul_ps(_mm_loadu_ps(nx.as_ptr()), vx),
                    _mm_mul_ps(_mm_loadu_ps(ny.as_ptr()), vy),
                );
                let xyz = _mm_add_ps(xy, _mm_mul_ps(_mm_loadu_ps(nz.as_ptr()), vz));
                let d = _mm_add_ps(xyz, _mm_loadu_ps(nw.as_ptr()));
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

/// Accumulate eight adjacent plane tests per byte and scan once per 64 tiles.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn convex_x_span_avx2(x: &[f32], r: f32) -> (usize, usize) {
    use core::arch::x86_64::*;
    let nx = x.len().saturating_sub(1);
    let (mut first, mut end) = (nx, 0);
    for (word, left) in x[..nx].chunks(64).enumerate() {
        let base = word * 64;
        let mut hits = 0u64;
        let (blocks, tail) = left.as_chunks::<8>();
        for (k, block) in blocks.iter().enumerate() {
            // SAFETY: every left plane has a right neighbour in x, even
            // the last lane of the last block. Both loads are unaligned.
            let (lo, hi) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr()),
                    _mm256_loadu_ps(x.as_ptr().add(base + k * 8 + 1)),
                )
            };
            let a = _mm256_cmp_ps::<_CMP_GE_OQ>(lo, _mm256_set1_ps(-r));
            let b = _mm256_cmp_ps::<_CMP_LE_OQ>(hi, _mm256_set1_ps(r));
            hits |= (_mm256_movemask_ps(_mm256_and_ps(a, b)) as u64) << (k * 8);
        }
        for (k, &lo) in tail.iter().enumerate() {
            let i = blocks.len() * 8 + k;
            hits |= u64::from(lo >= -r && x[base + i + 1] <= r) << i;
        }
        if hits != 0 {
            first = first.min(base + hits.trailing_zeros() as usize);
            end = base + (64 - hits.leading_zeros() as usize);
        }
    }
    (first, end)
}

/// Find contiguous convex tile range `[bx, ex)` where `x_dists[ix] >= -r && x_dists[ix+1] <= r`.
#[inline]
pub fn find_convex_x_span_simd(x_dists: &[f32], r: f32) -> (usize, usize) {
    let nx = x_dists.len().saturating_sub(1);
    #[cfg(target_arch = "x86_64")]
    if nx >= 16 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above.
        return unsafe { convex_x_span_avx2(x_dists, r) };
    }
    let mut bx = nx;
    let mut ex = 0usize;
    let neg_r = -r;
    let mut ix = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `ix + 4 <= nx` implies `ix + 5 <= x_dists.len()`.
        unsafe {
            use core::arch::aarch64::{
                vaddvq_u32, vandq_u32, vcgeq_f32, vcleq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32,
            };
            let v_neg = vdupq_n_f32(neg_r);
            let v_pos = vdupq_n_f32(r);
            let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let xp = x_dists.as_ptr();
            while ix + 4 <= nx {
                let dl = vld1q_f32(xp.add(ix));
                let dr = vld1q_f32(xp.add(ix + 1));
                let mask = vandq_u32(vcgeq_f32(dl, v_neg), vcleq_f32(dr, v_pos));
                let bits = vaddvq_u32(vandq_u32(mask, weights));
                if bits != 0 {
                    bx = bx.min(ix + bits.trailing_zeros() as usize);
                    ex = ex.max(ix + (32 - bits.leading_zeros() as usize));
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

/// Integrate complete eight-column packets in a contiguous depth plane.
/// The first plane has no previous sums. The caller finishes the tail.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub fn integrate_plane_avx2(
    dz: f32,
    inv_cos: &[f32],
    prev: [&[f32]; 4],
    src: [&[f32]; 4],
    dst: [&mut [f32]; 4],
) -> usize {
    use crate::simd_fog::x86::phi1_and_exp_neg_avx2;
    use core::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let first = prev.iter().all(|v| v.is_empty());
    let prev = prev.map(|v| v.as_chunks::<8>().0);
    let src = src.map(|v| v.as_chunks::<8>().0);
    let [r, g, b, t] = dst.map(|v| v.as_chunks_mut::<8>().0);
    let (scales, _) = inv_cos.as_chunks::<8>();
    let mut packets = scales.len();
    for s in src {
        packets = packets.min(s.len());
    }
    for d in [r.len(), g.len(), b.len(), t.len()] {
        packets = packets.min(d);
    }
    if !first {
        for p in prev {
            packets = packets.min(p.len());
        }
    }
    // SAFETY: all loads and stores operate on checked eight-float chunks,
    // without alignment assumptions. The whole loop enables AVX2 and FMA.
    unsafe {
        let load = |chunk: &[f32; 8]| _mm256_loadu_ps(chunk.as_ptr());
        let zero = _mm256_setzero_ps();
        for (i, scale) in scales[..packets].iter().enumerate() {
            let [ar, ag, ab, at] = if first {
                [zero, zero, zero, _mm256_set1_ps(1.)]
            } else {
                prev.map(|v| load(&v[i]))
            };
            let [sr, sg, sb, st] = src.map(|v| load(&v[i]));
            let ds = _mm256_mul_ps(load(scale), _mm256_set1_ps(dz));
            let (p1, fade) = phi1_and_exp_neg_avx2(_mm256_mul_ps(st, ds));
            let w = _mm256_mul_ps(_mm256_mul_ps(at, ds), p1);
            _mm256_storeu_ps(r[i].as_mut_ptr(), _mm256_fmadd_ps(sr, w, ar));
            _mm256_storeu_ps(g[i].as_mut_ptr(), _mm256_fmadd_ps(sg, w, ag));
            _mm256_storeu_ps(b[i].as_mut_ptr(), _mm256_fmadd_ps(sb, w, ab));
            _mm256_storeu_ps(t[i].as_mut_ptr(), _mm256_mul_ps(at, fade));
        }
    }
    packets * 8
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
        let lighting = SoftwareFogLighting::new(sun, fog);
        self.scatter_lit(camera, &lighting, cfg, width, height);
    }

    /// Front-to-back Hillaire `phi1(-u)` integration, eight or four columns at a time.
    pub fn integrate_simd(&mut self) {
        let cols = self.nx * self.ny;
        #[cfg(target_arch = "x86_64")]
        let wide = cols >= 8
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma");
        // Traverse contiguous Z planes instead of striding through eight
        // buffers per ray. The previous plane already holds the running sums.
        let mut depth = froxel_depth_from_slice(self.z_params, 0.);
        for iz in 0..self.nz {
            let next = froxel_depth_from_slice(self.z_params, (iz + 1) as f32);
            let dz = (next - depth).max(1e-5);
            depth = next;
            let base = iz * cols;
            let end = base + cols;
            let (pr, r) = self.integ_r[..end].split_at_mut(base);
            let (pg, g) = self.integ_g[..end].split_at_mut(base);
            let (pb, b) = self.integ_b[..end].split_at_mut(base);
            let (pt, t) = self.integ_t[..end].split_at_mut(base);
            let prev = [pr, pg, pb, pt].map(|v| &v[base.saturating_sub(cols)..]);
            let src = [
                &self.scatter_r[base..end],
                &self.scatter_g[base..end],
                &self.scatter_b[base..end],
                &self.extinction[base..end],
            ];
            let mut c = 0;
            #[cfg(target_arch = "x86_64")]
            if wide {
                // SAFETY: both features were detected before the depth loop.
                c = unsafe {
                    integrate_plane_avx2(dz, &self.col_inv_cos[..cols], prev, src, [r, g, b, t])
                };
            }
            while c + 4 <= cols {
                let [ar, ag, ab, at] = if iz == 0 {
                    [Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ONE]
                } else {
                    prev.map(|v| Vec4::from_slice(&v[c..]))
                };
                let [sr, sg, sb, st] = src.map(|v| Vec4::from_slice(&v[c..]));
                let ds = Vec4::from_slice(&self.col_inv_cos[c..]) * dz;
                let u = st * ds;
                let (p1, exp_neg) = phi1_and_exp_neg_x4(u.to_array());
                let w = at * ds * Vec4::from_array(p1);
                (ar + sr * w).write_to_slice(&mut r[c..]);
                (ag + sg * w).write_to_slice(&mut g[c..]);
                (ab + sb * w).write_to_slice(&mut b[c..]);
                (at * Vec4::from_array(exp_neg)).write_to_slice(&mut t[c..]);
                c += 4;
            }
            for col in c..cols {
                let [ar, ag, ab, at] = if iz == 0 {
                    [0., 0., 0., 1.]
                } else {
                    prev.map(|v| v[col])
                };
                let ds = dz * self.col_inv_cos[col];
                let u = src[3][col] * ds;
                let w = at * ds * crate::volumetric::phi1_neg_scalar(u);
                r[col] = ar + src[0][col] * w;
                g[col] = ag + src[1][col] * w;
                b[col] = ab + src[2][col] * w;
                t[col] = at * (-u).exp();
            }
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

    /// Optional four-tap tent filter matching the GPU's `tricubic_upsample` option.
    pub fn sample_filtered(&self, x: f32, y: f32, depth: f32, tent: bool) -> (Vec3, f32) {
        if !tent || self.nx == 0 || self.ny == 0 {
            return self.sample_trilinear(x, y, depth);
        }
        let dx = 0.5 / self.nx as f32;
        let dy = 0.5 / self.ny as f32;
        let mut sum = Vec4::ZERO;
        for u in [x - dx, x + dx] {
            for v in [y - dy, y + dy] {
                let (l, t) = self.sample_trilinear(u, v, depth);
                sum += l.extend(t);
            }
        }
        (sum.truncate() * 0.25, sum.w * 0.25)
    }

    /// Trilinear sample of integrated `(inscatter_rgb, transmittance)` at screen UV + linear view depth.
    #[inline]
    pub fn sample_trilinear(&self, uv_x: f32, uv_y: f32, view_depth: f32) -> (Vec3, f32) {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return (Vec3::ZERO, 1.0);
        }
        let fx = (uv_x.clamp(0.0, 1.0) * self.nx as f32 - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let fy = (uv_y.clamp(0.0, 1.0) * self.ny as f32 - 0.5).clamp(0.0, (self.ny - 1) as f32);
        // Texel z stores the integral through edge z+1. Edge zero is a virtual
        // transparent texel, not the already integrated first cell.
        let slice = froxel_slice_from_depth(self.z_params, view_depth);
        let fz = (slice - 1.0).clamp(0.0, (self.nz - 1) as f32);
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
        let v = Vec4::W.lerp(v, slice.min(1.0));
        (v.truncate(), v.w.clamp(0.0, 1.0))
    }
}
