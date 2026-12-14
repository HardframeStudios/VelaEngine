//! Parallel 16×16 analytical sphere rasterization using compact per-shard CSR tile bins,
//! a single scoped worker team with phase synchronization, deterministic PCG32 sub-pixel
//! coverage, and dynamic 4-tile raster work-stealing with zero pixel atomics.
#[path = "software_cloud_simd.rs"]
pub mod simd_tile;
pub use simd_tile::{ray_sphere_ortho_x4, ray_sphere_perspective_x4, shade_cloud};

use crate::{
    cloud::{
        Orbital, Sphere, eval_orbital_glow, lod_counts, perspective_axis_bounds, subpixel_hash,
    },
    software::{Canvas, ShadowMap, srgb},
    view::{Light, RenderList},
};
use glam::{Mat3A, Vec3};
use std::{
    ops::Range,
    sync::{
        Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

/// Per-canvas, high-water scratch. Reset to `Default` to release retained memory.
#[derive(Default)]
pub struct CloudScratch {
    /// Upper bound for scoped workers including the caller. Zero selects available CPUs.
    pub threads: usize,
    pub spans: Vec<CloudSpan>,
    pub shards: Vec<ProjectionShard>,
}

impl CloudScratch {
    pub fn workers(&self) -> usize {
        let available = thread::available_parallelism().map_or(1, |n| n.get());
        if self.threads == 0 {
            available
        } else {
            self.threads.min(available)
        }
    }

    /// Heap capacity retained for reuse across frames, excluding allocator overhead.
    pub fn retained_bytes(&self) -> usize {
        self.spans.capacity() * size_of::<CloudSpan>()
            + self.shards.capacity() * size_of::<ProjectionShard>()
            + self
                .shards
                .iter()
                .map(ProjectionShard::retained_bytes)
                .sum::<usize>()
    }
}

/// Contiguous LOD range with a common transform and radius multiplier.
pub struct CloudSpan {
    pub batch: u32,
    pub instance: u32,
    pub range: Range<u32>,
    pub boost: f32,
}

/// Compact CSR tile bins for one projection shard (4 flat arrays instead of per-tile `Vec`s).
#[derive(Default)]
pub struct ProjectionShard {
    pub spheres: Vec<ProjectedSphere>,
    pub pairs: Vec<(u32, u32)>,
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
    pub has_orbitals: bool,
}

impl ProjectionShard {
    pub fn retained_bytes(&self) -> usize {
        self.spheres.capacity() * size_of::<ProjectedSphere>()
            + self.pairs.capacity() * size_of::<(u32, u32)>()
            + self.offsets.capacity() * size_of::<u32>()
            + self.indices.capacity() * size_of::<u32>()
    }

    #[inline]
    pub fn tile_indices(&self, tid: usize) -> &[u32] {
        let start = self.offsets[tid] as usize;
        let end = self.offsets[tid + 1] as usize;
        &self.indices[start..end]
    }
}

/// Appearance stays in the shared template until a pixel wins the depth test.
#[derive(Clone, Copy)]
pub struct ProjectedSphere {
    pub c_view: Vec3,
    pub radius: f32,
    pub front_rev_z: f32,
    pub batch: u32,
    pub sphere_index: u32,
    /// Half-open screen-space pixel bounds `[x0, x1) x [y0, y1)`.
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    /// True when accepted by stochastic sub-pixel coverage (`diam_px <= 1.0`).
    pub subpixel: bool,
}

impl ProjectedSphere {
    pub fn source<'a>(&self, list: &'a RenderList) -> &'a Sphere {
        &list.cloud_batches[self.batch as usize].cloud.spheres()[self.sphere_index as usize]
    }
}

pub struct TileContext<'a> {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub fx: f32,
    pub fy: f32,
    pub proj_z: f32,
    pub proj_w: f32,
    pub near: f32,
    pub far: f32,
    pub ortho: bool,
    pub eye: Vec3,
    pub parallel: Option<Vec3>,
    pub inv_view: glam::Affine3A,
    pub inv_view_rot: Mat3A,
    pub light: Light,
    pub shadow: Option<&'a ShadowMap>,
    pub time_seconds: f32,
    pub list: &'a RenderList,
}

impl TileContext<'_> {
    /// Resolve LOD once per instance.
    pub fn schedule(&self, spans: &mut Vec<CloudSpan>) -> usize {
        spans.clear();
        spans.reserve(self.list.cloud_instances.len() * 2);
        let mut scheduled = 0;
        for (batch, b) in self.list.cloud_batches().iter().enumerate() {
            let data = &b.cloud.data;
            let total = data.spheres.len() as u32;
            let pin_end = data.pinned_prefix.min(total);
            for instance in b.instances.clone() {
                let inst = self.list.cloud_instances[instance as usize];
                let center = self
                    .list
                    .view
                    .transform_point3(inst.transform_point(data.bounds.center));
                let cz = -center.z;
                let r = data.radius * inst.abs_scale();
                if cz + r <= self.near || cz - r >= self.far {
                    continue;
                }
                let mut diam = r * self.fy * self.height as f32;
                if !self.ortho {
                    diam /= cz.max(self.near);
                }
                let (pins, shell, boost) = lod_counts(total, pin_end, data.lod_density, diam);
                for (range, boost) in [(0..pins, 1.0), (pin_end..pin_end + shell, boost)] {
                    scheduled += range.len();
                    if !range.is_empty() {
                        spans.push(CloudSpan {
                            batch: batch as u32,
                            instance,
                            range,
                            boost,
                        });
                    }
                }
            }
        }
        scheduled
    }
}

impl ProjectionShard {
    pub fn project(
        &mut self,
        ctx: &TileContext<'_>,
        spans: &[CloudSpan],
        mut skip: usize,
        count: usize,
    ) {
        self.has_orbitals = false;
        self.spheres.clear();
        self.pairs.clear();
        let num_tiles = (ctx.tiles_x * ctx.tiles_y) as usize;
        self.offsets.resize(num_tiles + 1, 0);
        self.offsets.fill(0);

        let mut left = count;
        let wf = ctx.width as f32;
        let hf = ctx.height as f32;
        let (fx, fy, near) = (ctx.fx, ctx.fy, ctx.near);
        let guard = 8.0 * f32::EPSILON * wf.max(hf);

        for span in spans {
            if skip >= span.range.len() {
                skip -= span.range.len();
                continue;
            }
            let start = span.range.start + skip as u32;
            let n = left.min((span.range.end - start) as usize);
            let inst = ctx.list.cloud_instances[span.instance as usize];
            let abs_scale = inst.abs_scale();
            let src = ctx.list.cloud_batches[span.batch as usize].cloud.spheres();
            for sphere_index in start..start + n as u32 {
                let mut s = src[sphere_index as usize];
                let w_center = inst.transform_point(s.center_vec());
                s.radius = s.radius * abs_scale * span.boost;
                let r_core = s.core_radius();
                let r_outer = s.outer_radius();
                let c_view = ctx.list.view.transform_point3(w_center);
                let cz = -c_view.z;
                if r_outer <= 0.0 || cz + r_outer <= near || cz - r_outer >= ctx.far {
                    continue;
                }
                let (bx_lo, bx_hi, by_lo, by_hi) = if ctx.ortho {
                    (
                        (c_view.x - r_outer) * fx,
                        (c_view.x + r_outer) * fx,
                        (c_view.y - r_outer) * fy,
                        (c_view.y + r_outer) * fy,
                    )
                } else if cz > 2.0 * r_outer && cz - r_outer > near {
                    let z2 = cz * cz - r_outer * r_outer;
                    let inv = z2.recip();
                    let bounds = |axis: f32, focal: f32| {
                        let scale = inv * focal;
                        let mid = axis * cz;
                        let half = r_outer * (axis * axis + z2).sqrt();
                        ((mid - half) * scale, (mid + half) * scale)
                    };
                    let (x0, x1) = bounds(c_view.x, fx);
                    let (y0, y1) = bounds(c_view.y, fy);
                    (x0, x1, y0, y1)
                } else {
                    let bx = perspective_axis_bounds(c_view.x, cz, r_outer, near) * fx;
                    let by = perspective_axis_bounds(c_view.y, cz, r_outer, near) * fy;
                    (bx.x, bx.y, by.x, by.y)
                };
                let px0 = (bx_lo * 0.5 + 0.5) * wf;
                let px1 = (bx_hi * 0.5 + 0.5) * wf;
                let py0 = (0.5 - by_hi * 0.5) * hf;
                let py1 = (0.5 - by_lo * 0.5) * hf;
                if px1 < 0.0 || px0 >= wf || py1 < 0.0 || py0 >= hf {
                    continue;
                }

                let (kind, _, opacity, _) = s.decode_orbital();
                let has_orb = opacity > 0.0 && !matches!(kind, Orbital::None);
                let diam_px = (px1 - px0).max(py1 - py0);

                let (x0, y0, x1, y1, subpixel) = if r_core > 0.0 && !has_orb && diam_px <= 1.0 {
                    // Deterministic PCG32 area-preserving sub-pixel coverage matching GPU.
                    let area_px = std::f32::consts::FRAC_PI_4 * (px1 - px0) * (py1 - py0);
                    if subpixel_hash(span.instance, sphere_index) >= area_px {
                        continue;
                    }
                    let cx = (0.5 * (px0 + px1)).floor().clamp(0.0, wf - 1.0) as u32;
                    let cy = (0.5 * (py0 + py1)).floor().clamp(0.0, hf - 1.0) as u32;
                    (cx, cy, cx + 1, cy + 1, true)
                } else {
                    let x0 = (px0 - 0.5 - guard).ceil().max(0.0) as u32;
                    let y0 = (py0 - 0.5 - guard).ceil().max(0.0) as u32;
                    let x1 = ((px1 + 0.5 + guard).max(0.0) as u32).min(ctx.width);
                    let y1 = ((py1 + 0.5 + guard).max(0.0) as u32).min(ctx.height);
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    (x0, y0, x1, y1, false)
                };

                let front_z = (cz - r_core).max(near);
                let front_rev_z = if ctx.ortho {
                    (ctx.proj_z * (-front_z) + ctx.proj_w).clamp(0.0, 1.0)
                } else {
                    (-ctx.proj_z + ctx.proj_w / front_z).clamp(0.0, 1.0)
                };
                self.has_orbitals |= has_orb;

                let s_idx = self.spheres.len() as u32;
                self.spheres.push(ProjectedSphere {
                    c_view,
                    radius: s.radius,
                    front_rev_z,
                    batch: span.batch,
                    sphere_index,
                    x0,
                    y0,
                    x1,
                    y1,
                    subpixel,
                });
                for ty in y0 / 16..=(y1 - 1) / 16 {
                    let row_tid = ty * ctx.tiles_x;
                    for tx in x0 / 16..=(x1 - 1) / 16 {
                        let tid = (row_tid + tx) as usize;
                        self.offsets[tid] += 1;
                        self.pairs.push((tid as u32, s_idx));
                    }
                }
            }
            left -= n;
            if left == 0 {
                break;
            }
            skip = 0;
        }

        // In-place exclusive prefix sum, direct CSR scatter into `indices`, then restore `offsets`.
        let mut sum = 0u32;
        for slot in &mut self.offsets[..num_tiles] {
            let c = *slot;
            *slot = sum;
            sum += c;
        }
        self.offsets[num_tiles] = sum;
        self.indices.resize(sum as usize, 0);
        for &(tid, s_idx) in &self.pairs {
            let slot = &mut self.offsets[tid as usize];
            self.indices[*slot as usize] = s_idx;
            *slot += 1;
        }
        for i in (1..=num_tiles).rev() {
            self.offsets[i] = self.offsets[i - 1];
        }
        self.offsets[0] = 0;
    }
}

/// Phase-1 to Phase-2 work-completion gate immune to OS thread-spawn shortfall and worker panics.
pub struct PhaseGate {
    pub done: AtomicUsize,
    pub total: usize,
    pub aborted: AtomicBool,
    pub ready: Mutex<bool>,
    pub cv: Condvar,
}

impl PhaseGate {
    pub fn new(total: usize) -> Self {
        Self {
            done: AtomicUsize::new(0),
            total,
            aborted: AtomicBool::new(false),
            ready: Mutex::new(total == 0),
            cv: Condvar::new(),
        }
    }

    pub fn complete_one(&self) {
        if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.total {
            let mut guard = self.ready.lock().unwrap_or_else(|e| e.into_inner());
            *guard = true;
            self.cv.notify_all();
        }
    }

    /// Wake all threads immediately after a worker panic so no peer can deadlock.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        let mut guard = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        *guard = true;
        self.cv.notify_all();
    }

    /// Wait until all Phase-1 jobs finish (`true`) or a worker aborts/panics (`false`).
    pub fn wait_all(&self) -> bool {
        if self.aborted.load(Ordering::Acquire) {
            return false;
        }
        if self.done.load(Ordering::Acquire) >= self.total {
            return !self.aborted.load(Ordering::Acquire);
        }
        let mut guard = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        while !*guard && !self.aborted.load(Ordering::Acquire) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        !self.aborted.load(Ordering::Acquire)
    }
}

/// RAII guard that aborts [`PhaseGate`] if a Phase-1 worker unwinds before completing its loop.
pub struct Phase1Guard<'a> {
    pub gate: &'a PhaseGate,
    pub completed: bool,
}

impl Drop for Phase1Guard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.gate.abort();
        }
    }
}

/// Disjoint per-shard access for single-scope two-phase execution.
pub struct ShardAccess {
    pub ptr: *mut ProjectionShard,
    pub len: usize,
}
// SAFETY: Phase 1 assigns each shard index `j` to at most one worker via atomic fetch_add;
// `PhaseGate` establishes a Release/Acquire happens-before boundary before any worker enters
// Phase 2, during which all shards are accessed read-only.
unsafe impl Sync for ShardAccess {}

impl ShardAccess {
    /// # Safety
    /// Caller must ensure `index < self.len` and no other thread accesses `index` concurrently.
    #[inline]
    pub unsafe fn project_slot(
        &self,
        index: usize,
        ctx: &TileContext<'_>,
        spans: &[CloudSpan],
        skip: usize,
        count: usize,
    ) {
        // SAFETY: forwarded to caller's exclusive-index invariant.
        let shard = unsafe { &mut *self.ptr.add(index) };
        shard.project(ctx, spans, skip, count);
    }
    /// # Safety
    /// Caller must ensure all Phase-1 mutable accesses have completed via happens-before sync.
    #[inline]
    pub unsafe fn as_slice(&self) -> &[ProjectionShard] {
        // SAFETY: forwarded to caller's happens-before read-only invariant.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Disjoint per-tile canvas pixel/depth access for 4-tile dynamic work-stealing.
pub struct CanvasAccess {
    pub depth: *mut f32,
    pub pixels: *mut u8,
    pub width: usize,
}
// SAFETY: Distinct 16×16 tiles `(tx, ty)` write to pairwise-disjoint `[tx*16..tx*16+16) x
// [ty*16..ty*16+16)` pixel rectangles, and each 4-tile chunk is claimed once via atomic fetch_add.
unsafe impl Sync for CanvasAccess {}

/// Reusable per-thread 16×16 tile raster workspace with SoA rays for 4-wide SIMD intersection.
pub struct TileScratch {
    pub rays: [Vec3; 256],
    pub ray_x: [f32; 256],
    pub ray_y: [f32; 256],
    pub ray_z: [f32; 256],
    pub z: [f32; 256],
    pub id: [Option<ProjectedSphere>; 256],
    pub hit_p: [Vec3; 256],
    pub glow: [Vec3; 256],
}

impl Default for TileScratch {
    fn default() -> Self {
        Self {
            rays: [Vec3::ZERO; 256],
            ray_x: [0.0; 256],
            ray_y: [0.0; 256],
            ray_z: [0.0; 256],
            z: [0.0; 256],
            id: [None; 256],
            hit_p: [Vec3::ZERO; 256],
            glow: [Vec3::ZERO; 256],
        }
    }
}

/// Rasterize all extracted `RenderList::cloud_batches` into `canvas`, compositing with
/// existing triangle depth and color in `canvas.depth` and `canvas.pixels`.
pub fn render_spheres(
    canvas: &mut Canvas,
    list: &RenderList,
    light: Light,
    shadow: Option<&ShadowMap>,
    time_seconds: f32,
) {
    let width = canvas.width();
    let height = canvas.height();
    if width == 0 || height == 0 || !list.has_clouds() {
        return;
    }
    // The tile workers write through raw pointers: both buffers must cover the
    // whole frame. The fields are public, so a caller may have resized them.
    let texels = (width as usize).checked_mul(height as usize);
    if texels != Some(canvas.depth.values.len())
        || texels.and_then(|n| n.checked_mul(3)) != Some(canvas.pixels.len())
    {
        return;
    }

    let inv_view = list.view_matrix().inverse();
    let proj = list.projection_matrix();
    let tiles_x = width.div_ceil(16);
    let tiles_y = height.div_ceil(16);
    let num_tiles = (tiles_x * tiles_y) as usize;
    let ctx = TileContext {
        width,
        height,
        tiles_x,
        tiles_y,
        fx: proj.x_axis.x,
        fy: proj.y_axis.y,
        proj_z: proj.z_axis.z,
        proj_w: proj.w_axis.z,
        near: list.near.max(1e-5),
        far: list.far.max(list.near.max(1e-5) + 1e-4),
        ortho: list.parallel().is_some(),
        eye: list.eye(),
        parallel: list.parallel(),
        inv_view,
        inv_view_rot: inv_view.matrix3,
        light,
        shadow,
        time_seconds,
        list,
    };

    let workers = canvas.cloud_scratch.workers();
    let CloudScratch { spans, shards, .. } = &mut canvas.cloud_scratch;
    let count = ctx.schedule(spans);
    if count == 0 {
        return;
    }

    if workers <= 1 {
        if shards.is_empty() {
            shards.push(ProjectionShard::default());
        }
        shards[0].project(&ctx, spans, 0, count);
        let mut scratch = TileScratch::default();
        let canvas_acc = CanvasAccess {
            depth: canvas.depth.values.as_mut_ptr(),
            pixels: canvas.pixels.as_mut_ptr(),
            width: width as usize,
        };
        for tid in 0..num_tiles {
            // SAFETY: the buffers behind `canvas_acc` cover `width * height` texels
            // (checked above), `tid < num_tiles` and this is the only thread.
            unsafe { rasterize_tile(&ctx, &shards[..1], tid, &canvas_acc, &mut scratch) };
        }
        return;
    }

    let grain = count.div_ceil(workers * 2).max(2048);
    let jobs = count.div_ceil(grain);
    if shards.len() < jobs {
        shards.resize_with(jobs, ProjectionShard::default);
    }
    let active_shards = &mut shards[..jobs];
    let shard_acc = ShardAccess {
        ptr: active_shards.as_mut_ptr(),
        len: jobs,
    };
    let canvas_acc = CanvasAccess {
        depth: canvas.depth.values.as_mut_ptr(),
        pixels: canvas.pixels.as_mut_ptr(),
        width: width as usize,
    };
    let next_proj = AtomicUsize::new(0);
    let gate = PhaseGate::new(jobs);
    let next_tile_chunk = AtomicUsize::new(0);
    let tile_chunk = 4usize;
    let total_chunks = num_tiles.div_ceil(tile_chunk);

    let worker_fn = || {
        // Phase 1: fine-grained dynamic projection into deterministic shard slots.
        let mut p1 = Phase1Guard {
            gate: &gate,
            completed: false,
        };
        loop {
            let j = next_proj.fetch_add(1, Ordering::Relaxed);
            if j >= jobs {
                break;
            }
            let skip = j * grain;
            let n = grain.min(count - skip);
            // SAFETY: each `j < jobs` is claimed at most once; exclusive `&mut` access.
            unsafe { shard_acc.project_slot(j, &ctx, spans, skip, n) };
            gate.complete_one();
        }
        p1.completed = true;
        drop(p1);

        // Wait for every projection shard to publish before any worker reads CSR bins.
        if !gate.wait_all() {
            return;
        }

        // SAFETY: all Phase 1 writes finished before `gate.wait_all()`; purely read-only now.
        let ro_shards = unsafe { shard_acc.as_slice() };
        let mut scratch = TileScratch::default();

        // Phase 2: dynamic 4-tile chunk work-stealing across the framebuffer.
        loop {
            let c = next_tile_chunk.fetch_add(1, Ordering::Relaxed);
            if c >= total_chunks {
                break;
            }
            let t0 = c * tile_chunk;
            let t1 = (t0 + tile_chunk).min(num_tiles);
            for tid in t0..t1 {
                // SAFETY: the buffers behind `canvas_acc` cover `width * height` texels
                // (checked above), `tid < num_tiles`, and each chunk of tiles is claimed
                // by exactly one worker through `next_tile_chunk`.
                unsafe { rasterize_tile(&ctx, ro_shards, tid, &canvas_acc, &mut scratch) };
            }
        }
    };

    let spawn_workers = workers.min(jobs.max(total_chunks));
    thread::scope(|scope| {
        for _ in 1..spawn_workers {
            if thread::Builder::new()
                .spawn_scoped(scope, worker_fn)
                .is_err()
            {
                break;
            }
        }
        worker_fn();
    });
}

/// Rasterize one 16×16 tile `tid` directly into its disjoint pixel rectangle in `canvas`.
///
/// # Safety
/// `canvas.depth` must be valid for reads and writes of `ctx.width * ctx.height`
/// floats and `canvas.pixels` for three bytes per texel, with `canvas.width ==
/// ctx.width` and `tid < ctx.tiles_x * ctx.tiles_y`. No other thread may access
/// the texels of tile `tid` during the call.
pub unsafe fn rasterize_tile(
    ctx: &TileContext<'_>,
    shards: &[ProjectionShard],
    tid: usize,
    canvas: &CanvasAccess,
    scratch: &mut TileScratch,
) {
    if shards.iter().all(|s| s.tile_indices(tid).is_empty()) {
        return;
    }

    let ty = (tid as u32) / ctx.tiles_x;
    let tx = (tid as u32) % ctx.tiles_x;
    let px0 = tx * 16;
    let py0 = ty * 16;
    let px1 = (px0 + 16).min(ctx.width);
    let py1 = (py0 + 16).min(ctx.height);
    let tw = (px1 - px0) as usize;
    let th = (py1 - py0) as usize;
    let inv_w = 1.0 / ctx.width as f32;
    let inv_h = 1.0 / ctx.height as f32;
    let inv_fx = 1.0 / ctx.fx;
    let inv_fy = 1.0 / ctx.fy;

    let mut tile_min_z = 1.0f32;
    for ly in 0..th {
        let row_off = (py0 as usize + ly) * canvas.width + px0 as usize;
        for lx in 0..tw {
            // SAFETY: `(px0 + lx, py0 + ly)` belongs exclusively to tile `tid`.
            let z = unsafe { *canvas.depth.add(row_off + lx) };
            let px = px0 + lx as u32;
            let py = py0 + ly as u32;
            let ndc_y = 1.0 - ((py as f32 + 0.5) * inv_h) * 2.0;
            let ndc_x = ((px as f32 + 0.5) * inv_w) * 2.0 - 1.0;
            let ray = Vec3::new(ndc_x * inv_fx, ndc_y * inv_fy, -1.0);
            let local_i = ly * 16 + lx;
            let unit_ray = if ctx.ortho { ray } else { ray.normalize() };
            scratch.rays[local_i] = unit_ray;
            scratch.ray_x[local_i] = unit_ray.x;
            scratch.ray_y[local_i] = unit_ray.y;
            scratch.ray_z[local_i] = unit_ray.z;
            scratch.z[local_i] = z;
            scratch.id[local_i] = None;
            scratch.glow[local_i] = Vec3::ZERO;
            tile_min_z = tile_min_z.min(z);
        }
    }

    // Opaque analytical cores with per-tile Reverse-Z Hi-Z early reject and 4-wide SIMD ray-sphere tests.
    for shard in shards {
        for &s_idx in shard.tile_indices(tid) {
            let ps = shard.spheres[s_idx as usize];
            if ps.radius <= 0.0 || ps.front_rev_z <= tile_min_z {
                continue;
            }
            let lx0 = (ps.x0.saturating_sub(px0) as usize).min(tw);
            let ly0 = (ps.y0.saturating_sub(py0) as usize).min(th);
            let lx1 = (ps.x1.saturating_sub(px0) as usize).min(tw);
            let ly1 = (ps.y1.saturating_sub(py0) as usize).min(th);

            if ps.subpixel {
                if lx0 < lx1 && ly0 < ly1 {
                    let local_i = ly0 * 16 + lx0;
                    if ps.front_rev_z > scratch.z[local_i] {
                        scratch.z[local_i] = ps.front_rev_z;
                        scratch.id[local_i] = Some(ps);
                        let front_dir = if ctx.ortho {
                            Vec3::Z
                        } else {
                            (-ps.c_view).normalize_or(Vec3::Z)
                        };
                        scratch.hit_p[local_i] = ps.c_view + front_dir * ps.radius;
                    }
                }
                continue;
            }

            let r2 = ps.radius * ps.radius;
            for ly in ly0..ly1 {
                let row = ly * 16;
                let mut lx = lx0;
                if ctx.ortho {
                    while lx + 4 <= lx1 {
                        let base = row + lx;
                        let rx = [
                            scratch.ray_x[base],
                            scratch.ray_x[base + 1],
                            scratch.ray_x[base + 2],
                            scratch.ray_x[base + 3],
                        ];
                        let ry = [
                            scratch.ray_y[base],
                            scratch.ray_y[base + 1],
                            scratch.ray_y[base + 2],
                            scratch.ray_y[base + 3],
                        ];
                        let (disc4, mut mask) = ray_sphere_ortho_x4(&rx, &ry, ps.c_view, r2);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let local_i = base + lane;
                            let dz = disc4[lane].sqrt();
                            let z0 = ps.c_view.z + dz;
                            let z1 = ps.c_view.z - dz;
                            let hit = if -z0 >= ctx.near {
                                let rev_z = (ctx.proj_z * z0 + ctx.proj_w).clamp(0.0, 1.0);
                                Some((rev_z, Vec3::new(rx[lane], ry[lane], z0)))
                            } else if -z1 >= ctx.near {
                                let rev_z = (ctx.proj_z * z1 + ctx.proj_w).clamp(0.0, 1.0);
                                Some((rev_z, Vec3::new(rx[lane], ry[lane], z1)))
                            } else {
                                None
                            };
                            if let Some((rev_z, p_view)) = hit
                                && rev_z > scratch.z[local_i]
                            {
                                scratch.z[local_i] = rev_z;
                                scratch.id[local_i] = Some(ps);
                                scratch.hit_p[local_i] = p_view;
                            }
                        }
                        lx += 4;
                    }
                } else {
                    while lx + 4 <= lx1 {
                        let base = row + lx;
                        let rx = [
                            scratch.ray_x[base],
                            scratch.ray_x[base + 1],
                            scratch.ray_x[base + 2],
                            scratch.ray_x[base + 3],
                        ];
                        let ry = [
                            scratch.ray_y[base],
                            scratch.ray_y[base + 1],
                            scratch.ray_y[base + 2],
                            scratch.ray_y[base + 3],
                        ];
                        let rz = [
                            scratch.ray_z[base],
                            scratch.ray_z[base + 1],
                            scratch.ray_z[base + 2],
                            scratch.ray_z[base + 3],
                        ];
                        let (b4, disc4, mut mask) =
                            ray_sphere_perspective_x4(&rx, &ry, &rz, ps.c_view, r2);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let local_i = base + lane;
                            let d = scratch.rays[local_i];
                            let s = disc4[lane].sqrt();
                            let p0 = d * (b4[lane] - s);
                            let z0 = -p0.z;
                            let hit = if z0 >= ctx.near {
                                let rev_z = (-ctx.proj_z + ctx.proj_w / z0).clamp(0.0, 1.0);
                                Some((rev_z, p0))
                            } else {
                                let p1 = d * (b4[lane] + s);
                                let z1 = -p1.z;
                                if z1 >= ctx.near {
                                    let rev_z = (-ctx.proj_z + ctx.proj_w / z1).clamp(0.0, 1.0);
                                    Some((rev_z, p1))
                                } else {
                                    None
                                }
                            };
                            if let Some((rev_z, p_view)) = hit
                                && rev_z > scratch.z[local_i]
                            {
                                scratch.z[local_i] = rev_z;
                                scratch.id[local_i] = Some(ps);
                                scratch.hit_p[local_i] = p_view;
                            }
                        }
                        lx += 4;
                    }
                }
                while lx < lx1 {
                    let local_i = row + lx;
                    let hit = if ctx.ortho {
                        let ox = scratch.rays[local_i].x;
                        let oy = scratch.rays[local_i].y;
                        let dx = ox - ps.c_view.x;
                        let dy = oy - ps.c_view.y;
                        let disc = r2 - (dx * dx + dy * dy);
                        if disc >= 0.0 {
                            let dz = disc.sqrt();
                            let z0 = ps.c_view.z + dz;
                            let z1 = ps.c_view.z - dz;
                            if -z0 >= ctx.near {
                                let rev_z = (ctx.proj_z * z0 + ctx.proj_w).clamp(0.0, 1.0);
                                Some((rev_z, Vec3::new(ox, oy, z0)))
                            } else if -z1 >= ctx.near {
                                let rev_z = (ctx.proj_z * z1 + ctx.proj_w).clamp(0.0, 1.0);
                                Some((rev_z, Vec3::new(ox, oy, z1)))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        let d = scratch.rays[local_i];
                        let b = ps.c_view.dot(d);
                        let o_perp = ps.c_view - b * d;
                        let disc = r2 - o_perp.length_squared();
                        if disc >= 0.0 {
                            let s = disc.sqrt();
                            let p0 = d * (b - s);
                            let z0 = -p0.z;
                            if z0 >= ctx.near {
                                let rev_z = (-ctx.proj_z + ctx.proj_w / z0).clamp(0.0, 1.0);
                                Some((rev_z, p0))
                            } else {
                                let p1 = d * (b + s);
                                let z1 = -p1.z;
                                if z1 >= ctx.near {
                                    let rev_z = (-ctx.proj_z + ctx.proj_w / z1).clamp(0.0, 1.0);
                                    Some((rev_z, p1))
                                } else {
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    };
                    if let Some((rev_z, p_view)) = hit
                        && rev_z > scratch.z[local_i]
                    {
                        scratch.z[local_i] = rev_z;
                        scratch.id[local_i] = Some(ps);
                        scratch.hit_p[local_i] = p_view;
                    }
                    lx += 1;
                }
            }
        }
    }

    // Closed-form GTO quantum orbital glow pass (perspective, depth-tested like GPU Early-Z).
    if !ctx.ortho {
        for shard in shards.iter().filter(|s| s.has_orbitals) {
            for &s_idx in shard.tile_indices(tid) {
                let ps = shard.spheres[s_idx as usize];
                let src_s = ps.source(ctx.list);
                if src_s.orbital == 0 {
                    continue;
                }
                let sphere = Sphere {
                    radius: ps.radius,
                    ..*src_s
                };
                let front_orb_z = (-ps.c_view.z - sphere.outer_radius()).max(ctx.near);
                let orb_rev_z = (-ctx.proj_z + ctx.proj_w / front_orb_z).clamp(0.0, 1.0);
                let lx0 = (ps.x0.saturating_sub(px0) as usize).min(tw);
                let ly0 = (ps.y0.saturating_sub(py0) as usize).min(th);
                let lx1 = (ps.x1.saturating_sub(px0) as usize).min(tw);
                let ly1 = (ps.y1.saturating_sub(py0) as usize).min(th);

                for ly in ly0..ly1 {
                    for lx in lx0..lx1 {
                        let local_i = ly * 16 + lx;
                        if orb_rev_z <= scratch.z[local_i] {
                            continue;
                        }
                        let (g, _) = eval_orbital_glow(
                            &sphere,
                            ps.c_view,
                            scratch.rays[local_i],
                            ctx.inv_view_rot,
                            ctx.time_seconds,
                        );
                        scratch.glow[local_i] += g * 0.45;
                    }
                }
            }
        }
    }

    // Deferred 1x shading per winning pixel.
    for ly in 0..th {
        let row_off = (py0 as usize + ly) * canvas.width + px0 as usize;
        for lx in 0..tw {
            let local_i = ly * 16 + lx;
            let sid = scratch.id[local_i];
            let glow = scratch.glow[local_i];
            if sid.is_none() && glow.length_squared() <= 1e-6 {
                continue;
            }
            let dst = row_off + lx;
            if let Some(ps) = sid {
                // SAFETY: `dst` is inside tile `tid`'s exclusive pixel rectangle.
                unsafe {
                    *canvas.depth.add(dst) = scratch.z[local_i];
                }
                let s = ps.source(ctx.list);
                let p_world = ctx.inv_view.transform_point3(scratch.hit_p[local_i]);
                let v = ctx
                    .parallel
                    .unwrap_or_else(|| (ctx.eye - p_world).normalize_or_zero());
                let n = if ps.subpixel {
                    (v + ctx.light.direction * 0.25).normalize_or(v)
                } else {
                    let n_world = ctx
                        .inv_view_rot
                        .mul_vec3((scratch.hit_p[local_i] - ps.c_view) * (1.0 / ps.radius))
                        .normalize_or_zero();
                    if n_world.dot(v) < 0.0 {
                        -n_world
                    } else {
                        n_world
                    }
                };
                let vis = ctx
                    .shadow
                    .map_or(1.0, |sm| sm.visibility(p_world, n.dot(ctx.light.direction)));
                let mut rgb = shade_cloud(s, n, v, ctx.light, vis);
                if glow.length_squared() > 1e-6 {
                    let g_tone = (glow * (glow * 2.51 + Vec3::splat(0.03)))
                        / (glow * (glow * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
                    rgb = (rgb + g_tone).min(Vec3::ONE);
                }
                let out_rgb = srgb(rgb);
                // SAFETY: `dst * 3 .. dst * 3 + 3` is inside tile `tid`'s exclusive pixel rectangle.
                unsafe {
                    std::ptr::copy_nonoverlapping(out_rgb.as_ptr(), canvas.pixels.add(dst * 3), 3);
                }
            } else {
                let g_tone = (glow * (glow * 2.51 + Vec3::splat(0.03)))
                    / (glow * (glow * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
                let add = srgb(g_tone);
                // SAFETY: `dst * 3 .. dst * 3 + 3` is inside tile `tid`'s exclusive pixel rectangle.
                unsafe {
                    let p = canvas.pixels.add(dst * 3);
                    *p = (*p).saturating_add(add[0]);
                    *p.add(1) = (*p.add(1)).saturating_add(add[1]);
                    *p.add(2) = (*p.add(2)).saturating_add(add[2]);
                }
            }
        }
    }
}
