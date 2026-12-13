//! Parallel 16×16 analytical sphere rasterization. Projection shards own their
//! bins; row jobs consume them in submission order, with no pixel atomics.
use crate::{
    cloud::{Orbital, Sphere, eval_orbital_glow, lod_counts, perspective_axis_bounds},
    software::{Canvas, ShadowMap, shade, srgb},
    view::{Light, RenderList},
};
use glam::{Mat3A, Vec3};
use std::{ops::Range, sync::Mutex, thread};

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
                .map(|shard| {
                    shard.bins.capacity() * size_of::<Vec<ProjectedSphere>>()
                        + shard.bins.iter().map(Vec::capacity).sum::<usize>()
                            * size_of::<ProjectedSphere>()
                })
                .sum::<usize>()
    }
}

/// Pop disjoint jobs in short critical sections, never locking during rasterization.
/// The caller also works; the scope joins before the next phase reads its output.
pub fn run_jobs<T>(
    jobs: impl ExactSizeIterator<Item = T> + Send,
    workers: usize,
    run: impl Fn(T) + Sync,
) {
    let workers = workers.min(jobs.len());
    if workers <= 1 {
        jobs.for_each(run);
        return;
    }
    let queue = Mutex::new(jobs);
    let work = || loop {
        let job = queue.lock().unwrap_or_else(|err| err.into_inner()).next();
        let Some(job) = job else { break };
        run(job);
    };
    thread::scope(|scope| {
        for _ in 1..workers {
            // The caller drains the queue even if the OS declines another thread.
            if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                break;
            }
        }
        work();
    });
}

/// Contiguous LOD range with a common transform and radius multiplier.
pub struct CloudSpan {
    pub batch: u32,
    pub instance: u32,
    pub range: Range<u32>,
    pub boost: f32,
}

#[derive(Default)]
pub struct ProjectionShard {
    pub bins: Vec<Vec<ProjectedSphere>>,
    pub has_orbitals: bool,
}

/// Appearance stays in the shared template until a pixel wins the depth test.
#[derive(Clone, Copy)]
pub struct ProjectedSphere {
    pub c_view: Vec3,
    pub radius: f32,
    pub front_rev_z: f32,
    pub batch: u32,
    pub sphere_index: u32,
    /// Half-open pixel bounds relative to the tile origin.
    pub x0: u8,
    pub y0: u8,
    pub x1: u8,
    pub y1: u8,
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
    /// Resolve LOD once per instance. Split very large templates so that even
    /// one cloud can occupy multiple workers without reordering equal depths.
    pub fn schedule(&self, spans: &mut Vec<CloudSpan>) -> usize {
        spans.clear();
        // Each visible instance contributes at most a prefix and a shell.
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
                let r = data.radius * inst.scale();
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
        let num_tiles = (ctx.tiles_x * ctx.height.div_ceil(16)) as usize;
        // Most bins are empty for sparse clouds. Allocate on first hit only.
        self.bins.resize_with(num_tiles, Vec::new);
        for bin in &mut self.bins {
            bin.clear();
        }
        let mut left = count;
        let wf = ctx.width as f32;
        let hf = ctx.height as f32;
        let (fx, fy, near) = (ctx.fx, ctx.fy, ctx.near);
        for span in spans {
            if skip >= span.range.len() {
                skip -= span.range.len();
                continue;
            }
            let start = span.range.start + skip as u32;
            let n = left.min((span.range.end - start) as usize);
            let inst = ctx.list.cloud_instances[span.instance as usize];
            let src = ctx.list.cloud_batches[span.batch as usize].cloud.spheres();
            for sphere_index in start..start + n as u32 {
                let mut s = src[sphere_index as usize];
                let w_center = inst.transform_point(s.center_vec());
                s.radius = s.radius * inst.scale() * span.boost;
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
                    // Unclipped tangent slopes. Near the eye, use the clipped
                    // construction below rather than dividing by a small z²-r².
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

                // Inclusive center samples. Keep a guard for projection roundoff.
                let guard = 8.0 * f32::EPSILON * wf.max(hf);
                let x0 = (px0 - 0.5 - guard).ceil() as u32;
                let y0 = (py0 - 0.5 - guard).ceil() as u32;
                let x1 = ((px1 + 0.5 + guard) as u32).min(ctx.width);
                let y1 = ((py1 + 0.5 + guard) as u32).min(ctx.height);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                let front_z = (cz - r_core).max(near);
                let front_rev_z = if ctx.ortho {
                    (ctx.proj_z * (-front_z) + ctx.proj_w).clamp(0.0, 1.0)
                } else {
                    (-ctx.proj_z + ctx.proj_w / front_z).clamp(0.0, 1.0)
                };
                let (kind, _, opacity, _) = s.decode_orbital();
                self.has_orbitals |= opacity > 0.0 && !matches!(kind, Orbital::None);
                for ty in y0 / 16..=(y1 - 1) / 16 {
                    for tx in x0 / 16..=(x1 - 1) / 16 {
                        self.bins[(ty * ctx.tiles_x + tx) as usize].push(ProjectedSphere {
                            c_view,
                            radius: s.radius,
                            front_rev_z,
                            batch: span.batch,
                            sphere_index,
                            x0: x0.saturating_sub(tx * 16) as u8,
                            y0: y0.saturating_sub(ty * 16) as u8,
                            x1: (x1 - tx * 16).min(16) as u8,
                            y1: (y1 - ty * 16).min(16) as u8,
                        });
                    }
                }
            }
            left -= n;
            if left == 0 {
                break;
            }
            skip = 0;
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

    let inv_view = list.view_matrix().inverse();
    let proj = list.projection_matrix();
    let ctx = TileContext {
        width,
        height,
        tiles_x: width.div_ceil(16),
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
    let parallel = count >= 4096;
    // A few chunks per worker balance projection on asymmetric CPUs. Keep
    // small clouds serial and cap the number of bin tables retained per frame.
    let grain = if parallel {
        count.div_ceil(workers * 3).max(4096)
    } else {
        count
    };
    let jobs = count.div_ceil(grain);
    if shards.len() < jobs {
        shards.resize_with(jobs, ProjectionShard::default);
    }
    let shards = &mut shards[..jobs];
    run_jobs(shards.iter_mut().enumerate(), workers, |(i, shard)| {
        shard.project(&ctx, spans, i * grain, grain.min(count - i * grain));
    });
    // A handful of large spheres can still cover thousands of tiles.
    if parallel || shards[0].bins.iter().map(Vec::len).sum::<usize>() >= 1024 {
        let row = width as usize * 16;
        let bands = canvas
            .depth
            .values
            .chunks_mut(row)
            .zip(canvas.pixels.chunks_mut(row * 3))
            .enumerate();
        run_jobs(bands, workers, |(y, (depth, pixels))| {
            rasterize_tile_band(&ctx, shards, y as u32, y as u32 + 1, depth, pixels);
        });
    } else {
        rasterize_tile_band(
            &ctx,
            shards,
            0,
            height.div_ceil(16),
            &mut canvas.depth.values,
            &mut canvas.pixels,
        );
    }
}

pub fn rasterize_tile_band(
    ctx: &TileContext<'_>,
    shards: &[ProjectionShard],
    ty_start: u32,
    ty_end: u32,
    depth_band: &mut [f32],
    pixel_band: &mut [u8],
) {
    let y_base = ty_start * 16;
    let w_usize = ctx.width as usize;
    let inv_w = 1.0 / ctx.width as f32;
    let inv_h = 1.0 / ctx.height as f32;
    let inv_fx = 1.0 / ctx.fx;
    let inv_fy = 1.0 / ctx.fy;

    let mut rays = [Vec3::ZERO; 256];
    let mut tile_z = [0.0f32; 256];
    let mut tile_id = [None; 256];
    let mut tile_hit_p = [Vec3::ZERO; 256];
    let mut tile_glow = [Vec3::ZERO; 256];

    for ty in ty_start..ty_end {
        let py0 = ty * 16;
        let py1 = (py0 + 16).min(ctx.height);
        for tx in 0..ctx.tiles_x {
            let tid = (ty * ctx.tiles_x + tx) as usize;
            if shards.iter().all(|shard| shard.bins[tid].is_empty()) {
                continue;
            }

            let px0 = tx * 16;
            let px1 = (px0 + 16).min(ctx.width);
            let tw = (px1 - px0) as usize;
            let th = (py1 - py0) as usize;

            let mut tile_min_z = 1.0f32;
            for ly in 0..th {
                let row_off = ((py0 + ly as u32 - y_base) as usize) * w_usize + px0 as usize;
                for lx in 0..tw {
                    let z = depth_band[row_off + lx];
                    let px = px0 + lx as u32;
                    let py = py0 + ly as u32;
                    let ndc_y = 1.0 - ((py as f32 + 0.5) * inv_h) * 2.0;
                    let ndc_x = ((px as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                    let ray = Vec3::new(ndc_x * inv_fx, ndc_y * inv_fy, -1.0);
                    rays[ly * 16 + lx] = if ctx.ortho { ray } else { ray.normalize() };
                    tile_z[ly * 16 + lx] = z;
                    tile_id[ly * 16 + lx] = None;
                    tile_glow[ly * 16 + lx] = Vec3::ZERO;
                    tile_min_z = tile_min_z.min(z);
                }
            }

            // Opaque analytical cores with per-tile Reverse-Z Hi-Z early reject
            for ps in shards.iter().flat_map(|s| &s.bins[tid]) {
                if ps.radius <= 0.0 || ps.front_rev_z <= tile_min_z {
                    continue;
                }
                let r2 = ps.radius * ps.radius;
                for ly in ps.y0 as usize..ps.y1 as usize {
                    for lx in ps.x0 as usize..ps.x1 as usize {
                        let local_i = ly * 16 + lx;
                        let hit = if ctx.ortho {
                            let ox = rays[local_i].x;
                            let oy = rays[local_i].y;
                            let dx = ox - ps.c_view.x;
                            let dy = oy - ps.c_view.y;
                            let disc = r2 - (dx * dx + dy * dy);
                            if disc >= 0.0 {
                                let z_hit = ps.c_view.z + disc.sqrt();
                                let z_dist = -z_hit;
                                if z_dist >= ctx.near {
                                    let rev_z = (ctx.proj_z * z_hit + ctx.proj_w).clamp(0.0, 1.0);
                                    Some((rev_z, Vec3::new(ox, oy, z_hit)))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            let d = rays[local_i];
                            let b = ps.c_view.dot(d);
                            let o_perp = ps.c_view - b * d;
                            let disc = r2 - o_perp.length_squared();
                            if disc >= 0.0 {
                                let t = b - disc.sqrt();
                                let p_view = d * t;
                                let z_dist = -p_view.z;
                                if z_dist >= ctx.near {
                                    let rev_z = (-ctx.proj_z + ctx.proj_w / z_dist).clamp(0.0, 1.0);
                                    Some((rev_z, p_view))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };
                        if let Some((rev_z, p_view)) = hit
                            && rev_z > tile_z[local_i]
                        {
                            tile_z[local_i] = rev_z;
                            tile_id[local_i] = Some(ps);
                            tile_hit_p[local_i] = p_view;
                        }
                    }
                }
            }

            // Closed-form GTO quantum orbital glow pass (perspective, depth-tested like GPU Early-Z)
            if !ctx.ortho {
                for ps in shards
                    .iter()
                    .filter(|s| s.has_orbitals)
                    .flat_map(|s| &s.bins[tid])
                {
                    if ps.source(ctx.list).orbital == 0 {
                        continue;
                    }
                    let sphere = Sphere {
                        radius: ps.radius,
                        ..*ps.source(ctx.list)
                    };
                    let front_orb_z = (-ps.c_view.z - sphere.outer_radius()).max(ctx.near);
                    let orb_rev_z = (-ctx.proj_z + ctx.proj_w / front_orb_z).clamp(0.0, 1.0);

                    for ly in ps.y0 as usize..ps.y1 as usize {
                        for lx in ps.x0 as usize..ps.x1 as usize {
                            let local_i = ly * 16 + lx;
                            if orb_rev_z <= tile_z[local_i] {
                                continue;
                            }
                            let d = rays[local_i];
                            let (g, _) = eval_orbital_glow(
                                &sphere,
                                ps.c_view,
                                d,
                                ctx.inv_view_rot,
                                ctx.time_seconds,
                            );
                            tile_glow[local_i] += g * 0.45;
                        }
                    }
                }
            }

            // Deferred 1x shading per winning pixel
            for ly in 0..th {
                let row_off = ((py0 + ly as u32 - y_base) as usize) * w_usize + px0 as usize;
                for lx in 0..tw {
                    let local_i = ly * 16 + lx;
                    let sid = tile_id[local_i];
                    let glow = tile_glow[local_i];
                    if sid.is_none() && glow.length_squared() <= 1e-6 {
                        continue;
                    }
                    let dst = row_off + lx;
                    if let Some(ps) = sid {
                        depth_band[dst] = tile_z[local_i];
                        let s = ps.source(ctx.list);
                        let p_world = ctx.inv_view.transform_point3(tile_hit_p[local_i]);
                        let n_world = ctx
                            .inv_view_rot
                            .mul_vec3((tile_hit_p[local_i] - ps.c_view) * (1.0 / ps.radius))
                            .normalize_or_zero();
                        let v = ctx
                            .parallel
                            .unwrap_or_else(|| (ctx.eye - p_world).normalize_or_zero());
                        let n = if n_world.dot(v) < 0.0 {
                            -n_world
                        } else {
                            n_world
                        };
                        let vis = ctx
                            .shadow
                            .map_or(1.0, |sm| sm.visibility(p_world, n.dot(ctx.light.direction)));
                        let inst = s.as_instance();
                        let mut rgb = shade(&inst, n, v, ctx.light, vis);
                        if glow.length_squared() > 1e-6 {
                            let g_tone = (glow * (glow * 2.51 + Vec3::splat(0.03)))
                                / (glow * (glow * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
                            rgb = (rgb + g_tone).min(Vec3::ONE);
                        }
                        pixel_band[dst * 3..dst * 3 + 3].copy_from_slice(&srgb(rgb));
                    } else {
                        let g_tone = (glow * (glow * 2.51 + Vec3::splat(0.03)))
                            / (glow * (glow * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
                        let add = srgb(g_tone);
                        let p = &mut pixel_band[dst * 3..dst * 3 + 3];
                        p[0] = p[0].saturating_add(add[0]);
                        p[1] = p[1].saturating_add(add[1]);
                        p[2] = p[2].saturating_add(add[2]);
                    }
                }
            }
        }
    }
}
