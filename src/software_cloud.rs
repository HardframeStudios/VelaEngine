//! 16x16 tile-binned multi-threaded analytical sphere and closed-form GTO
//! quantum orbital software rasterizer with per-tile Reverse-Z Hi-Z rejection.
use crate::{
    cloud::{Orbital, Sphere, eval_orbital_glow, lod_counts, perspective_axis_bounds},
    software::{Canvas, ShadowMap, shade, srgb},
    view::{Light, RenderList},
};
use glam::{Mat3A, Vec3};
use std::{num::NonZero, thread};

/// Pre-projected view-space sphere for 16x16 tile rasterization.
#[derive(Clone, Copy)]
pub struct ProjectedSphere {
    pub c_view: Vec3,
    pub r_core: f32,
    pub inv_r_core: f32,
    pub r_outer: f32,
    pub front_rev_z: f32,
    pub sphere_index: u32,
    pub has_orbital: bool,
    pub scx: f32,
    pub scy: f32,
    pub inv_rx2: f32,
    pub inv_ry2: f32,
    pub tx0: u32,
    pub ty0: u32,
    pub tx1: u32,
    pub ty1: u32,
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
    let wf = width as f32;
    let hf = height as f32;
    let tiles_x = width.div_ceil(16);
    let tiles_y = height.div_ceil(16);
    let num_tiles = (tiles_x * tiles_y) as usize;

    let view = list.view_matrix();
    let inv_view = view.inverse();
    let inv_view_rot = inv_view.matrix3;
    let proj = list.projection_matrix();
    let fx = proj.x_axis.x;
    let fy = proj.y_axis.y;
    let proj_z = proj.z_axis.z;
    let proj_w = proj.w_axis.z;
    let near = list.near.max(1e-5);
    let far = list.far.max(near + 1e-4);
    let ortho = list.parallel().is_some();

    let mut world_spheres: Vec<Sphere> = Vec::new();
    let mut projected: Vec<ProjectedSphere> = Vec::new();
    let mut tile_counts = vec![0u32; num_tiles];

    for batch in list.cloud_batches() {
        let data = &batch.cloud.data;
        let src = &data.spheres;
        if src.is_empty() {
            continue;
        }
        let total = src.len() as u32;
        for inst_idx in batch.instances.clone() {
            let inst = list.cloud_instances[inst_idx as usize];
            let scale = inst.scale();
            let c_cloud = view.transform_point3(inst.transform_point(data.bounds.center));
            let cz_cloud = -c_cloud.z;
            let r_cloud = data.radius * scale;
            if cz_cloud + r_cloud <= near || cz_cloud - r_cloud >= far {
                continue;
            }
            let diam_px = if ortho {
                r_cloud * fy * hf
            } else {
                r_cloud * fy * hf / cz_cloud.max(near)
            };
            let (pin_n, shell_n, rad_boost) =
                lod_counts(total, data.pinned_prefix, data.lod_density, diam_px);
            let pin_end = data.pinned_prefix.min(total);
            let ranges = [
                (0..pin_n, 1.0f32),
                (pin_end..(pin_end + shell_n).min(total), rad_boost),
            ];
            for (range, boost) in ranges {
                for local_idx in range {
                    let s0 = src[local_idx as usize];
                    let w_center = inst.transform_point(s0.center_vec());
                    let s = Sphere {
                        center: w_center.to_array(),
                        radius: s0.radius * scale * boost,
                        ..s0
                    };
                    let r_core = s.core_radius();
                    let r_outer = s.outer_radius();
                    if r_outer <= 0.0 {
                        continue;
                    }
                    let c_view = view.transform_point3(w_center);
                    let cz = -c_view.z;
                    if cz + r_outer <= near || cz - r_outer >= far {
                        continue;
                    }
                    let (bx_lo, bx_hi, by_lo, by_hi) = if ortho {
                        (
                            (c_view.x - r_outer) * fx,
                            (c_view.x + r_outer) * fx,
                            (c_view.y - r_outer) * fy,
                            (c_view.y + r_outer) * fy,
                        )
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
                    let cx0 = px0.clamp(0.0, wf - 1.0);
                    let cx1 = px1.clamp(0.0, wf - 1.0);
                    let cy0 = py0.clamp(0.0, hf - 1.0);
                    let cy1 = py1.clamp(0.0, hf - 1.0);
                    let tx0 = (cx0 as u32) >> 4;
                    let ty0 = (cy0 as u32) >> 4;
                    let tx1 = ((cx1 as u32) >> 4).min(tiles_x - 1);
                    let ty1 = ((cy1 as u32) >> 4).min(tiles_y - 1);

                    let scx = 0.5 * (px0 + px1);
                    let scy = 0.5 * (py0 + py1);
                    let rx = 0.5 * (px1 - px0) + 0.5;
                    let ry = 0.5 * (py1 - py0) + 0.5;
                    let inv_rx2 = 1.0 / (rx * rx).max(1.0);
                    let inv_ry2 = 1.0 / (ry * ry).max(1.0);

                    let front_z = (cz - r_core).max(near);
                    let front_rev_z = if ortho {
                        (proj_z * (-front_z) + proj_w).clamp(0.0, 1.0)
                    } else {
                        (-proj_z + proj_w / front_z).clamp(0.0, 1.0)
                    };
                    let (kind, _, opacity, _) = s.decode_orbital();
                    let has_orbital = opacity > 0.0 && !matches!(kind, Orbital::None);

                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            tile_counts[(ty * tiles_x + tx) as usize] += 1;
                        }
                    }
                    let sphere_index = world_spheres.len() as u32;
                    world_spheres.push(s);
                    projected.push(ProjectedSphere {
                        c_view,
                        r_core,
                        inv_r_core: if r_core > 0.0 { 1.0 / r_core } else { 0.0 },
                        r_outer,
                        front_rev_z,
                        sphere_index,
                        has_orbital,
                        scx,
                        scy,
                        inv_rx2,
                        inv_ry2,
                        tx0,
                        ty0,
                        tx1,
                        ty1,
                    });
                }
            }
        }
    }

    if projected.is_empty() {
        return;
    }

    let mut tile_offsets = vec![0usize; num_tiles + 1];
    let mut sum = 0usize;
    for (t, &c) in tile_counts.iter().enumerate() {
        tile_offsets[t] = sum;
        sum += c as usize;
    }
    tile_offsets[num_tiles] = sum;
    let mut tile_bins = vec![0u32; sum];
    let mut cursors = tile_offsets[..num_tiles].to_vec();

    for (p_idx, ps) in projected.iter().enumerate() {
        for ty in ps.ty0..=ps.ty1 {
            for tx in ps.tx0..=ps.tx1 {
                let tid = (ty * tiles_x + tx) as usize;
                let dst = cursors[tid];
                cursors[tid] = dst + 1;
                tile_bins[dst] = p_idx as u32;
            }
        }
    }

    let workers = if sum >= 1024 {
        thread::available_parallelism()
            .map(NonZero::get)
            .unwrap_or(1)
            .min(tiles_y as usize)
            .max(1)
    } else {
        1
    };
    let rows_per_worker = (tiles_y as usize).div_ceil(workers);
    let band_px = rows_per_worker * 16 * width as usize;

    let ctx = TileContext {
        width,
        height,
        tiles_x,
        fx,
        fy,
        proj_z,
        proj_w,
        near,
        ortho,
        eye: list.eye(),
        parallel: list.parallel(),
        inv_view,
        inv_view_rot,
        light,
        shadow,
        time_seconds,
        spheres: &world_spheres,
        projected: &projected,
        tile_offsets: &tile_offsets,
        tile_bins: &tile_bins,
    };

    if workers <= 1 {
        rasterize_tile_band(
            &ctx,
            0,
            tiles_y,
            0,
            &mut canvas.depth.values,
            &mut canvas.pixels,
        );
    } else {
        let depth_chunks = canvas.depth.values.chunks_mut(band_px);
        let pixel_chunks = canvas.pixels.chunks_mut(band_px * 3);
        thread::scope(|scope| {
            for (band_idx, (d_slice, p_slice)) in depth_chunks.zip(pixel_chunks).enumerate() {
                let ty_start = (band_idx * rows_per_worker) as u32;
                let ty_end =
                    ((band_idx + 1) * rows_per_worker as usize).min(tiles_y as usize) as u32;
                let y_base = ty_start * 16;
                let ctx_ref = &ctx;
                scope.spawn(move || {
                    rasterize_tile_band(ctx_ref, ty_start, ty_end, y_base, d_slice, p_slice);
                });
            }
        });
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
    pub ortho: bool,
    pub eye: Vec3,
    pub parallel: Option<Vec3>,
    pub inv_view: glam::Affine3A,
    pub inv_view_rot: Mat3A,
    pub light: Light,
    pub shadow: Option<&'a ShadowMap>,
    pub time_seconds: f32,
    pub spheres: &'a [Sphere],
    pub projected: &'a [ProjectedSphere],
    pub tile_offsets: &'a [usize],
    pub tile_bins: &'a [u32],
}

pub fn rasterize_tile_band(
    ctx: &TileContext<'_>,
    ty_start: u32,
    ty_end: u32,
    y_base: u32,
    depth_band: &mut [f32],
    pixel_band: &mut [u8],
) {
    let w_usize = ctx.width as usize;
    let inv_w = 1.0 / ctx.width as f32;
    let inv_h = 1.0 / ctx.height as f32;
    let inv_fx = 1.0 / ctx.fx;
    let inv_fy = 1.0 / ctx.fy;

    let mut tile_z = [0.0f32; 256];
    let mut tile_id = [u32::MAX; 256];
    let mut tile_hit_p = [Vec3::ZERO; 256];
    let mut tile_hit_n = [Vec3::ZERO; 256];
    let mut tile_glow = [Vec3::ZERO; 256];

    for ty in ty_start..ty_end {
        let py0 = ty * 16;
        let py1 = (py0 + 16).min(ctx.height);
        for tx in 0..ctx.tiles_x {
            let tid = (ty * ctx.tiles_x + tx) as usize;
            let start = ctx.tile_offsets[tid];
            let end = ctx.tile_offsets[tid + 1];
            if start == end {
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
                    tile_z[ly * 16 + lx] = z;
                    tile_id[ly * 16 + lx] = u32::MAX;
                    tile_glow[ly * 16 + lx] = Vec3::ZERO;
                    tile_min_z = tile_min_z.min(z);
                }
            }

            // Opaque analytical cores with per-tile Reverse-Z Hi-Z early reject
            let mut any_orbital = false;
            for &p_idx in &ctx.tile_bins[start..end] {
                let ps = &ctx.projected[p_idx as usize];
                any_orbital |= ps.has_orbital;
                if ps.r_core <= 0.0 || ps.front_rev_z <= tile_min_z {
                    continue;
                }
                let r2 = ps.r_core * ps.r_core;
                for ly in 0..th {
                    let py = py0 + ly as u32;
                    let ndc_y = 1.0 - ((py as f32 + 0.5) * inv_h) * 2.0;
                    for lx in 0..tw {
                        let px = px0 + lx as u32;
                        let ndc_x = ((px as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                        let local_i = ly * 16 + lx;
                        let hit = if ctx.ortho {
                            let ox = ndc_x * inv_fx;
                            let oy = ndc_y * inv_fy;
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
                            let d = Vec3::new(ndc_x * inv_fx, ndc_y * inv_fy, -1.0).normalize();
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
                            tile_id[local_i] = ps.sphere_index;
                            tile_hit_p[local_i] = p_view;
                            tile_hit_n[local_i] = (p_view - ps.c_view) * ps.inv_r_core;
                        }
                    }
                }
            }

            // Closed-form GTO quantum orbital glow pass (perspective, depth-tested like GPU Early-Z)
            if any_orbital && !ctx.ortho {
                for &p_idx in &ctx.tile_bins[start..end] {
                    let ps = &ctx.projected[p_idx as usize];
                    if !ps.has_orbital {
                        continue;
                    }
                    let front_orb_z = (-ps.c_view.z - ps.r_outer).max(ctx.near);
                    let orb_rev_z = (-ctx.proj_z + ctx.proj_w / front_orb_z).clamp(0.0, 1.0);
                    let sphere = &ctx.spheres[ps.sphere_index as usize];
                    for ly in 0..th {
                        let py = py0 + ly as u32;
                        let ndc_y = 1.0 - ((py as f32 + 0.5) * inv_h) * 2.0;
                        for lx in 0..tw {
                            let local_i = ly * 16 + lx;
                            if orb_rev_z <= tile_z[local_i] {
                                continue;
                            }
                            let px = px0 + lx as u32;
                            let ndc_x = ((px as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                            let d = Vec3::new(ndc_x * inv_fx, ndc_y * inv_fy, -1.0).normalize();
                            let (g, _) = eval_orbital_glow(
                                sphere,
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
                    if sid == u32::MAX && glow.length_squared() <= 1e-6 {
                        continue;
                    }
                    let dst = row_off + lx;
                    if sid != u32::MAX {
                        depth_band[dst] = tile_z[local_i];
                        let s = &ctx.spheres[sid as usize];
                        let p_world = ctx.inv_view.transform_point3(tile_hit_p[local_i]);
                        let n_world = ctx
                            .inv_view_rot
                            .mul_vec3(tile_hit_n[local_i])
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
