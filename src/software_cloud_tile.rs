//! Per-tile 16×16 analytical sphere rasterization kernel and scratch buffer
//! extracted from [`crate::software::cloud`].

use super::{
    CanvasAccess, ProjectedSphere, ProjectionShard, TileContext, ray_sphere_ortho_x4,
    ray_sphere_perspective_x4, shade_cloud,
};
use crate::{
    cloud::{Sphere, eval_orbital_glow},
    software::srgb,
};
use glam::Vec3;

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

/// Rasterize one 16×16 tile `tid` directly into its disjoint pixel rectangle in `canvas`.
///
/// # Safety
/// `canvas.depth` must be valid for reads and writes of `ctx.width * ctx.height`
/// floats, `canvas.hdr` (when present) for that many Vec3s and `canvas.pixels`
/// for three bytes per texel, with `canvas.width ==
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
            let ndc_y = 1.0 - ((py as f32 + 0.5) * inv_h) * 2.0 - ctx.shift.y;
            let ndc_x = ((px as f32 + 0.5) * inv_w) * 2.0 - 1.0 - ctx.shift.x;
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
                if let Some(hdr) = canvas.hdr {
                    let rgb = super::simd_tile::shade_cloud_hdr(s, n, v, ctx.light, vis);
                    // SAFETY: HDR covers all pixels and this tile exclusively owns `dst`.
                    unsafe {
                        *hdr.add(dst) = rgb + glow;
                    }
                    continue;
                }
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
            } else if let Some(hdr) = canvas.hdr {
                // SAFETY: HDR covers all pixels and this tile exclusively owns `dst`.
                unsafe {
                    *hdr.add(dst) += glow;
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
