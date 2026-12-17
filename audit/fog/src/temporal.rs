//! VF-7 (temporal clamp built from history) and VF-9 (froxel texture vs active-grid mapping).

use glam::Vec3;
use vela_lighting::{
    volumetric::{FogSettings, FroxelFogConfig, GodRayConfig, froxel_slice_from_depth},
    volumetric_layouts::{FogUniformInput, GpuFogUniform},
};

/// `froxel_scatter.glsl:527-536` for one channel: history centre + 4 history neighbours + current.
fn engine_resolve(curr: f32, h_c: f32, nb: [f32; 4], w: f32) -> f32 {
    let samples = [curr, h_c, nb[0], nb[1], nb[2], nb[3]];
    let m1 = samples.iter().sum::<f32>() / 6.0;
    let m2 = samples.iter().map(|v| v * v).sum::<f32>() / 6.0;
    let sig = (m2 - m1 * m1).max(0.0).sqrt();
    let clamped = h_c.clamp(m1 - sig * 1.35, m1 + sig * 1.35);
    curr + (clamped - curr) * w
}

/// Reference resolve: history clamped to the current frame's 3-tap min/max (separate pass).
fn current_box_resolve(curr_nb: [f32; 3], h_c: f32, w: f32) -> f32 {
    let lo = curr_nb.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = curr_nb.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let c = curr_nb[1];
    c + (h_c.clamp(lo, hi) - c) * w
}

pub fn run_temporal() {
    println!("== VF-7 temporal history clamp is built mostly from history (froxel_scatter.glsl:532-535), w = 0.90");
    let w = 0.90f32;
    // A: light switched off; uniform field 1 -> 0.
    let mut h = 1.0f32;
    let (mut n1, mut n5) = (0u32, 0u32);
    for f in 1..=200u32 {
        h = engine_resolve(0.0, h, [h; 4], w);
        if n5 == 0 && h < 0.05 {
            n5 = f;
        }
        if n1 == 0 && h < 0.01 {
            n1 = f;
            break;
        }
    }
    println!(" step 1 -> 0 (light off): engine residual <5% after {n5} frames, <1% after {n1} frames (0.9^n)");
    let mut hb = 1.0f32;
    hb = current_box_resolve([0.0; 3], hb, w);
    println!(" step 1 -> 0 with current-frame box clamp: residual {hb} after 1 frame");
    // B: a shaft 8 froxels wide moving 1 froxel / frame across a 64-froxel row (static camera).
    let n = 64usize;
    let width = 8usize;
    let mut hist_e = vec![0.0f32; n];
    let mut hist_b = vec![0.0f32; n];
    let mut ghost_e = 0.0f32;
    let mut ghost_b = 0.0f32;
    let mut lag_e = 0.0f32;
    for frame in 0..48usize {
        let p = frame % (n - width);
        let curr: Vec<f32> = (0..n).map(|x| if (p..p + width).contains(&x) { 1.0 } else { 0.0 }).collect();
        let at = |v: &[f32], i: isize| v[i.clamp(0, n as isize - 1) as usize];
        let ne: Vec<f32> = (0..n as isize)
            .map(|x| {
                let hc = at(&hist_e, x);
                // y neighbours equal the centre (shaft uniform in y); x neighbours from history.
                engine_resolve(at(&curr, x), hc, [at(&hist_e, x + 1), at(&hist_e, x - 1), hc, hc], w)
            })
            .collect();
        let nb: Vec<f32> = (0..n as isize)
            .map(|x| current_box_resolve([at(&curr, x - 1), at(&curr, x), at(&curr, x + 1)], at(&hist_b, x), w))
            .collect();
        if frame >= 32 {
            ghost_e += ne.iter().zip(&curr).map(|(o, c)| (o - c).max(0.0)).sum::<f32>();
            ghost_b += nb.iter().zip(&curr).map(|(o, c)| (o - c).max(0.0)).sum::<f32>();
            lag_e += ne.iter().zip(&curr).map(|(o, c)| (c - o).max(0.0)).sum::<f32>();
        }
        hist_e = ne;
        hist_b = nb;
    }
    println!(
        " moving shaft (8 wide, 1 froxel/frame), frames 32..47: ghost energy behind shaft = {:.2} shaft-widths (engine) vs {:.2} (current box); missing energy in shaft {:.2} (engine)",
        ghost_e / (16.0 * width as f32),
        ghost_b / (16.0 * width as f32),
        lag_e / (16.0 * width as f32)
    );
}

pub fn run_dynres() {
    println!("== VF-9 froxel lookups use the allocated texture extent, not the active grid");
    let active = [80u32, 30, 32, 4]; // 1280x480 window, z_slices 32
    let alloc = [80u32, 45]; // allocated at 1280x720
    let alloc_z = 64u32; // z_slices was 64 when allocated
    let froxel = FroxelFogConfig {
        z_slices: 32,
        max_distance: 120.0,
        ..FroxelFogConfig::default()
    };
    let u = GpuFogUniform::build(&FogUniformInput {
        fog: FogSettings::default(),
        god_rays: GodRayConfig::default(),
        froxel,
        eye_y: 5.2,
        clear_linear: Vec3::ZERO,
        viewport: [1280, 480],
        froxel_dims: active,
        froxel_alloc: alloc,
        lfv_dims: [1, 1, 5, 0],
        active_vol_mask: 0,
        frame_index: 0,
        camera_near: 0.2,
        camera_far: 600.0,
        orthographic: false,
    });
    println!(
        " GpuFogUniform: camera_depth.w (x scale) = {:.4}, froxel_uv_clamp = ({:.4}, {:.4}), froxel_z_params.w = {:.5}",
        u.camera_depth[3], u.froxel_uv_clamp[0], u.froxel_uv_clamp[1], u.froxel_z_params[3]
    );
    println!(" screen v | texel row read (forward_lit.glsl:272) | correct row");
    for v in [0.1f32, 0.3, 0.5, 0.66, 0.8, 0.99] {
        let vy = v.clamp(0.0, u.froxel_uv_clamp[1]);
        println!(" {v:8.2} | {:36.2} | {:.2}", vy * alloc[1] as f32 - 0.5, v * active[1] as f32 - 0.5);
    }
    let zp = froxel.z_params();
    println!(" depth[m] | texel slice read (w = slice * inv_nz, depth {alloc_z}) | correct slice");
    for d in [2.0f32, 10.0, 40.0, 119.0] {
        let s = froxel_slice_from_depth(zp, d);
        let w = (s * u.froxel_z_params[3]).clamp(0.0, 1.0);
        println!(" {d:8.1} | {:50.2} | {:.2}", w * alloc_z as f32 - 0.5, s - 0.5);
    }
}
