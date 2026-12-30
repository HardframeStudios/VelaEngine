//! Shadow audit probes (CPU). One command per probe:
//! cargo run --release --example audit_shadows -- <revision|classify|cascades|bias|penumbra|cache|all>
use anyhow::{Context, Result, bail};
use std::time::Instant;
use vela::{
    lighting::{
        CameraSliceInput, LightingSettings, STAGE_CSM, STAGE_SHADOW_CACHE, SceneLightingExtractor,
        SunLight,
        cache::{CascadeCacheConfig, ShadowCache},
        csm::{self, CascadeConfig, build_cascades},
    },
    prelude::*,
};

const W: u32 = 1920;
const H: u32 = 1080;
/// Garden: `examples/garden_sim/world.rs` SUN_AZIMUTH / SUN_ELEVATION.
const SUN_AZ: f32 = -1.277;
const SUN_EL: f32 = 0.156;

fn garden_sun() -> Vec3 {
    let (sa, ca) = SUN_AZ.sin_cos();
    let (se, ce) = SUN_EL.sin_cos();
    Vec3::new(ce * ca, se, ce * sa).normalize()
}

/// Garden `LightingSettings.csm` (examples/garden.rs:314-325).
fn garden_csm() -> CascadeConfig {
    // AUDIT_PCF caps the PCSS radius (texels) that the page containment test reserves.
    let pcf = std::env::var("AUDIT_PCF")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CascadeConfig::default().pcf_radius_texels);
    CascadeConfig {
        pcf_radius_texels: pcf,
        ..garden_csm_base()
    }
}

fn garden_csm_base() -> CascadeConfig {
    CascadeConfig {
        max_distance: 108.,
        caster_back_distance: 112.,
        distribution_ratio: 2.25,
        transition_fraction: 0.26,
        ..CascadeConfig::default()
    }
}

fn settings() -> LightingSettings {
    LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE,
        ..Default::default()
    }
}

fn main() -> Result<()> {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let all = which == "all";
    if all || which == "revision" {
        revision()?;
    }
    if all || which == "classify" {
        classify()?;
    }
    if all || which == "cascades" {
        cascades()?;
    }
    if all || which == "bias" {
        bias()?;
    }
    if all || which == "penumbra" {
        penumbra()?;
    }
    if all || which == "cache" {
        cache_walk()?;
    }
    if all || which == "sun" {
        sun_epsilon()?;
    }
    if all || which == "stability" {
        stability()?;
    }
    if all || which == "splits" {
        splits()?;
    }
    Ok(())
}

/// Scene with a camera, `statics` static boxes on a grid and `movables` movable boxes.
struct World {
    scene: Scene,
    cam: Object,
    statics: Vec<Object>,
    movables: Vec<Object>,
    parent: Object,
    child: Object,
}

fn world(statics: usize, movables: usize, spread: f32) -> Result<World> {
    let mut scene = Scene::new();
    scene.reserve(statics + movables + 8);
    let cam = scene
        .add("cam")
        .at(0.0, 2.0, 0.0)
        .look_at(Vec3::new(0.0, 0.0, -40.0))
        .with(Camera::perspective(61., 0.055, 2000.))
        .id();
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let side = (statics.max(1) as f32).sqrt().ceil() as usize;
    let mut s = Vec::with_capacity(statics);
    for i in 0..statics {
        let (x, z) = ((i % side) as f32, (i / side) as f32);
        let p = Vec3::new(
            (x / side as f32 - 0.5) * spread,
            0.5,
            -(z / side as f32) * spread,
        );
        s.push(
            scene
                .add("s")
                .at(p.x, p.y, p.z)
                .with(Mesh::new(cube.clone(), Vec3::ONE).as_static())
                .id(),
        );
    }
    let mut m = Vec::with_capacity(movables);
    let mside = (movables.max(1) as f32).sqrt().ceil() as usize;
    for i in 0..movables {
        let (x, z) = ((i % mside) as f32, (i / mside) as f32);
        let p = Vec3::new(
            (x / mside as f32 - 0.5) * spread,
            1.5,
            -(z / mside as f32) * spread - 0.3,
        );
        m.push(
            scene
                .add("m")
                .at(p.x, p.y, p.z)
                .with(Mesh::new(cube.clone(), Vec3::ONE))
                .id(),
        );
    }
    let parent = scene.add("parent").at(3.0, 0.0, -8.0).id();
    let child = scene
        .child(parent, "child")?
        .with(Mesh::new(cube, Vec3::ONE).as_static())
        .id();
    Ok(World {
        scene,
        cam,
        statics: s,
        movables: m,
        parent,
        child,
    })
}

/// L-3 / L-6 re-check: which edits bump `static_revision`, and what a frame costs.
fn revision() -> Result<()> {
    println!("== revision (L-3 stale static cache, L-6 scan cost) ==");
    let mut w = world(64, 64, 40.)?;
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    let st = settings();
    let sun = SunLight {
        direction: garden_sun(),
        ..SunLight::default()
    };
    let frame = |w: &mut World,
                 view: &mut RenderList,
                 ex: &mut SceneLightingExtractor|
     -> Result<(u64, u32)> {
        view.capture(&mut w.scene, w.cam, W, H)?;
        ex.extract(&w.scene, view, sun, &st, W, H);
        ex.confirm_shadows_rendered(1);
        Ok((ex.static_revision, ex.telemetry.cache_misses_frame))
    };
    frame(&mut w, &mut view, &mut ex)?;
    frame(&mut w, &mut view, &mut ex)?;
    type Edit = fn(&mut World) -> Result<()>;
    let edits: [(&str, Edit); 10] = [
        ("move movable (control: no bump)", |w| {
            w.scene.transform_mut(w.movables[0])?.position.x += 0.3;
            Ok(())
        }),
        ("material-only edit (control: no bump)", |w| {
            if let Some(m) = w.scene.get_mut::<Mesh>(w.statics[1]) {
                m.material.roughness = 0.11;
            }
            Ok(())
        }),
        ("get_mut static geometry", |w| {
            let g = Geometry::box_geometry(6.0, 1.0, 1.0)?;
            if let Some(m) = w.scene.get_mut::<Mesh>(w.statics[2]) {
                m.set_geometry(g);
            }
            Ok(())
        }),
        ("get_mut static cast_shadows=false", |w| {
            if let Some(m) = w.scene.get_mut::<Mesh>(w.statics[3]) {
                m.cast_shadows = false;
            }
            Ok(())
        }),
        ("take+insert static Mesh (same count)", |w| {
            let g = Geometry::box_geometry(1.0, 7.0, 1.0)?;
            w.scene.take::<Mesh>(w.statics[4]);
            w.scene
                .insert(w.statics[4], Mesh::new(g, Vec3::ONE).as_static())?;
            Ok(())
        }),
        ("hide static caster", |w| {
            w.scene.set_visible(w.statics[5], false)?;
            Ok(())
        }),
        ("show static caster", |w| {
            w.scene.set_visible(w.statics[5], true)?;
            Ok(())
        }),
        ("move parent of static child", |w| {
            w.scene.transform_mut(w.parent)?.position.x += 2.0;
            Ok(())
        }),
        ("remove static caster", |w| {
            w.scene.remove(w.statics[6])?;
            Ok(())
        }),
        ("static_caster -> movable", |w| {
            if let Some(m) = w.scene.get_mut::<Mesh>(w.child) {
                m.static_caster = false;
            }
            Ok(())
        }),
    ];
    for (name, edit) in edits {
        let before = ex.static_revision;
        edit(&mut w)?;
        let (rev, misses) = frame(&mut w, &mut view, &mut ex)?;
        let (_, misses2) = frame(&mut w, &mut view, &mut ex)?;
        println!(
            "{name:<40} rev {before}->{rev}  misses this frame {misses}, next frame {misses2}"
        );
    }

    // L-6: per-frame cost with N static meshes while movables animate.
    for statics in [56_518usize, 113_776] {
        let mut w = world(statics, 2048, 400.)?;
        let mut view = RenderList::new();
        let mut ex = SceneLightingExtractor::new();
        for _ in 0..3 {
            frame(&mut w, &mut view, &mut ex)?;
        }
        let mut refresh = Vec::with_capacity(60);
        let mut extract = Vec::with_capacity(60);
        for f in 0..60 {
            for (k, &m) in w.movables.iter().enumerate().take(256) {
                w.scene.transform_mut(m)?.position.y = 1.5 + 0.01 * ((f + k) % 7) as f32;
            }
            view.capture(&mut w.scene, w.cam, W, H)?;
            let mut probe = SceneLightingExtractor::new();
            std::mem::swap(&mut probe, &mut ex);
            let t0 = Instant::now();
            let rev = probe.refresh_static_revision_with_table(&w.scene, Some(&view.table));
            refresh.push(t0.elapsed().as_secs_f64() * 1e6);
            std::mem::swap(&mut probe, &mut ex);
            let _ = rev;
            let t1 = Instant::now();
            ex.extract(&w.scene, &view, sun, &st, W, H);
            extract.push(t1.elapsed().as_secs_f64() * 1e6);
            ex.confirm_shadows_rendered(1);
        }
        let (r, e) = (stats(&mut refresh), stats(&mut extract));
        println!(
            "L-6 {statics} static + 2048 movable (256 moving): refresh_static_revision median {:.1} us [p10 {:.1} p90 {:.1}] ; full extract median {:.1} us [p10 {:.1} p90 {:.1}]",
            r.1, r.0, r.2, e.1, e.0, e.2
        );
    }
    Ok(())
}

fn stats(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    (at(0.1), at(0.5), at(0.9))
}

fn lists(ex: &SceneLightingExtractor) -> Vec<Vec<u32>> {
    ex.movable_lists.iter().map(|l| l.rows.clone()).collect()
}

/// 63eee4e: parallel per-cascade movable classification vs inline, and fast path vs full path.
fn classify() -> Result<()> {
    println!("== classify (63eee4e parallel cascade classification) ==");
    let mut w = world(256, 6000, 260.)?;
    // Hide a few movables: they must never appear as casters.
    for &m in w.movables.iter().step_by(97) {
        w.scene.set_visible(m, false)?;
    }
    let hidden: Vec<u32> = {
        let col = w.scene.components.get::<Mesh>().context("mesh column")?;
        w.movables
            .iter()
            .step_by(97)
            .filter_map(|o| col.sparse.get(o.index()).copied())
            .collect()
    };
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    let st = settings();
    let sun = SunLight {
        direction: garden_sun(),
        ..SunLight::default()
    };
    for _ in 0..3 {
        view.capture(&mut w.scene, w.cam, W, H)?;
        ex.extract(&w.scene, &view, sun, &st, W, H);
        ex.confirm_shadows_rendered(1);
    }
    let mut mismatches = 0usize;
    let mut fast_vs_full = 0usize;
    let mut checked = 0usize;
    let mut par_t = Vec::with_capacity(200);
    let mut seq_t = Vec::with_capacity(200);
    for f in 0..200 {
        for (k, &m) in w.movables.iter().enumerate() {
            if k % 3 == f % 3 {
                w.scene.transform_mut(m)?.position.y = 1.5 + 0.02 * (f % 11) as f32;
            }
        }
        view.capture(&mut w.scene, w.cam, W, H)?;
        let t0 = Instant::now();
        ex.extract(&w.scene, &view, sun, &st, W, H);
        par_t.push(t0.elapsed().as_secs_f64() * 1e6);
        if ex.cache_plan.rebuild_static_mask != 0 {
            bail!("expected 4/4 cache hits on frame {f}");
        }
        // Second parallel call on the same frame: `guard` now sees unchanged content,
        // so compare like with like (par2 vs inline), both after one warm call.
        ex.extract(&w.scene, &view, sun, &st, W, H);
        let par = lists(&ex);
        // Same frame, forced inline: parallel_workers runs every job on this thread.
        vela::workers::IS_POOL_WORKER.with(|c| c.set(true));
        let t1 = Instant::now();
        ex.extract(&w.scene, &view, sun, &st, W, H);
        seq_t.push(t1.elapsed().as_secs_f64() * 1e6);
        vela::workers::IS_POOL_WORKER.with(|c| c.set(false));
        let seq = lists(&ex);
        ex.extract(&w.scene, &view, sun, &st, W, H);
        let par3 = lists(&ex);
        mismatches += usize::from(par != seq || par3 != par);
        checked += 1;
        if f % 20 == 0 {
            // Full path: invalidate -> every cascade rebuilds -> no fast path.
            let mut full = SceneLightingExtractor::new();
            full.extract(&w.scene, &view, sun, &st, W, H);
            // Same guard as the fast path's steady state: second call with unchanged content.
            full.shadow_content = ex.shadow_content;
            full.invalidate_static_shadows();
            full.extract(&w.scene, &view, sun, &st, W, H);
            if lists(&full) != par {
                fast_vs_full += 1;
                for (c, (a, b)) in par.iter().zip(lists(&full).iter()).enumerate() {
                    println!(
                        "  frame {f} c{c}: fast {} rows, full {} rows",
                        a.len(),
                        b.len()
                    );
                }
            }
        }
    }
    let leaked = ex
        .movable_lists
        .iter()
        .flat_map(|l| l.rows.iter())
        .filter(|r| {
            let row = **r as usize;
            hidden.contains(&(row as u32))
        })
        .count();
    let counts: Vec<usize> = ex.movable_lists.iter().map(|l| l.rows.len()).collect();
    let (p, s) = (stats(&mut par_t), stats(&mut seq_t));
    println!(
        "parallel vs inline lists: {mismatches} mismatching frames of {checked}; fast vs full path: {fast_vs_full} mismatching of 10; per-cascade movable rows {counts:?}; hidden rows in lists (row-id heuristic) {leaked}"
    );
    println!(
        "extract (6000 movables, 4/4 hits): parallel median {:.1} us [p10 {:.1} p90 {:.1}], inline median {:.1} us [p10 {:.1} p90 {:.1}]",
        p.1, p.0, p.2, s.1, s.0, s.2
    );
    Ok(())
}

/// Engine-identical camera input: a real `Camera::perspective(61, 0.055, 2000)` captured at W x H.
struct CamRig {
    scene: Scene,
    cam: Object,
    view: RenderList,
}

impl CamRig {
    fn new() -> Self {
        let mut scene = Scene::new();
        let cam = scene
            .add("cam")
            .with(Camera::perspective(61., 0.055, 2000.))
            .id();
        Self {
            scene,
            cam,
            view: RenderList::new(),
        }
    }
    fn input(&mut self, eye: Vec3, yaw: f32, pitch: f32) -> Result<CameraSliceInput> {
        let fwd = Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        );
        let t = self.scene.transform_mut(self.cam)?;
        t.position = eye;
        t.look_at(eye + fwd, Vec3::Y);
        self.view.capture(&mut self.scene, self.cam, W, H)?;
        Ok(vela::lighting::camera_slice_from_view(&self.view))
    }
}

fn garden_camera(eye: Vec3, yaw: f32, pitch: f32) -> Result<CameraSliceInput> {
    CamRig::new().input(eye, yaw, pitch)
}

/// Texel size, coverage and perspective aliasing of the garden cascade set.
fn cascades() -> Result<()> {
    println!(
        "== cascades (garden: 108 m, ratio 2.25, transition 0.26, 2048^2, fov 61 deg, {W}x{H}) =="
    );
    let cfg = garden_csm();
    let cam = garden_camera(Vec3::new(0., 1.7, 0.), 0.3, -0.05)?;
    let set = build_cascades(&cam, garden_sun(), &cfg);
    let tan_v = (61f32.to_radians() * 0.5).tan();
    // World size of one screen pixel at view depth z.
    let pixel = |z: f32| 2.0 * z * tan_v / H as f32;
    println!(
        "c | split_near fade raw_far split_far (m) | radius m | texel mm | texel/pixel @near @far | footprint/box area"
    );
    for (i, s) in set.slices.iter().take(set.count).enumerate() {
        let near = s.split_near.max(0.055);
        // Fraction of the 2r x 2r map covered by the slice's light-space footprint (8 corners hull, area by polygon).
        let area = footprint_area(&cam, s);
        println!(
            "{i} | {:.3} {:.2} {:.2} {:.2} | {:.2} | {:.2} | {:.1} {:.2} | {:.3}",
            s.split_near,
            s.fade_plane,
            s.raw_far,
            s.split_far,
            s.radius,
            s.texel_size * 1e3,
            s.texel_size / pixel(near),
            s.texel_size / pixel(s.split_far),
            area / (4.0 * s.radius * s.radius)
        );
    }
    // Worst under-sampling over depth (max texel/pixel of the *selected* cascade, at its start),
    // ignoring c0 near the near plane (< 0.5 m), for the shipped ratio and a sweep.
    let worst = |ratio: f32| -> (f32, [f32; 4]) {
        let c = CascadeConfig {
            distribution_ratio: ratio,
            ..cfg
        };
        let set = build_cascades(&cam, garden_sun(), &c);
        let mut per = [0f32; 4];
        for (i, s) in set.slices.iter().take(set.count).enumerate() {
            let start = if i == 0 {
                0.5
            } else {
                set.slices[i - 1].split_far
            };
            per[i] = s.texel_size / pixel(start.max(0.5));
        }
        (per.iter().copied().fold(0., f32::max), per)
    };
    for r in [1.5f32, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0] {
        let (m, per) = worst(r);
        println!(
            "ratio {r:.2}: texel/pixel at each cascade's first selected depth {:.2} {:.2} {:.2} {:.2}  max {m:.2}",
            per[0], per[1], per[2], per[3]
        );
    }
    Ok(())
}

/// Area of the convex hull of the 8 slice corners projected to light space.
fn footprint_area(cam: &CameraSliceInput, s: &csm::CascadeSlice) -> f32 {
    let inv = cam.projection.inverse();
    let world = cam.view.inverse();
    let mut pts = Vec::with_capacity(8);
    for i in 0..8 {
        let z = if i < 4 {
            s.split_near.max(0.055)
        } else {
            s.split_far
        };
        let h = cam.projection * Vec4::new(0., 0., -z, 1.);
        let x = if i & 1 == 0 { -h.w } else { h.w };
        let y = if i & 2 == 0 { -h.w } else { h.w };
        let v = inv * Vec4::new(x, y, h.z, h.w);
        let p = world.transform_point3(v.truncate() / v.w);
        let q = s.basis.transpose() * p;
        pts.push(Vec2::new(q.x, q.y));
    }
    hull_area(&mut pts)
}

fn hull_area(p: &mut [Vec2]) -> f32 {
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut h: Vec<Vec2> = Vec::with_capacity(2 * p.len());
    for pass in 0..2 {
        let start = h.len();
        let it: Vec<Vec2> = if pass == 0 {
            p.to_vec()
        } else {
            p.iter().rev().copied().collect()
        };
        for q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0. {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    let n = h.len();
    (0..n)
        .map(|i| h[i].perp_dot(h[(i + 1) % n]))
        .sum::<f32>()
        .abs()
        * 0.5
}

/// Exact 1-D port of `forward_lit.glsl::sample_cascade_tent4` (9-tap branch, spread > 1.15)
/// in the sun's vertical plane: light-space u (perpendicular to the sun ray) and z (toward the sun).
struct Map1d {
    t: f32,
    origin: f32,
    depth: Vec<f32>,
}

impl Map1d {
    fn new(t: f32, origin: f32, n: usize, surf: impl Fn(f32) -> f32) -> Self {
        let mut depth = Vec::with_capacity(n);
        depth.extend((0..n).map(|j| surf(origin + (j as f32 + 0.5) * t)));
        Self { t, origin, depth }
    }
    /// Bilinear-filtered `GreaterEqual` comparison at texel-space x (texel j centre at j + 0.5 - 0.5 = j).
    fn cmp(&self, x: f32, ref_z: f32) -> f32 {
        let i0 = x.floor();
        let a = x - i0;
        let at = |i: f32| {
            let j = i as isize;
            self.depth
                .get(usize::try_from(j).unwrap_or(usize::MAX))
                .map_or(1.0, |&d| if ref_z >= d { 1.0 } else { 0.0 })
        };
        (1.0 - a) * at(i0) + a * at(i0 + 1.0)
    }
    /// Receiver-plane depth bias: each tap compares against the receiver plane
    /// extrapolated to the tap centre (`slope` = dz/du of the receiver in world units).
    fn tent9_rpdb(&self, u: f32, ref_z: f32, slope: f32) -> f32 {
        let tc = (u - self.origin) / self.t - 0.5;
        let base = tc.floor();
        let f = tc - base;
        let (w0, w1, w2) = (3.0 - 2.0 * f, 5.0, 1.0 + 2.0 * f);
        let offs = [-1.0 - (1.0 - f) / w0, (2.0 + f) * 0.2, 2.0 + f / w2];
        let r = |o: f32| ref_z + slope * (base + o - tc) * self.t;
        (w0 * self.cmp(base + offs[0], r(offs[0]))
            + w1 * self.cmp(base + offs[1], r(offs[1]))
            + w2 * self.cmp(base + offs[2], r(offs[2])))
            / 9.0
    }
    /// 9-tap separable tent (R = 3 texels); the second axis is constant here.
    fn tent9(&self, u: f32, ref_z: f32) -> f32 {
        let tc = (u - self.origin) / self.t - 0.5;
        let base = tc.floor();
        let f = tc - base;
        let (w0, w1, w2) = (3.0 - 2.0 * f, 5.0, 1.0 + 2.0 * f);
        let off0 = -1.0 - (1.0 - f) / w0;
        let off1 = (2.0 + f) * 0.2;
        let off2 = 2.0 + f / w2;
        (w0 * self.cmp(base + off0, ref_z)
            + w1 * self.cmp(base + off1, ref_z)
            + w2 * self.cmp(base + off2, ref_z))
            / 9.0
    }
}

struct BiasCtx {
    texel: f32,
    cam_dist: f32,
    inv_fx: f32,
    cfg: CascadeConfig,
}

/// Biased lookup of world point (x, y) with normal (nx, ny) in the sun plane; returns (u, ref_z).
fn biased(ctx: &BiasCtx, l: Vec2, p: Vec2, n: Vec2) -> (f32, f32) {
    let uaxis = Vec2::new(-l.y, l.x);
    let nl = n.dot(l);
    let dist_bias = (ctx.cfg.normal_bias * ctx.cam_dist * ctx.inv_fx).max(0.0002);
    let offset_len = dist_bias.max(ctx.texel * ctx.cfg.texel_normal_bias);
    let perp = n - l * nl;
    let n_perp = if perp.length() > 1e-4 {
        perp.normalize()
    } else {
        n
    };
    let slope = (1.0 - nl * nl).max(0.).sqrt();
    let bp = p + n_perp * (offset_len * slope.max(0.25)) + l * (ctx.texel * 0.25);
    let ref_z = bp.dot(l) + ctx.cfg.receiver_depth_bias * ctx.texel;
    (bp.dot(uaxis), ref_z)
}

fn bias() -> Result<()> {
    println!(
        "== bias: exact 1-D port of sample_cascade_tent4 (9-tap), garden sun elevation {:.1} deg ==",
        SUN_EL.to_degrees()
    );
    let cfg = garden_csm();
    let cam = garden_camera(Vec3::new(0., 1.7, 0.), 0.3, -0.05)?;
    let set = build_cascades(&cam, garden_sun(), &cfg);
    let inv_fx = 1.0 / cam.projection.x_axis.x.abs();
    let e = SUN_EL;
    let l = Vec2::new(e.cos(), e.sin()); // x toward the sun azimuth, y up
    let uaxis = Vec2::new(-l.y, l.x);
    println!(
        "c | texel mm | dist m | depth bias along l (mm) | normal offset (mm) | flat ground lit vis (min/mean over 256 phases) | wall contact leak (m) | 30deg slope away vis"
    );
    for (i, s) in set.slices.iter().take(set.count).enumerate() {
        for dist in [s.split_near.max(0.5), s.raw_far] {
            let ctx = BiasCtx {
                texel: s.texel_size,
                cam_dist: dist,
                inv_fx,
                cfg,
            };
            let t = s.texel_size;
            let off = (cfg.normal_bias * dist * inv_fx)
                .max(0.0002)
                .max(t * cfg.texel_normal_bias);
            // Flat ground: z(u) = -u cot e  (u = -x sin e, z = x cos e).
            let ground = |u: f32| -u / e.tan();
            let n = 4096usize;
            let org = -(n as f32) * 0.5 * t;
            let map = Map1d::new(t, org, n, ground);
            let (mut vmin, mut vsum) = (1f32, 0f32);
            for k in 0..256 {
                let x = -(k as f32) * t / 256.0 * 1.37;
                let (u, rz) = biased(&ctx, l, Vec2::new(x, 0.), Vec2::Y);
                let v = map.tent9(u, rz);
                vmin = vmin.min(v);
                vsum += v;
            }
            // Wall of height 4 m at x = 0 (shadow side x < 0): stored z = max(ground, wall).
            let hgt = 4.0f32;
            let wall = |u: f32| {
                let g = -u / e.tan();
                if (0.0..=hgt * e.cos()).contains(&u) {
                    g.max(u * e.tan())
                } else {
                    g
                }
            };
            let wmap = Map1d::new(t, org, n, wall);
            let mut leak = 0f32;
            let mut x = -0.0005f32;
            while x > -3.0 {
                let (u, rz) = biased(&ctx, l, Vec2::new(x, 0.), Vec2::Y);
                if wmap.tent9(u, rz) >= 0.5 {
                    leak = -x;
                }
                x -= 0.0005;
            }
            // 30-degree slope facing away from the sun: normal tilted away by 30 deg.
            let ang = 30f32.to_radians();
            let nrm = Vec2::new(-ang.sin(), ang.cos());
            let slope_dir = Vec2::new(nrm.y, -nrm.x); // along the surface
            // Light-space depth of the tilted plane through origin as a function of u.
            let su = slope_dir.dot(uaxis);
            let sz = slope_dir.dot(l);
            let smap = Map1d::new(t, org, n, |u| u / su * sz);
            let mut smin = 1f32;
            for k in 0..256 {
                let p = slope_dir * (k as f32 * t / 256.0 * 1.37);
                let (u, rz) = biased(&ctx, l, p, nrm);
                smin = smin.min(smap.tent9(u, rz));
            }
            let nl_s = nrm.dot(l).max(0.);
            println!(
                "{i} | {:.2} | {:.2} | {:.1} | {:.1} | {:.3} / {:.3} | {:.3} | vis {:.3} (N.L {:.3})",
                t * 1e3,
                dist,
                (cfg.receiver_depth_bias + 0.25) * t * 1e3,
                off * 1e3,
                vmin,
                vsum / 256.0,
                leak,
                smin,
                nl_s
            );
        }
    }
    // Receiver-plane depth bias (per-tap reference), with the shipped biases and with smaller ones.
    println!("-- with receiver-plane depth bias (per-tap ref_z), flat ground + 4 m wall --");
    println!("variant | c | dist m | flat ground vis min/mean | wall leak m");
    for (name, tnb, rdb) in [
        ("shipped biases + RPDB", 1.35f32, 1.5f32),
        ("RPDB, texel_normal_bias 0.5, depth bias 0.5", 0.5, 0.5),
    ] {
        for (i, s) in set.slices.iter().take(set.count).enumerate() {
            let dist = s.split_near.max(0.5);
            let mut c2 = cfg;
            c2.texel_normal_bias = tnb;
            c2.receiver_depth_bias = rdb;
            let ctx = BiasCtx {
                texel: s.texel_size,
                cam_dist: dist,
                inv_fx,
                cfg: c2,
            };
            let t = s.texel_size;
            let n = 4096usize;
            let org = -(n as f32) * 0.5 * t;
            let ground_slope = -1.0 / e.tan();
            let map = Map1d::new(t, org, n, |u| -u / e.tan());
            let (mut vmin, mut vsum) = (1f32, 0f32);
            for k in 0..256 {
                let x = -(k as f32) * t / 256.0 * 1.37;
                let (u, rz) = biased(&ctx, l, Vec2::new(x, 0.), Vec2::Y);
                let v = map.tent9_rpdb(u, rz, ground_slope);
                vmin = vmin.min(v);
                vsum += v;
            }
            let hgt = 4.0f32;
            let wmap = Map1d::new(t, org, n, |u: f32| {
                let g = -u / e.tan();
                if (0.0..=hgt * e.cos()).contains(&u) {
                    g.max(u * e.tan())
                } else {
                    g
                }
            });
            let mut leak = 0f32;
            let mut x = -0.0005f32;
            while x > -3.0 {
                let (u, rz) = biased(&ctx, l, Vec2::new(x, 0.), Vec2::Y);
                if wmap.tent9_rpdb(u, rz, ground_slope) >= 0.5 {
                    leak = -x;
                }
                x -= 0.0005;
            }
            println!(
                "{name} | {i} | {dist:.2} | {vmin:.3} / {:.3} | {leak:.3}",
                vsum / 256.0
            );
        }
    }
    Ok(())
}

fn penumbra() -> Result<()> {
    println!("== penumbra: fixed 9-tap tent (R = 3 texels) vs a disc sun ==");
    let cfg = garden_csm();
    let cam = garden_camera(Vec3::new(0., 1.7, 0.), 0.3, -0.05)?;
    let set = build_cascades(&cam, garden_sun(), &cfg);
    // 10-90 % width of a step convolved with a tent of half-width R: 2 R (1 - sqrt(0.2)).
    let tent_w = |r: f32| 2.0 * r * (1.0 - 0.2f32.sqrt());
    // 10-90 % width of a step convolved with a uniform disc of angular radius a at blocker distance d:
    // solve CDF of the chord-length distribution numerically.
    let disc_w = |radius: f32| -> f32 {
        let cdf = |x: f32| -> f32 {
            // fraction of a unit disc with coordinate < x (x in [-1, 1])
            let x = x.clamp(-1.0, 1.0);
            (x * (1.0 - x * x).sqrt() + x.asin() + std::f32::consts::FRAC_PI_2)
                / std::f32::consts::PI
        };
        let solve = |target: f32| {
            let (mut lo, mut hi) = (-1f32, 1f32);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if cdf(mid) < target {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            lo
        };
        (solve(0.9) - solve(0.1)) * radius
    };
    let sun_real = 0.004_65f32; // rad, angular radius of the Sun
    let fog_sun = 0.021f32; // garden FogSettings::sun_angular_radius
    println!(
        "c | texel mm | PCF 10-90% width (mm, light space) | blocker distance at which a real sun gives the same width (m) | same for garden fog sun 0.021 rad (m)"
    );
    let mut prev = 0f32;
    for (i, s) in set.slices.iter().take(set.count).enumerate() {
        let w = tent_w(3.0) * s.texel_size;
        let d_real = w / disc_w(sun_real);
        let d_fog = w / disc_w(fog_sun);
        let jump = if prev > 0. { w / prev } else { 1. };
        prev = w;
        println!(
            "{i} | {:.2} | {:.1} (x{:.2} vs previous cascade) | {:.2} | {:.2}",
            s.texel_size * 1e3,
            w * 1e3,
            jump,
            d_real,
            d_fog
        );
    }
    for d in [0.1f32, 0.5, 2.0, 10.0, 40.0] {
        println!(
            "real sun, blocker {d:>5.1} m: physical 10-90% width {:.1} mm",
            disc_w(sun_real) * d * 1e3
        );
    }
    Ok(())
}

/// Garden-like camera walk + turn: how much coarser are the texels the shader actually uses
/// (cached padded page) than the live fitted cascade, and how often does each layer rebuild.
fn cache_walk() -> Result<()> {
    println!("== cache: texel inflation of cached pages over a walk/turn path ==");
    let cfg = garden_csm();
    let cache_cfg = CascadeCacheConfig::default();
    let mut cache = ShadowCache::new();
    let sun = garden_sun();
    let frames = 1800usize;
    let mut rig = CamRig::new();
    let mut ratio: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(frames));
    let mut misses = [0u32; 4];
    for f in 0..frames {
        let tt = f as f32 / 60.0;
        // 1.4 m/s walk with a slow 20 deg/s sinusoidal look-around.
        let eye = Vec3::new(1.4 * tt * 0.6, 1.7, -1.4 * tt * 0.8);
        let yaw = 0.35 * (tt * 0.9).sin() * 2.0;
        let cam = rig.input(eye, yaw, -0.06)?;
        let live = build_cascades(&cam, sun, &cfg);
        let mut set = live;
        let plan = cache.evaluate_view(&cache_cfg, &cfg, sun, 1, &mut set, Some(&cam));
        cache.confirm_rendered(plan.rebuild_static_mask, 1);
        for c in 0..set.count {
            ratio[c].push(f64::from(
                set.slices[c].texel_size / live.slices[c].texel_size,
            ));
            if plan.rebuild_static_mask & (1 << c) != 0 {
                misses[c] += 1;
            }
        }
    }
    for c in 0..4 {
        let s = stats(&mut ratio[c]);
        let mean = ratio[c].iter().sum::<f64>() / ratio[c].len() as f64;
        println!(
            "c{c}: used/live texel size p10 {:.3} median {:.3} p90 {:.3} mean {:.3} (area x{:.2}); static rebuilds {} / {frames}",
            s.0,
            s.1,
            s.2,
            mean,
            mean * mean,
            misses[c]
        );
    }
    Ok(())
}

/// The cache keeps the old light basis while the sun turns by up to acos(sun_cos_epsilon).
/// Shadow geometry follows the old sun; N.L and the normal offset follow the new one.
fn sun_epsilon() -> Result<()> {
    println!("== sun: cached light basis under sun motion ==");
    let cfg = garden_csm();
    let cache_cfg = CascadeCacheConfig::default();
    let cam = garden_camera(Vec3::new(0., 1.7, 0.), 0.3, -0.05)?;
    let max_angle = cache_cfg.sun_cos_epsilon.acos();
    println!(
        "sun_cos_epsilon {} -> max reused sun error {:.4} rad ({:.3} deg)",
        cache_cfg.sun_cos_epsilon,
        max_angle,
        max_angle.to_degrees()
    );
    for el_deg in [8.94f32, 20.0, 45.0] {
        let el = el_deg.to_radians();
        let dir = |e: f32| {
            let (sa, ca) = SUN_AZ.sin_cos();
            let (se, ce) = e.sin_cos();
            Vec3::new(ce * ca, se, ce * sa).normalize()
        };
        let mut cache = ShadowCache::new();
        let mut set = build_cascades(&cam, dir(el), &cfg);
        let p = cache.evaluate_view(&cache_cfg, &cfg, dir(el), 1, &mut set, Some(&cam));
        cache.confirm_rendered(p.rebuild_static_mask, 1);
        // Raise the sun step by step until the cache misses.
        let mut de = 0f32;
        let mut last_hit = 0f32;
        while de < 0.01 {
            de += 0.000_05;
            let mut s2 = build_cascades(&cam, dir(el + de), &cfg);
            let p2 = cache.evaluate_view(&cache_cfg, &cfg, dir(el + de), 1, &mut s2, Some(&cam));
            cache.confirm_rendered(p2.rebuild_static_mask, 1);
            if p2.hit_mask == 0b1111 {
                last_hit = de;
            } else {
                break;
            }
        }
        // Ground shadow tip of a vertical caster of height h: x = h / tan(e).
        let tip = |h: f32| h / el.tan() - h / (el + last_hit).tan();
        println!(
            "elevation {el_deg:5.2} deg: last 4/4 hit at +{:.4} rad; ground shadow-tip error then {:.2} m (h = 5 m), {:.2} m (h = 20 m); c0 texel on ground {:.1} mm",
            last_hit,
            tip(5.0),
            tip(20.0),
            set.slices[0].texel_size / el.sin() * 1e3
        );
    }
    Ok(())
}

/// Texel-grid stability: projected texel coordinates of fixed world points must move by
/// whole texels between frames (no sub-texel swimming), with and without the cache.
fn stability() -> Result<()> {
    println!("== stability: sub-texel drift of fixed world points between frames ==");
    let cfg = garden_csm();
    let cache_cfg = CascadeCacheConfig::default();
    let sun = garden_sun();
    let pts = [
        Vec3::new(3.1, 0.0, -7.3),
        Vec3::new(-20.4, 2.2, -41.7),
        Vec3::new(55.5, 1.0, -80.9),
    ];
    for (label, origin) in [
        ("near origin", Vec3::ZERO),
        ("1 km from origin", Vec3::new(1000., 0., -1000.)),
        ("8 km from origin", Vec3::new(8000., 0., -8000.)),
    ] {
        let mut rig = CamRig::new();
        let mut cache = ShadowCache::new();
        let mut prev: Option<[[Vec2; 3]; 4]> = None;
        let mut worst_live = 0f32;
        let mut worst_cached = 0f32;
        let mut prev_cached: Option<[[Vec2; 3]; 4]> = None;
        for f in 0..600 {
            let tt = f as f32 / 60.0;
            let eye = origin + Vec3::new(1.31 * tt, 1.7, -0.97 * tt);
            let cam = rig.input(eye, 0.2 * (tt * 0.7).sin(), -0.05)?;
            let live = build_cascades(&cam, sun, &cfg);
            let mut cached = live;
            let p = cache.evaluate_view(&cache_cfg, &cfg, sun, 1, &mut cached, Some(&cam));
            cache.confirm_rendered(p.rebuild_static_mask, 1);
            let proj = |set: &csm::CascadeSet| -> [[Vec2; 3]; 4] {
                std::array::from_fn(|c| {
                    std::array::from_fn(|k| {
                        let q = set.slices[c]
                            .view_projection
                            .project_point3(origin + pts[k]);
                        Vec2::new(q.x, q.y) * 0.5 * cfg.shadow_size as f32
                    })
                })
            };
            let (a, b) = (proj(&live), proj(&cached));
            let drift = |x: &[[Vec2; 3]; 4], y: &[[Vec2; 3]; 4]| {
                let mut m = 0f32;
                for c in 0..4 {
                    for k in 0..3 {
                        let d = x[c][k] - y[c][k];
                        let fr = (d - d.round()).abs();
                        m = m.max(fr.x).max(fr.y);
                    }
                }
                m
            };
            if let Some(pv) = &prev {
                worst_live = worst_live.max(drift(&a, pv));
            }
            if let Some(pv) = &prev_cached {
                worst_cached = worst_cached.max(drift(&b, pv));
            }
            prev = Some(a);
            prev_cached = Some(b);
        }
        println!(
            "{label}: max sub-texel drift per frame, live cascades {worst_live:.5} texel, cached pages {worst_cached:.5} texel (GPU raster snaps at 1/256 = 0.0039)"
        );
    }
    Ok(())
}

/// Worst texel/pixel ratio over the visible ground range for split ratio x transition.
fn splits() -> Result<()> {
    println!(
        "== splits: worst texel/pixel over [2.58 m (nearest ground at pitch -0.05), 108 m] =="
    );
    let cfg = garden_csm();
    let cam = garden_camera(Vec3::new(0., 1.7, 0.), 0.3, -0.05)?;
    let tan_v = (61f32.to_radians() * 0.5).tan();
    let pixel = |z: f32| 2.0 * z * tan_v / H as f32;
    let eval = |ratio: f32, trans: f32| -> (f32, [f32; 4]) {
        let c = CascadeConfig {
            distribution_ratio: ratio,
            transition_fraction: trans,
            ..cfg
        };
        let set = build_cascades(&cam, garden_sun(), &c);
        let mut per = [0f32; 4];
        for (i, s) in set.slices.iter().take(set.count).enumerate() {
            // A cascade is the sole/first choice from the previous split_far (or 2.58 m).
            let start = if i == 0 {
                2.58
            } else {
                set.slices[i - 1].split_far.max(2.58)
            };
            if start < s.split_far {
                per[i] = s.texel_size / pixel(start);
            }
        }
        (per.iter().copied().fold(0., f32::max), per)
    };
    let (base, per) = eval(2.25, 0.26);
    println!(
        "shipped ratio 2.25 transition 0.26: per cascade {:.2} {:.2} {:.2} {:.2} max {base:.2}",
        per[0], per[1], per[2], per[3]
    );
    let mut best = (f32::MAX, 0., 0., [0f32; 4]);
    for ri in 0..=60 {
        let r = 1.5 + ri as f32 * 0.1;
        for ti in 0..=6 {
            let t = 0.05 + ti as f32 * 0.05;
            let (m, per) = eval(r, t);
            if m < best.0 {
                best = (m, r, t, per);
            }
        }
    }
    println!(
        "best in grid (ratio 1.5..7.5, transition 0.05..0.35): ratio {:.2} transition {:.2}: per cascade {:.2} {:.2} {:.2} {:.2} max {:.2}",
        best.1, best.2, best.3[0], best.3[1], best.3[2], best.3[3], best.0
    );
    let (m, per) = eval(2.25, 0.10);
    println!(
        "ratio 2.25 transition 0.10: per cascade {:.2} {:.2} {:.2} {:.2} max {m:.2}",
        per[0], per[1], per[2], per[3]
    );
    Ok(())
}
