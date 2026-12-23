//! PoCs on the real LightingPipeline.
use crate::rig::*;
use anyhow::{Context, Result};
use std::time::Instant;
use vela::{
    glam::Mat3,
    gpu::wgpu as w,
    lighting::{motion::MotionHistory, volumetric::*, *},
    post::*,
    prelude::*,
};

pub struct Stage<'a> {
    pub rig: &'a Rig,
    pub pipe: LightingPipeline,
    pub target: w::Texture,
    pub view: w::TextureView,
}
impl<'a> Stage<'a> {
    pub fn new(rig: &'a Rig, size: [u32; 2], stages: u32) -> Self {
        let format = w::TextureFormat::Rgba16Float;
        let target = rig.texture(format, size);
        let mut pipe =
            LightingPipeline::new(&rig.device, &rig.queue, format, size[0], size[1], 1024);
        pipe.settings.stages = stages;
        let view = target.create_view(&Default::default());
        Self {
            rig,
            pipe,
            target,
            view,
        }
    }
    pub fn render(&mut self, scene: &mut Scene, camera: Object) -> Result<()> {
        self.pipe
            .render(&self.rig.queue, scene, camera, &self.view)?;
        Ok(())
    }
    pub fn wait(&self) -> Result<()> {
        self.rig.device.poll(w::PollType::wait_indefinitely())?;
        Ok(())
    }
}

fn taa() -> PostSettings {
    let mut s = PostSettings::linear();
    s.temporal.feedback = 0.9;
    s
}

fn copy_key(k: &gpu_volumetric::FroxelHistoryKey) -> gpu_volumetric::FroxelHistoryKey {
    gpu_volumetric::FroxelHistoryKey { ..*k }
}

fn fog_scene() -> Result<(Scene, Object)> {
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.14, 0.24, 0.42);
    let camera = scene
        .add("camera")
        .at(0., 3., 18.)
        .look_at(Vec3::new(0., 2.5, 0.))
        .with(Camera::perspective(55., 0.2, 600.))
        .id();
    scene
        .add("sun")
        .at(60., 30., -50.)
        .with(DirectionalLight::new(Vec3::new(1., 0.63, 0.32), 4.3));
    scene.add("floor").at(0., -0.5, 0.).with(Mesh::new(
        Geometry::box_geometry(120., 1., 120.)?,
        Vec3::splat(0.4),
    ));
    for i in 0..7 {
        scene
            .add("pillar")
            .at(i as f32 * 3. - 9., 4., -4.)
            .with(Mesh::new(
                Geometry::box_geometry(1.2, 8., 1.2)?,
                Vec3::splat(0.5),
            ));
    }
    Ok((scene, camera))
}

pub fn fog_history(rig: &Rig) -> Result<()> {
    let size = [640, 360];
    let stages = STAGE_HDR | STAGE_CSM | STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
    // Returns accepted histories and the last 16 frames.
    let render =
        |jitter: bool, slices: u32, shift: u32, speed: f32| -> Result<(u32, Vec<Vec<Vec3>>)> {
            let (mut scene, camera) = fog_scene()?;
            let mut stage = Stage::new(rig, size, stages);
            stage.pipe.settings.fog = FogSettings::dual_layer_valley(0.03, 1.8, 0.095, 10.);
            stage.pipe.settings.froxel_fog.z_slices = slices;
            stage.pipe.settings.froxel_fog.tile_pixel_shift = shift;
            stage.pipe.settings.froxel_fog.max_distance = 60.;
            stage.pipe.enable_post(if jitter {
                taa()
            } else {
                PostSettings::linear()
            });
            let (mut kept, mut frames) = (0, Vec::with_capacity(16));
            for i in 0..64 {
                scene.transform_mut(camera)?.position.x = speed * i as f32;
                let old = stage
                    .pipe
                    .renderer
                    .volumetric
                    .history_key
                    .as_ref()
                    .map(copy_key);
                stage.render(&mut scene, camera)?;
                let new = stage
                    .pipe
                    .renderer
                    .volumetric
                    .history_key
                    .as_ref()
                    .context("froxel key")?;
                kept += u32::from(old.is_some_and(|old| old.compatible(new)));
                if i >= 48 {
                    frames.push(rig.read_half(&stage.target)?);
                }
            }
            Ok((kept, frames))
        };
    println!(
        "camera | post | froxel history accepted | PSNR vs 128 slices, 4 px tiles | unstable frame-to-frame change"
    );
    for speed in [0., 0.03] {
        for (label, jitter) in [("linear", false), ("TAA", true)] {
            let (kept, image) = render(jitter, 24, 4, speed)?;
            let (_, reference) = render(jitter, 128, 2, speed)?;
            let mut flicker = 0f64;
            for t in 1..16 {
                for i in 0..image[0].len() {
                    let d = (image[t][i].y - image[t - 1][i].y)
                        - (reference[t][i].y - reference[t - 1][i].y);
                    flicker += f64::from(d.abs()) / (15 * image[0].len()) as f64;
                }
            }
            println!(
                "{speed} m/frame | {label} | {kept}/63 | {:.2} | {flicker:.6}",
                psnr(&image[15], &reference[15], |_| true),
            );
        }
    }
    Ok(())
}

fn boxes(wall: Option<f32>) -> Result<(Scene, Object)> {
    let mut scene = Scene::new();
    scene.background = Vec3::splat(0.05);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(60., 0.1, 1000.))
        .id();
    scene
        .add("card")
        .at(0., 0., -4.)
        .rotate(Quat::from_rotation_z(0.21))
        .with(Mesh::new(
            Geometry::box_geometry(2.6, 2.6, 0.01)?,
            Material::glow(Vec3::splat(0.9)),
        ));
    if let Some(z) = wall {
        scene.add("wall").at(0., 0., -z).with(Mesh::new(
            Geometry::box_geometry(4. * z, 4. * z, 0.01)?,
            Material::glow(Vec3::splat(0.05)),
        ));
    }
    Ok((scene, camera))
}

/// End to end: static camera, static scene, default TAA settings.
pub fn real_silhouette(rig: &Rig) -> Result<()> {
    let n = 256u32;
    let k = 8u32;
    println!("background | AA | edge PSNR | edge flicker sd | px");
    for (label, wall) in [
        ("sky", None),
        ("wall 6 m", Some(6.)),
        ("wall 20 m", Some(20.)),
    ] {
        let (mut scene, camera) = boxes(wall)?;
        let mut big = Stage::new(rig, [n * k; 2], STAGE_HDR);
        big.pipe.enable_post(PostSettings::linear());
        big.render(&mut scene, camera)?;
        let fine = rig.read_half(&big.target)?;
        let mut reference = vec![Vec3::ZERO; (n * n) as usize];
        for (i, c) in fine.iter().enumerate() {
            let (x, y) = (i as u32 % (n * k) / k, i as u32 / (n * k) / k);
            reference[(y * n + x) as usize] += *c / (k * k) as f32;
        }
        let (lo, hi) = reference
            .iter()
            .fold((f32::MAX, 0f32), |(a, b), c| (a.min(c.y), b.max(c.y)));
        let pad = 0.02 * (hi - lo);
        let edge = |i: usize| reference[i].y > lo + pad && reference[i].y < hi - pad;
        for mode in ["off", "TAA"] {
            let mut stage = Stage::new(rig, [n; 2], STAGE_HDR);
            stage.pipe.enable_post(if mode == "off" {
                PostSettings::linear()
            } else {
                taa()
            });
            let mut sum = vec![(0f32, 0f32); reference.len()];
            let mut error = 0.;
            for i in 0..80 {
                stage.render(&mut scene, camera)?;
                if i >= 48 {
                    let image = rig.read_half(&stage.target)?;
                    error += psnr(&image, &reference, edge) / 32.;
                    for (s, c) in sum.iter_mut().zip(&image) {
                        *s = (s.0 + c.y / 32., s.1 + c.y * c.y / 32.);
                    }
                }
            }
            let (f, m) = sum
                .iter()
                .enumerate()
                .filter(|(i, _)| edge(*i))
                .fold((0., 0), |(f, m), (_, s)| {
                    (f + (s.1 - s.0 * s.0).max(0.).sqrt(), m + 1)
                });
            println!(
                "{label:>9} | {mode} | {error:6.2} | {:.4} | {m}",
                f / m as f32
            );
        }
    }
    Ok(())
}

/// A card sliding in front of a wall: engine, no AA and the 3x3 depth test against 8x8 SSAA.
pub fn real_motion(rig: &Rig) -> Result<()> {
    use crate::resolve::{ANY_OF_NINE, FIX, KEEP_FILTERED};
    let n = 256u32;
    let k = 8u32;
    println!("px/frame | AA | edge PSNR | PSNR uncovered in the last 6 frames");
    let projection = projection(0.1, 1000.)?;
    for speed in [0f32, 0.3, 1.3, 4.3] {
        let step = speed * 4. / (projection.x_axis.x * n as f32 * 0.5);
        let (mut scene, camera) = boxes(Some(20.))?;
        let (card, _) = scene
            .components
            .get::<Mesh>()
            .map(|c| (c.ids[0], 0))
            .context("card")?;
        let frames = 48;
        let pose = |scene: &mut Scene, i: i32| -> Result<()> {
            scene.transform_mut(card)?.position.x = (i - frames) as f32 * step;
            Ok(())
        };
        let mut big = Stage::new(rig, [n * k; 2], STAGE_HDR);
        big.pipe.enable_post(PostSettings::linear());
        let mut fine = |scene: &mut Scene, i: i32| -> Result<Vec<Vec3>> {
            pose(scene, i)?;
            big.render(scene, camera)?;
            let image = rig.read_half(&big.target)?;
            let mut out = vec![Vec3::ZERO; (n * n) as usize];
            for (i, c) in image.iter().enumerate() {
                let (x, y) = (i as u32 % (n * k) / k, i as u32 / (n * k) / k);
                out[(y * n + x) as usize] += *c / (k * k) as f32;
            }
            Ok(out)
        };
        let before = fine(&mut scene, frames - 6)?;
        let reference = fine(&mut scene, frames)?;
        for mode in ["off", "engine", "3x3 depth", "dilated"] {
            let mut stage = Stage::new(rig, [n; 2], STAGE_HDR);
            stage.pipe.enable_post(if mode == "off" {
                PostSettings::linear()
            } else {
                taa()
            });
            let edits = match mode {
                "3x3 depth" => &[ANY_OF_NINE, KEEP_FILTERED][..],
                "dilated" => FIX,
                _ => &[],
            };
            if let Some(post) = stage.pipe.post.as_mut().filter(|_| !edits.is_empty()) {
                post.pipelines.temporal = rig.resolve_variant(post, edits)?;
            }
            for i in 0..=frames {
                pose(&mut scene, i)?;
                stage.render(&mut scene, camera)?;
            }
            let image = rig.read_half(&stage.target)?;
            println!(
                "{speed:.1} | {mode:>9} | {:6.2} | {:6.2}",
                psnr(&image, &reference, |i| reference[i].y > 0.07
                    && reference[i].y < 0.88),
                psnr(&image, &reference, |i| before[i].y > 0.5
                    && reference[i].y < 0.06),
            );
        }
    }
    Ok(())
}

/// Mip level chosen for a 1 texel : 1 display pixel surface, read from a level-coded texture.
pub fn mip_bias(rig: &Rig) -> Result<()> {
    use vela::texture::{MaterialTable, PbrMaterial, Texture, TextureLayout};
    let size = [256u32; 2];
    let side = 256u32;
    let mut levels = Vec::with_capacity(9);
    for mip in 0..9u32 {
        let value = 255 - (mip.min(2) * 100) as u8;
        levels.push([value, value, value, 255].repeat(((side >> mip) * (side >> mip)) as usize));
    }
    let mut data = Vec::with_capacity(9);
    data.extend(levels.iter().map(Vec::as_slice));
    let texture = Texture::upload(
        &rig.device,
        &rig.queue,
        TextureLayout {
            size: w::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8Unorm,
            mip_count: 9,
        },
        &data,
    )?;
    println!("render scale | sampled level at 1 texel per display pixel (native = 0)");
    for scale in [1f32, 0.75, 0.5] {
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        let camera = scene
            .add("camera")
            .at(0., 0., 4.)
            .with(Camera::orthographic(2., 0.1, 10.))
            .id();
        scene.add("panel").with(
            Mesh::new(Geometry::plane_geometry(2., 2.)?, Material::glow(Vec3::ONE))
                .with_material_id(0),
        );
        let mut stage = Stage::new(rig, size, STAGE_HDR);
        let mut table = MaterialTable::new(
            texture.clone(),
            [PbrMaterial {
                emissive_map: Some(0),
                ..Default::default()
            }],
        );
        table.emissive = Some(texture.clone());
        stage.pipe.set_materials(table)?;
        let mut s = taa();
        s.render_scale = scale;
        stage.pipe.enable_post(s);
        for _ in 0..16 {
            stage.render(&mut scene, camera)?;
        }
        let c = rig.read_half(&stage.target)?[(128 * 256 + 128) as usize].x;
        println!("{scale} | {:.2} (value {c:.3})", (1. - c) / (100. / 255.));
    }
    Ok(())
}

/// Frames per GPU timing sample delivered to the controller, without CPU waits in between.
pub fn cadence(rig: &Rig) -> Result<()> {
    let (mut scene, camera) = fog_scene()?;
    let mut stage = Stage::new(rig, [1920, 1080], STAGE_ALL);
    let mut s = taa();
    s.dynamic_resolution = Some(DynamicResolution {
        target_ms: 1000.,
        min_scale: 1.,
        max_scale: 1.,
    });
    stage.pipe.enable_post(s);
    let (mut samples, mut last) = (0u32, 0usize);
    for i in 0..360 {
        stage.render(&mut scene, camera)?;
        stage.rig.device.poll(w::PollType::Poll)?;
        std::thread::sleep(std::time::Duration::from_millis(16));
        let count = stage.pipe.post.as_ref().context("post")?.resolution.count;
        if i >= 60 {
            samples += u32::from(count != last);
        }
        last = count;
    }
    println!(
        "300 frames at ~60 Hz: {samples} samples, one per {:.2} frames; 16-sample window = {:.0} frames",
        300. / samples as f32,
        4800. / samples as f32
    );
    Ok(())
}

/// Auto exposure across an origin rebase in the middle of an adaptation.
pub fn rebase_exposure(rig: &Rig) -> Result<()> {
    for event in [
        "none",
        "rebase_origin",
        "50 deg snap turn",
        "0.5 s hitch",
        "TAA toggled",
    ] {
        let mut scene = Scene::new();
        scene.background = Vec3::splat(0.5);
        let camera = scene
            .add("camera")
            .with(Camera::perspective(60., 0.1, 100.))
            .id();
        scene.set_world_pos(camera, [0., 0., 0.])?;
        let mut stage = Stage::new(rig, [64, 64], STAGE_HDR);
        let mut s = taa();
        s.exposure = PostSettings::default().exposure;
        stage.pipe.enable_post(s);
        let mut line = String::with_capacity(96);
        for i in 0..14 {
            if i == 4 {
                scene.background = Vec3::splat(0.05);
            }
            stage.pipe.post_delta_seconds = 1. / 60.;
            if i == 10 {
                match event {
                    "rebase_origin" => {
                        scene.rebase_origin([3000., 0., 0.], 256.);
                    }
                    "50 deg snap turn" => {
                        scene.transform_mut(camera)?.rotation = Quat::from_rotation_y(0.873);
                    }
                    "0.5 s hitch" => stage.pipe.post_delta_seconds = 0.5,
                    "TAA toggled" => {
                        if let Some(post) = &mut stage.pipe.post {
                            post.settings.temporal.feedback = 0.;
                        }
                    }
                    _ => {}
                }
            }
            stage.render(&mut scene, camera)?;
            if i >= 8 {
                let gain = rig.read_half(&stage.target)?[0].x / scene.background.x;
                line += &format!(" {gain:.3}");
            }
        }
        println!("{event:>16} at frame 10; gain, frames 8..13:{line} (target 3.6)");
    }
    Ok(())
}

/// Exported velocity at a pixel covered by a SphereCloud in front of a moving mesh.
pub fn cloud_motion(rig: &Rig) -> Result<()> {
    use vela::cloud::{CloudData, SphereCloud};
    let n = 256u32;
    let velocity = |cloud_step: f32, wall_step: f32| -> Result<[f32; 2]> {
        let mut scene = Scene::new();
        scene.background = Vec3::splat(0.1);
        let camera = scene
            .add("camera")
            .with(Camera::orthographic(4., 0.1, 100.))
            .id();
        let data = std::sync::Arc::new(CloudData::new(vec![Sphere::new(
            Vec3::ZERO,
            0.8,
            Vec3::ONE,
        )]));
        let cloud = scene
            .add("cloud")
            .at(0., 0., -4.)
            .with(SphereCloud::from_data(data))
            .id();
        let wall = scene
            .add("wall")
            .at(0., 0., -10.)
            .with(Mesh::new(
                Geometry::box_geometry(20., 20., 0.1)?,
                Vec3::splat(0.3),
            ))
            .id();
        let mut stage = Stage::new(rig, [n; 2], STAGE_HDR);
        let mut s = taa();
        s.temporal.motion_vectors = true;
        stage.pipe.enable_post(s);
        for i in 0..6 {
            scene.transform_mut(cloud)?.position.x = cloud_step * i as f32;
            scene.transform_mut(wall)?.position.x = wall_step * i as f32;
            stage.render(&mut scene, camera)?;
        }
        let post = stage.pipe.post.as_ref().context("post")?;
        let motion = rig.read_half(post.motion_vectors().context("motion")?.texture())?;
        let [center, corner] =
            [(n / 2, n / 2), (4, 4)].map(|(x, y)| motion[(y * n + x) as usize].x * n as f32);
        Ok([center, corner])
    };
    let px = |step: f32| step / 4. * n as f32;
    for (label, cloud, wall) in [
        ("static cloud, moving wall", 0f32, 0.05f32),
        ("moving cloud, static wall", 0.05, 0.),
    ] {
        let [center, corner] = velocity(cloud, wall)?;
        println!(
            "{label}: cloud pixel {center:.2} px (expected {:.2}); wall pixel {corner:.2} px (expected {:.2})",
            px(cloud),
            px(wall)
        );
    }
    Ok(())
}

/// GTAO under TAA: the engine leaves `renderer.temporal_jitter` off.
pub fn gtao_phase(rig: &Rig) -> Result<()> {
    let size = [640, 360];
    let stages = STAGE_HDR | STAGE_GTAO | STAGE_BENT_NORMAL;
    let render = |jitter: bool, slices: u32, steps: u32| -> Result<Vec<Vec3>> {
        let (mut scene, camera) = fog_scene()?;
        scene
            .add("hemisphere")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.3), 1.));
        let mut stage = Stage::new(rig, size, stages);
        stage.pipe.settings.gtao.slice_count = slices;
        stage.pipe.settings.gtao.steps_per_slice = steps;
        stage.pipe.renderer.temporal_jitter = jitter;
        stage.pipe.enable_post(taa());
        for _ in 0..64 {
            stage.render(&mut scene, camera)?;
        }
        rig.read_half(&stage.target)
    };
    let reference = render(true, 16, 16)?;
    for jitter in [false, true] {
        println!(
            "temporal_jitter {jitter:>5}: PSNR vs 16x16 samples {:.2}",
            psnr(&render(jitter, 3, 4)?, &reference, |_| true)
        );
    }
    Ok(())
}

/// Camera cut / origin rebase against a converged dynamic-resolution controller.
pub fn resolution_reset(rig: &Rig) -> Result<()> {
    let size = [1920, 1080];
    let (mut scene, camera) = boxes(Some(20.))?;
    scene.set_world_pos(camera, [0., 0., 0.])?;
    let mut stage = Stage::new(rig, size, STAGE_HDR);
    let mut s = taa();
    // Unreachable budget: the controller belongs at min_scale on every frame.
    s.dynamic_resolution = Some(DynamicResolution {
        target_ms: 0.0001,
        ..Default::default()
    });
    stage.pipe.enable_post(s);
    let settle = |stage: &mut Stage<'_>, scene: &mut Scene| -> Result<(u32, f64, u32)> {
        let (mut frames, mut pixels, mut allocations) = (0, 0., 0);
        let mut generation = stage.pipe.renderer.screen.generation;
        for _ in 0..400 {
            stage.render(scene, camera)?;
            stage.wait()?;
            frames += 1;
            let screen = &stage.pipe.renderer.screen;
            allocations += u32::from(screen.generation != generation);
            generation = screen.generation;
            pixels += f64::from(screen.width * screen.height) / (960. * 540.);
            if screen.width == 960 {
                break;
            }
        }
        Ok((frames, pixels / f64::from(frames), allocations))
    };
    let report = |label: &str, (frames, pixels, allocations): (u32, f64, u32)| {
        println!(
            "{label:>28}: {frames} frames to return to 0.5, mean {pixels:.2}x the pixels, {allocations} target reallocations"
        );
    };
    report("first frames", settle(&mut stage, &mut scene)?);
    for _ in 0..30 {
        stage.render(&mut scene, camera)?;
        stage.wait()?;
    }
    if let Some(post) = &mut stage.pipe.post {
        post.reset_history();
    }
    report(
        "reset_history() (camera cut)",
        settle(&mut stage, &mut scene)?,
    );
    scene.rebase_origin([3000., 0., 0.], 256.);
    report("Scene::rebase_origin", settle(&mut stage, &mut scene)?);
    Ok(())
}

/// Wall time of render() on frames that change the scale, against frames that do not.
pub fn reallocation(rig: &Rig) -> Result<()> {
    let size = [2560, 1440];
    let (mut scene, camera) = fog_scene()?;
    let mut stage = Stage::new(rig, size, STAGE_ALL);
    stage.pipe.enable_post(taa());
    let mut times = [Vec::with_capacity(64), Vec::with_capacity(512)];
    for i in 0..480u32 {
        let scale = if i / 8 % 2 == 0 { 0.75 } else { 0.78125 };
        if let Some(post) = &mut stage.pipe.post {
            post.settings.render_scale = scale;
        }
        let generation = stage.pipe.renderer.screen.generation;
        let t = Instant::now();
        stage.render(&mut scene, camera)?;
        stage.wait()?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if i >= 32 {
            times[usize::from(generation == stage.pipe.renderer.screen.generation)].push(ms);
        }
    }
    for (label, t) in ["scale step", "steady"].into_iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        let q = |p: usize| t[(t.len() - 1) * p / 100];
        println!(
            "{label:>10}: median {:.3} ms (p10 {:.3}, p90 {:.3}), n={}",
            q(50),
            q(10),
            q(90),
            t.len()
        );
    }
    Ok(())
}

/// CPU cost of MotionHistory::capture with one mover in a large static population.
pub fn motion_cost() -> Result<()> {
    let count = 100_000usize;
    let g = Geometry::box_geometry(0.1, 0.1, 0.1)?;
    for (instanced, camera_only) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .with(Camera::perspective(60., 0.1, 1000.))
            .id();
        let mover = scene
            .add("mover")
            .at(0., 0., -4.)
            .with(Mesh::new(g.clone(), Vec3::ONE))
            .id();
        if instanced {
            let mut mesh = InstancedMesh::new(g.clone(), Vec3::ONE, count);
            for i in 0..count {
                mesh.set_matrix_at(
                    i,
                    Affine3A::from_translation(Vec3::new((i % 317) as f32, (i / 317) as f32, -50.)),
                );
            }
            scene.add("instances").with(mesh);
        } else {
            for i in 0..count {
                scene
                    .add("static")
                    .at((i % 317) as f32, (i / 317) as f32, -50.)
                    .with(Mesh::new(g.clone(), Vec3::ONE));
            }
        }
        let mut list = RenderList::new();
        let mut history = MotionHistory::default();
        let frame = PostFrame::default();
        let mut us = Vec::with_capacity(64);
        let mut moved = 0;
        let mut table_us = Vec::with_capacity(64);
        for i in 0..64 {
            let moved_node = if camera_only { camera } else { mover };
            scene.transform_mut(moved_node)?.position.x = i as f32 * 0.01;
            let t = Instant::now();
            list.capture(&mut scene, camera, 1920, 1080)?;
            if i >= 8 {
                table_us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let t = Instant::now();
            history.capture(&scene, &list.table, frame, Some(frame));
            if i >= 8 {
                us.push(t.elapsed().as_secs_f64() * 1e6);
                moved = moved.max(history.transforms.len());
            }
        }
        us.sort_by(f64::total_cmp);
        table_us.sort_by(f64::total_cmp);
        println!(
            "  RenderList::capture median {:.0} us",
            table_us[table_us.len() / 2]
        );
        println!(
            "{count} static {}, {} moves: capture median {:.2} us (p10 {:.2}, p90 {:.2}), {moved} transform(s)",
            if instanced {
                "InstancedMesh rows"
            } else {
                "Mesh rows"
            },
            if camera_only {
                "only the camera"
            } else {
                "one Mesh"
            },
            us[us.len() / 2],
            us[us.len() / 10],
            us[us.len() * 9 / 10]
        );
    }
    Ok(())
}

/// f32 reprojection error of the frame uniform far from the origin, against f64.
pub fn far_origin() -> Result<()> {
    use vela::glam::{DMat4, DVec3, DVec4};
    let p = projection(0.1, 1000.)?;
    let topology = graph::Topology::new(&taa(), [1920, 1080], false);
    println!(
        "origin distance m | max reprojection error px (1 cm/frame dolly, 0.1 deg/frame yaw, surfaces 2..50 m)"
    );
    for distance in [0f32, 250., 1_000., 4_000., 16_000., 64_000.] {
        let pose = |i: f32| {
            Mat4::from_rotation_y(-0.00175 * i)
                * Mat4::from_translation(-Vec3::new(distance + 0.01 * i, 1.7, distance))
        };
        let mut worst = 0f64;
        for i in 0..64 {
            let frame = |i: f32| PostFrame {
                projection: p,
                view: pose(i),
                ..Default::default()
            };
            let (old, new) = (frame(i as f32), frame(i as f32 + 1.));
            let uniform = FrameUniform::new(&taa(), new, Some(old), topology, false, 0., 0);
            let engine = Mat4::from_cols_array_2d(&uniform.previous_from_current).as_dmat4();
            let [pd, ov, nv] = [p, old.view, new.view].map(|m| m.as_dmat4());
            let exact: DMat4 = pd * (ov * nv.inverse()) * pd.inverse();
            for depth in [2., 10., 50.] {
                for (x, y) in [(0., 0.), (0.8, 0.8), (-0.8, 0.5)] {
                    let clip = DVec4::new(x, y, 0.1 / depth, 1.);
                    let [a, b]: [DVec3; 2] = [engine, exact].map(|m| {
                        let c = m * clip;
                        c.truncate() / c.w
                    });
                    worst = worst.max(((a - b).x * 960.).hypot((a - b).y * 540.));
                }
            }
        }
        println!("{distance:>8} | {worst:.4}");
    }
    Ok(())
}

/// Horizontal glowing strips behind a glossy floor; everything else is black.
pub fn ssr(rig: &Rig) -> Result<()> {
    let size = [960u32, 540];
    let strips = 12;
    println!(
        "steps | camera | floor px expected to reflect | missed | mean |level error| of the hits"
    );
    for (label, eye, pitch) in [
        ("0.6 m, -4 deg", 0.6f32, -0.07f32),
        ("1.7 m, -10 deg", 1.7, -0.175),
    ] {
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        let camera = scene
            .add("camera")
            .at(0., eye, 0.)
            .rotate(Quat::from_rotation_x(pitch))
            .with(Camera::perspective(60., 0.1, 200.))
            .id();
        scene.add("floor").at(0., -0.5, -20.).with(Mesh::new(
            Geometry::box_geometry(60., 1., 60.)?,
            Material::metal(Vec3::ONE, 0.1),
        ));
        let level = |i: usize| 1. + i as f32;
        for i in 0..strips {
            scene
                .add("strip")
                .at(0., 0.125 + 0.25 * i as f32, -12.05)
                .with(Mesh::new(
                    Geometry::box_geometry(40., 0.25, 0.1)?,
                    Material::glow(Vec3::X * level(i)),
                ));
        }
        for steps in [8u32, 24, 64] {
            let mut stage = Stage::new(rig, size, STAGE_HDR | STAGE_SSR);
            stage.pipe.settings.ssr.steps = steps;
            stage.pipe.enable_post(PostSettings::linear());
            stage.render(&mut scene, camera)?;
            let image = rig.read_half(&stage.target)?;
            let p = Camera::perspective(60., 0.1, 200.)
                .projection_matrix(size[0] as f32 / size[1] as f32)?;
            let rotation = Mat3::from_rotation_x(pitch);
            let (mut expected, mut missed, mut hits, mut error) = (0u32, 0u32, 0u32, 0f32);
            for (i, c) in image.iter().enumerate() {
                let (x, y) = (i as u32 % size[0], i as u32 / size[0]);
                let ndc = Vec2::new(
                    (x as f32 + 0.5) / size[0] as f32 * 2. - 1.,
                    1. - (y as f32 + 0.5) / size[1] as f32 * 2.,
                );
                let ray =
                    (rotation * Vec3::new(ndc.x / p.x_axis.x, ndc.y / p.y_axis.y, -1.)).normalize();
                if ray.y >= -1e-4 {
                    continue;
                }
                let q = Vec3::Y * eye + ray * (eye / -ray.y);
                if q.z < -11.5 || q.x.abs() > 25. {
                    continue;
                }
                let out = Vec3::new(ray.x, -ray.y, ray.z);
                let hit = q + out * ((-12. - q.z) / out.z);
                if hit.y > 0.25 * strips as f32 || hit.distance(q) > 20. {
                    continue;
                }
                // The mirrored point must itself be well inside the frame (no edge fade).
                let v = rotation.transpose() * (hit - Vec3::Y * eye);
                let s = Vec2::new(v.x * p.x_axis.x, v.y * p.y_axis.y) / -v.z;
                if v.z >= 0. || s.abs().max_element() > 0.86 {
                    continue;
                }
                expected += 1;
                if c.x < 0.2 {
                    missed += 1;
                } else {
                    let want = level((hit.y / 0.25) as usize);
                    hits += 1;
                    error += (c.x / want - 1.).abs();
                }
            }
            println!(
                "{steps:>2} | {label} | {expected} | {:.2} % | {:.3}",
                100. * missed as f32 / expected.max(1) as f32,
                error / hits.max(1) as f32
            );
        }
    }
    Ok(())
}
