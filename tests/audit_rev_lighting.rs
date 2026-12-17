//! Audit PoC (branch agent/rev-lighting only): lighting, shadow cache and material defects @2aecab7.
//! cargo test --release -j 6 --test audit_rev_lighting [--features showcase,gpu-skinning] -- --nocapture --test-threads 1
#![cfg(all(feature = "lighting", feature = "gpu", not(target_arch = "wasm32")))]
#[cfg(feature = "ibl")]
use anyhow::Context;
use anyhow::Result;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{
        DebugView, LightingPipeline, LightingSettings, STAGE_CSM, STAGE_HDR, STAGE_SHADOW_CACHE,
        SceneLightingExtractor, SunLight,
    },
    prelude::*,
    three::InstancedMesh,
};

/// Write an 8-bit PPM when AUDIT_OUT names a directory.
fn dump(name: &str, img: &[[f32; 4]], [width, height]: [u32; 2], scale: f32) -> Result<()> {
    let Some(dir) = std::env::var_os("AUDIT_OUT") else {
        return Ok(());
    };
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.reserve(img.len() * 3);
    for p in img {
        for c in &p[..3] {
            out.push(((c * scale).clamp(0., 1.).powf(1. / 2.2) * 255.) as u8);
        }
    }
    std::fs::write(std::path::Path::new(&dir).join(name), out)?;
    Ok(())
}

struct Gpu {
    device: w::Device,
    queue: w::Queue,
}

fn half(h: u16) -> f32 {
    let (s, e, m) = (h >> 15, (h >> 10) & 31, f32::from(h & 1023));
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1. + m / 1024.) * 2f32.powi(i32::from(e) - 15),
    };
    if s == 1 { -v } else { v }
}

impl Gpu {
    fn new() -> Result<Self> {
        let adapter = pollster::block_on(
            w::Instance::new(w::InstanceDescriptor {
                backends: w::Backends::VULKAN,
                ..vela::gpu::instance_descriptor()
            })
            .request_adapter(&w::RequestAdapterOptions {
                power_preference: w::PowerPreference::HighPerformance,
                ..Default::default()
            }),
        )?;
        println!("adapter: {}", adapter.get_info().name);
        let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
        Ok(Self { device, queue })
    }

    fn target(&self, width: u32, height: u32, format: w::TextureFormat) -> w::Texture {
        self.device.create_texture(&w::TextureDescriptor {
            label: None,
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Read an Rgba16Float texture as linear f32 pixels.
    fn read(&self, tex: &w::Texture) -> Result<Vec<[f32; 4]>> {
        let size = tex.size();
        let stride = (size.width * 8).next_multiple_of(256);
        let buf = self.device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: u64::from(stride) * u64::from(size.height),
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &buf,
                layout: w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            size,
        );
        self.queue.submit([enc.finish()]);
        buf.slice(..).map_async(w::MapMode::Read, |_| ());
        self.device.poll(w::PollType::wait_indefinitely())?;
        let bytes = buf.slice(..).get_mapped_range()?;
        let mut out = Vec::with_capacity((size.width * size.height) as usize);
        for row in bytes.chunks_exact(stride as usize) {
            for p in row[..size.width as usize * 8].as_chunks::<8>().0 {
                out.push(std::array::from_fn(|i| {
                    half(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]))
                }));
            }
        }
        Ok(out)
    }

    fn pipeline(&self, width: u32, height: u32, shadow: u32) -> LightingPipeline {
        let mut pipe = LightingPipeline::new(
            &self.device,
            &self.queue,
            w::TextureFormat::Rgba16Float,
            width,
            height,
            shadow,
        );
        pipe.settings.hdr.linear_output = true;
        pipe.settings.csm.shadow_size = shadow;
        pipe
    }

    /// Render `frames` and return the scene-linear HDR image.
    fn shot(
        &self,
        pipe: &mut LightingPipeline,
        scene: &mut Scene,
        cam: Object,
        [width, height]: [u32; 2],
        frames: u32,
    ) -> Result<Vec<[f32; 4]>> {
        let target = self.target(width, height, w::TextureFormat::Rgba16Float);
        let view = target.create_view(&Default::default());
        for _ in 0..frames {
            pipe.render(&self.queue, scene, cam, &view)?;
            self.device.poll(w::PollType::wait_indefinitely())?;
        }
        self.read(&pipe.renderer.screen.hdr_texture)
    }
}

/// (pixels differing by more than 10 % of the reference maximum, that maximum)
fn diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> (usize, f32) {
    let top = b.iter().map(|p| p[0]).fold(0., f32::max);
    let n = a
        .iter()
        .zip(b)
        .filter(|(a, b)| (a[0] - b[0]).abs() > 0.1 * top)
        .count();
    (n, top)
}

const SIZE: [u32; 2] = [640, 360];

struct Stage {
    scene: Scene,
    cam: Object,
    blocker: Object,
}

fn shadow_stage(instanced: bool, blocker: Mesh) -> Result<Stage> {
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 7., 6.)
        .look_at(Vec3::new(0., 0., -6.))
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    scene
        .add("sun")
        .at(0.3, 1., 0.2)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene
        .add("ground")
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(Mesh::new(Geometry::plane_geometry(80., 80.)?, Vec3::splat(0.6)).as_static());
    let blocker = scene.add("blocker").at(-4., 2.5, -6.).with(blocker).id();
    if instanced {
        // One small instance far outside the view. Nothing about the shadowed area changes.
        scene
            .add("instanced")
            .at(0., -50., 0.)
            .with(InstancedMesh::new(
                Geometry::box_geometry(0.1, 0.1, 0.1)?,
                Vec3::ONE,
                1,
            ));
    }
    Ok(Stage {
        scene,
        cam,
        blocker,
    })
}

/// N1: any InstancedMesh makes InstanceTable::sync non-incremental, so a movable caster that a
/// static page baked is neither removed from the page nor drawn in the movable layer.
#[test]
fn n1_instanced_mesh_freezes_movable_shadows() -> Result<()> {
    let g = Gpu::new()?;
    for instanced in [false, true] {
        let cube = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::splat(0.5));
        let mut s = shadow_stage(instanced, cube)?;
        let mut pipe = g.pipeline(SIZE[0], SIZE[1], 2048);
        pipe.settings.debug_view = DebugView::DirectOnly;
        g.shot(&mut pipe, &mut s.scene, s.cam, SIZE, 3)?;
        for step in 1..=30 {
            s.scene.transform_mut(s.blocker)?.position.x = -4. + 8. * step as f32 / 30.;
            g.shot(&mut pipe, &mut s.scene, s.cam, SIZE, 1)?;
        }
        let live = g.shot(&mut pipe, &mut s.scene, s.cam, SIZE, 60)?;
        let mut fresh = g.pipeline(SIZE[0], SIZE[1], 2048);
        fresh.settings.debug_view = DebugView::DirectOnly;
        let want = g.shot(&mut fresh, &mut s.scene, s.cam, SIZE, 3)?;
        let (n, top) = diff(&live, &want);
        dump(&format!("n1_live_{instanced}.ppm"), &live, SIZE, 1.6)?;
        dump(&format!("n1_fresh_{instanced}.ppm"), &want, SIZE, 1.6)?;
        println!(
            "N1 instanced={instanced}: caster moved 8 m, 60 frames later {n} wrong pixels of {} (max lit {top:.3}); incremental={} settled={} movable casters={}",
            live.len(),
            pipe.list.table.incremental_move_sync,
            pipe.extractor
                .settled_pages
                .iter()
                .flatten()
                .map(|w| w.count_ones())
                .sum::<u32>(),
            pipe.extractor
                .movable_lists
                .iter()
                .map(|l| l.rows.len())
                .sum::<usize>(),
        );
    }
    Ok(())
}

/// N3: every start of a baked caster rebuilds all static layers; a rebuild bakes every caster
/// that is at rest, which arms the next one.
#[test]
fn n3_settled_casters_thrash_static_pages() -> Result<()> {
    for movers in [0usize, 16, 64, 256] {
        for keep_settled in [false, true] {
            let mut scene = Scene::new();
            let cam = scene
                .add("camera")
                .at(0., 8., 30.)
                .look_at(Vec3::ZERO)
                .with(Camera::perspective(60., 0.1, 300.))
                .id();
            let cube = Mesh::new(Geometry::box_geometry(0.5, 1., 0.5)?, Vec3::ONE);
            for i in 0..2000 {
                scene
                    .add("static")
                    .at((i % 50) as f32 - 25., 0.5, (i / 50) as f32 - 20.)
                    .with(cube.clone().as_static());
            }
            let ids: Vec<_> = (0..movers)
                .map(|i| {
                    scene
                        .add("npc")
                        .at((i % 32) as f32 - 16., 0.5, (i / 32) as f32)
                        .with(cube.clone())
                        .id()
                })
                .collect();
            let settings = LightingSettings {
                stages: STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_HDR,
                ..Default::default()
            };
            let mut view = RenderList::new();
            let mut ex = SceneLightingExtractor::new();
            let mut seed = 0x9e37_79b9u32;
            let mut until = vec![0u32; movers];
            let (mut rebuild_frames, mut layers, mut redrawn) = (0u32, 0u32, 0u64);
            const FRAMES: u32 = 1200;
            for frame in 1..=FRAMES {
                for (i, id) in ids.iter().enumerate() {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // Rest 4 s on average, then walk for 1 s (60 Hz).
                    if until[i] < frame && seed.is_multiple_of(240) {
                        until[i] = frame + 60;
                    }
                    if until[i] >= frame {
                        scene.transform_mut(*id)?.position.z += 0.01;
                    }
                }
                view.capture(&mut scene, cam, 1280, 720)?;
                if !keep_settled {
                    for page in &mut ex.settled_pages {
                        page.fill(0);
                    }
                }
                ex.extract(&scene, &view, SunLight::default(), &settings, 1280, 720);
                let mask = ex.cache_plan.rebuild_static_mask;
                if frame > 2 && mask != 0 {
                    rebuild_frames += 1;
                    layers += mask.count_ones();
                    redrawn += u64::from(ex.telemetry.static_shadow_instances);
                }
                ex.confirm_shadows_rendered(1);
            }
            println!(
                "N3 movers {movers:3} settle={keep_settled}: static rebuild on {rebuild_frames}/{FRAMES} frames ({:.1} %), {layers} layers, {redrawn} static casters redrawn; camera and statics never move",
                100. * f64::from(rebuild_frames) / f64::from(FRAMES)
            );
        }
    }
    Ok(())
}

/// N3b: GPU shadow time of the same crowd, with and without the settled bits, interleaved.
#[test]
fn n3b_settle_gpu_cost() -> Result<()> {
    let g = Gpu::new()?;
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 8., 30.)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    let rock = Mesh::new(Geometry::sphere_geometry(0.5, 64, 32)?, Vec3::ONE);
    for i in 0..2000 {
        scene
            .add("static")
            .at((i % 50) as f32 - 25., 0.5, (i / 50) as f32 - 20.)
            .with(rock.clone().as_static());
    }
    let body = Mesh::new(Geometry::box_geometry(0.5, 1., 0.5)?, Vec3::ONE);
    let ids: Vec<_> = (0..256)
        .map(|i| {
            scene
                .add("npc")
                .at((i % 32) as f32 - 16., 0.5, (i / 32) as f32)
                .with(body.clone())
                .id()
        })
        .collect();
    let mut pipes = [g.pipeline(640, 360, 2048), g.pipeline(640, 360, 2048)];
    let target = g.target(640, 360, w::TextureFormat::Rgba16Float);
    let view = target.create_view(&Default::default());
    let mut times = [Vec::with_capacity(600), Vec::with_capacity(600)];
    let mut seed = 0x9e37_79b9u32;
    let mut until = vec![0u32; ids.len()];
    for frame in 1..=600u32 {
        for (i, id) in ids.iter().enumerate() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if until[i] < frame && seed.is_multiple_of(240) {
                until[i] = frame + 60;
            }
            if until[i] >= frame {
                scene.transform_mut(*id)?.position.z += 0.01;
            }
        }
        for (settle, (pipe, out)) in pipes.iter_mut().zip(&mut times).enumerate() {
            if settle == 0 {
                for page in &mut pipe.extractor.settled_pages {
                    page.fill(0);
                }
            }
            pipe.render(&g.queue, &mut scene, cam, &view)?;
            g.device.poll(w::PollType::wait_indefinitely())?;
            if frame > 30
                && let Some(ms) = pipe.extractor.telemetry.timings.shadows_ms
            {
                out.push(ms);
            }
        }
    }
    for (name, t) in ["settle off", "settle on (shipped)"]
        .into_iter()
        .zip(&mut times)
    {
        t.sort_by(f64::total_cmp);
        let n = t.len().max(1);
        println!(
            "N3b {name}: {} samples, shadow GPU ms mean {:.3}, p50 {:.3}, p90 {:.3}, p99 {:.3}",
            t.len(),
            t.iter().sum::<f64>() / n as f64,
            t.get(n / 2).copied().unwrap_or(0.),
            t.get(n * 9 / 10).copied().unwrap_or(0.),
            t.get(n * 99 / 100).copied().unwrap_or(0.)
        );
    }
    Ok(())
}

/// N6: default HDR path feeds the interpolated shading normal to the receiver plane.
#[test]
fn n6_smooth_normal_receiver_plane() -> Result<()> {
    let g = Gpu::new()?;
    for segments in [8u32, 16, 32] {
        let mut vis = Vec::with_capacity(2);
        for hdr in [true, false] {
            let mut scene = Scene::new();
            let cam = scene
                .add("camera")
                .at(0., 0., 6.)
                .with(Camera::perspective(30., 0.1, 100.))
                .id();
            scene
                .add("sun")
                .at(1., 0.4, 0.5)
                .with(DirectionalLight::new(Vec3::ONE, 1.));
            scene.add("ball").with(
                Mesh::new(
                    Geometry::sphere_geometry(1., segments as _, (segments / 2) as _)?,
                    Vec3::splat(0.5),
                )
                .as_static(),
            );
            let mut on = [Vec::new(), Vec::new()];
            for (shadows, out) in [false, true].into_iter().zip(&mut on) {
                let mut pipe = g.pipeline(512, 512, 2048);
                pipe.settings.stages = if shadows {
                    STAGE_CSM | STAGE_SHADOW_CACHE
                } else {
                    0
                };
                pipe.settings.debug_view = DebugView::DirectOnly;
                *out = if hdr {
                    pipe.settings.stages |= STAGE_HDR;
                    g.shot(&mut pipe, &mut scene, cam, [512, 512], 2)?
                } else {
                    let t = g.target(512, 512, w::TextureFormat::Rgba16Float);
                    let v = t.create_view(&Default::default());
                    for _ in 0..2 {
                        pipe.render(&g.queue, &mut scene, cam, &v)?;
                    }
                    g.read(&t)?
                        .into_iter()
                        .map(|p| p.map(invert_aces))
                        .collect()
                };
            }
            let v: Vec<f32> = on[0]
                .iter()
                .zip(&on[1])
                .map(|(a, b)| if a[0] > 0.01 { b[0] / a[0] } else { -1. })
                .collect();
            vis.push(v);
        }
        let lit = vis[1].iter().filter(|v| **v > 0.95).count();
        let dark = vis[0]
            .iter()
            .zip(&vis[1])
            .filter(|(h, l)| **l > 0.95 && **h >= 0. && **h < 0.8)
            .count();
        println!(
            "N6 sphere {segments} segments: {dark} of {lit} pixels that are fully lit with the geometric normal fall below 0.8 visibility in the default HDR resolve"
        );
    }
    Ok(())
}

fn invert_aces(y: f32) -> f32 {
    // y = x(2.51x + 0.03) / (x(2.43x + 0.59) + 0.14)
    let y = y.clamp(0., 0.999);
    let (a, b, c) = (2.43 * y - 2.51, 0.59 * y - 0.03, 0.14 * y);
    (-b - (b * b - 4. * a * c).sqrt()) / (2. * a)
}

/// SD-2 follow-up: profile across one straight shadow edge.
#[test]
fn n5_penumbra_steps() -> Result<()> {
    let g = Gpu::new()?;
    const W: u32 = 1536;
    for (radius, gap) in [
        (0.00465f32, 20f32),
        (0.00465, 60.),
        (0.021, 10.),
        (0.021, 60.),
    ] {
        let mut scene = Scene::new();
        let half_width = 1.7 * radius * gap;
        let cam = scene
            .add("camera")
            .at(0., 1.7, 0.)
            .look_at(Vec3::new(0., 0., -3.))
            .with(Camera::perspective(50., 0.055, 800.))
            .id();
        scene
            .add("sun")
            .at(0., 1., 0.0001)
            .with(DirectionalLight::new(Vec3::ONE, 1.).with_source_radius(radius));
        scene
            .add("ground")
            .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with(Mesh::new(Geometry::plane_geometry(200., 200.)?, Vec3::splat(0.6)).as_static());
        // Roof whose edge runs along z at x = 0, `gap` metres above the ground.
        scene
            .add("roof")
            .at(-25., gap, 0.)
            .with(Mesh::new(Geometry::box_geometry(50., 0.1, 50.)?, Vec3::ONE).as_static());
        let mut img = Vec::with_capacity(2);
        for stages in [STAGE_HDR, STAGE_HDR | STAGE_CSM | STAGE_SHADOW_CACHE] {
            let mut pipe = g.pipeline(W, 864, 2048);
            pipe.settings.stages = stages;
            pipe.settings.debug_view = DebugView::DirectOnly;
            img.push(g.shot(&mut pipe, &mut scene, cam, [W, 864], 3)?);
            if let Some(c) = pipe.extractor.cascades.filter(|_| stages & STAGE_CSM != 0) {
                print!("N5 c0 texel {:.2} mm: ", c.slices[0].texel_size * 1000.);
            }
        }
        dump(&format!("n5_{radius}_{gap}.ppm"), &img[1], [W, 864], 1.6)?;
        // Centre row looks at (0, 0, -3): distance sqrt(1.7^2 + 3^2).
        let dist = (1.7f32 * 1.7 + 9.).sqrt();
        let metre = 2. * dist * (25f32.to_radians()).tan() * (W as f32 / 864.) / W as f32;
        let row = 432 * W as usize;
        let vis: Vec<f32> = (0..W as usize)
            .map(|x| img[1][row + x][0] / img[0][row + x][0].max(1e-6))
            .collect();
        let inside: Vec<usize> = (1..W as usize)
            .filter(|&x| vis[x] > 0.02 && vis[x] < 0.98)
            .collect();
        let flat = inside
            .iter()
            .filter(|&&x| (vis[x] - vis[x - 1]).abs() < 2e-3)
            .count();
        let step = inside
            .iter()
            .map(|&x| (vis[x] - vis[x - 1]).abs())
            .fold(0., f32::max);
        // Ideal disc: visible fraction of a uniform disk cut by a chord.
        let r = radius.tan() * gap;
        let ideal = |x: f32| {
            let t = (x / r).clamp(-1., 1.);
            0.5 + (t * (1. - t * t).sqrt() + t.asin()) / std::f32::consts::PI
        };
        let err = (0..W as usize)
            .map(|x| (vis[x] - ideal((x as f32 + 0.5 - W as f32 * 0.5) * metre)).abs())
            .fold(0., f32::max);
        println!(
            "sun {radius} rad, gap {gap} m, physical penumbra {:.0} mm: {} penumbra px ({:.0} mm), {flat} on plateaus ({:.0} %), max step {step:.3}/px (ideal {:.3}), max |err| vs disc {err:.3}",
            2. * r * 1000.,
            inside.len(),
            inside.len() as f32 * metre * 1000.,
            100. * flat as f32 / inside.len().max(1) as f32,
            2. * metre / (std::f32::consts::PI * r),
        );
        let _ = half_width;
        let mut line = String::with_capacity(256);
        let (lo, hi) = (
            inside.first().copied().unwrap_or(0),
            inside.last().copied().unwrap_or(0),
        );
        for k in 0..=32usize {
            let x = lo + (hi - lo) * k / 32;
            line += &format!("{:.2} ", vis[x]);
        }
        println!("   profile: {line}");
    }
    Ok(())
}

/// Rows of a light list with non-finite entries must not disturb the finite ones.
#[test]
fn c1_nan_light_and_tiny_targets() -> Result<()> {
    let g = Gpu::new()?;
    let build = |bad: bool| -> Result<(Scene, Object)> {
        let mut scene = Scene::new();
        let cam = scene
            .add("camera")
            .at(0., 3., 5.)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(60., 0.1, 100.))
            .id();
        scene
            .add("ground")
            .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with(Mesh::new(Geometry::plane_geometry(20., 20.)?, Vec3::splat(0.6)).as_static());
        scene
            .add("lamp")
            .at(0., 1., 0.)
            .with(vela::lights::PointLight::new(Vec3::ONE, 4., 6.));
        if bad {
            scene
                .add("nan position")
                .at(f32::NAN, 1., 0.)
                .with(vela::lights::PointLight::new(Vec3::ONE, 4., 6.));
            scene
                .add("nan colour")
                .at(1., 1., 0.)
                .with(vela::lights::PointLight::new(
                    Vec3::new(f32::NAN, 1., 1.),
                    4.,
                    6.,
                ));
        }
        Ok((scene, cam))
    };
    for bad in [false, true] {
        let (mut scene, cam) = build(bad)?;
        let mut pipe = g.pipeline(320, 180, 1024);
        let img = g.shot(&mut pipe, &mut scene, cam, [320, 180], 2)?;
        let nan = img
            .iter()
            .filter(|p| p.iter().any(|c| !c.is_finite()))
            .count();
        println!(
            "C1 bad lights={bad}: non-finite pixels {nan}, visible lights {}, centre {:?}",
            pipe.extractor.telemetry.visible_local_lights,
            img[90 * 320 + 160]
        );
    }
    let (mut scene, cam) = build(false)?;
    for size in [[1, 1], [2, 1], [1, 720], [16, 16]] {
        let mut pipe = g.pipeline(size[0], size[1], 1);
        let img = g.shot(&mut pipe, &mut scene, cam, size, 2)?;
        println!("C1 target {size:?}: {} px, first {:?}", img.len(), img[0]);
    }
    Ok(())
}

/// Count GPU objects that a steady frame recreates.
#[test]
fn c2_steady_state_generations() -> Result<()> {
    let g = Gpu::new()?;
    let cube = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::splat(0.5));
    let mut s = shadow_stage(false, cube)?;
    for (name, edge_aa, linear) in [
        ("default", false, false),
        ("edge_aa", true, false),
        ("linear", false, true),
    ] {
        let mut pipe = g.pipeline(SIZE[0], SIZE[1], 2048);
        pipe.settings.hdr.linear_output = linear;
        pipe.settings.hdr.edge_aa = edge_aa;
        let target = g.target(SIZE[0], SIZE[1], w::TextureFormat::Rgba16Float);
        let view = target.create_view(&Default::default());
        let (mut lit, mut rows, mut shadow, mut screen) = (0, 0, 0, 0);
        for frame in 0..40u32 {
            let before = (
                pipe.renderer.lit_bg.clone(),
                pipe.bound_instances,
                pipe.renderer.shadow_targets.generation,
                pipe.renderer.screen.generation,
            );
            s.scene.transform_mut(s.blocker)?.position.x = frame as f32 * 0.05;
            pipe.render(&g.queue, &mut s.scene, s.cam, &view)?;
            if frame >= 10 {
                lit += u32::from(before.0 != pipe.renderer.lit_bg);
                rows += u32::from(before.1 != pipe.bound_instances);
                shadow += u32::from(before.2 != pipe.renderer.shadow_targets.generation);
                screen += u32::from(before.3 != pipe.renderer.screen.generation);
            }
        }
        println!(
            "C2 {name}: 30 steady frames: lit bind group rebuilt {lit}, instance group {rows}, shadow targets {shadow}, screen targets {screen}"
        );
    }
    Ok(())
}

#[cfg(feature = "gpu-skinning")]
mod skin {
    use super::*;
    use std::sync::Arc;
    use vela::{
        animation::{BonePalette, Influence},
        gpu::skinning::{GpuSkin, SkinSource, SkinningPipeline},
    };

    /// N2: a pose change alone must reach the shadow maps of a movable caster.
    #[test]
    fn n2_skinned_caster_shadow_follows_pose() -> Result<()> {
        let g = Gpu::new()?;
        let body = Geometry::box_geometry(2., 2., 2.)?;
        let n = body.vertices().len();
        let influence = Influence {
            joints: [0; 4],
            weights: [1., 0., 0., 0.],
        };
        let skinning = Arc::new(SkinningPipeline::new(&g.device));
        for (nudge, unsettle) in [(false, false), (false, true), (true, false)] {
            let mut images = Vec::with_capacity(2);
            for fresh in [false, true] {
                let mut skin = GpuSkin::new(
                    &g.device,
                    skinning.clone(),
                    SkinSource {
                        geometry: &body,
                        bounds: Bounds {
                            center: Vec3::new(4., 0., 0.),
                            half_size: Vec3::new(5., 1., 1.),
                        },
                        influences: &vec![influence; n],
                        bones: 1,
                        #[cfg(feature = "morph-targets")]
                        morphs: None,
                    },
                )?;
                let mesh = Mesh::new(skin.geometry.clone(), Vec3::splat(0.5));
                let mut s = shadow_stage(false, mesh)?;
                let mut pipe = g.pipeline(SIZE[0], SIZE[1], 2048);
                pipe.settings.debug_view = DebugView::DirectOnly;
                let target = g.target(SIZE[0], SIZE[1], w::TextureFormat::Rgba16Float);
                let view = target.create_view(&Default::default());
                let mut palette = BonePalette::new(1);
                for frame in 0..40u32 {
                    let x = if fresh {
                        8.
                    } else {
                        8. * (frame as f32 / 30.).min(1.)
                    };
                    palette.previous.copy_from_slice(&palette.current.clone());
                    palette.current[0] = Mat4::from_translation(Vec3::X * x);
                    if nudge {
                        // Workaround probe: dirty the row every frame.
                        s.scene.transform_mut(s.blocker)?.position.y =
                            2.5 + 1e-5 * (frame % 2) as f32;
                    }
                    if unsettle {
                        for page in &mut pipe.extractor.settled_pages {
                            page.fill(0);
                        }
                    }
                    pipe.capture_view(&mut s.scene, s.cam, &view)?;
                    pipe.render_captured_with(
                        &g.queue,
                        &mut s.scene,
                        s.cam,
                        &view,
                        |pipe, enc| {
                            let gpu = gpu::lock_scene(&pipe.scene_gpu);
                            if let Err(e) = skin.encode(
                                &g.device,
                                &g.queue,
                                enc,
                                &gpu.pool,
                                &palette,
                                [&[], &[]],
                            ) {
                                println!("skin encode: {e:?}");
                            }
                            Ok(())
                        },
                        |_| {},
                    )?;
                    g.device.poll(w::PollType::wait_indefinitely())?;
                }
                images.push(g.read(&pipe.renderer.screen.hdr_texture)?);
            }
            let (bad, top) = diff(&images[0], &images[1]);
            dump(&format!("n2_live_{nudge}.ppm"), &images[0], SIZE, 1.6)?;
            dump(&format!("n2_fresh_{nudge}.ppm"), &images[1], SIZE, 1.6)?;
            println!(
                "N2 root nudged={nudge} settled bits cleared={unsettle}: pose moved the body 8 m, root fixed: {bad} wrong pixels of {} (max lit {top:.3})",
                images[0].len()
            );
        }
        Ok(())
    }
}

#[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
mod maps {
    use super::*;
    use vela::texture::{MaterialTable, PbrMaterial, Texture, TextureLayout};

    fn flat(g: &Gpu, side: u32, texels: &[[u8; 4]]) -> Result<Texture> {
        Ok(Texture::upload(
            &g.device,
            &g.queue,
            TextureLayout {
                size: w::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
                format: w::TextureFormat::Rgba8Unorm,
                mip_count: 1,
            },
            &[bytemuck::cast_slice(texels)],
        )?)
    }

    fn encode(n: Vec3) -> [u8; 4] {
        let c = (n.normalize() * 127.5 + Vec3::splat(127.5)).round();
        [c.x as u8, c.y as u8, c.z as u8, 255]
    }

    fn table(g: &Gpu, side: u32, normals: &[[u8; 4]]) -> Result<MaterialTable> {
        let mut t = MaterialTable::new(
            flat(g, 1, &[[255; 4]])?,
            [PbrMaterial {
                normal_map: Some(0),
                ..Default::default()
            }],
        );
        t.normal = Some(flat(g, side, normals)?);
        Ok(t)
    }

    /// N4: receiver plane built from the normal-mapped normal: unoccluded ground shadows itself.
    #[test]
    fn n4_normal_map_tilts_receiver_plane() -> Result<()> {
        let g = Gpu::new()?;
        for elevation in [12f32, 30., 60.] {
            for tilt in [0f32, 5., 10., 20.] {
                let (s, c) = tilt.to_radians().sin_cos();
                // Checker of +/- tilt along u: zero mean relief, like any real map.
                let pair = [encode(Vec3::new(s, 0., c)), encode(Vec3::new(-s, 0., c))];
                let mut out = [[0f32; 4]; 2];
                for (hdr, slot) in [true, false].into_iter().zip(&mut out) {
                    let mut img = [Vec::new(), Vec::new()];
                    for (on, dst) in [false, true].into_iter().zip(&mut img) {
                        let mut scene = Scene::new();
                        let cam = scene
                            .add("camera")
                            .at(0., 1.7, 0.)
                            .look_at(Vec3::new(0., 0., -6.))
                            .with(Camera::perspective(60., 0.055, 500.))
                            .id();
                        let e = elevation.to_radians();
                        scene
                            .add("sun")
                            .at(e.cos(), e.sin(), 0.)
                            .with(DirectionalLight::new(Vec3::ONE, 1.));
                        let mut plane = Geometry::plane_geometry(200., 200.)?;
                        let uv: Vec<[f32; 2]> = plane
                            .vertices()
                            .iter()
                            .map(|v| [v.position[0] / 4., -v.position[1] / 4.])
                            .collect();
                        plane = plane.with_uvs(uv)?;
                        scene
                            .add("ground")
                            .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                            .with(
                                Mesh::new(plane, Vec3::splat(0.6))
                                    .with_material_id(0)
                                    .as_static(),
                            );
                        let mut pipe = g.pipeline(SIZE[0], SIZE[1], 2048);
                        pipe.set_materials(table(&g, 2, &[pair[0], pair[1], pair[1], pair[0]])?)?;
                        pipe.settings.stages = if on {
                            STAGE_CSM | STAGE_SHADOW_CACHE
                        } else {
                            0
                        };
                        pipe.settings.debug_view = DebugView::DirectOnly;
                        *dst = if hdr {
                            pipe.settings.stages |= STAGE_HDR;
                            g.shot(&mut pipe, &mut scene, cam, SIZE, 3)?
                        } else {
                            let t = g.target(SIZE[0], SIZE[1], w::TextureFormat::Rgba16Float);
                            let v = t.create_view(&Default::default());
                            for _ in 0..3 {
                                pipe.render(&g.queue, &mut scene, cam, &v)?;
                            }
                            g.read(&t)?
                                .into_iter()
                                .map(|p| p.map(invert_aces))
                                .collect()
                        };
                    }
                    let vis: Vec<f32> = img[0]
                        .iter()
                        .zip(&img[1])
                        .filter(|(a, _)| a[0] > 0.004)
                        .map(|(a, b)| b[0] / a[0])
                        .collect();
                    let n = vis.len().max(1) as f32;
                    *slot = [
                        vis.iter().sum::<f32>() / n,
                        vis.iter().copied().fold(f32::INFINITY, f32::min),
                        100. * vis.iter().filter(|v| **v < 0.9).count() as f32 / n,
                        n,
                    ];
                }
                println!(
                    "N4 sun {elevation:2} deg, map tilt {tilt:2} deg, no occluders: HDR resolve mean vis {:.3} min {:.3}, {:.1} % px < 0.9 | forward (geometric normal) mean {:.3} min {:.3}, {:.1} %",
                    out[0][0], out[0][1], out[0][2], out[1][0], out[1][1], out[1][2]
                );
            }
        }
        Ok(())
    }

    /// N4b: the same plane error inside a real penumbra, against the forward path.
    #[test]
    fn n4b_normal_map_in_penumbra() -> Result<()> {
        let g = Gpu::new()?;
        for tilt in [0f32, 10., 20., 30.] {
            let (s, c) = tilt.to_radians().sin_cos();
            let pair = [encode(Vec3::new(s, 0., c)), encode(Vec3::new(-s, 0., c))];
            let mut vis = Vec::with_capacity(2);
            for hdr in [true, false] {
                let mut img = [Vec::new(), Vec::new()];
                for (on, dst) in [false, true].into_iter().zip(&mut img) {
                    let mut scene = Scene::new();
                    let cam = scene
                        .add("camera")
                        .at(0., 3., 6.)
                        .look_at(Vec3::ZERO)
                        .with(Camera::perspective(60., 0.055, 500.))
                        .id();
                    scene
                        .add("sun")
                        .at(0.8, 0.6, 0.)
                        .with(DirectionalLight::new(Vec3::ONE, 1.).with_source_radius(0.02));
                    let mut plane = Geometry::plane_geometry(60., 60.)?;
                    let uv: Vec<[f32; 2]> = plane
                        .vertices()
                        .iter()
                        .map(|v| [v.position[0] / 2., -v.position[1] / 2.])
                        .collect();
                    plane = plane.with_uvs(uv)?;
                    scene
                        .add("ground")
                        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
                        .with(
                            Mesh::new(plane, Vec3::splat(0.6))
                                .with_material_id(0)
                                .as_static(),
                        );
                    scene.add("beam").at(16., 12., 0.).with(
                        Mesh::new(Geometry::box_geometry(2., 0.2, 40.)?, Vec3::ONE).as_static(),
                    );
                    let mut pipe = g.pipeline(SIZE[0], SIZE[1], 2048);
                    pipe.set_materials(table(&g, 2, &[pair[0], pair[1], pair[1], pair[0]])?)?;
                    pipe.settings.stages = if on {
                        STAGE_CSM | STAGE_SHADOW_CACHE
                    } else {
                        0
                    };
                    pipe.settings.debug_view = DebugView::DirectOnly;
                    *dst = if hdr {
                        pipe.settings.stages |= STAGE_HDR;
                        g.shot(&mut pipe, &mut scene, cam, SIZE, 3)?
                    } else {
                        let t = g.target(SIZE[0], SIZE[1], w::TextureFormat::Rgba16Float);
                        let v = t.create_view(&Default::default());
                        for _ in 0..3 {
                            pipe.render(&g.queue, &mut scene, cam, &v)?;
                        }
                        g.read(&t)?
                            .into_iter()
                            .map(|p| p.map(invert_aces))
                            .collect()
                    };
                }
                vis.push(
                    img[0]
                        .iter()
                        .zip(&img[1])
                        .map(|(a, b)| {
                            if a[0] > 0.01 {
                                (b[0] / a[0]).min(1.)
                            } else {
                                -1.
                            }
                        })
                        .collect::<Vec<f32>>(),
                );
            }
            let pen: Vec<(f32, f32)> = vis[0]
                .iter()
                .zip(&vis[1])
                .filter(|(h, f)| **h >= 0. && **f >= 0. && (**f < 0.98 || **h < 0.98))
                .map(|(h, f)| (*h, *f))
                .collect();
            let err = pen.iter().map(|(h, f)| (h - f).abs()).sum::<f32>() / pen.len().max(1) as f32;
            let big = pen.iter().filter(|(h, f)| (h - f).abs() > 0.2).count();
            println!(
                "N4b map tilt {tilt:2} deg: {} shadow px, mean |vis_hdr - vis_forward| {err:.3}, {big} px ({:.1} %) off by > 0.2",
                pen.len(),
                100. * big as f32 / pen.len().max(1) as f32
            );
        }
        Ok(())
    }

    /// C3/N7: recover the shaded normal from the GeometryClusters debug view, which writes
    /// 0.14 * (0.38 + 0.62 * max(n.sun, 0)) with the prepass normal, for six sun directions.
    #[test]
    fn c3_mapped_normal_frames() -> Result<()> {
        let g = Gpu::new()?;
        let local = Vec3::new(0.35, 0.5, 0.79).normalize();
        let cases: [(&str, Affine3A, bool, bool); 6] = [
            ("identity", Affine3A::IDENTITY, false, false),
            ("mirrored u", Affine3A::IDENTITY, true, false),
            (
                "scale 3,0.5,1 + rot",
                Affine3A::from_scale_rotation_translation(
                    Vec3::new(3., 0.5, 1.),
                    Quat::from_euler(vela::glam::EulerRot::XYZ, 0.3, -0.4, 0.7),
                    Vec3::ZERO,
                ),
                false,
                false,
            ),
            (
                "scale + mirrored u",
                Affine3A::from_scale_rotation_translation(
                    Vec3::new(3., 0.5, 1.),
                    Quat::from_euler(vela::glam::EulerRot::XYZ, 0.3, -0.4, 0.7),
                    Vec3::ZERO,
                ),
                true,
                false,
            ),
            (
                "negative scale x",
                Affine3A::from_scale(Vec3::new(-1., 1., 1.)),
                false,
                false,
            ),
            (
                "back face",
                Affine3A::from_quat(Quat::from_rotation_y(std::f32::consts::PI - 0.3)),
                false,
                true,
            ),
        ];
        for (name, m, mirror, back) in cases {
            let mut axis = [0f32; 6];
            for (k, value) in axis.iter_mut().enumerate() {
                let mut scene = Scene::new();
                let cam = scene
                    .add("camera")
                    .at(0., 0., 5.)
                    .with(Camera::perspective(30., 0.1, 50.))
                    .id();
                let mut d = [0f32; 3];
                d[k / 2] = if k % 2 == 0 { 1. } else { -1. };
                let d = Vec3::from(d);
                scene
                    .add("sun")
                    .at(d.x, d.y, d.z)
                    .with(DirectionalLight::new(Vec3::ONE, 1.));
                let plane = Geometry::plane_geometry(2., 2.)?;
                // glTF/WebGPU layout: v grows downwards, u to the right (or mirrored).
                let uv: Vec<[f32; 2]> = plane
                    .vertices()
                    .iter()
                    .map(|v| {
                        let u = 0.5 + 0.5 * v.position[0];
                        [if mirror { 1. - u } else { u }, 0.5 - 0.5 * v.position[1]]
                    })
                    .collect();
                let (s, r, t) = m.to_scale_rotation_translation();
                let id = scene
                    .add("quad")
                    .with(Mesh::new(plane.with_uvs(uv)?, Vec3::ONE).with_material_id(0))
                    .id();
                let node = scene.transform_mut(id)?;
                node.scale = s;
                node.rotation = r;
                node.position = t;
                let mut pipe = g.pipeline(64, 64, 64);
                pipe.settings.stages = STAGE_HDR;
                pipe.settings.debug_view = DebugView::GeometryClusters;
                pipe.set_materials(table(&g, 1, &[encode(local)])?)?;
                let img = g.shot(&mut pipe, &mut scene, cam, [64, 64], 1)?;
                *value = (img[32 * 64 + 32][0] / 0.14 - 0.38) / 0.62;
            }
            let got = Vec3::new(axis[0] - axis[1], axis[2] - axis[3], axis[4] - axis[5]);
            let t = m
                .transform_vector3(if mirror { Vec3::NEG_X } else { Vec3::X })
                .normalize();
            let n = m
                .transform_vector3(Vec3::X)
                .cross(m.transform_vector3(Vec3::Y))
                .normalize();
            let n = if n.dot(m.matrix3.determinant().signum() * n) < 0. {
                -n
            } else {
                n
            };
            let up = m.transform_vector3(Vec3::Y);
            let up = (up - n * n.dot(up) - t * t.dot(up)).normalize();
            let sign = if back { -1. } else { 1. };
            let want = |b: Vec3| ((t * local.x + b * local.y + n * local.z) * sign).normalize();
            println!(
                "C3 {name:20}: shaded n {got:.3?} | +green = -dP/dv (glTF, up in the image) {:.3?} err {:.1} deg | +green = +dP/dv err {:.1} deg",
                want(up),
                got.normalize()
                    .dot(want(up))
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees(),
                got.normalize()
                    .dot(want(-up))
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees(),
            );
        }
        Ok(())
    }
}

#[cfg(feature = "ibl")]
mod ibl {
    use super::*;
    use vela::lighting::ibl::Probe;

    /// N8: orientation without an installed probe turns the hemisphere fallback off.
    #[test]
    fn n8_orientation_without_probe() -> Result<()> {
        let g = Gpu::new()?;
        let cube = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::splat(0.5));
        let mut s = shadow_stage(false, cube)?;
        s.scene
            .add("ambient")
            .with(vela::lights::HemisphereLight::new(
                Vec3::splat(0.5),
                Vec3::splat(0.2),
                1.,
            ));
        for oriented in [false, true] {
            let mut pipe = g.pipeline(SIZE[0], SIZE[1], 256);
            pipe.settings.debug_view = DebugView::IndirectOnly;
            if oriented {
                pipe.renderer.environment.set_orientation(&g.queue, 0., 1.);
            }
            let img = g.shot(&mut pipe, &mut s.scene, s.cam, SIZE, 2)?;
            println!(
                "N8 set_orientation={oriented}: mean indirect {:.4}",
                img.iter().map(|p| p[1]).sum::<f32>() / img.len() as f32
            );
        }
        Ok(())
    }

    /// C4: GPU white furnace: probe = 1 everywhere, no sun. A white surface must return 1.
    #[test]
    fn c4_gpu_white_furnace() -> Result<()> {
        let g = Gpu::new()?;
        let probe = Probe::bake(&[[1.; 3]], [1, 1], 64, 32).context("probe")?;
        for metal in [0f32, 1.] {
            for rough in [0.08f32, 0.3, 0.6, 1.] {
                let mut scene = Scene::new();
                let cam = scene
                    .add("camera")
                    .at(0., 0., 4.)
                    .with(Camera::perspective(35., 0.1, 50.))
                    .id();
                scene.add("ball").with(Mesh::new(
                    Geometry::sphere_geometry(1., 128, 64)?,
                    Material {
                        color: Vec3::ONE,
                        metalness: metal,
                        roughness: rough,
                        ..Default::default()
                    },
                ));
                let mut pipe = g.pipeline(256, 256, 64);
                pipe.settings.stages = STAGE_HDR;
                pipe.settings.debug_view = DebugView::IndirectOnly;
                anyhow::ensure!(pipe.renderer.set_environment(&g.queue, Some(&probe)));
                let img = g.shot(&mut pipe, &mut scene, cam, [256, 256], 1)?;
                let lit: Vec<f32> = img.iter().map(|p| p[0]).filter(|v| *v > 0.2).collect();
                println!(
                    "C4 metal {metal} rough {rough:.2}: {} px, radiance min {:.4} mean {:.4} max {:.4} (expected 1)",
                    lit.len(),
                    lit.iter().copied().fold(f32::INFINITY, f32::min),
                    lit.iter().sum::<f32>() / lit.len() as f32,
                    lit.iter().copied().fold(0., f32::max)
                );
            }
        }
        Ok(())
    }
}
