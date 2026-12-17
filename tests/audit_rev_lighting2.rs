//! Audit PoC (branch agent/rev-lighting only), part 2: light grid budget, fog history, probes, regressions.
//! cargo test --release -j 6 --test audit_rev_lighting2 [--features showcase] -- --nocapture --test-threads 1
#![cfg(all(
    feature = "lighting",
    feature = "gpu",
    feature = "software",
    not(target_arch = "wasm32")
))]
use anyhow::Result;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{
        DebugView, LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_CSM, STAGE_FROXEL_FOG,
        STAGE_HDR, STAGE_HEIGHT_FOG, STAGE_SHADOW_CACHE,
        software::{SurfacePoint, eval_brdf_split},
    },
    lights::PointLight,
    prelude::*,
    vela_shader::ggx::{env_brdf_approx, specular_sky_weight},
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

fn ground(scene: &mut Scene, size: f32) -> Result<()> {
    scene
        .add("ground")
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(Mesh::new(Geometry::plane_geometry(size, size)?, Vec3::splat(0.6)).as_static());
    Ok(())
}

/// G1: the index pool is 1 Mi entries for every resolution; overflowing cells get no lights.
#[test]
fn g1_light_grid_budget() -> Result<()> {
    let g = Gpu::new()?;
    for (size, radius, count) in [[1920u32, 1080u32], [3840, 2160]]
        .into_iter()
        .flat_map(|s| [20f32, 60.].map(|r| (s, r)))
        .flat_map(|(s, r)| [8usize, 16, 32, 64].map(|c| (s, r, c)))
    {
        {
            let mut scene = Scene::new();
            let cam = scene
                .add("camera")
                .at(0., 4., 20.)
                .look_at(Vec3::new(0., 2., 0.))
                .with(Camera::perspective(60., 0.1, 400.))
                .id();
            ground(&mut scene, 120.)?;
            for i in 0..count {
                let a = i as f32 * 2.399_963;
                let r = 14. * ((i as f32 + 0.5) / count as f32).sqrt();
                scene
                    .add("lamp")
                    .at(r * a.cos(), 5., r * a.sin())
                    .with(PointLight::new(Vec3::ONE, 20., radius));
            }
            let start = std::time::Instant::now();
            let mut img = Vec::with_capacity(2);
            for budget in [1_048_576u32, 1 << 26] {
                let mut pipe = g.pipeline(size[0], size[1], 64);
                pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
                pipe.settings.debug_view = DebugView::DirectOnly;
                pipe.settings.light_grid.max_culled_entries = budget;
                img.push(g.shot(&mut pipe, &mut scene, cam, size, 2)?);
            }
            if radius == 60. {
                dump(&format!("g1_{}_{count}.ppm", size[1]), &img[0], size, 0.4)?;
                dump(
                    &format!("g1_{}_{count}_ref.ppm", size[1]),
                    &img[1],
                    size,
                    0.4,
                )?;
            }
            let lit = img[1].iter().filter(|p| p[0] > 1e-3).count();
            let black = img[0]
                .iter()
                .zip(&img[1])
                .filter(|(a, b)| b[0] > 1e-3 && a[0] < 0.01 * b[0])
                .count();
            let wrong = img[0]
                .iter()
                .zip(&img[1])
                .filter(|(a, b)| (a[0] - b[0]).abs() > 0.02 * b[0].max(1e-3))
                .count();
            println!(
                "G1 {}x{} {count:2} lights r={radius} m: {:.1} % of lit pixels wrong, {:.1} % black (default max_culled_entries vs 64 Mi), {:.1} s",
                size[0],
                size[1],
                100. * wrong as f32 / lit.max(1) as f32,
                100. * black as f32 / lit.max(1) as f32,
                start.elapsed().as_secs_f32()
            );
        }
    }
    Ok(())
}

/// G2: fog attenuates the sun on its way to the air, not on its way to the ground below it.
#[test]
fn g2_surface_sun_ignores_fog_path() -> Result<()> {
    let g = Gpu::new()?;
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 1.7, 0.)
        .look_at(Vec3::new(0., 0., -3.))
        .with(Camera::perspective(50., 0.055, 400.))
        .id();
    let dir = Vec3::new(-0.62, 0.34, -0.71).normalize();
    scene
        .add("sun")
        .at(dir.x, dir.y, dir.z)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    ground(&mut scene, 60.)?;
    let mut mean = [0f32; 2];
    for (fog, out) in [false, true].into_iter().zip(&mut mean) {
        let mut pipe = g.pipeline(320, 180, 64);
        pipe.settings.fog =
            vela::lighting::volumetric::FogSettings::dual_layer_valley(0.022, 1.5, 0.11, 12.);
        pipe.settings.stages = STAGE_HDR | if fog { STAGE_HEIGHT_FOG } else { 0 };
        pipe.settings.debug_view = DebugView::DirectOnly;
        let img = g.shot(&mut pipe, &mut scene, cam, [320, 180], 2)?;
        *out = img[90 * 320 + 160][0];
    }
    let fog = vela::lighting::volumetric::FogSettings::dual_layer_valley(0.022, 1.5, 0.11, 12.);
    let tau: f32 = fog
        .layers
        .iter()
        .map(|l| l.density * (l.falloff * l.height).exp() / (l.falloff * dir.y))
        .sum();
    println!(
        "G2 direct sun on the ground (y = 0): fog off {:.4}, fog on {:.4}; T_sun(0) used for the air just above it: {:.3}",
        mean[0],
        mean[1],
        (-tau).exp()
    );
    Ok(())
}

/// G3: frame-to-frame noise of froxel fog for a frozen scene and camera.
#[test]
fn g3_froxel_history_noise() -> Result<()> {
    let g = Gpu::new()?;
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 3., 18.)
        .look_at(Vec3::new(0., 3., 0.))
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    scene
        .add("sun")
        .at(0.8, 0.6, -0.3)
        .with(DirectionalLight::new(Vec3::ONE, 5.));
    ground(&mut scene, 200.)?;
    let slat = Geometry::box_geometry(0.4, 12., 0.4)?;
    for i in 0..16 {
        scene
            .add("slat")
            .at(i as f32 * 1.6 - 12., 6., -4.)
            .with(Mesh::new(slat.clone(), Vec3::splat(0.4)).as_static());
    }
    for weight in [0f32, 0.9] {
        let mut pipe = g.pipeline(640, 360, 2048);
        pipe.settings.stages =
            STAGE_HDR | STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
        pipe.settings.debug_view = DebugView::VolumetricInscatter;
        pipe.settings.fog.layers[0].density = 0.03;
        pipe.settings.fog.layers[0].falloff = 0.05;
        pipe.settings.fog.sun_inscatter_intensity = 1.35;
        pipe.settings.froxel_fog.history_weight = weight;
        g.shot(&mut pipe, &mut scene, cam, [640, 360], 80)?;
        const N: usize = 24;
        let mut frames = Vec::with_capacity(N);
        for _ in 0..N {
            frames.push(g.shot(&mut pipe, &mut scene, cam, [640, 360], 1)?);
        }
        let mut dev: Vec<f32> = (0..640 * 360)
            .map(|i| {
                let m = frames.iter().map(|f| f[i][0]).sum::<f32>() / N as f32;
                let v = frames.iter().map(|f| (f[i][0] - m).powi(2)).sum::<f32>() / N as f32;
                v.sqrt() / m.max(1e-4)
            })
            .collect();
        dev.sort_by(f32::total_cmp);
        let at = |q: f32| 100. * dev[((dev.len() - 1) as f32 * q) as usize];
        println!(
            "G3 history_weight {weight}: temporal sigma/mean of in-scatter, frozen scene: p50 {:.2} %, p90 {:.2} %, p99 {:.2} %, max {:.2} %",
            at(0.5),
            at(0.9),
            at(0.99),
            at(1.)
        );
    }
    Ok(())
}

/// VF-7: frames until a switched-off light leaves the froxel history.
#[test]
fn g4_light_off_lag() -> Result<()> {
    let g = Gpu::new()?;
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 2., 10.)
        .look_at(Vec3::new(0., 2., 0.))
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    ground(&mut scene, 100.)?;
    let lamp = scene
        .add("lamp")
        .at(0., 2.5, 0.)
        .with(PointLight::new(Vec3::ONE, 60., 12.))
        .id();
    let mut pipe = g.pipeline(320, 180, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS | STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.fog.layers[0].density = 0.03;
    pipe.settings.fog.layers[0].falloff = 0.05;
    pipe.settings.fog.inscatter_color = Vec3::ZERO;
    let probe = 70 * 320 + 160;
    let on = g.shot(&mut pipe, &mut scene, cam, [320, 180], 60)?[probe][0];
    scene
        .get_mut::<PointLight>(lamp)
        .ok_or_else(|| anyhow::anyhow!("lamp"))?
        .intensity = 0.;
    let mut left = Vec::with_capacity(60);
    for _ in 0..60 {
        left.push(g.shot(&mut pipe, &mut scene, cam, [320, 180], 1)?[probe][0]);
    }
    let done = left.iter().position(|v| *v < 0.01 * on);
    println!(
        "G4 light off: in-scatter {on:.4}, first frames {:?}, < 1 % after {:?} frames",
        &left[..4],
        done.map(|n| n + 1)
    );
    Ok(())
}

/// SD-1 regression: garden sun and cascade settings on unoccluded flat ground.
#[test]
fn r1_flat_ground_visibility() -> Result<()> {
    let g = Gpu::new()?;
    let (az, el) = (-1.277f32, 0.156f32);
    let sun = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 1.7, 0.)
        .look_at(Vec3::new(0., 1.7 - 0.05, -1.))
        .with(Camera::perspective(61., 0.055, 2000.))
        .id();
    scene
        .add("sun")
        .at(sun.x, sun.y, sun.z)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    ground(&mut scene, 900.)?;
    let mut img = Vec::with_capacity(2);
    let mut splits = [0f32; 4];
    for stages in [0, STAGE_CSM | STAGE_SHADOW_CACHE] {
        let mut pipe = g.pipeline(1280, 720, 2048);
        pipe.settings.stages = STAGE_HDR | stages;
        pipe.settings.debug_view = DebugView::DirectOnly;
        pipe.settings.csm.max_distance = 108.;
        pipe.settings.csm.caster_back_distance = 112.;
        pipe.settings.csm.distribution_ratio = 2.25;
        pipe.settings.csm.transition_fraction = 0.26;
        img.push(g.shot(&mut pipe, &mut scene, cam, [1280, 720], 4)?);
        if let Some(c) = pipe.extractor.cascades {
            splits = c.slices.map(|s| s.split_far);
        }
    }
    let vis: Vec<f32> = img[0]
        .iter()
        .zip(&img[1])
        .filter(|(a, _)| a[0] > 1e-3)
        .map(|(a, b)| b[0] / a[0])
        .collect();
    println!(
        "R1 (SD-1) garden sun {:.1} deg, splits {splits:?}: {} ground px, vis mean {:.4} min {:.4}, px < 0.98: {}",
        el.to_degrees(),
        vis.len(),
        vis.iter().sum::<f32>() / vis.len() as f32,
        vis.iter().copied().fold(1., f32::min),
        vis.iter().filter(|v| **v < 0.98).count()
    );
    Ok(())
}

/// S-2 regression: HDR resolve and forward path agree on the orientation of smooth normals.
#[test]
fn r2_silhouette_normals() -> Result<()> {
    let g = Gpu::new()?;
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::perspective(40., 0.1, 100.))
        .id();
    scene
        .add("sun")
        .at(1., 0., 0.)
        .with(DirectionalLight::new(Vec3::ONE, 1.));
    scene.add("ball").with(Mesh::new(
        Geometry::sphere_geometry(1., 6, 6)?,
        Vec3::splat(0.5),
    ));
    let mut pipe = g.pipeline(512, 512, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.debug_view = DebugView::DirectOnly;
    let hdr = g.shot(&mut pipe, &mut scene, cam, [512, 512], 2)?;
    let mut pipe = g.pipeline(512, 512, 64);
    pipe.settings.stages = 0;
    pipe.settings.debug_view = DebugView::DirectOnly;
    let t = g.target(512, 512, w::TextureFormat::Rgba16Float);
    let v = t.create_view(&Default::default());
    for _ in 0..2 {
        pipe.render(&g.queue, &mut scene, cam, &v)?;
    }
    let aces = |x: f32| (x * (x * 2.51 + 0.03)) / (x * (x * 2.43 + 0.59) + 0.14);
    let ldr = g.read(&t)?;
    let drawn = hdr.iter().filter(|p| p[0] > 1e-3).count();
    let wrong = hdr
        .iter()
        .zip(&ldr)
        .filter(|(h, l)| (aces(h[0]) - l[0]).abs() > 0.02)
        .count();
    println!(
        "R2 (S-2) 6-segment sphere: {wrong} px differ between HDR resolve and forward ({drawn} sunlit px)"
    );
    Ok(())
}

fn brdf_spec_albedo(f0: Vec3, metal: f32, rough: f32, nv: f32) -> f64 {
    let v = Vec3::new((1. - nv * nv).sqrt(), 0., nv);
    let s = SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Z,
        view_dir: v,
        base_color: f0,
        metallic: metal,
        roughness: rough,
        emission: Vec3::ZERO,
    };
    let a2 = f64::from(rough).powi(4);
    const N: usize = 512;
    let mut sum = 0f64;
    for i in 0..N {
        for j in 0..N {
            let (u1, u2) = ((i as f64 + 0.5) / N as f64, (j as f64 + 0.5) / N as f64);
            let ct = ((1. - u1) / (1. + (a2 - 1.) * u1)).sqrt();
            let st = (1. - ct * ct).max(0.).sqrt();
            let phi = std::f64::consts::TAU * u2;
            let h = Vec3::new((st * phi.cos()) as f32, (st * phi.sin()) as f32, ct as f32);
            let vh = v.dot(h);
            let l = 2. * vh * h - v;
            if vh > 0. && l.z > 0. {
                let d = a2 / (std::f64::consts::PI * (ct * ct * (a2 - 1.) + 1.).powi(2));
                let pdf = d * ct / (4. * f64::from(vh));
                sum += f64::from(eval_brdf_split(&s, l.normalize()).1.x) / pdf;
            }
        }
    }
    sum / (N * N) as f64
}

/// S-7/S-8: compensated specular albedo, fit against an independent quadrature.
#[test]
fn r3_dfg_and_multiscatter() {
    let (mut worst_metal, mut worst_dielectric) = (0f64, 0f64);
    for rough in [0.08f32, 0.15, 0.3, 0.5, 0.75, 1.] {
        for nv in [0.05f32, 0.2, 0.5, 1.] {
            let metal = brdf_spec_albedo(Vec3::ONE, 1., rough, nv);
            worst_metal = worst_metal.max((metal - 1.).abs());
            let [a, b] = env_brdf_approx(nv, rough);
            let gain = 1. + 0.04 * (1. / (a + b) - 1.);
            let want = brdf_spec_albedo(Vec3::ONE, 0., rough, nv);
            let got = f64::from((0.04 * a + b) * gain);
            worst_dielectric = worst_dielectric.max((got / want - 1.).abs());
        }
    }
    println!(
        "R3 (S-8) white metal directional albedo: max |E - 1| {worst_metal:.4}; (S-7) f0 = 0.04 env albedo vs quadrature of the direct BRDF: max relative error {:.2} %",
        100. * worst_dielectric
    );
}

/// S-6: sky weight of the specular lobe against GGX importance sampling.
#[test]
fn r4_sky_weight() {
    let mut worst = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
    for rough in [0.08f32, 0.3, 0.6, 1.] {
        for tilt in [0f32, 30., 60., 90., 120., 150., 180.] {
            for view in [-80f32, -60., -30., 0., 30., 60., 80.] {
                let (s, c) = tilt.to_radians().sin_cos();
                let n = Vec3::new(s, c, 0.);
                let t = Vec3::new(c, -s, 0.);
                let (vs, vc) = view.to_radians().sin_cos();
                let v = n * vc + t * vs;
                let b = n.cross(t);
                let a2 = rough.powi(4);
                let (mut up, mut all) = (0f64, 0f64);
                for i in 0..256 {
                    for j in 0..256 {
                        let (u1, u2) = ((i as f32 + 0.5) / 256., (j as f32 + 0.5) / 256.);
                        let ct = ((1. - u1) / (1. + (a2 - 1.) * u1)).sqrt();
                        let st = (1. - ct * ct).max(0.).sqrt();
                        let phi = std::f32::consts::TAU * u2;
                        let h = t * (st * phi.cos()) + b * (st * phi.sin()) + n * ct;
                        let vh = v.dot(h);
                        let l = 2. * vh * h - v;
                        let nl = n.dot(l);
                        if vh <= 0. || nl <= 0. {
                            continue;
                        }
                        let nv = vc.max(1e-3);
                        let g = 2. * nl * nv
                            / (nl * (nv * nv * (1. - a2) + a2).sqrt()
                                + nv * (nl * nl * (1. - a2) + a2).sqrt());
                        let w = f64::from(g * vh / (nv * ct));
                        all += w;
                        up += if l.y > 0. { w } else { 0. };
                    }
                }
                let want = (up / all.max(1e-9)) as f32;
                let r = 2. * n.dot(v) * n - v;
                let got = specular_sky_weight(n.y, r.y, rough);
                if (got - want).abs() > worst.0 {
                    worst = ((got - want).abs(), rough, tilt, view, got, want);
                }
            }
        }
    }
    println!(
        "R4 (S-6) worst |weight - exact| {:.3} at rough {} surface tilt {} deg view {} deg: {:.3} vs {:.3}",
        worst.0, worst.1, worst.2, worst.3, worst.4, worst.5
    );
    for rough in [0.08f32, 0.3, 0.6, 1.] {
        println!(
            "   floor n.v 0.1 rough {rough}: {:.3} (exact 1)",
            specular_sky_weight(1., 0.1, rough)
        );
    }
}

#[cfg(feature = "ibl")]
mod probe {
    use super::*;
    use std::f32::consts::{PI, TAU};
    use vela::lighting::ibl::Probe;

    fn direction(x: usize, y: usize, w: usize, h: usize) -> (Vec3, f32) {
        let (r, c) = (PI * (y as f32 + 0.5) / h as f32).sin_cos();
        let az = TAU * ((x as f32 + 0.5) / w as f32 - 0.5);
        (
            Vec3::new(r * az.sin(), c, -r * az.cos()),
            r * (PI / h as f32) * (TAU / w as f32),
        )
    }

    /// I1: mip 0 point-samples the panorama and SH comes from mip 0 only.
    #[test]
    fn i1_small_sun_in_panorama() -> Result<()> {
        let (w, h) = (2048usize, 1024usize);
        for size in [64u32, 128, 256] {
            let (mut lo, mut hi) = (f32::INFINITY, 0f32);
            let (mut lo2, mut hi2) = (f32::INFINITY, 0f32);
            for k in 0..12 {
                let sun = Vec3::new(
                    (k as f32 * 0.53).sin(),
                    0.5 + 0.03 * k as f32,
                    -(k as f32 * 0.53).cos(),
                )
                .normalize();
                let (mut pixels, mut exact, mut up) = (Vec::with_capacity(w * h), 0f64, 0f64);
                for y in 0..h {
                    for x in 0..w {
                        let (d, omega) = direction(x, y, w, h);
                        let l = if d.dot(sun) > 0.00465f32.cos() {
                            44_000.
                        } else {
                            0.5
                        };
                        exact += f64::from(l * d.dot(sun).max(0.) * omega);
                        up += f64::from(l * d.y.max(0.) * omega);
                        pixels.push([l; 3]);
                    }
                }
                let Some(p) = Probe::bake(&pixels, [w as u32, h as u32], size, 1) else {
                    anyhow::bail!("bake")
                };
                let got = p.irradiance_over_pi(sun).x / (exact as f32 / PI);
                let gup = p.irradiance_over_pi(Vec3::Y).x / (up as f32 / PI);
                lo = lo.min(got);
                hi = hi.max(got);
                lo2 = lo2.min(gup);
                hi2 = hi2.max(gup);
            }
            println!(
                "I1 probe size {size}, 2048x1024 panorama with a 0.27 deg radius sun, 12 positions: irradiance/exact toward the sun {lo:.2}..{hi:.2}, horizontal ground {lo2:.2}..{hi2:.2}"
            );
        }
        Ok(())
    }

    /// I2: prefilter noise at the sample counts the examples use.
    #[test]
    fn i2_prefilter_samples() -> Result<()> {
        let (w, h) = (128usize, 64usize);
        let sun = Vec3::new(0.3, 0.16, -0.9).normalize();
        let mut pixels = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (d, _) = direction(x, y, w, h);
                let glow = d.dot(sun).max(0.).powi(64);
                pixels.push([0.3 * (1.15 - 0.35 * d.y) + 3. * glow; 3]);
            }
        }
        let decode = |p: &Probe| p.texels.iter().map(|t| half(t[0])).collect::<Vec<_>>();
        let Some(reference) = Probe::bake(&pixels, [128, 64], 64, 16384) else {
            anyhow::bail!("bake")
        };
        let reference = decode(&reference);
        for samples in [32u32, 64, 128, 1024] {
            let Some(p) = Probe::bake(&pixels, [128, 64], 64, samples) else {
                anyhow::bail!("bake")
            };
            let got = decode(&p);
            let mut line = format!(
                "I2 outdoors-like sky, {samples} samples, max relative texel error per mip:"
            );
            let mut at = 0usize;
            for mip in 0..=6 {
                let n = 6 * (64usize >> mip).pow(2);
                let e = got[at..at + n]
                    .iter()
                    .zip(&reference[at..at + n])
                    .map(|(a, b)| (a / b - 1.).abs())
                    .fold(0., f32::max);
                line += &format!(" {:.1}%", 100. * e);
                at += n;
            }
            println!("{line}");
        }
        Ok(())
    }
}
