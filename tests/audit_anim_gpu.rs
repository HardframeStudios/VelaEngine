//! Audit PoC: GPU skinning inside the renderer. Run:
//! cargo test --release -j 6 --features gpu-skinning,morph-targets,animation-blending --test audit_anim_gpu -- --nocapture --test-threads 1
#![cfg(all(
    feature = "gpu-skinning",
    feature = "morph-targets",
    feature = "lighting",
    not(target_arch = "wasm32")
))]
use anyhow::{Context, Result};
use std::sync::Arc;
use vela::{
    animation::{BonePalette, Influence, MorphTargets, SurfacePoint},
    geometry::Vertex,
    gpu::{self, skinning::*, wgpu as w},
    lighting::{LightingPipeline, STAGE_CSM, STAGE_HDR, STAGE_SHADOW_CACHE},
    prelude::*,
};

pub struct Rng(pub u64);
impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    pub fn vec(&mut self, a: f32, b: f32) -> Vec3 {
        Vec3::new(self.range(a, b), self.range(a, b), self.range(a, b))
    }
}

pub fn device() -> Result<(w::Device, w::Queue)> {
    let adapter = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    println!("adapter: {}", adapter.get_info().name);
    Ok(pollster::block_on(gpu::request_device(&adapter))?)
}

pub fn read(
    device: &w::Device,
    queue: &w::Queue,
    src: &w::Buffer,
    offset: u64,
    size: u64,
) -> Result<Vec<u8>> {
    let dst = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(src, offset, &dst, 0, size);
    queue.submit([encoder.finish()]);
    dst.slice(..).map_async(w::MapMode::Read, |_| {});
    device.poll(w::PollType::wait_indefinitely())?;
    let out = dst.slice(..).get_mapped_range()?.to_vec();
    Ok(out)
}

pub fn rigid(
    device: &w::Device,
    pipeline: &Arc<SkinningPipeline>,
    g: &Geometry,
    reach: f32,
) -> Result<GpuSkin> {
    let influences = vec![
        Influence {
            joints: [0; 4],
            weights: [1., 0., 0., 0.]
        };
        g.vertices().len()
    ];
    let b = g.bounds();
    Ok(GpuSkin::new(
        device,
        pipeline.clone(),
        SkinSource {
            geometry: g,
            bounds: Bounds {
                center: b.center,
                half_size: b.half_size + reach,
            },
            influences: &influences,
            bones: 1,
            morphs: None,
        },
    )?)
}
pub fn pose(palette: &mut BonePalette, m: Mat4) {
    palette.previous[0] = palette.current[0];
    palette.current[0] = m;
}

#[test]
fn p1_gpu_matches_f64() -> Result<()> {
    let (device, queue) = device()?;
    let pipeline = Arc::new(SkinningPipeline::new(&device));
    let mut rng = Rng(0x1234_aaaa_5555_0001);
    let mut pool = gpu::GeometryPool::new(&device);
    let (mut pos, mut old, mut angle, mut count) = (0f64, 0f64, 0f64, 0);
    for scale in [1f32, 0.01, 1e-4] {
        let (mut p_err, mut n_err) = (0f64, 0f64);
        // Three characters with different joint counts share one pool and one submission.
        let mut skins = Vec::with_capacity(3);
        for bones in [1usize, 37, 300] {
            let n = 700;
            let vertices: Vec<_> = (0..n)
                .map(|_| Vertex::new(rng.vec(-1., 1.), rng.vec(-1., 1.).normalize_or(Vec3::Y)))
                .collect();
            let g = Geometry::new(vertices, (0..699).collect())?;
            let influences: Vec<_> = (0..n)
                .map(|_| Influence {
                    joints: std::array::from_fn(|_| (rng.bits() % bones as u64) as u16),
                    weights: [rng.unit() + 0.01, rng.unit(), rng.unit(), rng.unit()],
                })
                .collect();
            let morphs = MorphTargets {
                vertices: n,
                deltas: (0..3 * n)
                    .map(|_| SurfacePoint {
                        position: rng.vec(-0.3, 0.3),
                        normal: rng.vec(-0.1, 0.1),
                    })
                    .collect(),
            };
            let skin = GpuSkin::new(
                &device,
                pipeline.clone(),
                SkinSource {
                    geometry: &g,
                    bounds: g.bounds(),
                    influences: &influences,
                    bones,
                    morphs: Some(&morphs),
                },
            )?;
            pool.ensure_base(&device, &queue, &skin.geometry)?;
            let mut palette = BonePalette::new(bones);
            // One mirrored, nonuniform scale per skin keeps the blends invertible.
            let s = Vec3::new(1., 2.5, if bones == 37 { -0.7 } else { 0.7 }) * scale;
            for m in palette.current.iter_mut().chain(&mut palette.previous) {
                let axis = rng.vec(-1., 1.).normalize_or(Vec3::Y);
                *m = Mat4::from_translation(rng.vec(-2., 2.))
                    * Mat4::from_axis_angle(axis, rng.range(-0.5, 0.5))
                    * Mat4::from_scale(s);
            }
            let weights: [[f32; 3]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| rng.range(-0.5, 1.5)));
            skins.push((g, influences, morphs, skin, palette, weights));
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        for (.., skin, palette, weights) in &mut skins {
            skin.encode(
                &device,
                &queue,
                &mut encoder,
                &pool,
                palette,
                [&weights[0], &weights[1]],
            )?;
        }
        queue.submit([encoder.finish()]);
        for (g, influences, morphs, skin, palette, weights) in &skins {
            let slot = pool.slot(skin.geometry.key()).context("slot")?;
            let n = g.vertices().len();
            let bytes = read(
                &device,
                &queue,
                &pool.vertices,
                u64::from(slot.base_vertex) * 24,
                n as u64 * 24,
            )?;
            let now: &[f32] = bytemuck::cast_slice(&bytes);
            let bytes = read(&device, &queue, &skin.previous, 0, n as u64 * 16)?;
            let previous: &[f32] = bytemuck::cast_slice(&bytes);
            for i in 0..n {
                let sum: f64 = influences[i].weights.iter().map(|&x| f64::from(x)).sum();
                for (k, bones) in [&palette.current, &palette.previous]
                    .into_iter()
                    .enumerate()
                {
                    let mut p = Vec3::from(g.vertices()[i].position).as_dvec3();
                    let mut v = Vec3::from(g.vertices()[i].normal).as_dvec3();
                    for (t, &w) in weights[k].iter().enumerate() {
                        let d = morphs.deltas[t * n + i];
                        p += d.position.as_dvec3() * f64::from(w);
                        v += d.normal.as_dvec3() * f64::from(w);
                    }
                    let mut m = glam::DMat4::ZERO;
                    for (j, &w) in influences[i].joints.iter().zip(&influences[i].weights) {
                        m += bones[*j as usize].as_dmat4() * (f64::from(w) / sum);
                    }
                    let want = m.transform_point3(p);
                    if k == 0 {
                        let got = Vec3::from_slice(&now[6 * i..]).as_dvec3();
                        p_err = p_err.max((got - want).length());
                        let wn = (glam::DMat3::from_mat4(m).inverse().transpose() * v).normalize();
                        let gn = Vec3::from_slice(&now[6 * i + 3..]).as_dvec3();
                        n_err =
                            n_err.max(2. * ((wn - gn).length() / 2.).min(1.).asin().to_degrees());
                    } else {
                        old = old
                            .max((Vec3::from_slice(&previous[4 * i..]).as_dvec3() - want).length());
                    }
                    count += 1;
                }
            }
        }
        println!(
            "P1 palette scale {scale:e}: worst GPU position error {p_err:.1e} m, normal error {n_err:.4} deg"
        );
        pos = pos.max(p_err);
        angle = angle.max(n_err);
    }
    println!(
        "P1 total {count} vertices, position {pos:.1e}, previous {old:.1e}, normal {angle:.4} deg"
    );
    Ok(())
}

/// Adding any geometry that does not fit repacks the pool from CPU data.
#[test]
fn p2_pool_growth_restores_the_bind_pose() -> Result<()> {
    let (device, queue) = device()?;
    let pipeline = Arc::new(SkinningPipeline::new(&device));
    for policy in ["default (Immediate)", "Budgeted"] {
        let mut pool = gpu::GeometryPool::new(&device);
        if policy == "Budgeted" {
            pool.policy = vela::streaming::StreamingPolicy::default();
        }
        let g = Geometry::box_geometry(1., 1., 1.)?;
        let mut skin = rigid(&device, &pipeline, &g, 5.)?;
        pool.ensure_base(&device, &queue, &skin.geometry)?;
        let mut palette = BonePalette::new(1);
        pose(&mut palette, Mat4::from_translation(3. * Vec3::X));
        let mut encoder = device.create_command_encoder(&Default::default());
        skin.encode(&device, &queue, &mut encoder, &pool, &palette, [&[], &[]])?;
        queue.submit([encoder.finish()]);
        let x = |pool: &gpu::GeometryPool| -> Result<f32> {
            let slot = pool.slot(skin.geometry.key()).context("slot")?;
            let b = read(
                &device,
                &queue,
                &pool.vertices,
                u64::from(slot.base_vertex) * 24,
                4,
            )?;
            Ok(*bytemuck::from_bytes::<f32>(&b))
        };
        let before = x(&pool)?;
        let generation = pool.generation;
        // A prop of 8k vertices streams in on a frame where the LOD holds the pose.
        let prop = Geometry::sphere_geometry(1., 128, 64)?;
        pool.ensure_base(&device, &queue, &prop)?;
        println!(
            "P2 policy {policy}: posed x {before}, after a {}-vertex prop is added x {} (bind x {}), generation {generation} -> {}",
            prop.vertices().len(),
            x(&pool)?,
            g.vertices()[0].position[0],
            pool.generation
        );
    }
    Ok(())
}

pub const SIZE: u32 = 256;
pub struct View {
    pub texture: w::Texture,
    pub view: w::TextureView,
}
pub fn target(device: &w::Device) -> View {
    let texture = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8Unorm,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    View { texture, view }
}
pub fn pixels(device: &w::Device, queue: &w::Queue, t: &View) -> Result<Vec<u8>> {
    let dst = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(SIZE * SIZE * 4),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        t.texture.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &dst,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: None,
            },
        },
        t.texture.size(),
    );
    queue.submit([encoder.finish()]);
    dst.slice(..).map_async(w::MapMode::Read, |_| {});
    device.poll(w::PollType::wait_indefinitely())?;
    let out = dst.slice(..).get_mapped_range()?.to_vec();
    Ok(out)
}
pub fn save(name: &str, data: &[u8]) -> Result<()> {
    if let Ok(dir) = std::env::var("AUDIT_OUT") {
        let mut ppm = Vec::with_capacity(data.len());
        ppm.extend_from_slice(format!("P6 {SIZE} {SIZE} 255\n").as_bytes());
        ppm.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]]),
        );
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.ppm")), ppm)?;
    }
    Ok(())
}

/// The documented LOD pattern: encode only when the mixer evaluated a pose.
#[test]
fn p2b_held_frame_after_streaming_shows_the_bind_pose() -> Result<()> {
    let (device, queue) = device()?;
    let t = target(&device);
    let mut images = Vec::with_capacity(2);
    for stream_in in [false, true] {
        let mut pipe = LightingPipeline::new(
            &device,
            &queue,
            w::TextureFormat::Rgba8Unorm,
            SIZE,
            SIZE,
            256,
        );
        pipe.settings.stages = STAGE_HDR;
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .at(0., 0., 10.)
            .with(Camera::orthographic(10., 0.1, 100.))
            .id();
        scene
            .add("sun")
            .at(1., 2., 6.)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
        let g = Geometry::box_geometry(1., 1., 1.)?;
        let mut skin = rigid(&device, &Arc::new(SkinningPipeline::new(&device)), &g, 4.)?;
        scene
            .add("actor")
            .with(Mesh::new(skin.geometry.clone(), Vec3::ONE));
        let mut palette = BonePalette::new(1);
        pose(&mut palette, Mat4::from_translation(3. * Vec3::X));
        for frame in 0..2 {
            if frame == 1 && stream_in {
                // Behind the camera: allocated by the shadow/main extraction only if drawn,
                // so keep it visible but a single pixel wide.
                scene
                    .add("prop")
                    .at(-4.9, -4.9, 0.)
                    .scale(Vec3::splat(0.01))
                    .with(Mesh::new(
                        Geometry::sphere_geometry(1., 128, 64)?,
                        Vec3::ONE,
                    ));
            }
            pipe.capture_view(&mut scene, camera, &t.view)?;
            pipe.render_captured_with(
                &queue,
                &mut scene,
                camera,
                &t.view,
                |pipe, encoder| {
                    if frame == 0 {
                        let gpu = gpu::lock_scene(&pipe.scene_gpu);
                        skin.encode(&device, &queue, encoder, &gpu.pool, &palette, [&[], &[]])?;
                    }
                    Ok(())
                },
                |_| {},
            )?;
        }
        images.push(pixels(&device, &queue, &t)?);
    }
    // Centre of mass of the drawn actor in pixels, 25.6 px per metre.
    for (image, label) in images.iter().zip(["held frame", "held frame + new prop"]) {
        let bg = &image[..3];
        let (mut sum, mut n) = (0., 0.);
        for (i, p) in image.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
            if (64..192).contains(&y) && p[..3].iter().zip(bg).any(|(a, b)| a.abs_diff(*b) > 8) {
                sum += f64::from(x);
                n += 1.;
            }
        }
        println!(
            "P2b {label}: actor centre at x = {:.2} m",
            (sum / f64::max(n, 1.) + 0.5) / 25.6 - 5.
        );
        save(&format!("hold_{}", label.replace(' ', "_")), image)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mover {
    Skinned,
    Transform,
}
/// A character standing on the spot: after `hold` still frames the pose moves
/// by 1.5 m, the scene graph does not change. Returns the last frame.
pub fn shadow_run(
    device: &w::Device,
    queue: &w::Queue,
    cache: bool,
    mover: Mover,
    frames: u32,
    drift: f32,
) -> Result<Vec<u8>> {
    let t = target(device);
    let mut pipe = LightingPipeline::new(
        device,
        queue,
        w::TextureFormat::Rgba8Unorm,
        SIZE,
        SIZE,
        1024,
    );
    pipe.settings.stages = STAGE_HDR | STAGE_CSM | STAGE_SHADOW_CACHE;
    pipe.settings.cache.enabled = cache;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 7., 9.)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 60.))
        .id();
    scene
        .add("sun")
        .at(3., 6., 2.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene
        .add("ground")
        .at(0., -0.1, 0.)
        .with(Mesh::new(Geometry::box_geometry(20., 0.2, 20.)?, Vec3::splat(0.6)).as_static());
    let g = Geometry::box_geometry(0.8, 1.6, 0.8)?;
    let mut skin = rigid(device, &Arc::new(SkinningPipeline::new(device)), &g, 2.)?;
    let actor = scene
        .add("actor")
        .at(-1., 1.2, 0.)
        .with(Mesh::new(skin.geometry.clone(), Vec3::new(0.9, 0.2, 0.1)))
        .id();
    let mut palette = BonePalette::new(1);
    for i in 0..8 + frames {
        let moved = if i >= 8 { 1.5 } else { 0. };
        if drift != 0. {
            scene.transform_mut(camera)?.position.x += drift;
        }
        let bone = if mover == Mover::Skinned { moved } else { 0. };
        if mover == Mover::Transform && i == 8 {
            scene.transform_mut(actor)?.position.x = -1. + moved;
        }
        pose(&mut palette, Mat4::from_translation(Vec3::X * bone));
        pipe.capture_view(&mut scene, camera, &t.view)?;
        pipe.render_captured_with(
            queue,
            &mut scene,
            camera,
            &t.view,
            |pipe, encoder| {
                let gpu = gpu::lock_scene(&pipe.scene_gpu);
                skin.encode(device, queue, encoder, &gpu.pool, &palette, [&[], &[]])?;
                Ok(())
            },
            |_| {},
        )?;
    }
    pixels(device, queue, &t)
}

#[test]
fn p3_shadow_of_a_skinned_mesh_freezes() -> Result<()> {
    let (device, queue) = device()?;
    for (mover, frames, drift) in [
        (Mover::Transform, 1, 0.),
        (Mover::Transform, 60, 0.),
        (Mover::Skinned, 1, 0.),
        (Mover::Skinned, 60, 0.),
        (Mover::Skinned, 600, 0.),
        (Mover::Transform, 60, 0.01),
        (Mover::Skinned, 60, 0.01),
    ] {
        let want = shadow_run(&device, &queue, false, mover, frames, drift)?;
        let got = shadow_run(&device, &queue, true, mover, frames, drift)?;
        let bad = want
            .as_chunks::<4>()
            .0
            .iter()
            .zip(got.as_chunks::<4>().0)
            .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > 24))
            .count();
        println!(
            "P3 {mover:?}, camera {drift} m/frame, {frames} frames after the move: {bad} of {} pixels differ from the uncached shadow",
            SIZE * SIZE
        );
        save(&format!("shadow_{mover:?}_{frames}_cached"), &got)?;
        save(&format!("shadow_{mover:?}_{frames}_reference"), &want)?;
    }
    Ok(())
}

#[test]
fn p4_picking_uses_the_bind_pose() -> Result<()> {
    let (device, queue) = device()?;
    let t = target(&device);
    let mut pipe = LightingPipeline::new(
        &device,
        &queue,
        w::TextureFormat::Rgba8Unorm,
        SIZE,
        SIZE,
        256,
    );
    pipe.settings.stages = STAGE_HDR;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 10.)
        .with(Camera::orthographic(10., 0.1, 100.))
        .id();
    scene
        .add("sun")
        .at(1., 2., 6.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let g = Geometry::box_geometry(1., 1., 1.)?;
    let mut skin = rigid(&device, &Arc::new(SkinningPipeline::new(&device)), &g, 4.)?;
    scene
        .add("actor")
        .with(Mesh::new(skin.geometry.clone(), Vec3::ONE));
    let mut palette = BonePalette::new(1);
    pose(&mut palette, Mat4::from_translation(3. * Vec3::X));
    pipe.capture_view(&mut scene, camera, &t.view)?;
    pipe.render_captured_with(
        &queue,
        &mut scene,
        camera,
        &t.view,
        |pipe, encoder| {
            let gpu = gpu::lock_scene(&pipe.scene_gpu);
            skin.encode(&device, &queue, encoder, &gpu.pool, &palette, [&[], &[]])?;
            Ok(())
        },
        |_| {},
    )?;
    let image = pixels(&device, &queue, &t)?;
    let background = image[..3].to_vec();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, SIZE, SIZE)?;
    let (mut drawn, mut both, mut picked) = (0, 0, 0);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = ((y * SIZE + x) * 4) as usize;
            let covered = image[i..i + 3]
                .iter()
                .zip(&background)
                .any(|(a, b)| a.abs_diff(*b) > 8);
            let ndc = Vec2::new(
                (x as f32 + 0.5) / SIZE as f32 * 2. - 1.,
                1. - (y as f32 + 0.5) / SIZE as f32 * 2.,
            );
            let hit = list.pick(ndc).is_some();
            drawn += usize::from(covered);
            picked += usize::from(hit);
            both += usize::from(covered && hit);
        }
    }
    println!("P4 posed 3 m aside: {drawn} pixels drawn, {picked} pixels picked, {both} in common");
    Ok(())
}

/// Cost of one compute pass per character against one pass for the crowd.
#[test]
fn p5_crowd_dispatch_cost() -> Result<()> {
    use std::time::Instant;
    let (device, queue) = device()?;
    println!(
        "load average {}",
        std::fs::read_to_string("/proc/loadavg")?.trim()
    );
    let pipeline = Arc::new(SkinningPipeline::new(&device));
    let (count, n, bones) = (1000usize, 1024usize, 64usize);
    let mut rng = Rng(0x5050_1111_2222_0001);
    let mut make = |vertices: usize| -> Result<GpuSkin> {
        let v: Vec<_> = (0..vertices)
            .map(|_| Vertex::new(rng.vec(-1., 1.), Vec3::Y))
            .collect();
        let g = Geometry::new(v, (0..(vertices as u32 / 3) * 3).collect())?;
        let influences: Vec<_> = (0..vertices)
            .map(|_| Influence {
                joints: std::array::from_fn(|_| (rng.bits() % bones as u64) as u16),
                weights: [0.4, 0.3, 0.2, 0.1],
            })
            .collect();
        Ok(GpuSkin::new(
            &device,
            pipeline.clone(),
            SkinSource {
                geometry: &g,
                bounds: g.bounds(),
                influences: &influences,
                bones,
                morphs: None,
            },
        )?)
    };
    let mut crowd = (0..count).map(|_| make(n)).collect::<Result<Vec<_>>>()?;
    let mut merged = make(count * n)?;
    let mut pool = gpu::GeometryPool::with_capacity(
        &device,
        (2 * count * n) as u64 + 64,
        (2 * count * n) as u64 + 64,
    );
    for s in crowd.iter().chain([&merged]) {
        pool.ensure_base(&device, &queue, &s.geometry)?;
    }
    let palette = BonePalette::new(bones);
    let labels = [
        "GpuSkin::encode x1000 (one pass each)",
        "one pass, 1000 dispatches",
        "one dispatch of the same vertices (bound)",
    ];
    let mut cpu: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(40));
    let mut total: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(40));
    for round in 0..45 {
        for k in 0..3 {
            let k = (k + round) % 3;
            device.poll(w::PollType::wait_indefinitely())?;
            let start = Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            match k {
                0 => {
                    for s in &mut crowd {
                        s.encode(&device, &queue, &mut encoder, &pool, &palette, [&[], &[]])?;
                    }
                }
                1 if round > 0 => {
                    for s in &mut crowd {
                        // The same palette packing and upload as GpuSkin::encode.
                        for (dst, (now, old)) in s.staging[1..]
                            .as_chunks_mut::<6>()
                            .0
                            .iter_mut()
                            .zip(palette.current.iter().zip(&palette.previous))
                        {
                            dst[..3].copy_from_slice(&now.transpose().to_cols_array_2d()[..3]);
                            dst[3..].copy_from_slice(&old.transpose().to_cols_array_2d()[..3]);
                        }
                        queue.write_buffer(&s.frame, 0, bytemuck::cast_slice(&s.staging));
                    }
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline.pipeline);
                    for s in &crowd {
                        let (_, group) = s.binding.as_ref().context("binding")?;
                        pass.set_bind_group(0, group, &[]);
                        pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
                    }
                }
                _ => merged.encode(&device, &queue, &mut encoder, &pool, &palette, [&[], &[]])?,
            }
            let commands = encoder.finish();
            queue.submit([commands]);
            let encoded = start.elapsed().as_secs_f64() * 1e3;
            device.poll(w::PollType::wait_indefinitely())?;
            if round >= 5 {
                cpu[k].push(encoded);
                total[k].push(start.elapsed().as_secs_f64() * 1e3 - encoded);
            }
        }
    }
    for ((label, c), t) in labels.iter().zip(&mut cpu).zip(&mut total) {
        c.sort_by(f64::total_cmp);
        t.sort_by(f64::total_cmp);
        println!(
            "P5 {label}: CPU encode+submit {:.2} ms (p10 {:.2}, p90 {:.2}), GPU wait after submit {:.2} ms (p10 {:.2}, p90 {:.2})",
            c[20], c[4], c[36], t[20], t[4], t[36]
        );
    }
    Ok(())
}
