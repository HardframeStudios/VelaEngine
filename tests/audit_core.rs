//! Audit probes that need the default (GPU, devtools) features. They print, they do not assert.
#![cfg(all(
    feature = "gpu",
    feature = "software",
    feature = "devtools",
    not(target_arch = "wasm32")
))]
use anyhow::{Context, Result};
use vela::{
    gpu::{self, wgpu as w},
    prelude::*,
    software::Canvas as Soft,
};

pub struct Gpu {
    pub device: w::Device,
    pub queue: w::Queue,
    pub name: String,
}
pub fn open() -> Result<Gpu> {
    let mut desc = w::InstanceDescriptor::new_without_display_handle();
    desc.backends = w::Backends::VULKAN;
    let adapter = pollster::block_on(w::Instance::new(desc).request_adapter(&Default::default()))?;
    let name = format!("{:?}", adapter.get_info().name);
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    Ok(Gpu {
        device,
        queue,
        name,
    })
}
pub fn render(g: &Gpu, scene: &mut Scene, camera: Object, size: u32) -> Result<Vec<u8>> {
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let texture = g.device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut renderer = gpu::Renderer::new(&g.device, format, 1);
    renderer.render(
        &g.queue,
        scene,
        camera,
        &texture.create_view(&Default::default()),
    )?;
    let stride = (size * 4).next_multiple_of(256);
    let buffer = g.device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(stride * size),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = g.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );
    g.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(w::MapMode::Read, |_| {});
    g.device.poll(w::PollType::wait_indefinitely())?;
    let mapped = buffer.slice(..).get_mapped_range()?;
    let mut out = Vec::with_capacity((size * size * 3) as usize);
    for row in mapped.chunks(stride as usize) {
        for px in row[..size as usize * 4].as_chunks::<4>().0 {
            out.extend_from_slice(&px[..3]);
        }
    }
    Ok(out)
}
/// Centroid and count of lit pixels.
pub fn blob(px: &[u8], size: u32) -> (f32, f32, usize) {
    let (mut x, mut y, mut n) = (0., 0., 0usize);
    for (i, p) in px.as_chunks::<3>().0.iter().enumerate() {
        if p.iter().any(|&v| v > 8) {
            x += (i as u32 % size) as f32 + 0.5;
            y += (i as u32 / size) as f32 + 0.5;
            n += 1;
        }
    }
    (x / n.max(1) as f32, y / n.max(1) as f32, n)
}

#[test]
fn offcenter_clouds_gpu_vs_software() -> Result<()> {
    let g = open()?;
    println!("adapter {}", g.name);
    for (name, l, r, t, b) in [
        ("symmetric", -8., 8., 8., -8.),
        ("off-centre 0..16", 0., 16., 8., -8.),
        ("y flipped", -8., 8., -8., 8.),
        ("x flipped", 8., -8., 8., -8.),
    ] {
        let mut scene = Scene::new();
        scene
            .add("sky")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
        scene
            .add("c")
            .with(SphereCloud::from_spheres(vec![CloudSphere::new(
                Vec3::new(3., 1., 0.),
                1.,
                Material::from(Vec3::ONE),
            )]));
        let cam = scene
            .add("cam")
            .at(0., 0., 10.)
            .with(Camera::orthographic_off_center(l, r, t, b, 0.1, 100.))
            .id();
        let mut canvas = Soft::new(256, 256)?;
        canvas.render(&mut scene, cam)?;
        let gpu = render(&g, &mut scene, cam, 256)?;
        println!(
            "{name:18} software {:?} | gpu {:?}",
            blob(canvas.pixels(), 256),
            blob(&gpu, 256)
        );
    }
    Ok(())
}

#[test]
fn devtools_pick_of_a_gpu_view() -> Result<()> {
    for skip in [false, true] {
        let mut scene = Scene::new();
        let camera = scene.add("cam").at(0., 0., 5.).with(Camera::default()).id();
        let id = scene
            .add("box")
            .with(Mesh::new(Geometry::box_geometry(2., 2., 2.)?, 0xffffff))
            .id();
        let mut list = RenderList::new().with_skip_cpu_instances(skip);
        list.capture(&mut scene, camera, 128, 128)?;
        let probe = vela::devtools::Probe::default();
        let frame = probe.capture_scene(&scene, Time::default(), camera, &list)?;
        let picker = frame.pick.as_ref().context("picker")?;
        println!(
            "skip_cpu_instances {skip}: RenderList::pick {:?} | snapshot().pick {:?} | devtools pick {} (object {})",
            list.pick(Vec2::new(0.1, 0.2)).map(|h| h.object.debug_id()),
            list.snapshot()
                .pick(Vec2::new(0.1, 0.2))
                .map(|h| h.object.debug_id()),
            picker(0.1, 0.2),
            id.debug_id(),
        );
    }
    Ok(())
}

/// Bytes written to the GPU instance buffer by one frame in which only the camera moves.
#[test]
fn instance_upload_bytes_when_only_the_camera_moves() -> Result<()> {
    let g = open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let texture = g.device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let n = 100_000usize;
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let place = |i: usize| {
        Vec3::new(
            (i % 100) as f32,
            (i / 100 % 100) as f32,
            (i / 10_000) as f32,
        ) * 2.
    };
    for (name, instanced, twice) in [
        ("1e5 Mesh nodes, one world update per frame", false, false),
        ("1e5 Mesh nodes, App::step then a camera edit", false, true),
        ("one InstancedMesh of 1e5", true, false),
    ] {
        let mut app = App::new();
        let cam = app
            .world
            .scene
            .add("cam")
            .at(0., 0., 60.)
            .with(Camera::default())
            .id();
        if instanced {
            let mut im = InstancedMesh::new(cube.clone(), 0x808080, n);
            for i in 0..n {
                im.set_matrix_at(i, Affine3A::from_translation(place(i)));
            }
            app.world.scene.add("im").with(im);
        } else {
            for i in 0..n {
                let p = place(i);
                app.world
                    .scene
                    .add("o")
                    .at(p.x, p.y, p.z)
                    .with(Mesh::new(cube.clone(), 0x808080));
            }
        }
        // A simulated prop that moves in FixedUpdate.
        let prop = app.world.scene.add("prop").id();
        app.add_system(Stage::Update, move |w| {
            if let Ok(t) = w.scene.transform_mut(prop) {
                t.position.x += 0.01;
            }
        });
        let mut renderer = gpu::Renderer::new(&g.device, format, 1);
        let (mut bytes, mut ms) = (Vec::with_capacity(40), Vec::with_capacity(40));
        for frame in 0..44 {
            if twice {
                app.step(std::time::Duration::from_millis(16));
            }
            app.world.scene.transform_mut(cam)?.position.x += 0.01;
            let t = std::time::Instant::now();
            renderer.render(&g.queue, &mut app.world.scene, cam, &view)?;
            if frame >= 4 {
                bytes.push(renderer.uploaded_bytes);
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            g.device.poll(w::PollType::wait_indefinitely())?;
        }
        bytes.sort_unstable();
        ms.sort_by(f64::total_cmp);
        println!(
            "{name:48}: {:>9} B uploaded per frame (median), render() CPU {:.2} ms (p10 {:.2}, p90 {:.2})",
            bytes[20], ms[20], ms[4], ms[36]
        );
    }
    Ok(())
}

/// Two cameras on one shared GPU scene, each renderer keeping its own view.
#[test]
fn shared_scene_two_renderers_upload() -> Result<()> {
    let g = open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shared = gpu::GpuScene::shared(&g.device);
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    for i in 0..100_000u32 {
        scene
            .add("o")
            .at((i % 300) as f32 * 2., 0., (i / 300) as f32 * -2.)
            .with(Mesh::new(cube.clone(), 0x808080));
    }
    let cams = [0., 100.].map(|x| scene.add("cam").at(x, 5., 10.).with(Camera::default()).id());
    let mut two = [
        gpu::Renderer::with_gpu_scene(&g.device, format, 1, shared.clone()),
        gpu::Renderer::with_gpu_scene(&g.device, format, 1, shared),
    ];
    let texture = g.device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    for frame in 0..4 {
        let mut bytes = Vec::with_capacity(2);
        for (r, cam) in two.iter_mut().zip(cams) {
            r.render(&g.queue, &mut scene, cam, &view)?;
            bytes.push(r.uploaded_bytes);
        }
        println!(
            "shared GpuScene, nothing moves, frame {frame}: bytes uploaded by each renderer {bytes:?}"
        );
        g.device.poll(w::PollType::wait_indefinitely())?;
    }
    Ok(())
}

/// The same lit scene on both back ends: how many pixels differ and by how much.
#[test]
fn software_vs_gpu_image_difference() -> Result<()> {
    let g = open()?;
    let size = 512;
    for (name, side) in [("double-sided (default)", true), ("single-sided", false)] {
        let mut scene = Scene::new();
        scene.background = Vec3::new(0.02, 0.03, 0.05);
        scene
            .add("sun")
            .at(3., 5., 4.)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
        scene.add("sky").with(HemisphereLight::new(
            Vec3::new(0.4, 0.5, 0.8),
            Vec3::new(0.2, 0.15, 0.1),
            1.,
        ));
        let ball = Geometry::sphere_geometry(0.8, 48, 32)?;
        let cube = Geometry::box_geometry(1., 1., 1.)?;
        let plane = Geometry::plane_geometry(8., 8.)?;
        for i in 0..5 {
            let m = Material {
                color: Vec3::new(0.8, 0.5, 0.3),
                roughness: 0.15 + 0.2 * i as f32,
                metalness: (i % 2) as f32,
                emissive: Vec3::ZERO,
            };
            scene
                .add("ball")
                .at(i as f32 * 1.8 - 3.6, 0.8, 0.)
                .with(Mesh::new(ball.clone(), m).with_double_sided(side));
            scene
                .add("cube")
                .at(i as f32 * 1.8 - 3.6, -0.9, 0.5)
                .rotate(Quat::from_rotation_y(i as f32))
                .with(Mesh::new(cube.clone(), m).with_double_sided(side));
        }
        // Seen from behind.
        scene
            .add("back")
            .at(0., 0., -3.)
            .rotate(Quat::from_rotation_y(std::f32::consts::PI))
            .with(Mesh::new(plane.clone(), 0x406080).with_double_sided(side));
        let cam = scene
            .add("cam")
            .at(0., 0.4, 8.)
            .with(Camera::perspective(50., 0.1, 100.))
            .id();
        let mut canvas = Soft::new(size, size)?;
        canvas.render(&mut scene, cam)?;
        let gpu = render(&g, &mut scene, cam, size)?;
        let mut hist = [0usize; 5];
        let mut worst = 0;
        for (a, b) in canvas
            .pixels()
            .as_chunks::<3>()
            .0
            .iter()
            .zip(gpu.as_chunks::<3>().0)
        {
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| x.abs_diff(*y))
                .max()
                .unwrap_or(0);
            worst = worst.max(d);
            hist[match d {
                0 => 0,
                1 => 1,
                2..=3 => 2,
                4..=15 => 3,
                _ => 4,
            }] += 1;
        }
        println!(
            "{name}: {} px, max channel difference 0: {} | 1: {} | 2-3: {} | 4-15: {} | 16+: {} | worst {worst}",
            size * size,
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            hist[4]
        );
    }
    Ok(())
}
