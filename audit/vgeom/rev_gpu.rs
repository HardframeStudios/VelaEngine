//! Re-audit @2aecab7, GPU side: draw truncation, occlusion parity, pool limits.
//! Run: `env -u WAYLAND_DISPLAY -u DISPLAY cargo test --release -j 6 --test audit_vgeom_rev_gpu -- --nocapture --test-threads=1`
//! (second implementation: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`).
#![cfg(feature = "lighting")]

use anyhow::{Context, Result};
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, gpu::Occlusion},
    prelude::*,
    streaming::StreamingPolicy,
};

const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;

fn adapter() -> Result<w::Adapter> {
    let a = pollster::block_on(w::Instance::default().request_adapter(&Default::default()))?;
    println!("adapter {} ({:?})", a.get_info().name, a.get_info().backend);
    Ok(a)
}

fn target(device: &w::Device, width: u32, height: u32) -> (w::Texture, w::TextureView) {
    let t = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: FORMAT,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let v = t.create_view(&Default::default());
    (t, v)
}

fn pixels(device: &w::Device, queue: &w::Queue, t: &w::Texture) -> Result<Vec<[u8; 4]>> {
    let size = t.size();
    let stride = (size.width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let b = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(stride) * u64::from(size.height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        t.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &b,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([e.finish()]);
    b.slice(..).map_async(w::MapMode::Read, |_| ());
    device.poll(w::PollType::wait_indefinitely())?;
    let m = b.slice(..).get_mapped_range()?;
    let mut out = Vec::with_capacity((size.width * size.height) as usize);
    for row in m.chunks(stride as usize) {
        out.extend_from_slice(row[..size.width as usize * 4].as_chunks::<4>().0);
    }
    Ok(out)
}

fn diff(a: &[[u8; 4]], b: &[[u8; 4]]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn bumps(n: u32, extent: f32, seed: f32) -> Result<Geometry> {
    Ok(Geometry::surface(n, n, |u, v| {
        let (x, z) = ((u - 0.5) * extent, (v - 0.5) * extent);
        let f = |x: f32, z: f32| {
            extent
                * (0.03 * (x * 25.0 / extent + seed).sin() * (z * 21.0 / extent).cos()
                    + 0.004 * (x * 190.0 / extent).sin() * (z * 170.0 / extent + seed).cos())
        };
        let e = extent / n as f32;
        let slope = Vec3::new(f(x - e, z) - f(x + e, z), 2.0 * e, f(x, z - e) - f(x, z + e));
        Vertex::new(Vec3::new(x, f(x, z), z), slope.normalize())
    })?)
}

/// Default scratch budgets against `reserve_dag_leaves`, same scene, same camera.
#[test]
fn ga_budget_truncation() -> Result<()> {
    let adapter = adapter()?;
    let mesh = bumps(1000, 100.0, 0.3)?.virtualized(128)?;
    let dag = mesh.dag().context("dag")?;
    println!("mesh {} tris, {} leaf clusters", dag.leaf_triangles, dag.leaf_clusters);
    for (width, height, side, lod, layers, hiz) in [
        (1920u32, 1080u32, 4i32, 1.0f32, 1, true),
        (3840, 2160, 4, 1.0, 1, true),
        (1920, 1080, 4, 1.0, 6, true),
        (1920, 1080, 4, 1.0, 6, false),
        (3840, 2160, 4, 1.0, 2, false),
        (3840, 2160, 4, 1.0, 4, true),
        (3840, 2160, 4, 1.0, 4, false),
    ] {
        let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
        let mut scene = Scene::new();
        scene.background = Color::hex(0xff00ff);
        scene
            .add("sun")
            .at(2., 5., 3.)
            .with(DirectionalLight::new(Vec3::ONE, 3.0));
        let half = (side - 1) as f32 * 50.0;
        for k in 0..side * side * layers {
            let (x, z, y) = (k % side, k / side % side, k / (side * side));
            scene
                .add("tile")
                .at(x as f32 * 100.0 - half, y as f32 * -12.0, z as f32 * 100.0 - half)
                .with(Mesh::new(mesh.clone(), 0x80a060).as_static());
        }
        let mut camera = Camera::perspective(60., 0.1, 4000.);
        camera.lod_pixels = lod;
        let height_over = side as f32 * 62.0;
        let camera = scene
            .add("camera")
            .at(0.0, height_over, 0.1)
            .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
            .with(camera)
            .id();
        let mut shots = Vec::with_capacity(2);
        let mut note = String::new();
        for reserve in [true, false] {
            let mut p = LightingPipeline::new(&device, &queue, FORMAT, width, height, 256);
            p.reserve_dag_leaves = reserve;
            p.renderer.occlusion = hiz.then(|| Occlusion::new(&device));
            let (t, v) = target(&device, width, height);
            for _ in 0..3 {
                p.render(&queue, &mut scene, camera, &v)?;
                device.poll(w::PollType::wait_indefinitely())?;
            }
            let s = p.renderer.poll_occlusion_stats();
            shots.push(pixels(&device, &queue, &t)?);
            let m = &p.renderer.culler.main_clusters;
            note += &format!(
                "\n    reserve {reserve}: cut bound {} clusters / {} tris, capacity {} clusters / {} tris, stats {} candidates {} early",
                p.color.max_dag_cut_clusters,
                p.color.max_dag_cut_tris,
                m.vis_cap,
                m.indices_cap / 3,
                s.candidates,
                s.early_drawn,
            );
        }
        let bg = |s: &[[u8; 4]]| s.iter().filter(|p| p[0] > 240 && p[1] < 20 && p[2] > 240).count();
        println!(
            "{width}x{height}, {side}x{side} tiles x {layers} storeys, occlusion {hiz}, lod {lod} px: {} of {} pixels differ, background {} -> {}{note}",
            diff(&shots[0], &shots[1]),
            width * height,
            bg(&shots[0]),
            bg(&shots[1])
        );
    }
    Ok(())
}

struct Rng(u32);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn span(&mut self, r: f32) -> f32 {
        (self.f() * 2.0 - 1.0) * r
    }
}

/// Random cuts, resizes, projections and toggles: culled frames against frames without occlusion.
#[test]
fn gb_occlusion_fuzz() -> Result<()> {
    let adapter = adapter()?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let frames: u32 = std::env::var("AUDIT_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(400);
    let mut scene = Scene::new();
    scene.background = Color::hex(0x204060);
    scene
        .add("sun")
        .at(2., 4., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let ground = bumps(200, 160.0, 0.0)?.virtualized(64)?;
    scene.add("ground").with(Mesh::new(ground, 0x80a060).with_double_sided(false));
    let rock = Geometry::sphere_geometry(2.5, 64, 48)?.virtualized(64)?;
    let flat = Geometry::sphere_geometry(2.0, 48, 32)?.clustered(32)?;
    let cube = Geometry::box_geometry(3., 3., 3.)?;
    let mut r = Rng(0x9E37);
    for k in 0..180 {
        let g = [&rock, &flat, &cube][k % 3];
        let s = match k % 5 {
            0 => Vec3::ONE,
            1 => Vec3::new(-1., 1., 1.),
            2 => Vec3::new(4., 0.3, 1.),
            3 => Vec3::new(1., -2., 0.5),
            _ => Vec3::splat(0.4),
        };
        let o = scene
            .add("prop")
            .at(r.span(70.), 2.0 + r.f() * 8.0, r.span(70.))
            .rotate(Quat::from_rotation_y(r.f() * 6.0) * Quat::from_rotation_x(r.f() * 3.0))
            .with(Mesh::new(g.clone(), 0xb08040).with_double_sided(k % 2 == 0))
            .id();
        scene.transform_mut(o)?.scale = s;
    }
    for k in 0..6 {
        scene
            .add("wall")
            .at(r.span(50.), 8., r.span(50.))
            .rotate(Quat::from_rotation_y(r.f() * 3.0))
            .with(Mesh::new(Geometry::box_geometry(50., 26., 1.)?, 0x909090 + k));
    }
    let camera = scene.add("camera").with(Camera::perspective(60., 0.1, 500.)).id();
    let mut plain = LightingPipeline::new(&device, &queue, FORMAT, 320, 180, 256);
    let mut culled = LightingPipeline::new(&device, &queue, FORMAT, 320, 180, 256);
    culled.renderer.occlusion = Some(Occlusion::new(&device));
    let sizes = [(320u32, 180u32), (321, 181), (257, 129), (512, 64), (97, 301), (640, 361)];
    let mut size = sizes[0];
    let (mut bad, mut worst, mut skipped, mut cands) = (0u32, 0usize, 0u64, 0u64);
    let mut first = Vec::with_capacity(8);
    let mut pos = Vec3::new(0., 8., 60.);
    for f in 0..frames {
        let kind = f % 8;
        // Two frames at rest, small steps, then a cut; every 16th frame another size.
        if kind >= 2 {
            let step = if kind == 7 { 70.0 } else { 1.5 };
            pos = Vec3::new(r.span(step) + pos.x, 1.0 + r.f() * 12.0, r.span(step) + pos.z)
                .clamp(Vec3::new(-75., 0.5, -75.), Vec3::new(75., 30., 75.));
        }
        if f % 16 == 15 {
            size = sizes[(r.f() * 5.99) as usize];
        }
        let cam = match (f / 24) % 4 {
            0 | 1 => Camera::perspective(60., 0.1, 500.),
            2 => Camera::orthographic(40.0, 0.1, 400.),
            _ => Camera::perspective(110., 2.0, 300.),
        };
        *scene.get_mut::<Camera>(camera).context("camera")? = cam;
        let t = scene.transform_mut(camera)?;
        t.position = pos;
        if kind >= 2 {
            t.rotation = Quat::from_rotation_y(r.f() * if kind == 7 { 6.3 } else { 0.2 } + (f / 8) as f32)
                * Quat::from_rotation_x(r.span(0.4));
        }
        if f % 50 == 49 {
            // A feature toggle: occlusion off for one frame, then on with no history.
            culled.renderer.occlusion = None;
        } else if culled.renderer.occlusion.is_none() {
            culled.renderer.occlusion = Some(Occlusion::new(&device));
        }
        let (ta, va) = target(&device, size.0, size.1);
        let (tb, vb) = target(&device, size.0, size.1);
        plain.render(&queue, &mut scene, camera, &va)?;
        culled.render(&queue, &mut scene, camera, &vb)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let s = culled.renderer.poll_occlusion_stats();
        skipped += u64::from(s.skipped);
        cands += u64::from(s.candidates);
        let d = diff(&pixels(&device, &queue, &ta)?, &pixels(&device, &queue, &tb)?);
        if d > 0 {
            bad += 1;
            worst = worst.max(d);
            if first.len() < 8 {
                first.push((f, kind, size, (f / 24) % 4, d));
            }
        }
    }
    println!(
        "{frames} frames: {bad} differ (worst {worst} px); occlusion skipped {skipped} of {cands} candidates ({:.1}%); first bad (frame, kind, size, projection, px) {first:?}",
        100.0 * skipped as f64 / cands.max(1) as f64
    );
    Ok(())
}

/// A pool at its binding limit: what every refused page leaves behind.
#[test]
fn gc_pool_limit() -> Result<()> {
    let adapter = adapter()?;
    let mut d = gpu::device_descriptor(&adapter);
    d.required_limits.max_storage_buffer_binding_size = 4 << 20;
    let (device, queue) = pollster::block_on(adapter.request_device(&d))?;
    let mesh = bumps(500, 100.0, 0.3)?.virtualized(128)?;
    let dag = mesh.dag().context("dag")?;
    let bytes = |f: fn(&vela::dag::DagGroup) -> u64| dag.groups.iter().map(f).sum::<u64>() / 1024;
    println!(
        "binding limit 4096 KiB; DAG {} groups: meta {} KiB, vertex words {} KiB, triangles {} KiB",
        dag.groups.len(),
        bytes(|g| u64::from(g.cluster_count) * 48),
        bytes(|g| u64::from(g.vert_word_count) * 4),
        bytes(|g| u64::from(g.tri_count) * 4)
    );
    let mut scene = Scene::new();
    scene
        .add("sun")
        .at(2., 5., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene.add("tile").with(Mesh::new(mesh.clone(), 0x80a060).as_static());
    let camera = scene
        .add("camera")
        .at(0., 20., 40.)
        .rotate(Quat::from_rotation_x(-0.5))
        .with(Camera::perspective(60., 0.1, 1000.))
        .id();
    let mut p = LightingPipeline::new(&device, &queue, FORMAT, 640, 360, 256);
    gpu::lock_scene(&p.scene_gpu).pool.policy = StreamingPolicy::Budgeted {
        upload_bytes_per_frame: 1024 * 1024,
        max_resident_bytes: 0,
    };
    let (_t, v) = target(&device, 640, 360);
    for f in 0..=300u32 {
        p.render(&queue, &mut scene, camera, &v)?;
        device.poll(w::PollType::wait_indefinitely())?;
        if [0, 5, 10, 20, 40, 80, 150, 300].contains(&f) {
            let g = gpu::lock_scene(&p.scene_gpu);
            let (pool, s) = (&g.pool, &g.pool.streamer);
            let live: u64 = s
                .assets
                .iter()
                .flat_map(|a| &a.groups)
                .filter(|a| a.resident)
                .map(|a| u64::from(a.cluster_count))
                .sum();
            let free: u64 = pool.free_clusters.ranges.iter().map(|r| r[1]).sum();
            println!(
                "frame {f}: resident {}/{} groups, requested {}, overflow slabs {}, cluster slots used {} live {live} leaked {}, pinned invariant {}",
                s.latest_stats.resident_groups,
                s.latest_stats.total_groups,
                s.latest_stats.requested_groups_frame,
                s.overflow_slabs.len(),
                pool.cluster_len - free,
                pool.cluster_len - free - live,
                s.verify_top_down_invariant()
            );
        }
    }
    // Eager policy: the same asset must fail, and every retry is another upload.
    let mut pool = vela::gpu::GeometryPool::new(&device);
    for k in 0..4 {
        let e = pool.ensure(&device, &queue, &mesh).err();
        println!(
            "immediate retry {k}: {}, hierarchy vec4s {}, cluster slots {}, slabs {}",
            e.map_or("ok".into(), |e| format!("{e}")),
            pool.dag_vec4_len,
            pool.cluster_len,
            pool.streamer.overflow_slabs.len()
        );
    }
    Ok(())
}

/// VG-N3: bytes of the indexed base copy next to the DAG pages.
#[test]
fn gd_resident_bytes() -> Result<()> {
    let adapter = adapter()?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let mesh = bumps(1500, 100.0, 0.3)?.virtualized(128)?;
    let mut pool = vela::gpu::GeometryPool::new(&device);
    pool.ensure(&device, &queue, &mesh)?;
    println!(
        "{} tris: base vertices {} indices {}; DAG payload {:.2} MiB",
        mesh.indices().len() / 3,
        pool.vertex_len,
        pool.index_len,
        pool.streamer.resident_bytes as f64 / 1048576.0
    );
    Ok(())
}
