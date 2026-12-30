//! Devices without optional features, surface formats, zero sizes and resize storms.
use anyhow::{Context, Result, anyhow};
use std::panic::{AssertUnwindSafe, catch_unwind};
use vela::{gpu::{self, wgpu as w}, lighting::LightingPipeline, prelude::*};

fn scene() -> Result<(Scene, Object)> {
    let mut s = Scene::new();
    s.background = Color::hex(0x204060);
    s.add("sun").at(2., 4., 3.).with(DirectionalLight::new(Vec3::ONE, 3.));
    s.add("sky").with(HemisphereLight::new(Vec3::splat(0.5), Vec3::splat(0.2), 1.));
    let hills = Geometry::surface(96, 96, |u, v| { let (x, z) = ((u - 0.5) * 60., (v - 0.5) * 60.); Vertex::new(Vec3::new(x, (x * 0.4).sin() + (z * 0.3).cos(), z), Vec3::Y) })?;
    s.add("hills").with(Mesh::new(hills, 0x80a060).with_clusters(32)?);
    for i in 0..12 { s.add(format!("b{i}")).at(i as f32 * 2. - 12., 2.5, 0.).with(Mesh::new(Geometry::sphere_geometry(0.9, 24, 16)?, 0xe09040)); }
    let cam = s.add("cam").at(0., 6., 18.).with(Camera::perspective(50., 0.1, 200.)).id();
    Ok((s, cam))
}
fn texture(d: &w::Device, f: w::TextureFormat, x: u32, y: u32) -> w::Texture {
    d.create_texture(&w::TextureDescriptor { label: None, size: w::Extent3d { width: x, height: y, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: w::TextureDimension::D2, format: f, usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC, view_formats: &[] })
}
fn read(d: &w::Device, q: &w::Queue, t: &w::Texture, bpp: u32) -> Result<Vec<u8>> {
    let (x, y) = (t.width(), t.height());
    let row = (x * bpp).next_multiple_of(256);
    let b = d.create_buffer(&w::BufferDescriptor { label: None, size: u64::from(row * y), usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut e = d.create_command_encoder(&w::CommandEncoderDescriptor::default());
    e.copy_texture_to_buffer(t.as_image_copy(), w::TexelCopyBufferInfo { buffer: &b, layout: w::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, t.size());
    q.submit([e.finish()]);
    b.map_async(w::MapMode::Read, .., |_| {});
    d.poll(w::PollType::wait_indefinitely())?;
    let m = b.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?;
    Ok(m.chunks(row as usize).flat_map(|r| r[..(x * bpp) as usize].iter().copied()).collect())
}
fn guarded<T>(d: &w::Device, name: &str, f: impl FnOnce() -> Result<T>) -> Option<T> {
    let scope = d.push_error_scope(w::ErrorFilter::Validation);
    let r = catch_unwind(AssertUnwindSafe(f));
    let e = pollster::block_on(scope.pop());
    let short = |s: String| s.replace('\n', " ").chars().take(330).collect::<String>();
    match (r, e) {
        (Ok(Ok(v)), None) => { println!("  {name}: ok"); Some(v) }
        (Ok(Ok(v)), Some(e)) => { println!("  {name}: VALIDATION {}", short(e.to_string())); Some(v) }
        (Ok(Err(e)), _) => { println!("  {name}: Err({})", short(e.to_string())); None }
        (Err(p), _) => { println!("  {name}: PANIC {}", short(p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_default())); None }
    }
}

fn main() -> Result<()> {
    std::panic::set_hook(Box::new(|_| {}));
    let want = std::env::var("AUDIT_ADAPTER").unwrap_or_else(|_| "nvidia".into()).to_lowercase();
    let mut desc = gpu::instance_descriptor();
    desc.backends = w::Backends::VULKAN;
    let inst = w::Instance::new(desc);
    let adapter = pollster::block_on(inst.enumerate_adapters(w::Backends::VULKAN)).into_iter().find(|a| a.get_info().name.to_lowercase().contains(&want)).context("adapter")?;
    println!("{}", adapter.get_info().name);
    let srgb = w::TextureFormat::Rgba8UnormSrgb;
    let mut images = Vec::with_capacity(2);
    for bare in [false, true] {
        let mut dd = gpu::device_descriptor(&adapter);
        if bare { dd.required_features = w::Features::empty(); }
        let (d, q) = pollster::block_on(adapter.request_device(&dd))?;
        println!("device {}", if bare { "without any optional feature" } else { "with the offered optional features" });
        let img = guarded(&d, "LightingPipeline default settings 320x180", || {
            let (mut s, cam) = scene()?;
            let t = texture(&d, srgb, 320, 180);
            let mut p = LightingPipeline::new(&d, &q, srgb, 320, 180, 512);
            for _ in 0..3 { p.render(&q, &mut s, cam, &t.create_view(&w::TextureViewDescriptor::default()))?; }
            read(&d, &q, &t, 4)
        });
        images.push(img);
        if bare { continue; }
        for (f, bpp) in [(srgb, 4), (w::TextureFormat::Rgba8Unorm, 4), (w::TextureFormat::Bgra8Unorm, 4), (w::TextureFormat::Rgb10a2Unorm, 4), (w::TextureFormat::Rgba16Float, 8)] {
            let px = guarded(&d, &format!("surface format {f:?}"), || {
                let (mut s, cam) = scene()?;
                let t = texture(&d, f, 320, 180);
                let mut p = LightingPipeline::new(&d, &q, f, 320, 180, 512);
                p.render(&q, &mut s, cam, &t.create_view(&w::TextureViewDescriptor::default()))?;
                read(&d, &q, &t, bpp)
            });
            if let Some(px) = px && bpp == 4 && f != w::TextureFormat::Rgb10a2Unorm {
                let n = px.len() / 4;
                println!("     mean byte over the frame: {:.1}", px.chunks(4).map(|c| f64::from(c[1])).sum::<f64>() / n as f64);
            }
        }
        guarded(&d, "new(0, 0) and render into 1x1", || {
            let (mut s, cam) = scene()?;
            let mut p = LightingPipeline::new(&d, &q, srgb, 0, 0, 512);
            let t = texture(&d, srgb, 1, 1);
            p.render(&q, &mut s, cam, &t.create_view(&w::TextureViewDescriptor::default()))?;
            Ok(())
        });
        guarded(&d, "resize storm: 200 sizes 1..2000, render after each", || {
            let (mut s, cam) = scene()?;
            let mut p = LightingPipeline::new(&d, &q, srgb, 64, 64, 512);
            for i in 0..200u32 {
                let (x, y) = (1 + (i * 7919) % 1999, 1 + (i * 104_729) % 1099);
                let t = texture(&d, srgb, x, y);
                p.render(&q, &mut s, cam, &t.create_view(&w::TextureViewDescriptor::default()))?;
            }
            d.poll(w::PollType::wait_indefinitely())?;
            Ok(())
        });
        guarded(&d, "target size differs from the constructor size", || {
            let (mut s, cam) = scene()?;
            let mut p = LightingPipeline::new(&d, &q, srgb, 64, 64, 512);
            let t = texture(&d, srgb, 100, 50);
            p.render(&q, &mut s, cam, &t.create_view(&w::TextureViewDescriptor::default()))?;
            Ok(())
        });
        guarded(&d, "render after device.destroy()", || {
            let (mut s, cam) = scene()?;
            let t = texture(&d, srgb, 64, 64);
            let mut p = LightingPipeline::new(&d, &q, srgb, 64, 64, 512);
            let v = t.create_view(&w::TextureViewDescriptor::default());
            p.render(&q, &mut s, cam, &v)?;
            d.destroy();
            for _ in 0..3 { p.render(&q, &mut s, cam, &v)?; }
            Ok(())
        });
    }
    if let [Some(a), Some(b)] = images.as_slice() {
        let d = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
        println!("feature-less device vs full device: max byte difference {d}");
    }
    Ok(())
}
