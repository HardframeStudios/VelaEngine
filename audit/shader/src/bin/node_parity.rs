//! NodeMaterial::standard() claims to match the built-in scene shader: render both and compare.
use anyhow::{Result, anyhow};
use vela::{gpu::{self, wgpu as w}, prelude::*, shader::NodeMaterial};
use vela_audit_shader::open;

const N: u32 = 256;
fn shot(d: &w::Device, q: &w::Queue, r: &mut gpu::Renderer, scene: &mut Scene, cam: Object) -> Result<Vec<u8>> {
    let tex = d.create_texture(&w::TextureDescriptor { label: None, size: w::Extent3d { width: N, height: N, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: w::TextureDimension::D2, format: w::TextureFormat::Rgba8UnormSrgb, usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC, view_formats: &[] });
    r.render(q, scene, cam, &tex.create_view(&w::TextureViewDescriptor::default()))?;
    let buf = d.create_buffer(&w::BufferDescriptor { label: None, size: u64::from(N * N * 4), usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&w::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), w::TexelCopyBufferInfo { buffer: &buf, layout: w::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(N * 4), rows_per_image: None } }, tex.size());
    q.submit([enc.finish()]);
    buf.map_async(w::MapMode::Read, .., |_| {});
    d.poll(w::PollType::wait_indefinitely())?;
    let out = buf.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?.to_vec();
    Ok(out)
}

fn main() -> Result<()> {
    let g = open()?;
    println!("{}", g.info.name);
    let fmt = w::TextureFormat::Rgba8UnormSrgb;
    let mut builtin = gpu::Renderer::new(&g.device, fmt, 1024);
    let mut node = gpu::Renderer::with_node_material(&g.device, fmt, 1024, &NodeMaterial::standard())?;
    for (metal, rough) in [(0.0, 0.1), (0.0, 0.5), (0.0, 1.0), (1.0, 0.1), (1.0, 0.3), (1.0, 0.6), (1.0, 1.0)] {
        let mut scene = Scene::new();
        let mut mesh = Mesh::new(Geometry::sphere_geometry(1.0, 64, 48)?, 0xf0d0b0);
        mesh.material.metalness = metal;
        mesh.material.roughness = rough;
        scene.add("ball").with(mesh);
        scene.add("sun").at(2., 4., 3.).with(DirectionalLight::new(Vec3::ONE, 2.0));
        scene.add("sky").with(HemisphereLight::new(Vec3::splat(0.9), Vec3::splat(0.1), 1.));
        let cam = scene.add("cam").at(0., 0., 4.).with(Camera::perspective(35., 0.1, 100.)).id();
        let a = shot(&g.device, &g.queue, &mut builtin, &mut scene, cam)?;
        let b = shot(&g.device, &g.queue, &mut node, &mut scene, cam)?;
        let (mut max, mut sum, mut over) = (0i32, 0i64, 0u32);
        for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            let d = (0..3).map(|i| (i32::from(x[i]) - i32::from(y[i])).abs()).fold(0, i32::max);
            max = max.max(d);
            sum += i64::from(d);
            over += u32::from(d > 2);
        }
        let c = ((N / 2) * N + N / 2) as usize * 4;
        println!("metal {metal} rough {rough}: max {max}/255, mean {:.2}, pixels over 2/255: {:.1} %  centre built-in {:?} node {:?}", sum as f64 / f64::from(N * N), f64::from(over) * 100.0 / f64::from(N * N), &a[c..c + 3], &b[c..c + 3]);
    }
    Ok(())
}
