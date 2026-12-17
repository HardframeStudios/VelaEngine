//! What do per-pass timestamps cover? Heavy compute pass A -> dependent pass B, 60 submissions.
//! Columns: span(A), gap end(A)->begin(B), span(B), first->last, CPU submit->idle.
use anyhow::{Context, Result, anyhow};
use std::time::Instant;
use vela_audit_shader::{Gpu, open};
use wgpu as w;

const HEAVY: &str = "@group(0) @binding(0) var<storage, read_write> a: array<u32>;
@compute @workgroup_size(64) fn heavy(@builtin(global_invocation_id) g: vec3u) {
  var x = a[g.x] + g.x;
  for (var i = 0u; i < 4000u; i++) { x = x * 1664525u + 1013904223u; }
  a[g.x] = x;
}
@compute @workgroup_size(64) fn light(@builtin(global_invocation_id) g: vec3u) { a[g.x] = a[g.x] ^ 1u; }
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
@group(0) @binding(1) var<storage, read> b: array<u32>;
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  var x = b[u32(p.x)] + u32(p.y);
  for (var i = 0u; i < LOOPS; i++) { x = x * 1664525u + 1013904223u; }
  return vec4f(f32(x & 255u) / 255.0);
}
";

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn pass_compute(enc: &mut w::CommandEncoder, p: &w::ComputePipeline, b: &w::BindGroup, q: &w::QuerySet, i: u32, n: u32) {
    let mut pass = enc.begin_compute_pass(&w::ComputePassDescriptor {
        label: None,
        timestamp_writes: Some(w::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }),
    });
    pass.set_pipeline(p);
    pass.set_bind_group(0, b, &[]);
    pass.dispatch_workgroups(n, 1, 1);
}

fn run(gpu: &Gpu, label: &str, first_render: bool, second: &str, loops: u32) -> Result<()> {
    let d = &gpu.device;
    let module = d.create_shader_module(w::ShaderModuleDescriptor { label: None, source: w::ShaderSource::Wgsl(HEAVY.replace("LOOPS", &format!("{loops}u")).into()) });
    let comp = |entry| d.create_compute_pipeline(&w::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some(entry), compilation_options: w::PipelineCompilationOptions::default(), cache: None });
    let (heavy, light) = (comp("heavy"), comp("light"));
    let n = 65_535u32.min(8192);
    let mk = |size, usage| d.create_buffer(&w::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let buf = mk(u64::from(n) * 256, w::BufferUsages::STORAGE);
    let bind = |layout: &w::BindGroupLayout, binding| d.create_bind_group(&w::BindGroupDescriptor { label: None, layout, entries: &[w::BindGroupEntry { binding, resource: buf.as_entire_binding() }] });
    let (bh, bl) = (bind(&heavy.get_bind_group_layout(0), 0), bind(&light.get_bind_group_layout(0), 0));
    let fmt = w::TextureFormat::Rgba8Unorm;
    let render = d.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: w::VertexState { module: &module, entry_point: Some("vs"), compilation_options: w::PipelineCompilationOptions::default(), buffers: &[] },
        fragment: Some(w::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: w::PipelineCompilationOptions::default(), targets: &[Some(fmt.into())] }),
        primitive: w::PrimitiveState::default(), depth_stencil: None, multisample: w::MultisampleState::default(), multiview_mask: None, cache: None,
    });
    let br = bind(&render.get_bind_group_layout(0), 1);
    let view = d.create_texture(&w::TextureDescriptor { label: None, size: w::Extent3d { width: 1920, height: 1080, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: w::TextureDimension::D2, format: fmt, usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING, view_formats: &[] }).create_view(&w::TextureViewDescriptor::default());
    let q = d.create_query_set(&w::QuerySetDescriptor { label: None, ty: w::QueryType::Timestamp, count: 4 });
    let res = mk(32, w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC);
    let read = mk(32, w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ);
    let period = f64::from(gpu.queue.get_timestamp_period()) * 1e-6;
    let mut cols: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(60));
    for k in 0..70 {
        let mut enc = d.create_command_encoder(&w::CommandEncoderDescriptor::default());
        let draw = |enc: &mut w::CommandEncoder, i: u32| {
            let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(w::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: w::Operations { load: w::LoadOp::Clear(w::Color::BLACK), store: w::StoreOp::Store } })],
                timestamp_writes: Some(w::RenderPassTimestampWrites { query_set: &q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }),
                ..Default::default()
            });
            pass.set_pipeline(&render);
            pass.set_bind_group(0, &br, &[]);
            pass.draw(0..3, 0..1);
        };
        if first_render { draw(&mut enc, 0); } else { pass_compute(&mut enc, &heavy, &bh, &q, 0, n); }
        match second { "render" => draw(&mut enc, 2), _ => pass_compute(&mut enc, &light, &bl, &q, 2, n) }
        enc.resolve_query_set(&q, 0..4, &res, 0);
        enc.copy_buffer_to_buffer(&res, 0, &read, 0, 32);
        d.poll(w::PollType::wait_indefinitely())?;
        let t = Instant::now();
        gpu.queue.submit([enc.finish()]);
        read.map_async(w::MapMode::Read, .., |_| {});
        d.poll(w::PollType::wait_indefinitely())?;
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let ts: Vec<u64> = { let m = read.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?; bytemuck::cast_slice(&m).to_vec() };
        read.unmap();
        if k < 10 { continue; }
        let ms = |a: usize, b: usize| ts[b].wrapping_sub(ts[a]) as i64 as f64 * period;
        for (c, v) in cols.iter_mut().zip([ms(0, 1), ms(1, 2), ms(2, 3), ms(0, 3), wall]) { c.push(v); }
    }
    let [a, g, b, t, wl] = cols.each_mut().map(|c| med(c));
    println!("{label:34} span A {a:7.3}  gap {g:7.3}  span B {b:7.3}  first->last {t:7.3}  wall {wl:7.3}  | sum of spans / first->last = {:.2}", (a + b) / t);
    Ok(())
}

fn main() -> Result<()> {
    let gpu = open()?;
    gpu.device.features().contains(w::Features::TIMESTAMP_QUERY).then_some(()).context("no timestamps")?;
    println!("{} {}", gpu.info.name, gpu.info.driver_info);
    run(&gpu, "compute heavy -> compute dependent", false, "compute", 600)?;
    run(&gpu, "compute heavy -> render dependent", false, "render", 600)?;
    for loops in [75, 150, 300, 600, 1200] {
        println!("fragment loop count {loops}");
        run(&gpu, "  render heavy -> compute", true, "compute", loops)?;
        run(&gpu, "  render heavy -> render", true, "render", loops)?;
    }
    Ok(())
}
