//! Shared headless compute runner for the shader audit PoCs.
use anyhow::{Context, Result, anyhow, bail};
use wgpu as w;

pub struct Gpu {
    pub device: w::Device,
    pub queue: w::Queue,
    pub info: w::AdapterInfo,
}

/// `AUDIT_ADAPTER` is a case-insensitive substring of the Vulkan adapter name (default `nvidia`).
pub fn open() -> Result<Gpu> {
    let want = std::env::var("AUDIT_ADAPTER").unwrap_or_else(|_| "nvidia".into()).to_lowercase();
    let mut desc = w::InstanceDescriptor::new_without_display_handle();
    desc.backends = w::Backends::VULKAN;
    let instance = w::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(w::Backends::VULKAN));
    let adapter = adapters
        .into_iter()
        .find(|a| a.get_info().name.to_lowercase().contains(&want))
        .with_context(|| format!("no Vulkan adapter matching {want}"))?;
    let info = adapter.get_info();
    let features = adapter.features() & w::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
        label: Some("audit"),
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))?;
    Ok(Gpu { device, queue, info })
}

impl Gpu {
    /// Run `entry` with storage buffers 0..n; returns their contents after the dispatch.
    pub fn run(&self, wgsl: &str, entry: &str, buffers: &[Vec<u32>], groups: u32) -> Result<Vec<Vec<u32>>> {
        let scope = self.device.push_error_scope(w::ErrorFilter::Validation);
        let module = self.device.create_shader_module(w::ShaderModuleDescriptor {
            label: None,
            source: w::ShaderSource::Wgsl(wgsl.into()),
        });
        let pipeline = self.device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: w::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            bail!("pipeline: {e}");
        }
        let mut gpu = Vec::with_capacity(buffers.len());
        for b in buffers {
            let buffer = self.device.create_buffer(&w::BufferDescriptor {
                label: None,
                size: (b.len() * 4) as u64,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST | w::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(b));
            gpu.push(buffer);
        }
        let entries: Vec<_> = gpu
            .iter()
            .enumerate()
            .map(|(i, b)| w::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let scope = self.device.push_error_scope(w::ErrorFilter::Validation);
        let bind = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&w::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let mut reads = Vec::with_capacity(gpu.len());
        for b in &gpu {
            let read = self.device.create_buffer(&w::BufferDescriptor {
                label: None,
                size: b.size(),
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(b, 0, &read, 0, b.size());
            reads.push(read);
        }
        self.queue.submit([encoder.finish()]);
        for r in &reads {
            r.map_async(w::MapMode::Read, .., |_| {});
        }
        self.device.poll(w::PollType::wait_indefinitely())?;
        if let Some(e) = pollster::block_on(scope.pop()) {
            bail!("dispatch: {e}");
        }
        let mut out = Vec::with_capacity(reads.len());
        for r in &reads {
            let bytes = r.get_mapped_range(..).map_err(|e| anyhow!("{e:?}"))?;
            out.push(bytemuck::cast_slice::<u8, u32>(&bytes).to_vec());
        }
        Ok(out)
    }
}

/// xorshift64* — the fuzzers need determinism, not quality.
#[derive(Clone, Copy)]
pub struct Rng(pub u64);
impl Rng {
    pub fn draw(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u32) -> u32 {
        ((self.draw() >> 33) as u32) % n.max(1)
    }
    pub fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
}
