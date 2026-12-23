//! Half-float accumulator PoCs: what a round trip really returns, meter variants, siblings.
use crate::rig::*;
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    post::{contracts::post_contract, graph::HDR, *},
    prelude::*,
    shader::{BindingKind, ShaderContract, StageMask, StorageFormat, compile_glsl_str},
};

/// The device of the other PoCs cannot filter f32 or write timestamps.
pub fn wide_rig() -> Result<Rig> {
    let mut descriptor = vela::gpu::instance_descriptor();
    if std::env::var_os("AUDIT_VULKAN").is_some() {
        descriptor.backends = w::Backends::VULKAN;
    }
    let instance = w::Instance::new(descriptor);
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let wanted = w::Features::FLOAT32_FILTERABLE | w::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
        required_features: adapter.features() & wanted,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    Ok(Rig {
        device,
        queue,
        name: format!("{} ({:?})", info.name, info.backend),
    })
}

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.
    }
}

fn words(rig: &Rig, buffer: &w::Buffer) -> Result<Vec<u32>> {
    let read = rig.device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = rig.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &read, 0, buffer.size());
    rig.queue.submit([encoder.finish()]);
    read.slice(..).map_async(w::MapMode::Read, |_| {});
    rig.device.poll(w::PollType::wait_indefinitely())?;
    let bytes = read.slice(..).get_mapped_range()?;
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}

/// Does the compiler keep unpack(pack(x))? Which way does a store round?
pub fn round_trip(rig: &Rig) -> Result<()> {
    const N: u32 = 4096;
    let contract = ShaderContract::new("half probe")
        .storage_ro(0, 0, "input_values", StageMask::COMPUTE, None)
        .storage_rw(0, 1, "output_words", StageMask::COMPUTE, None)
        .storage_texture_2d(
            0,
            2,
            "half_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            vela::shader::StorageTextureAccess::WriteOnly,
        )
        .compute_entry("probe_cs", [64, 1, 1]);
    let source = r#"#version 450
layout(local_size_x=64) in;
layout(std430,set=0,binding=0) readonly buffer In { float input_values[]; };
layout(std430,set=0,binding=1) buffer Out { uvec4 output_words[]; };
layout(rgba16f,set=0,binding=2) uniform writeonly image2D half_out;
void main() {
    uint i = gl_GlobalInvocationID.x;
    float x = input_values[i];
    uint packed = packHalf2x16(vec2(x,0.0));
    float same = unpackHalf2x16(packHalf2x16(vec2(x,0.0))).x;
    float masked = uintBitsToFloat(floatBitsToUint(x) & 0xffffe000u);
    output_words[i] = uvec4(packed & 0xffffu,floatBitsToUint(same),floatBitsToUint(x-same),floatBitsToUint(x-masked));
    imageStore(half_out,ivec2(int(i&63u),int(i>>6u)),vec4(x));
}"#;
    let compiled = compile_glsl_str(source, &[], contract.clone())?;
    let module = compiled.create_shader_module(&rig.device, Some("half probe"));
    let layout = contract.create_bind_group_layout(&rig.device, 0, None);
    let pipeline = compute(rig, &[&layout], &module, "probe_cs");
    let mut rng = Rng(0x1234_5677);
    let mut input = Vec::with_capacity(N as usize);
    input.extend((0..N).map(|_| (rng.next() * 24. - 12.).exp2() * (1. + rng.next())));
    let buffer = |size, usage| {
        rig.device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let source = buffer(
        u64::from(N) * 4,
        w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
    );
    rig.queue
        .write_buffer(&source, 0, bytemuck::cast_slice(&input));
    let output = buffer(
        u64::from(N) * 16,
        w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC,
    );
    let image = storage(rig, HDR, [64, 64]);
    let view = image.create_view(&Default::default());
    let group = rig.device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: source.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::TextureView(&view),
            },
        ],
    });
    let mut encoder = rig.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(N / 64, 1, 1);
    }
    rig.queue.submit([encoder.finish()]);
    let out = words(rig, &output)?;
    let stored = rig.read_half(&image)?;
    let trunc = |x: f32| f32::from_bits(x.to_bits() & 0xffff_e000);
    let near = |x: f32| half_value(half_bits(x));
    let count = |f: &dyn Fn(usize) -> bool| (0..N as usize).filter(|i| f(*i)).count();
    let o = |i: usize, k: usize| out[i * 4 + k];
    let normal = |i: usize| input[i] >= 6.2e-5;
    println!("{} normal inputs of {N}", count(&normal));
    println!(
        "packHalf rounds to nearest: {}, truncates: {}",
        count(&|i| normal(i) && half_value(o(i, 0) as u16) == near(input[i])),
        count(&|i| normal(i) && half_value(o(i, 0) as u16) == trunc(input[i]))
    );
    println!(
        "unpack(pack(x)) == x bit for bit: {}, == nearest half: {}, == truncated half: {}",
        count(&|i| o(i, 1) == input[i].to_bits()),
        count(&|i| f32::from_bits(o(i, 1)) == near(input[i])),
        count(&|i| f32::from_bits(o(i, 1)) == trunc(input[i]))
    );
    println!(
        "residual x-unpack(pack(x)) == 0: {}; residual of the bit mask == 0: {}, exact: {}",
        count(&|i| f32::from_bits(o(i, 2)) == 0.),
        count(&|i| f32::from_bits(o(i, 3)) == 0.),
        count(&|i| f32::from_bits(o(i, 3)) == input[i] - trunc(input[i]))
    );
    println!(
        "imageStore(rgba16f) nearest: {}, truncated: {}",
        count(&|i| normal(i) && stored[i].x == near(input[i])),
        count(&|i| normal(i) && stored[i].x == trunc(input[i]))
    );
    Ok(())
}

fn compute(
    rig: &Rig,
    groups: &[&w::BindGroupLayout],
    module: &w::ShaderModule,
    entry: &str,
) -> w::ComputePipeline {
    let mut layouts = Vec::with_capacity(groups.len());
    layouts.extend(groups.iter().map(|g| Some(*g)));
    let layout = rig
        .device
        .create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
    rig.device
        .create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module,
            entry_point: Some(entry),
            compilation_options: w::PipelineCompilationOptions {
                constants: &[],
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        })
}

fn storage(rig: &Rig, format: w::TextureFormat, [width, height]: [u32; 2]) -> w::Texture {
    rig.device.create_texture(&w::TextureDescriptor {
        label: Some("half audit"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::STORAGE_BINDING
            | w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

const ROUND: &str = "unpackHalf2x16(packHalf2x16(vec2(gain,0.0))).x";
const MASK: &str = "uintBitsToFloat(floatBitsToUint(gain) & 0xffffe000u)";
const CARRY: &str = "        old.x += old.z;\n";

#[derive(Clone, Copy)]
pub struct Variant {
    pub name: &'static str,
    pub format: StorageFormat,
    pub edits: &'static [(&'static str, &'static str)],
}

pub const VARIANTS: [Variant; 4] = [
    Variant {
        name: "master",
        format: StorageFormat::Rgba16Float,
        edits: &[],
    },
    Variant {
        name: "no carry",
        format: StorageFormat::Rgba16Float,
        edits: &[(CARRY, "")],
    },
    Variant {
        name: "bit mask",
        format: StorageFormat::Rgba16Float,
        edits: &[(ROUND, MASK)],
    },
    Variant {
        name: "rgba32f",
        format: StorageFormat::Rgba32Float,
        edits: &[("rgba16f", "rgba32f"), (CARRY, ""), (ROUND, "gain")],
    },
];

pub fn meter_pipeline(rig: &Rig, post: &mut PostProcessor, v: Variant) -> Result<()> {
    let mut meter = include_str!("../../crates/vela-post/src/shaders/meter.glsl").to_owned();
    for (from, to) in v.edits {
        ensure!(meter.matches(from).count() == 1, "anchor: {from}");
        meter = meter.replace(from, to);
    }
    let mut contract = post_contract();
    contract.entry_points.clear();
    for b in &mut contract.bindings {
        if let BindingKind::StorageTexture { format, .. } = &mut b.kind {
            *format = v.format;
        }
    }
    let contract = contract.compute_entry("meter_cs", [16, 16, 1]);
    let meter_layout = contract.create_bind_group_layout(&rig.device, 1, None);
    let module = compile_glsl_str(
        include_str!("../../crates/vela-post/src/shaders/post.glsl"),
        &[
            (
                "fullscreen.glsl",
                include_str!("../../crates/vela-post/src/shaders/fullscreen.glsl"),
            ),
            (
                "frame.glsl",
                include_str!("../../crates/vela-post/src/shaders/frame.glsl"),
            ),
            ("meter.glsl", &meter),
            (
                "composite.glsl",
                include_str!("../../crates/vela-post/src/shaders/composite.glsl"),
            ),
            (
                "temporal.glsl",
                include_str!("../../crates/vela-post/src/shaders/temporal.glsl"),
            ),
        ],
        contract,
    )?
    .create_shader_module(&rig.device, Some(v.name));
    post.pipelines.meter = compute(
        rig,
        &[&post.pipelines.layout, &meter_layout],
        &module,
        "meter_cs",
    );
    post.pipelines.meter_layout = meter_layout;
    Ok(())
}

pub struct Metered<'a> {
    pub view: View<'a>,
    pub textures: [w::Texture; 2],
}

impl<'a> Metered<'a> {
    pub fn new(rig: &'a Rig, v: Variant, settings: PostSettings) -> Result<Self> {
        let mut view = View::new(rig, [64; 2], [64; 2], settings);
        meter_pipeline(rig, &mut view.post, v)?;
        let format = if v.format == StorageFormat::Rgba16Float {
            HDR
        } else {
            w::TextureFormat::Rgba32Float
        };
        let textures = [storage(rig, format, [1, 1]), storage(rig, format, [1, 1])];
        let topology = graph::Topology::new(&view.post.settings, [64; 2], false);
        let mut targets = graph::Targets::new(&rig.device, topology);
        targets.meter = [0, 1].map(|i| textures[i].create_view(&Default::default()));
        view.post.targets = Some(targets);
        Ok(Self { view, textures })
    }
    /// Gain and sun visibility written by the last frame.
    pub fn state(&self) -> Result<[f32; 2]> {
        let texture = &self.textures[self.view.post.frame_index.wrapping_sub(1) as usize & 1];
        Ok(if texture.format() == HDR {
            let v = self.view.rig.read_half(texture)?[0];
            [v.x + v.z, v.y]
        } else {
            let v = self.view.rig.read(texture)?[0];
            [v[0], v[1]]
        })
    }
}

fn auto() -> PostSettings {
    let mut s = PostSettings::linear();
    s.exposure = Exposure {
        min_gain: 1e-3,
        max_gain: 1e3,
        ..PostSettings::default().exposure
    };
    s.lens.sun_flare = 0.24;
    s
}

pub fn meter_variants(rig: &Rig) -> Result<()> {
    let n = 64usize * 64;
    let sun = |fps: u32| -> Result<PostFrame> {
        Ok(PostFrame {
            projection: projection(0.1, 1000.)?,
            sun_direction: Vec3::NEG_Z,
            sun_radiance: Vec3::ONE,
            sun_radius: 0.05,
            delta_seconds: 1. / fps as f32,
            ..Default::default()
        })
    };
    println!(
        "variant | fps | brighten EV | darken EV | sun appears (1 = right) | sun hides (0 = right)"
    );
    // Awkward luminances: neither they nor the gains are exact halves.
    let (dark, bright) = (0.0613f32, 0.3719f32);
    let quick = std::env::var_os("AUDIT_QUICK").is_some();
    for v in VARIANTS {
        for fps in [30u32, 60, 144, 240, 500, 1000] {
            if quick && fps != 240 {
                continue;
            }
            let mut row = Vec::with_capacity(4);
            for (from, to, za, zb) in [(bright, dark, 0.5f32, 0f32), (dark, bright, 0., 0.5)] {
                let mut m = Metered::new(rig, v, auto())?;
                for i in 0..=fps * 30 {
                    if i < 2 {
                        let (c, z) = if i == 0 { (from, za) } else { (to, zb) };
                        m.view.upload(&vec![Vec3::splat(c); n], &vec![z; n]);
                    }
                    m.view.encode(sun(fps)?);
                    if i % 256 == 0 {
                        rig.device.poll(w::PollType::wait_indefinitely())?;
                    }
                }
                let [gain, visible] = m.state()?;
                // The right answer is the same meter started on the final scene.
                let mut fresh = Metered::new(rig, VARIANTS[3], auto())?;
                fresh.view.upload(&vec![Vec3::splat(to); n], &vec![zb; n]);
                fresh.view.encode(sun(fps)?);
                let [target, _] = fresh.state()?;
                row.push(((gain / target).log2(), visible));
            }
            println!(
                "{:>8} | {fps:>4} | {:+.4} | {:+.4} | {:.4} | {:.5}",
                v.name, row[0].0, row[1].0, row[0].1, row[1].1
            );
        }
    }
    Ok(())
}

/// GPU time of the meter dispatch, variants interleaved.
pub fn meter_cost(rig: &Rig) -> Result<()> {
    ensure!(
        rig.device.features().contains(w::Features::TIMESTAMP_QUERY),
        "no timestamps"
    );
    const BATCH: u32 = 256;
    let n = 64usize * 64;
    let mut all = Vec::with_capacity(VARIANTS.len());
    for v in VARIANTS {
        let mut m = Metered::new(rig, v, auto())?;
        m.view.upload(&vec![Vec3::splat(0.37); n], &vec![0.; n]);
        m.view.encode(PostFrame::default());
        m.view.encode(PostFrame::default());
        all.push(m);
    }
    let set = rig.device.create_query_set(&w::QuerySetDescriptor {
        label: None,
        ty: w::QueryType::Timestamp,
        count: 2,
    });
    let resolve = rig.device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 256,
        usage: w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut samples = vec![Vec::with_capacity(60); all.len()];
    for round in 0..60 {
        for k in 0..all.len() {
            let k = (k + round) % all.len();
            let post = &all[k].view.post;
            let targets = post.targets.as_ref().context("targets")?;
            let mut steps = Vec::with_capacity(2);
            for side in &targets.plans {
                steps.extend(
                    side[0]
                        .iter()
                        .flat_map(|p| &p.steps)
                        .filter_map(|s| match s {
                            graph::Step::Meter { group, output } => Some((group, output)),
                            graph::Step::Draw { .. } => None,
                        }),
                );
            }
            ensure!(steps.len() == 2);
            let mut encoder = rig.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(w::ComputePassTimestampWrites {
                        query_set: &set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&post.pipelines.meter);
                for i in 0..BATCH {
                    let (group, output) = steps[i as usize & 1];
                    pass.set_bind_group(0, group, &[]);
                    pass.set_bind_group(1, output, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            encoder.resolve_query_set(&set, 0..2, &resolve, 0);
            rig.queue.submit([encoder.finish()]);
            let raw = words(rig, &resolve)?;
            let time = |i: usize| u64::from(raw[i * 2]) | u64::from(raw[i * 2 + 1]) << 32;
            let us = (time(1) - time(0)) as f64 * f64::from(rig.queue.get_timestamp_period()) / 1e3;
            samples[k].push(us / f64::from(BATCH));
        }
    }
    println!("one dispatch, 60 interleaved samples of {BATCH}: min | median us");
    for (v, s) in VARIANTS.iter().zip(&mut samples) {
        s.sort_by(f64::total_cmp);
        println!("{:>8} | {:.3} | {:.3}", v.name, s[0], s[s.len() / 2]);
    }
    Ok(())
}

/// Same noisy static scene through f16 and f32 temporal history.
pub fn taa_bias(rig: &Rig) -> Result<()> {
    if !rig
        .device
        .features()
        .contains(w::Features::FLOAT32_FILTERABLE)
    {
        println!("skipped: f32 is not filterable here");
        return Ok(());
    }
    const N: u32 = 128;
    let n = (N * N) as usize;
    println!(
        "feedback | level | noise | mean f16/f32-1 % | p99 abs % | f32 mean / input mean - 1 % | mean rounded f16/f32-1 %"
    );
    for feedback in [0.9f32, 0.98] {
        for level in [0.013f32, 0.71] {
            for noise in [0.02f32, 0.3] {
                let mut settings = PostSettings::linear();
                settings.temporal.feedback = feedback;
                let mut views = Vec::with_capacity(3);
                for (format, round) in [
                    (HDR, false),
                    (w::TextureFormat::Rgba32Float, false),
                    (HDR, true),
                ] {
                    let mut view = View::new(rig, [N; 2], [N; 2], settings);
                    view.post.pipelines.composite = rig.copy_composite(&view.post)?;
                    let module = rig.device.create_shader_module(w::ShaderModuleDescriptor {
                        label: None,
                        source: w::ShaderSource::Wgsl(graph::SHADER.into()),
                    });
                    view.post.pipelines.temporal = graph::fullscreen(
                        &rig.device,
                        &view.post.pipelines.render_layout,
                        &module,
                        "taa_fs",
                        format,
                    );
                    if round {
                        view.post.pipelines.temporal = rig.resolve_variant(&view.post, ROUNDED)?;
                    }
                    let mut targets = graph::Targets::new(
                        &rig.device,
                        graph::Topology::new(&view.post.settings, [N; 2], false),
                    );
                    targets.history = Some([0, 1].map(|_| {
                        graph::image_with_format(&rig.device, "history", [N; 2], false, format)
                    }));
                    view.post.targets = Some(targets);
                    views.push(view);
                }
                let mut rng = Rng(0x9e37_79b9);
                let depth = vec![0.0123f32; n];
                let mut color = vec![Vec3::ZERO; n];
                let mut input_sum = 0f64;
                let mut sums = [vec![0f64; n], vec![0f64; n], vec![0f64; n]];
                for i in 0..600 {
                    color.iter_mut().for_each(|c| {
                        *c = Vec3::splat(level * (1. + noise * (rng.next() * 2. - 1.)))
                    });
                    for view in &mut views {
                        view.upload(&color, &depth);
                        view.encode(PostFrame {
                            projection: projection(0.1, 1000.)?,
                            ..Default::default()
                        });
                    }
                    if i >= 472 {
                        input_sum += color
                            .iter()
                            .map(|c| f64::from(half_value(half_bits(c.x))))
                            .sum::<f64>()
                            / n as f64;
                        for (view, sum) in views.iter().zip(&mut sums) {
                            for (s, c) in sum.iter_mut().zip(view.read()?) {
                                *s += f64::from(c[0]);
                            }
                        }
                    }
                }
                let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
                let mut worst = Vec::with_capacity(n);
                worst.extend(
                    sums[0]
                        .iter()
                        .zip(&sums[1])
                        .map(|(a, b)| (a / b - 1.).abs() * 100.),
                );
                worst.sort_by(f64::total_cmp);
                println!(
                    "{feedback} | {level} | {noise} | {:+.4} | {:.4} | {:+.3} | {:+.4}",
                    (mean(&sums[0]) / mean(&sums[1]) - 1.) * 100.,
                    worst[n * 99 / 100],
                    (mean(&sums[1]) / input_sum - 1.) * 100.,
                    (mean(&sums[2]) / mean(&sums[1]) - 1.) * 100.
                );
            }
        }
    }
    Ok(())
}

/// Caller-supplied motion with the expected previous depth in the engine's own f16 format.
pub fn far_velocity(rig: &Rig) -> Result<()> {
    let edit: &[(&str, &str)] = &[(
        "velocity.z > 0.0 ? velocity.z",
        "velocity.z >= 6.103515625e-5 ? velocity.z",
    )];
    const N: u32 = 96;
    let n = (N * N) as usize;
    println!(
        "near | distance m | temporal noise left, own motion | external motion f16 z | external z=0 | external f16 z, small z treated as omitted"
    );
    for near in [0.1f32, 0.01] {
        for distance in [1e3f32, 1e4, 3e4, 1e5, 1.7e5, 3e5, 1e6] {
            let z = near / distance;
            let mut left = Vec::with_capacity(4);
            for mode in 0..4 {
                let mut settings = PostSettings::linear();
                settings.temporal.feedback = 0.9;
                let mut view = View::new(rig, [N; 2], [N; 2], settings);
                view.post.pipelines.composite = rig.copy_composite(&view.post)?;
                if mode == 3 {
                    view.post.pipelines.temporal = rig.resolve_variant(&view.post, edit)?;
                }
                let velocity = rig.texture(HDR, [N; 2]);
                let texel =
                    [0f32, 0., if mode == 1 || mode == 3 { z } else { 0. }, 1.].map(half_bits);
                rig.write(&velocity, bytemuck::cast_slice(&vec![texel; n]), 8);
                let velocity = velocity.create_view(&Default::default());
                let mut rng = Rng(0x51ed_270b);
                let depth = vec![z; n];
                let mut color = vec![Vec3::ZERO; n];
                let (mut m, mut s) = (vec![0f32; n], vec![0f32; n]);
                for i in 0..96 {
                    color
                        .iter_mut()
                        .for_each(|c| *c = Vec3::splat(0.4 + 0.2 * rng.next()));
                    view.upload(&color, &depth);
                    let mut encoder = rig.device.create_command_encoder(&Default::default());
                    let [c, d, t] = [&view.color, &view.depth, &view.out]
                        .map(|t| t.create_view(&Default::default()));
                    view.post.encode(
                        &rig.queue,
                        &mut encoder,
                        PostInputs {
                            color: &c,
                            depth: &d,
                            velocity: (mode > 0).then_some(&velocity),
                            target: &t,
                        },
                        PostFrame {
                            projection: projection(near, 1e9)?,
                            ..Default::default()
                        },
                    );
                    rig.queue.submit([encoder.finish()]);
                    if i >= 64 {
                        for ((m, s), c) in m.iter_mut().zip(&mut s).zip(view.read()?) {
                            *m += c[0] / 32.;
                            *s += c[0] * c[0] / 32.;
                        }
                    }
                }
                let var = m
                    .iter()
                    .zip(&s)
                    .map(|(m, s)| (s - m * m).max(0.))
                    .sum::<f32>()
                    / n as f32;
                left.push(var.sqrt() / (0.2 / 12f32.sqrt()));
            }
            println!(
                "{near} | {distance:>8} | {:.3} | {:.3} | {:.3} | {:.3}",
                left[0], left[1], left[2], left[3]
            );
        }
    }
    Ok(())
}

const RESULT: &str = "return vec4(min(vec3(65504.0),mix(current,clipped,old_weight/(old_weight+new_weight))),encoded_z);";
pub const ROUNDED: &[(&str, &str)] = &[(
    RESULT,
    "vec3 kept = min(vec3(65504.0),mix(current,clipped,old_weight/(old_weight+new_weight)));
    return vec4(uintBitsToFloat((floatBitsToUint(kept)+0x1000u) & 0xffffe000u),encoded_z);",
)];

/// Whole post chain at 1440p with and without the explicit rounding, interleaved.
pub fn taa_cost(rig: &Rig) -> Result<()> {
    let size = [2560u32, 1440];
    let n = (size[0] * size[1]) as usize;
    let mut rng = Rng(77);
    let mut color = Vec::with_capacity(n);
    color.extend((0..n).map(|_| Vec3::splat(rng.next())));
    let mut views = Vec::with_capacity(2);
    for edits in [&[][..], ROUNDED] {
        let mut settings = PostSettings::linear();
        settings.temporal.feedback = 0.9;
        let mut view = View::new(rig, size, size, settings);
        view.post.pipelines.temporal = rig.resolve_variant(&view.post, edits)?;
        view.upload(&color, &vec![0.0123; n]);
        views.push(view);
    }
    let set = rig.device.create_query_set(&w::QuerySetDescriptor {
        label: None,
        ty: w::QueryType::Timestamp,
        count: 2,
    });
    let resolve = rig.device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 256,
        usage: w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut samples = [Vec::with_capacity(120), Vec::with_capacity(120)];
    for round in 0..124usize {
        for k in 0..2 {
            let k = (k + round) & 1;
            views[k].post.post_query = Some((set.clone(), 0));
            views[k].encode(PostFrame {
                projection: projection(0.1, 1000.)?,
                ..Default::default()
            });
            let mut encoder = rig.device.create_command_encoder(&Default::default());
            encoder.resolve_query_set(&set, 0..2, &resolve, 0);
            rig.queue.submit([encoder.finish()]);
            let raw = words(rig, &resolve)?;
            let time = |i: usize| u64::from(raw[i * 2]) | u64::from(raw[i * 2 + 1]) << 32;
            if round >= 4 {
                samples[k].push(
                    (time(1) - time(0)) as f64 * f64::from(rig.queue.get_timestamp_period()) / 1e3,
                );
            }
        }
    }
    for (name, s) in ["master", "rounded"].iter().zip(&mut samples) {
        s.sort_by(f64::total_cmp);
        println!(
            "1440p TAA + composite, {name}: min {:.1} us, median {:.1} us",
            s[0],
            s[s.len() / 2]
        );
    }
    Ok(())
}

/// Packed bloom targets against f16 ones: energy and hue of the pyramid.
pub fn bloom_format() -> Result<()> {
    const N: u32 = 256;
    let n = (N * N) as usize;
    let rigs = [Rig::new()?, wide_rig()?];
    for rig in &rigs {
        println!("{:?}", graph::bloom_format(&rig.device));
    }
    println!("levels | input | packed/f16-1 % r g b");
    for levels in [5u32, 8] {
        for level in [0.0371f32, 0.613, 7.77] {
            let mut sums = [[0f64; 3]; 2];
            for (rig, sum) in rigs.iter().zip(&mut sums) {
                let mut s = PostSettings::linear();
                s.bloom = Bloom {
                    threshold: 0.,
                    knee: 0.,
                    strength: 1.,
                    levels,
                    ..PostSettings::default().bloom
                };
                let mut view = View::new(rig, [N; 2], [N; 2], s);
                let mut rng = Rng(0x2545_f491);
                let mut color = Vec::with_capacity(n);
                color.extend((0..n).map(|_| Vec3::splat(level * (0.5 + rng.next()))));
                view.upload(&color, &vec![0.; n]);
                view.encode(PostFrame::default());
                for (px, c) in view.read()?.iter().zip(&color) {
                    for (s, v) in sum.iter_mut().zip(px) {
                        *s += f64::from(*v - half_value(half_bits(c.x)));
                    }
                }
            }
            let e = |i: usize| (sums[0][i] / sums[1][i] - 1.) * 100.;
            println!(
                "{levels} | {level} | {:+.3} {:+.3} {:+.3}",
                e(0),
                e(1),
                e(2)
            );
        }
    }
    Ok(())
}
