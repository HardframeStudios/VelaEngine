//! Reusable GPU resources and two alternating binding plans. No texture copies,
//! bind-group creation, pipeline compilation or host reads on a steady-state frame.
pub use crate::contracts::*;
use crate::{PostSettings, gpu::PostInputs};
use vela_shader::{CompiledShader, ShaderError};
use vela_shader::{FAST_PIPELINE_OPTIONS, ShaderNeed, create_checked_shader_module};
use vela_shader::{LazyCompute, LazyPipeline, LazyRender, PipelineSet};
use wgpu as w;

pub const HDR: w::TextureFormat = w::TextureFormat::Rgba16Float;
pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/post.wgsl"));
/// What [`SHADER`] needs beyond plain WebGPU.
pub const SHADER_NEEDS: &[ShaderNeed] = include!(concat!(env!("OUT_DIR"), "/shader_needs.rs"));

/// Positive-only bloom needs neither alpha nor signed channels. Keep temporal
/// history at full RGBA16F precision on every adapter.
pub fn bloom_format(device: &w::Device) -> w::TextureFormat {
    if device
        .features()
        .contains(w::Features::RG11B10UFLOAT_RENDERABLE)
    {
        w::TextureFormat::Rg11b10Ufloat
    } else {
        HDR
    }
}

/// Room for every pass and both hooks.
pub const MAX_PIPELINES: usize = 12;

pub struct Pipelines {
    pub device: w::Device,
    pub layout: w::BindGroupLayout,
    pub meter_layout: w::BindGroupLayout,
    pub render_layout: w::PipelineLayout,
    pub sampler: w::Sampler,
    pub uniform: w::Buffer,
    pub motion: crate::MotionBindings,
    pub output_format: w::TextureFormat,
    pub custom: Option<LazyRender>,
    pub display_transform: Option<LazyRender>,
    pub custom_user_group: Option<w::BindGroup>,
    pub display_user_group: Option<w::BindGroup>,
    #[cfg(feature = "motion-vectors")]
    pub velocity: LazyRender,
    #[cfg(feature = "taa")]
    pub temporal: LazyRender,
    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
    pub temporal_velocity: LazyRender,
    /// [`Self::temporal`] for frames with something transparent: see [`crate::Temporal`].
    #[cfg(feature = "taa")]
    pub temporal_cover: LazyRender,
    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
    pub temporal_cover_velocity: LazyRender,
    pub shutter: LazyRender,
    pub shutter_edges: LazyRender,
    pub meter: LazyCompute,
    pub prefilter: LazyRender,
    pub reduce: LazyRender,
    pub expand: LazyRender,
    pub composite: LazyRender,
}

impl Pipelines {
    /// Every pass is built when this returns, except in a browser. Those for frames with
    /// something transparent wait for [`crate::PostProcessor::transparency_pipelines`].
    pub fn new(device: &w::Device, output: w::TextureFormat) -> Self {
        let pipelines = Self::deferred(device, output);
        pipelines.common().ahead();
        pipelines
    }

    /// Each pass is built when first drawn with, or compiled before that.
    pub fn deferred(device: &w::Device, output: w::TextureFormat) -> Self {
        let contract = post_contract();
        let layout = contract.create_bind_group_layout(device, 0, Some("post inputs"));
        let meter_layout = contract.create_bind_group_layout(device, 1, Some("post meter output"));
        let shader = create_checked_shader_module(device, Some("vela post"), SHADER);
        let compute_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("post meter"),
            bind_group_layouts: &[Some(&layout), Some(&meter_layout)],
            immediate_size: 0,
        });
        // All shared histogram counters are initialized before the first barrier.
        let meter = {
            let shader = shader.clone();
            LazyPipeline::slow(device, move |device| {
                device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: Some("post meter"),
                    layout: Some(&compute_layout),
                    module: &shader,
                    entry_point: Some("meter_cs"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    cache: vela_shader::pipeline_cache!(device),
                })
            })
        };
        let render_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("post fullscreen"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bloom = bloom_format(device);
        let pass =
            |entry, format| deferred_fullscreen(device, &render_layout, &shader, entry, format);
        Self {
            device: device.clone(),
            layout,
            meter_layout,
            meter,
            motion: crate::MotionBindings::new(device),
            uniform: device.create_buffer(&w::BufferDescriptor {
                label: Some("post frame"),
                size: FRAME_BYTES,
                usage: w::BufferUsages::COPY_DST | w::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&w::SamplerDescriptor {
                label: Some("post clamp"),
                min_filter: w::FilterMode::Linear,
                mag_filter: w::FilterMode::Linear,
                ..Default::default()
            }),
            output_format: output,
            custom: None,
            display_transform: None,
            custom_user_group: None,
            display_user_group: None,
            #[cfg(feature = "motion-vectors")]
            velocity: pass("velocity_fs", HDR),
            #[cfg(feature = "taa")]
            temporal: pass("taa_fs", HDR),
            #[cfg(all(feature = "taa", feature = "motion-vectors"))]
            temporal_velocity: pass("taa_velocity_fs", HDR),
            #[cfg(feature = "taa")]
            temporal_cover: pass("taa_cover_fs", HDR),
            #[cfg(all(feature = "taa", feature = "motion-vectors"))]
            temporal_cover_velocity: pass("taa_cover_velocity_fs", HDR),
            shutter: pass("shutter_fs", HDR),
            shutter_edges: pass("shutter_edges_fs", HDR),
            prefilter: pass("prefilter_fs", bloom),
            reduce: pass("reduce_fs", bloom),
            expand: pass("expand_fs", bloom),
            composite: pass("composite_fs", output),
            render_layout,
        }
    }

    /// Every pass, whatever the settings and the scene become.
    pub fn all(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES + 2);
        set.append(self.common());
        #[cfg(feature = "taa")]
        set.add(&self.temporal_cover);
        #[cfg(all(feature = "taa", feature = "motion-vectors"))]
        set.add(&self.temporal_cover_velocity);
        set
    }

    /// The pass that resolves TAA. `exported`: it writes the motion as well. `covered`: it
    /// reads from the alpha of the scene color what is transparent.
    #[cfg(feature = "taa")]
    pub fn resolve(&self, exported: bool, covered: bool) -> &LazyRender {
        #[cfg(feature = "motion-vectors")]
        if exported {
            return if covered {
                &self.temporal_cover_velocity
            } else {
                &self.temporal_velocity
            };
        }
        #[cfg(not(feature = "motion-vectors"))]
        let _ = exported;
        if covered {
            &self.temporal_cover
        } else {
            &self.temporal
        }
    }

    /// Every pass of frames without anything transparent.
    pub fn common(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES);
        #[cfg(feature = "motion-vectors")]
        set.add(&self.velocity);
        #[cfg(feature = "taa")]
        set.add(&self.temporal);
        #[cfg(all(feature = "taa", feature = "motion-vectors"))]
        set.add(&self.temporal_velocity);
        set.add(&self.shutter)
            .add(&self.shutter_edges)
            .add(&self.meter)
            .add(&self.prefilter)
            .add(&self.reduce)
            .add(&self.expand)
            .add(&self.composite);
        for hook in self.custom.iter().chain(&self.display_transform) {
            set.add(hook);
        }
        set
    }

    /// The passes that [`Targets::plan`] can schedule for `topology`.
    pub fn of(&self, topology: Topology) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES);
        if let Some(custom) = self.custom.as_ref().filter(|_| topology.custom) {
            set.add(custom);
        }
        #[cfg(any(feature = "taa", feature = "motion-vectors"))]
        let exported = topology.export_motion;
        #[cfg(feature = "taa")]
        if topology.taa && !exported {
            set.add(&self.temporal);
        }
        #[cfg(all(feature = "taa", feature = "motion-vectors"))]
        if topology.taa && exported {
            set.add(&self.temporal_velocity);
        }
        #[cfg(feature = "motion-vectors")]
        if exported && !topology.taa {
            set.add(&self.velocity);
        }
        if topology.meter {
            set.add(&self.meter);
        }
        if topology.blur {
            set.add(self.blur(topology));
        }
        if topology.levels > 0 {
            set.add(&self.prefilter);
        }
        if topology.levels > 1 {
            set.add(&self.reduce).add(&self.expand);
        }
        set.add(self.display_transform.as_ref().unwrap_or(&self.composite));
        set
    }

    /// The pass that blurs by the shutter.
    pub fn blur(&self, topology: Topology) -> &LazyRender {
        if topology.blur_edges {
            &self.shutter_edges
        } else {
            &self.shutter
        }
    }

    pub fn pipeline_layout_with_user(
        &self,
        label: &str,
        user_layout: Option<&w::BindGroupLayout>,
    ) -> w::PipelineLayout {
        let layouts: &[Option<&w::BindGroupLayout>] = match user_layout {
            Some(extra) => &[Some(&self.layout), Some(extra)],
            None => &[Some(&self.layout)],
        };
        self.device
            .create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                immediate_size: 0,
            })
    }

    /// Build the pre-tonemap pass from an already-created [`w::ShaderModule`] (`fullscreen_vs` + `custom_fs`).
    pub fn custom_tonemap_module(&self, module: &w::ShaderModule) -> LazyRender {
        self.custom_tonemap_module_with_layout(module, None)
    }

    /// Build the pre-tonemap pass with an optional user `set = 1` [`w::BindGroupLayout`].
    pub fn custom_tonemap_module_with_layout(
        &self,
        module: &w::ShaderModule,
        user_layout: Option<&w::BindGroupLayout>,
    ) -> LazyRender {
        let pass = if let Some(extra) = user_layout {
            let layout = self.pipeline_layout_with_user("post custom user layout", Some(extra));
            deferred_fullscreen(&self.device, &layout, module, "custom_fs", HDR)
        } else {
            deferred_fullscreen(&self.device, &self.render_layout, module, "custom_fs", HDR)
        };
        pass.ahead()
    }

    /// `contract` for a shader that may use what this device has.
    pub fn fit(&self, contract: ShaderContract) -> ShaderContract {
        contract.features(self.device.features().into())
    }

    /// Build the pre-tonemap pass from precompiled WGSL (e.g. compiled in `build.rs` with `vela-shader`,
    /// requiring zero runtime `glsl` feature).
    pub fn custom_tonemap_wgsl(&self, wgsl: &str) -> Result<LazyRender, ShaderError> {
        let compiled =
            CompiledShader::from_wgsl(self.fit(pre_tonemap_contract()), wgsl.to_owned())?;
        let module =
            compiled.try_create_shader_module(&self.device, Some("post custom tone map"))?;
        Ok(self.custom_tonemap_module(&module))
    }

    /// Build the final display pass from an already-created [`w::ShaderModule`] (`fullscreen_vs` + `composite_fs`).
    pub fn display_transform_module(&self, module: &w::ShaderModule) -> LazyRender {
        self.display_transform_module_with_layout(module, None)
    }

    /// Build the final display pass with an optional user `set = 1` [`w::BindGroupLayout`].
    pub fn display_transform_module_with_layout(
        &self,
        module: &w::ShaderModule,
        user_layout: Option<&w::BindGroupLayout>,
    ) -> LazyRender {
        let pass = if let Some(extra) = user_layout {
            let layout = self.pipeline_layout_with_user("post display user layout", Some(extra));
            deferred_fullscreen(
                &self.device,
                &layout,
                module,
                "composite_fs",
                self.output_format,
            )
        } else {
            deferred_fullscreen(
                &self.device,
                &self.render_layout,
                module,
                "composite_fs",
                self.output_format,
            )
        };
        pass.ahead()
    }

    /// Build the final display pass from precompiled WGSL (e.g. compiled in `build.rs` with `vela-shader`,
    /// requiring zero runtime `glsl` feature).
    pub fn display_transform_wgsl(&self, wgsl: &str) -> Result<LazyRender, ShaderError> {
        let compiled =
            CompiledShader::from_wgsl(self.fit(display_transform_contract()), wgsl.to_owned())?;
        let module =
            compiled.try_create_shader_module(&self.device, Some("post display transform"))?;
        Ok(self.display_transform_module(&module))
    }

    /// Build the pass for [`custom_tonemap_shader`].
    #[cfg(feature = "glsl")]
    pub fn custom_tonemap(&self, body: &str) -> Result<LazyRender, ShaderError> {
        let compiled = custom_tonemap_shader_with(body, self.device.features().into())?;
        let module =
            compiled.try_create_shader_module(&self.device, Some("post custom tone map"))?;
        Ok(self.custom_tonemap_module(&module))
    }

    /// Build the final display pass for [`display_transform_shader`].
    #[cfg(feature = "glsl")]
    pub fn display_transform_pipeline(&self, body: &str) -> Result<LazyRender, ShaderError> {
        let compiled = display_transform_shader_with(body, self.device.features().into())?;
        let module =
            compiled.try_create_shader_module(&self.device, Some("post display transform"))?;
        Ok(self.display_transform_module(&module))
    }

    pub fn bind(
        &self,
        inputs: PostInputs<'_>,
        source: &w::TextureView,
        aux: &w::TextureView,
        meter: &w::TextureView,
    ) -> w::BindGroup {
        let texture = |binding, view| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(view),
        };
        self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("post inputs"),
            layout: &self.layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&self.sampler),
                },
                texture(2, source),
                texture(3, inputs.depth),
                texture(4, aux),
                texture(5, meter),
                texture(6, inputs.velocity.unwrap_or(inputs.color)),
                texture(7, &self.motion.visibility),
                w::BindGroupEntry {
                    binding: 8,
                    resource: self.motion.buffer.as_entire_binding(),
                },
            ],
        })
    }
}

/// Passes whose shader keeps the driver busy for a good part of a second.
pub const SLOW: [&str; 5] = [
    "taa_fs",
    "taa_velocity_fs",
    "taa_cover_fs",
    "taa_cover_velocity_fs",
    "composite_fs",
];

/// [`fullscreen`] when it is first drawn with, or compiled before that.
pub fn deferred_fullscreen(
    device: &w::Device,
    layout: &w::PipelineLayout,
    module: &w::ShaderModule,
    entry: &'static str,
    format: w::TextureFormat,
) -> LazyRender {
    let (layout, module) = (layout.clone(), module.clone());
    let build = move |device: &w::Device| fullscreen(device, &layout, &module, entry, format);
    LazyPipeline::with_speed(device, build, SLOW.contains(&entry))
}

pub fn fullscreen(
    device: &w::Device,
    layout: &w::PipelineLayout,
    module: &w::ShaderModule,
    entry: &str,
    format: w::TextureFormat,
) -> w::RenderPipeline {
    let add = w::BlendComponent {
        src_factor: w::BlendFactor::One,
        dst_factor: w::BlendFactor::One,
        operation: w::BlendOperation::Add,
    };
    let blend = (entry == "expand_fs").then_some(w::BlendState {
        color: add,
        alpha: add,
    });
    let color = Some(w::ColorTargetState {
        format,
        blend,
        write_mask: w::ColorWrites::ALL,
    });
    let targets = [color.clone(), color];
    let exports = matches!(entry, "taa_velocity_fs" | "taa_cover_velocity_fs");
    let count = if exports { 2 } else { 1 };
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: w::VertexState {
            module,
            entry_point: Some("fullscreen_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(w::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &targets[..count],
        }),
        primitive: Default::default(),
        multisample: Default::default(),
        depth_stencil: None,
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

pub fn image(
    device: &w::Device,
    label: &str,
    [width, height]: [u32; 2],
    storage: bool,
) -> w::TextureView {
    image_with_format(device, label, [width, height], storage, HDR)
}

pub fn image_with_format(
    device: &w::Device,
    label: &str,
    [width, height]: [u32; 2],
    storage: bool,
    format: w::TextureFormat,
) -> w::TextureView {
    let usage = if storage {
        w::TextureUsages::STORAGE_BINDING
    } else {
        w::TextureUsages::RENDER_ATTACHMENT
    };
    image_with_usage(device, label, [width, height], format, usage)
}

#[cfg(feature = "motion-vectors")]
pub fn velocity_image(device: &w::Device, extent: [u32; 2]) -> w::TextureView {
    image_with_usage(
        device,
        "motion vectors",
        extent,
        HDR,
        w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
    )
}

pub fn image_with_usage(
    device: &w::Device,
    label: &str,
    [width, height]: [u32; 2],
    format: w::TextureFormat,
    usage: w::TextureUsages,
) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some(label),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: usage | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Topology {
    /// Jittered scene inputs; `extent` is the unjittered history/display grid.
    #[cfg(feature = "temporal-upscaling")]
    pub render_extent: [u32; 2],
    pub extent: [u32; 2],
    pub taa: bool,
    pub export_motion: bool,
    pub blur: bool,
    pub blur_edges: bool,
    pub levels: u32,
    pub meter: bool,
    pub custom: bool,
}
impl Topology {
    pub fn scene_extent(self) -> [u32; 2] {
        #[cfg(feature = "temporal-upscaling")]
        {
            self.render_extent
        }
        #[cfg(not(feature = "temporal-upscaling"))]
        {
            self.extent
        }
    }

    pub fn tracks_motion(self) -> bool {
        self.taa || self.blur || self.export_motion
    }

    /// Only changes after the temporal and metering passes preserve history.
    pub fn shares_history(self, other: Self) -> bool {
        self.extent == other.extent
            && self.taa == other.taa
            && self.meter == other.meter
            && self.custom == other.custom
    }
    pub fn new(s: &PostSettings, extent: [u32; 2], custom: bool) -> Self {
        let max_levels = u32::BITS - extent[0].max(extent[1]).saturating_sub(1).leading_zeros();
        Self {
            extent,
            #[cfg(feature = "temporal-upscaling")]
            render_extent: extent,
            taa: s.temporal.taa_enabled(),
            export_motion: s.temporal.export_motion(),
            blur: s.temporal.blur_enabled(),
            blur_edges: s.temporal.blur_enabled() && s.temporal.shutter_edges,
            levels: if s.bloom.strength > 0. {
                s.bloom.levels.min(8).min(max_levels.max(1))
            } else {
                0
            },
            meter: s.exposure.middle_grey > 0. || s.lens.sun_flare > 0.,
            custom,
        }
    }
}

// Keep the deformation binding cached across LOD holds. When a deformation
// texture is active, blur is always scheduled if enabled in the topology.
pub const BINDING_COUNT: usize = 2 + cfg!(feature = "deformation") as usize;
// Something transparent can come and go with every frame, so both kinds stay cached.
pub const PLAN_COUNT: usize = BINDING_COUNT * (1 + cfg!(feature = "taa") as usize);

/// Full-precision 1×1 format for exposure and sun visibility state.
/// Core WebGPU supports `Rgba32Float` as write-only storage and unfilterable sampled texture
/// without optional features, preventing half-float adaptation stalls at high frame rates.
pub const METER: w::TextureFormat = w::TextureFormat::Rgba32Float;

pub struct Targets {
    pub topology: Topology,
    pub meter: [w::TextureView; 2],
    #[cfg(feature = "motion-vectors")]
    pub velocity: Option<w::TextureView>,
    pub history: Option<[w::TextureView; 2]>,
    pub custom: Option<w::TextureView>,
    pub blurred: Option<w::TextureView>,
    pub bloom: Vec<w::TextureView>,
    /// History parity × binding variant (stationary, shutter, deformation), first of frames
    /// without anything transparent, then of those with.
    pub plans: [[Option<Plan>; PLAN_COUNT]; 2],
}
impl Targets {
    pub fn new(device: &w::Device, topology: Topology) -> Self {
        let full = |label| image(device, label, topology.extent, false);
        let mut bloom = Vec::with_capacity(topology.levels as usize);
        Self::resize_bloom(device, topology, &mut bloom);
        Self {
            topology,
            meter: std::array::from_fn(|_| {
                image_with_format(device, "exposure + visibility", [1, 1], true, METER)
            }),
            #[cfg(feature = "motion-vectors")]
            velocity: topology
                .export_motion
                .then(|| velocity_image(device, topology.extent)),
            history: topology
                .taa
                .then(|| std::array::from_fn(|_| full("temporal history"))),
            custom: topology
                .custom
                .then(|| image(device, "custom tone map", topology.scene_extent(), false)),
            blurred: topology.blur.then(|| full("shutter")),
            bloom,
            plans: Default::default(),
        }
    }

    /// Every texture of the targets.
    pub fn views(&self) -> impl Iterator<Item = &w::TextureView> {
        let views = self.meter.iter().chain(self.history.iter().flatten());
        #[cfg(feature = "motion-vectors")]
        let views = views.chain(&self.velocity);
        (views.chain(&self.custom).chain(&self.blurred)).chain(&self.bloom)
    }

    /// Update downstream passes without disturbing exposure, history parity
    /// or the overlapping part of the bloom pyramid. Returns whether history survived.
    pub fn reconfigure(&mut self, device: &w::Device, topology: Topology) -> bool {
        if !self.topology.shares_history(topology) {
            let mut replacement = Self::new(device, topology);
            std::mem::swap(&mut replacement.meter, &mut self.meter);
            *self = replacement;
            return false;
        }
        self.plans = Default::default();
        #[cfg(feature = "motion-vectors")]
        if topology.export_motion != self.topology.export_motion {
            self.velocity = topology
                .export_motion
                .then(|| velocity_image(device, topology.extent));
        }
        #[cfg(feature = "temporal-upscaling")]
        if topology.custom && topology.render_extent != self.topology.render_extent {
            self.custom = Some(image(
                device,
                "custom tone map",
                topology.render_extent,
                false,
            ));
        }
        if topology.blur != self.topology.blur {
            self.blurred = topology
                .blur
                .then(|| image(device, "shutter", topology.extent, false));
        }
        Self::resize_bloom(device, topology, &mut self.bloom);
        self.topology = topology;
        true
    }

    pub fn resize_bloom(device: &w::Device, topology: Topology, bloom: &mut Vec<w::TextureView>) {
        let levels = topology.levels as usize;
        bloom.truncate(levels);
        if bloom.len() == levels {
            return;
        }
        bloom.reserve(levels - bloom.len());
        let format = bloom_format(device);
        let mut size = bloom.last().map_or(topology.extent, |last| {
            let extent = last.texture().size();
            [extent.width, extent.height]
        });
        for _ in bloom.len()..levels {
            size = size.map(|v| v.div_ceil(2));
            bloom.push(image_with_format(device, "bloom", size, false, format));
        }
    }

    /// `covered`: see [`Pipelines::resolve`].
    pub fn plan(
        &self,
        p: &Pipelines,
        inputs: PostInputs<'_>,
        index: usize,
        moving: bool,
        covered: bool,
    ) -> Plan {
        #[cfg(not(feature = "taa"))]
        let _ = covered;
        let mut steps = Vec::with_capacity(5 + 2 * self.bloom.len());
        let old_meter = &self.meter[index ^ 1];
        let meter = &self.meter[index];
        let mut source = inputs.color;
        if let (Some(custom), Some(view)) = (&p.custom, &self.custom) {
            steps.push(Step::Draw {
                pipeline: w::RenderPipeline::clone(custom),
                group: p.bind(inputs, source, source, old_meter),
                view: Some(view.clone()),
                #[cfg(all(feature = "taa", feature = "motion-vectors"))]
                velocity: None,
                add: false,
                user_hook: UserHook::PreTonemap,
            });
            source = view;
        }
        let velocity = inputs.velocity.cloned();
        #[cfg(feature = "taa")]
        if let Some(history) = &self.history {
            let pipeline = p.resolve(self.topology.export_motion, covered);
            steps.push(Step::Draw {
                pipeline: w::RenderPipeline::clone(pipeline),
                group: p.bind(inputs, source, &history[index ^ 1], old_meter),
                view: Some(history[index].clone()),
                #[cfg(feature = "motion-vectors")]
                velocity: self.velocity.clone(),
                add: false,
                user_hook: UserHook::None,
            });
            source = &history[index];
        }
        // Only downstream passes can sample the generated attachment.
        #[cfg(feature = "motion-vectors")]
        let inputs = if let Some(view) = &self.velocity {
            if !self.topology.taa {
                steps.push(Step::draw(
                    &p.velocity,
                    p.bind(inputs, source, source, old_meter),
                    view,
                    false,
                ));
            }
            PostInputs {
                velocity: Some(view),
                ..inputs
            }
        } else {
            inputs
        };
        if self.topology.meter {
            let output = p.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("meter destination"),
                layout: &p.meter_layout,
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(meter),
                }],
            });
            steps.push(Step::Meter {
                group: p.bind(inputs, source, source, old_meter),
                output,
            });
        }
        if moving && let Some(view) = &self.blurred {
            steps.push(Step::draw(
                p.blur(self.topology),
                p.bind(inputs, source, source, meter),
                view,
                false,
            ));
            source = view;
        }
        let mut smaller = source;
        for (i, level) in self.bloom.iter().enumerate() {
            let pipe = if i == 0 { &p.prefilter } else { &p.reduce };
            steps.push(Step::draw(
                pipe,
                p.bind(inputs, smaller, source, meter),
                level,
                false,
            ));
            smaller = level;
        }
        for pair in self.bloom.windows(2).rev() {
            steps.push(Step::draw(
                &p.expand,
                p.bind(inputs, &pair[1], source, meter),
                &pair[0],
                true,
            ));
        }
        let bloom = self.bloom.first().unwrap_or(source);
        let composite = p.display_transform.as_ref().unwrap_or(&p.composite);
        let display_hook = if p.display_transform.is_some() {
            UserHook::DisplayTransform
        } else {
            UserHook::None
        };
        steps.push(Step::Draw {
            pipeline: w::RenderPipeline::clone(composite),
            group: p.bind(inputs, source, bloom, meter),
            view: None,
            #[cfg(all(feature = "taa", feature = "motion-vectors"))]
            velocity: None,
            add: false,
            user_hook: display_hook,
        });
        Plan {
            color: inputs.color.clone(),
            depth: inputs.depth.clone(),
            velocity,
            steps,
        }
    }
}

pub struct Plan {
    pub color: w::TextureView,
    pub depth: w::TextureView,
    pub velocity: Option<w::TextureView>,
    pub steps: Vec<Step>,
}
impl Plan {
    pub fn matches(&self, inputs: PostInputs<'_>) -> bool {
        self.reads(inputs) && self.velocity.as_ref() == inputs.velocity
    }
    /// Whether the scene color and depth are the ones it was made for.
    pub fn reads(&self, inputs: PostInputs<'_>) -> bool {
        self.color == *inputs.color && self.depth == *inputs.depth
    }
    pub fn encode(
        &self,
        p: &Pipelines,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        query: Option<(w::QuerySet, u32)>,
    ) {
        let last = self.steps.len().saturating_sub(1);
        for (idx, step) in self.steps.iter().enumerate() {
            let is_first = idx == 0;
            let is_last = idx == last;
            match step {
                Step::Meter { group, output } => {
                    let ts = query
                        .as_ref()
                        .filter(|_| is_first || is_last)
                        .map(|(set, base)| w::ComputePassTimestampWrites {
                            query_set: set,
                            beginning_of_pass_write_index: is_first.then_some(*base),
                            end_of_pass_write_index: is_last.then_some(*base + 1),
                        });
                    let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("auto exposure + sun visibility"),
                        timestamp_writes: ts,
                    });
                    pass.set_pipeline(&p.meter);
                    pass.set_bind_group(0, group, &[]);
                    pass.set_bind_group(1, output, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                Step::Draw {
                    pipeline,
                    group,
                    view,
                    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
                    velocity,
                    add,
                    user_hook,
                } => {
                    let load = if *add {
                        w::LoadOp::Load
                    } else {
                        // SAFETY: Fullscreen triangle overwrites 100% of pixels in every non-additive pass.
                        w::LoadOp::DontCare(unsafe { w::LoadOpDontCare::enabled() })
                    };
                    let attachment = |view| w::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: w::Operations {
                            load,
                            store: w::StoreOp::Store,
                        },
                    };
                    let attachments = [
                        Some(attachment(view.as_ref().unwrap_or(target))),
                        #[cfg(all(feature = "taa", feature = "motion-vectors"))]
                        velocity.as_ref().map(attachment),
                    ];
                    let ts = query
                        .as_ref()
                        .filter(|_| is_first || is_last)
                        .map(|(set, base)| w::RenderPassTimestampWrites {
                            query_set: set,
                            beginning_of_pass_write_index: is_first.then_some(*base),
                            end_of_pass_write_index: is_last.then_some(*base + 1),
                        });
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("post fullscreen"),
                        timestamp_writes: ts,
                        color_attachments: &attachments
                            [..1 + usize::from(attachments.get(1).is_some_and(Option::is_some))],
                        ..Default::default()
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, group, &[]);
                    match user_hook {
                        UserHook::None => {}
                        UserHook::PreTonemap => {
                            if let Some(bg) = &p.custom_user_group {
                                pass.set_bind_group(1, bg, &[]);
                            }
                        }
                        UserHook::DisplayTransform => {
                            if let Some(bg) = &p.display_user_group {
                                pass.set_bind_group(1, bg, &[]);
                            }
                        }
                    }
                    pass.draw(0..3, 0..1);
                }
            }
        }
    }
}

/// Identifies whether a render step accepts a user-supplied `set = 1` bind group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserHook {
    None,
    PreTonemap,
    DisplayTransform,
}

pub enum Step {
    Meter {
        group: w::BindGroup,
        output: w::BindGroup,
    },
    Draw {
        pipeline: w::RenderPipeline,
        group: w::BindGroup,
        view: Option<w::TextureView>,
        #[cfg(all(feature = "taa", feature = "motion-vectors"))]
        velocity: Option<w::TextureView>,
        add: bool,
        user_hook: UserHook,
    },
}
impl Step {
    pub fn draw(
        pipeline: &w::RenderPipeline,
        group: w::BindGroup,
        view: &w::TextureView,
        add: bool,
    ) -> Self {
        Self::Draw {
            pipeline: pipeline.clone(),
            group,
            view: Some(view.clone()),
            #[cfg(all(feature = "taa", feature = "motion-vectors"))]
            velocity: None,
            add,
            user_hook: UserHook::None,
        }
    }
}
