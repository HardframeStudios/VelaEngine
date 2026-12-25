//! Baked light on the GPU: its own prepass and resolve pipelines, one screen target and
//! bind group 3. Transparent surfaces have a pipeline of their own, see `gpu_baked_blend.rs`.
//!
//! [`crate::gpu::LitRenderer`] draws with them only in a frame that sees a lit surface, see
//! [`BakedState::active`]. Any other frame uses the pipelines, targets and bindings it always
//! had. Nothing here exists until [`crate::gpu::LitRenderer::baked_light`] is first called.
//!
//! # Records
//! One storage buffer of words tells both passes about the light of a surface:
//! - [`HEADER`] words: whether texels are square roots, [`BakedLightSettings::reflection_dimming`],
//!   [`BakedLightSettings::ambient_occlusion`], unused;
//! - one word for each instance row: where its record starts, zero without baked light;
//! - groups of [`GROUP`] words: number of places | replaced light `<< 8`, four weights, four
//!   layers of the map array, the weights of those with the range of their encoding;
//! - records of [`LEVEL`] words: group, number of whole levels | of those in pages
//!   `<<` [`PAGED_SHIFT`] | [`MAPPED`], texels per metre, the rectangle in the map. Then as
//!   many words for each level, those in pages last: first vertex in the pool, number of
//!   vertices, and five more. By vertex: the start of the plane of each place or
//!   [`NO_LIGHT`]. By map: the start of the light UVs, then offset and scale into the
//!   rectangle of the record. A level in pages has its first group in the pool, its number of
//!   groups and, by vertex, the start of its table; its light UVs lie in the pages;
//! - tables of the levels in pages: for every group of clusters the start of its light in each
//!   place, or [`NO_LIGHT`].
use crate::{
    BakedLightSettings,
    baked_contracts::{BAKED_GROUP, prepass_baked_contract, vis_resolve_baked_contract},
    contracts::prepass_contract,
    gpu::LitRenderer,
    gpu_layouts::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module, mesh_vertex_buffers},
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets, VIS_FORMAT, create_2d},
};
use vela_shader::{LazyPipeline, LazyRender, PipelineSet};
use wgpu as w;

pub const PREPASS_BAKED_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/prepass_baked.wgsl"));
pub const VIS_RESOLVE_BAKED_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/vis_resolve_baked.wgsl"));

/// One word per pixel: RGB9E5 light, a place in a light map, or [`NO_LIGHT`].
pub const BAKED_FORMAT: w::TextureFormat = w::TextureFormat::R32Uint;
/// Words before the table of instance rows.
pub const HEADER: usize = 4;
/// Words of a group.
pub const GROUP: usize = 13;
/// Words of a record before its levels, and of each level.
pub const LEVEL: usize = 7;
/// Where a record counts its levels in pages. Each count has 15 bits.
pub const PAGED_SHIFT: u32 = 15;
/// Bit of a record whose light comes from maps.
pub const MAPPED: u32 = 1 << 31;
/// A pixel, or a plane of a level, without baked light.
pub const NO_LIGHT: u32 = u32::MAX;

/// The buffers and maps of the application, which [`BakedState`] binds.
#[derive(Clone, PartialEq)]
pub struct BakedInputs {
    /// Words described in the [module](self).
    pub records: w::Buffer,
    /// Light UVs and planes of light, one word per vertex.
    pub vertices: w::Buffer,
    /// A `D2Array` view of the light maps. Without one, no record may be [`MAPPED`].
    pub maps: Option<w::TextureView>,
}

pub struct BakedState {
    pub prepass_bgl: w::BindGroupLayout,
    pub resolve_bgl: w::BindGroupLayout,
    pub prepass_pipeline: LazyRender,
    pub prepass_virtual: LazyRender,
    pub resolve_pipeline: LazyRender,
    /// Writes the HDR intermediate, as [`crate::gpu_vis::VisResolveState::filtered_pipeline`].
    pub filtered_pipeline: LazyRender,
    pub sampler: w::Sampler,
    /// Bound while there are no maps.
    pub no_maps: w::TextureView,
    pub inputs: Option<BakedInputs>,
    /// The screen target and the [`ScreenTargets::generation`] it belongs to.
    pub target: Option<(u64, w::TextureView)>,
    /// Group 3 of the prepass and of the resolve.
    pub groups: Option<(w::BindGroup, w::BindGroup)>,
    #[cfg(feature = "hdr-transparency")]
    pub blend: crate::gpu_baked_blend::BakedBlend,
    /// Whether the frame sees a lit surface. Set by [`LitRenderer::set_baked_frame`].
    pub active: bool,
}

impl BakedState {
    pub fn new(renderer: &LitRenderer) -> Self {
        let device = &renderer.device;
        let prepass = prepass_baked_contract();
        let prepass_bgl = prepass.create_bind_group_layout(
            device,
            BAKED_GROUP,
            Some("vela-lighting baked prepass bgl"),
        );
        let resolve_bgl = vis_resolve_baked_contract().create_bind_group_layout(
            device,
            BAKED_GROUP,
            Some("vela-lighting baked resolve bgl"),
        );
        #[cfg(feature = "materials")]
        let mesh_bgl = &renderer.mesh_bgl;
        #[cfg(not(feature = "materials"))]
        let mesh_bgl = &renderer.instances_bgl;
        let view_bgl = prepass_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting prepass bgl"),
        );
        // SAFETY: Build-time Naga-validated GLSL shaders matching the contracts of `baked_contracts`.
        let (prepass_mod, resolve_mod) = unsafe {
            (
                create_trusted_shader_module(
                    device,
                    Some("vela-lighting prepass baked"),
                    PREPASS_BAKED_SHADER,
                ),
                create_trusted_shader_module(
                    device,
                    Some("vela-lighting vis resolve baked"),
                    VIS_RESOLVE_BAKED_SHADER,
                ),
            )
        };
        let layout = |label, groups: [Option<&w::BindGroupLayout>; 4]| {
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &groups,
                immediate_size: 0,
            })
        };
        let prepass = |entry: &'static str, clusters: Option<&w::BindGroupLayout>| {
            let layout = layout(
                "vela-lighting prepass baked pl",
                [
                    Some(&view_bgl),
                    Some(mesh_bgl),
                    clusters,
                    Some(&prepass_bgl),
                ],
            );
            let (module, wraps) = (prepass_mod.clone(), renderer.map_wraps.clone());
            LazyPipeline::new(device, move |device| {
                create_baked_prepass_pipeline(device, &layout, &module, entry, wraps.options())
            })
        };
        let resolve_layout = layout(
            "vela-lighting vis resolve baked pl",
            [
                Some(&renderer.lit_bgl),
                Some(&renderer.instances_bgl),
                Some(&renderer.vis_resolve.bgl),
                Some(&resolve_bgl),
            ],
        );
        let resolve = |format| {
            let (layout, module) = (resolve_layout.clone(), resolve_mod.clone());
            LazyPipeline::slow(device, move |device| {
                crate::gpu_vis::create_resolve_pipeline(device, &layout, &module, format)
            })
        };
        let no_maps = create_2d(
            device,
            "vela-lighting no light maps",
            1,
            1,
            w::TextureFormat::Rgba8Unorm,
            w::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self {
            prepass_pipeline: prepass("prepass_vs", None),
            prepass_virtual: prepass(
                "prepass_vs_virtual",
                Some(&renderer.culler.layouts.virtual_bgl),
            ),
            resolve_pipeline: resolve(renderer.surface_format),
            filtered_pipeline: resolve(HDR_FORMAT),
            sampler: device.create_sampler(&w::SamplerDescriptor {
                label: Some("vela-lighting light maps"),
                mag_filter: w::FilterMode::Linear,
                min_filter: w::FilterMode::Linear,
                mipmap_filter: w::MipmapFilterMode::Linear,
                ..Default::default()
            }),
            prepass_bgl,
            resolve_bgl,
            no_maps,
            inputs: None,
            target: None,
            groups: None,
            #[cfg(feature = "hdr-transparency")]
            blend: crate::gpu_baked_blend::BakedBlend::new(renderer),
            active: false,
        }
    }

    pub fn add_pipelines(&self, set: &mut PipelineSet) {
        set.add(&self.prepass_pipeline)
            .add(&self.prepass_virtual)
            .add(&self.resolve_pipeline)
            .add(&self.filtered_pipeline);
        #[cfg(feature = "hdr-transparency")]
        set.add(&self.blend.pipeline);
    }

    /// Bind `inputs` and the target of `screen`. Nothing is created while both stay the same.
    pub fn bind(&mut self, device: &w::Device, screen: &ScreenTargets, inputs: &BakedInputs) {
        let resized = !matches!(&self.target, Some((made, _)) if *made == screen.generation);
        if !resized && self.groups.is_some() && self.inputs.as_ref() == Some(inputs) {
            return;
        }
        if resized {
            let target = create_2d(
                device,
                "vela-lighting baked light",
                screen.width,
                screen.height,
                BAKED_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            );
            self.target = Some((screen.generation, target.create_view(&Default::default())));
        }
        let Some((_, target)) = &self.target else {
            return;
        };
        let records = w::BindGroupEntry {
            binding: 0,
            resource: inputs.records.as_entire_binding(),
        };
        let prepass = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting baked prepass bg"),
            layout: &self.prepass_bgl,
            entries: &[
                records.clone(),
                w::BindGroupEntry {
                    binding: 1,
                    resource: inputs.vertices.as_entire_binding(),
                },
            ],
        });
        let resolve = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting baked resolve bg"),
            layout: &self.resolve_bgl,
            entries: &[
                records,
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(target),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(
                        inputs.maps.as_ref().unwrap_or(&self.no_maps),
                    ),
                },
                w::BindGroupEntry {
                    binding: 4,
                    resource: w::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.groups = Some((prepass, resolve));
        #[cfg(feature = "hdr-transparency")]
        {
            self.blend.group = None;
        }
        self.inputs = Some(inputs.clone());
    }

    /// The resolve into the HDR intermediate, or straight into the target.
    pub fn resolve_into(&self, intermediate: bool) -> &LazyRender {
        if intermediate {
            &self.filtered_pipeline
        } else {
            &self.resolve_pipeline
        }
    }

    /// Group 3 of the prepass and its third target, in a frame with baked light.
    pub fn prepass(&self) -> Option<(&w::BindGroup, &w::TextureView)> {
        let (group, _) = self.groups.as_ref().filter(|_| self.active)?;
        Some((group, &self.target.as_ref()?.1))
    }

    /// Group 3 of the resolve in a frame with baked light.
    pub fn resolve(&self) -> Option<&w::BindGroup> {
        Some(&self.groups.as_ref().filter(|_| self.active)?.1)
    }
}

/// The first words of the records.
pub fn header(squared: bool, settings: &BakedLightSettings) -> [u32; HEADER] {
    [
        u32::from(squared),
        settings.reflection_dimming.clamp(0., 1.).to_bits(),
        settings.ambient_occlusion.clamp(0., 1.).to_bits(),
        0,
    ]
}

/// The ordinary prepass with one more target. `entry` draws whole meshes or clusters.
pub fn create_baked_prepass_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    entry: &str,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    let buffers = mesh_vertex_buffers();
    let whole = entry == "prepass_vs";
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting prepass baked"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: if whole { &buffers } else { &[] },
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("prepass_fs"),
            compilation_options: options,
            targets: &[
                Some(VIS_FORMAT.into()),
                #[cfg(feature = "materials")]
                Some(crate::gpu_targets::SURFACE_FORMAT.into()),
                Some(BAKED_FORMAT.into()),
            ],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

impl LitRenderer {
    /// What baked light adds to the renderer, made at the first call. Its pipelines join
    /// [`Self::pipelines`] from then on.
    pub fn baked_light(&self) -> &BakedState {
        self.baked.get_or_init(|| BakedState::new(self))
    }

    /// Say before every frame whether it sees a surface with baked light, and what to bind
    /// then. Call it after [`Self::upload_frame`], which sizes the targets.
    pub fn set_baked_frame(&mut self, inputs: Option<&BakedInputs>) {
        if inputs.is_some() {
            self.baked_light();
        }
        let Some(baked) = self.baked.get_mut() else {
            return;
        };
        baked.active = inputs.is_some();
        if let Some(inputs) = inputs {
            baked.bind(&self.device, &self.screen, inputs);
        }
    }
}
