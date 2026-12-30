//! Baked light on the GPU: its own prepass and resolve pipelines, bind group 3 and one target
//! of the screen, [`ScreenTargets::baked_view`]. Transparent surfaces have a pipeline of their
//! own, see `gpu_baked_blend.rs`.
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
    gpu_coverage::{PrepassKind, PrepassPipelines},
    gpu_layouts::create_trusted_shader_module,
    gpu_targets::{HDR_FORMAT, ScreenTargets, create_2d},
};
use vela_shader::{LazyPipeline, LazyRender, PipelineSet};
use wgpu as w;

pub const PREPASS_BAKED_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/prepass_baked.wgsl"));
pub const VIS_RESOLVE_BAKED_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/vis_resolve_baked.wgsl"));
#[cfg(feature = "area-lights")]
pub const VIS_RESOLVE_BAKED_NO_AREA_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/vis_resolve_baked_no_area.wgsl"));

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
    pub prepass_pipeline: PrepassPipelines,
    pub prepass_virtual: PrepassPipelines,
    pub resolve_pipeline: LazyRender,
    /// Writes the HDR intermediate, as [`crate::gpu_vis::VisResolveState::filtered_pipeline`].
    pub filtered_pipeline: LazyRender,
    /// Baked resolve variant including rectangular area lights, used only when rect lights are active.
    #[cfg(feature = "area-lights")]
    pub area_resolve_pipeline: LazyRender,
    /// Baked HDR intermediate variant including rectangular area lights.
    #[cfg(feature = "area-lights")]
    pub area_filtered_pipeline: LazyRender,
    #[cfg(all(feature = "area-lights", not(target_arch = "wasm32")))]
    pub area_warming: [vela_shader::Warming; 2],
    pub sampler: w::Sampler,
    /// Bound while there are no maps.
    pub no_maps: w::TextureView,
    pub inputs: Option<BakedInputs>,
    /// The [`ScreenTargets::generation`] of the target in `groups`.
    pub screen_generation: u64,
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
        let prepass = |clusters: Option<&w::BindGroupLayout>| {
            let layout = layout(
                "vela-lighting prepass baked pl",
                [
                    Some(&view_bgl),
                    Some(mesh_bgl),
                    clusters,
                    Some(&prepass_bgl),
                ],
            );
            let kind = PrepassKind {
                clusters: clusters.is_some(),
                baked: true,
                cutout: false,
                #[cfg(all(feature = "vertex-colors", not(feature = "materials")))]
                tint: false,
            };
            PrepassPipelines::new(device, &layout, &prepass_mod, &renderer.map_wraps, kind)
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
        #[cfg(feature = "area-lights")]
        let base_resolve_mod = {
            // SAFETY: Build-time Naga-validated GLSL shader matching vis_resolve_baked_no_area_contract().
            unsafe {
                create_trusted_shader_module(
                    device,
                    Some("vela-lighting vis resolve baked no area"),
                    VIS_RESOLVE_BAKED_NO_AREA_SHADER,
                )
            }
        };
        #[cfg(not(feature = "area-lights"))]
        let base_resolve_mod = resolve_mod.clone();
        let resolve = |module: &w::ShaderModule, format| {
            let (layout, module) = (resolve_layout.clone(), module.clone());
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
            prepass_pipeline: prepass(None),
            prepass_virtual: prepass(Some(&renderer.culler.layouts.virtual_bgl)),
            resolve_pipeline: resolve(&base_resolve_mod, renderer.surface_format),
            filtered_pipeline: resolve(&base_resolve_mod, HDR_FORMAT),
            #[cfg(feature = "area-lights")]
            area_resolve_pipeline: resolve(&resolve_mod, renderer.surface_format),
            #[cfg(feature = "area-lights")]
            area_filtered_pipeline: resolve(&resolve_mod, HDR_FORMAT),
            #[cfg(all(feature = "area-lights", not(target_arch = "wasm32")))]
            area_warming: Default::default(),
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
            screen_generation: 0,
            groups: None,
            #[cfg(feature = "hdr-transparency")]
            blend: crate::gpu_baked_blend::BakedBlend::new(renderer),
            active: false,
        }
    }

    pub fn add_pipelines(&self, set: &mut PipelineSet) {
        self.prepass_pipeline.add_to(set);
        self.prepass_virtual.add_to(set);
        set.add(&self.resolve_pipeline).add(&self.filtered_pipeline);
        #[cfg(feature = "area-lights")]
        set.add(&self.area_resolve_pipeline)
            .add(&self.area_filtered_pipeline);
        #[cfg(feature = "hdr-transparency")]
        set.add(&self.blend.pipeline);
    }

    /// Bind `inputs` and the target of `screen`, made at the first call for it. Nothing is
    /// created while both stay the same.
    pub fn bind(&mut self, device: &w::Device, screen: &mut ScreenTargets, inputs: &BakedInputs) {
        let same_inputs = self.groups.is_some() && self.inputs.as_ref() == Some(inputs);
        if same_inputs && self.screen_generation == screen.generation {
            return;
        }
        let (width, height) = (screen.width, screen.height);
        let target = &*screen.baked_view.get_or_insert_with(|| {
            create_2d(
                device,
                "vela-lighting baked light",
                width,
                height,
                BAKED_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default())
        });
        let records = w::BindGroupEntry {
            binding: 0,
            resource: inputs.records.as_entire_binding(),
        };
        let made = self.groups.take().filter(|_| same_inputs);
        let prepass = made.map(|(prepass, _)| prepass).unwrap_or_else(|| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting baked prepass bg"),
                layout: &self.prepass_bgl,
                entries: &[
                    records.clone(),
                    w::BindGroupEntry {
                        binding: 1,
                        resource: inputs.vertices.as_entire_binding(),
                    },
                ],
            })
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
        if !same_inputs {
            #[cfg(feature = "hdr-transparency")]
            {
                self.blend.group = None;
            }
            self.inputs = Some(inputs.clone());
        }
        self.screen_generation = screen.generation;
    }

    /// The resolve into the HDR intermediate, or straight into the target.
    pub fn resolve_into(&self, intermediate: bool) -> &LazyRender {
        if intermediate {
            &self.filtered_pipeline
        } else {
            &self.resolve_pipeline
        }
    }

    /// The resolve pipeline for `intermediate` and whether rectangular area lights are active.
    pub fn resolve_for(&self, intermediate: bool, area_lights: bool) -> &LazyRender {
        #[cfg(feature = "area-lights")]
        if area_lights {
            return if intermediate {
                &self.area_filtered_pipeline
            } else {
                &self.area_resolve_pipeline
            };
        }
        #[cfg(not(feature = "area-lights"))]
        let _ = area_lights;
        self.resolve_into(intermediate)
    }

    /// Select the baked resolve pipeline for a live frame, warming the area variant in the background.
    pub fn resolve_for_draw(&self, intermediate: bool, area_lights: bool) -> &LazyRender {
        #[cfg(feature = "area-lights")]
        {
            let area = if intermediate {
                &self.area_filtered_pipeline
            } else {
                &self.area_resolve_pipeline
            };
            crate::gpu_vis::select_area_pipeline(
                self.resolve_into(intermediate),
                area,
                #[cfg(not(target_arch = "wasm32"))]
                &self.area_warming[usize::from(intermediate)],
                area_lights,
            )
        }
        #[cfg(not(feature = "area-lights"))]
        {
            let _ = area_lights;
            self.resolve_into(intermediate)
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
            baked.bind(&self.device, &mut self.screen, inputs);
        }
    }
}
