//! Bind standard materials once per pass. Mesh rows select immutable-size
//! table slots; changing a slot never invalidates geometry or instance data.
use super::{
    GeometryPool, GpuScene, Renderer, ScenePipelineSpec, SharedGpuScene, Stream, bind_groups,
    lock_scene, scene_pipeline, scene_pipeline_with, wgpu as w,
};
use crate::{
    shader::{
        FAST_PIPELINE_OPTIONS, WRAP_PIPELINE_OPTIONS, bind_group_layout_from_contract,
        create_checked_shader_module, scene_pbr_contract,
    },
    texture::{MaterialTable, PbrMaterial, Texture, TextureError},
    view::{InstanceTable, RenderList},
};
use glam::Vec3;
use std::ops::Range;
use vela_shader::when_done;
use w::util::DeviceExt;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_pbr.wgsl"));

#[cfg(feature = "pbr-glass")]
pub const GLASS_FAST_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("102", 1.0)],
        zero_initialize_workgroup_memory: false,
    };

#[cfg(feature = "pbr-glass")]
pub const GLASS_WRAP_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("100", 1.0), ("102", 1.0)],
        zero_initialize_workgroup_memory: false,
    };

#[cfg(feature = "instance-uv-phase")]
pub const UV_PHASE_VERTEX_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("101", 1.0)],
        zero_initialize_workgroup_memory: false,
    };

pub struct PbrBindings {
    /// Keep arrays and slot count fixed after construction. Use `set_material`
    /// for record edits so CPU classification and the GPU buffer stay in sync.
    pub table: MaterialTable,
    pub materials: w::Buffer,
    pub ids: w::Buffer,
    pub group: w::BindGroup,
    pub stamp: Option<crate::view::rows::RowStamp>,
    pub blend_count: usize,
    pub coverage_dirty: bool,
    /// Whether the pipelines can mirror maps and hold their edge: see [`Self::set_material`].
    pub wraps: bool,
    pub blend_pipeline: Option<w::RenderPipeline>,
    pub shader: w::ShaderModule,
    pub layout: w::PipelineLayout,
    pub depth_layout: w::PipelineLayout,
    pub blended: Vec<BlendDraw>,
    pub runs: Vec<(super::Draw, DrawBounds)>,
    #[cfg(feature = "instance-uv-phase")]
    pub uv_phases: Option<w::Buffer>,
    #[cfg(feature = "instance-uv-phase")]
    pub has_uv_phases: bool,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_main: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_shadow: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_blend: Option<w::RenderPipeline>,
    #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
    pub forward_ext: Option<super::pbr_hooks::ForwardExtension>,
}

pub type DrawBounds = ([f32; 3], [f32; 3]);

pub struct BlendDraw {
    pub z: f32,
    pub key: usize,
    pub instance: u32,
    pub indices: Option<Range<u32>>,
}

pub fn material_buffer(
    device: &w::Device,
    table: &MaterialTable,
) -> Result<w::Buffer, TextureError> {
    table.validate()?;
    let layers = table.base.texture.depth_or_array_layers();
    let count = table.entries.len() as u64 + 1 + u64::from(layers);
    let limits = device.limits();
    if count
        > limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 32
    {
        return Err(TextureError::InvalidSize);
    }
    // Slot zero = plain mesh. Append legacy base-only slots so a row still
    // needs just one u32 and no special-case branch in either shader.
    let mut packed = Vec::with_capacity(count as usize);
    packed.push(table.pack(PbrMaterial::default()));
    packed.extend(table.entries.iter().map(|&entry| table.pack(entry)));
    packed.extend((0..layers).map(|layer| {
        table.pack(PbrMaterial {
            base_map: Some(layer),
            ..Default::default()
        })
    }));
    let materials = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("vela PBR materials"),
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        contents: bytemuck::cast_slice(&packed),
    });
    Ok(materials)
}

pub fn write_material_ids(
    queue: &w::Queue,
    ids: &w::Buffer,
    table: &MaterialTable,
    rows: &InstanceTable,
) {
    let bytes = rows.len() as u64 * 4;
    if let Some(size) = w::BufferSize::new(bytes) {
        let Some(mut dst) = queue.write_buffer_with(ids, 0, size) else {
            return;
        };
        let count = table.entries.len() as u32;
        let layers = table.base.texture.depth_or_array_layers();
        dst.slice(..)
            .into_chunks::<4>()
            .0
            .write_iter((0..rows.len()).map(|row| {
                let key = rows.kind_of(row).key;
                match rows.material_id_of(row) {
                    Some(i) if i < count => i + 1,
                    Some(_) => 0,
                    None => key
                        .base_map
                        .filter(|&i| i < layers)
                        .map_or(0, |i| count + i + 1),
                }
                .to_ne_bytes()
            }));
    }
}

/// Options for prewarming forward PBR pipelines separately from [`MaterialTable`] allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PbrPipelineOptions {
    /// Compile mirror/clamp wrap-mode shaders (`MaterialTable::wraps`).
    pub wraps: bool,
    /// Pre-compile the blended/glass pipeline eagerly instead of lazily on the first blended draw.
    pub warm_blend: bool,
    /// Pre-compile per-instance UV phase pipelines eagerly (when `instance-uv-phase` is enabled).
    pub warm_uv_phase: bool,
}

/// Pre-compiled forward PBR shader, pipeline layouts, and render pipelines built without
/// allocating renderable texture array slices. Pair with [`Renderer::with_materials_and_pipelines`]
/// or [`Renderer::attach_materials`] for stall-free lazy Massing -> PBR upgrades.
pub struct PbrPipelines {
    pub format: w::TextureFormat,
    pub wraps: bool,
    pub shader: w::ShaderModule,
    pub layout: w::PipelineLayout,
    pub depth_layout: w::PipelineLayout,
    pub main: w::RenderPipeline,
    pub shadow: w::RenderPipeline,
    pub blend: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_main: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_shadow: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_blend: Option<w::RenderPipeline>,
}

impl PbrPipelines {
    /// Prewarm default forward PBR pipelines for `format` without allocating texture arrays.
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Self {
        Self::with_options(device, format, PbrPipelineOptions::default())
    }

    /// Prewarm forward PBR pipelines with explicit wrap/blend/UV-phase options.
    pub fn with_options(
        device: &w::Device,
        format: w::TextureFormat,
        options: PbrPipelineOptions,
    ) -> Self {
        let shader = create_checked_shader_module(device, Some("vela PBR"), SHADER);
        let mut contract = scene_pbr_contract();
        let maps = bind_group_layout_from_contract(device, &contract, 1, Some("vela PBR maps"));
        let make_layout = |contract: &crate::shader::ShaderContract| {
            let frame =
                bind_group_layout_from_contract(device, contract, 0, Some("vela PBR frame"));
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela PBR"),
                bind_group_layouts: &[Some(&frame), Some(&maps)],
                immediate_size: 0,
            })
        };
        let layout = make_layout(&contract);
        // Never bind the shadow attachment as a sampled image in its own pass.
        contract
            .bindings
            .retain(|b| b.group == 0 && matches!(b.binding, 0 | 3));
        let depth_layout = make_layout(&contract);
        let wraps = options.wraps;
        let main = scene_pipeline(
            device,
            &shader,
            Some(format),
            true,
            Some(&layout),
            false,
            PbrBindings::map_options(wraps),
        );
        let shadow = scene_pipeline(
            device,
            &shader,
            None,
            true,
            Some(&depth_layout),
            false,
            PbrBindings::map_options(wraps),
        );
        let blend_state = PbrBindings::blend_spec_for(wraps).0;
        let blend = options.warm_blend.then(|| {
            scene_pipeline_with(
                device,
                &shader,
                ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(&layout),
                    blend: Some(blend_state),
                    vertex_options: FAST_PIPELINE_OPTIONS,
                    fragment_options: PbrBindings::blend_spec_for(wraps).1,
                    depth_compare: w::CompareFunction::Greater,
                    depth_write: None,
                },
            )
        });
        #[cfg(feature = "instance-uv-phase")]
        let (phase_main, phase_shadow, phase_blend) = if options.warm_uv_phase {
            (
                Some(scene_pipeline_with(
                    device,
                    &shader,
                    ScenePipelineSpec {
                        format: Some(format),
                        textured: true,
                        layout: Some(&layout),
                        blend: None,
                        vertex_options: UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: PbrBindings::map_options(wraps),
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )),
                Some(scene_pipeline_with(
                    device,
                    &shader,
                    ScenePipelineSpec {
                        format: None,
                        textured: true,
                        layout: Some(&depth_layout),
                        blend: None,
                        vertex_options: UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: PbrBindings::map_options(wraps),
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )),
                options.warm_blend.then(|| {
                    scene_pipeline_with(
                        device,
                        &shader,
                        ScenePipelineSpec {
                            format: Some(format),
                            textured: true,
                            layout: Some(&layout),
                            blend: Some(blend_state),
                            vertex_options: UV_PHASE_VERTEX_OPTIONS,
                            fragment_options: PbrBindings::blend_spec_for(wraps).1,
                            depth_compare: w::CompareFunction::Greater,
                            depth_write: None,
                        },
                    )
                }),
            )
        } else {
            (None, None, None)
        };
        Self {
            format,
            wraps,
            shader,
            layout,
            depth_layout,
            main,
            shadow,
            blend,
            #[cfg(feature = "instance-uv-phase")]
            phase_main,
            #[cfg(feature = "instance-uv-phase")]
            phase_shadow,
            #[cfg(feature = "instance-uv-phase")]
            phase_blend,
        }
    }
}

impl Renderer {
    /// Standard metallic-roughness forward pass. No bindless features, tangent
    /// stream, dummy textures or changes to the shared instance layout required.
    pub fn with_materials(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        table: MaterialTable,
    ) -> Result<Self, TextureError> {
        Self::with_materials_and_scene(device, format, shadow_size, table, GpuScene::shared(device))
    }

    pub fn with_materials_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        table: MaterialTable,
        scene: SharedGpuScene,
    ) -> Result<Self, TextureError> {
        let pipelines = PbrPipelines::with_options(
            device,
            format,
            PbrPipelineOptions {
                wraps: table.wraps(),
                ..Default::default()
            },
        );
        Self::with_materials_and_pipelines(device, format, shadow_size, table, pipelines, scene)
    }

    /// Construct a forward PBR renderer reusing pre-compiled [`PbrPipelines`] without
    /// recompiling shaders or main/shadow pipelines.
    pub fn with_materials_and_pipelines(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        table: MaterialTable,
        pipelines: PbrPipelines,
        scene: SharedGpuScene,
    ) -> Result<Self, TextureError> {
        let (main, shadow, bindings) =
            PbrBindings::from_pipelines(device, format, table, pipelines)?;
        let mut renderer = Self::from_pipelines(device, format, shadow_size, main, shadow, scene);
        #[cfg(feature = "vertex-colors")]
        {
            renderer.builtin_colors = true;
        }
        renderer.pbr = Some(Box::new(bindings));
        Ok(renderer)
    }

    /// Upgrade an existing plain/massing or textured renderer in place to forward PBR using
    /// pre-compiled [`PbrPipelines`], keeping uploaded geometry, instances, and depth targets live.
    pub fn attach_materials(
        &mut self,
        table: MaterialTable,
        pipelines: PbrPipelines,
    ) -> Result<(), TextureError> {
        let (main, shadow, bindings) =
            PbrBindings::from_pipelines(&self.device, self.surface_format, table, pipelines)?;
        let (group, shadow_group, bound_instances) = {
            let gpu = lock_scene(&self.scene_gpu);
            let (g, sg) = bind_groups(
                &self.device,
                (&main, &shadow),
                (&self.uniform, &gpu.instances.buffer),
                (&self.map, &self.sampler),
            );
            (g, sg, gpu.instances.generation)
        };
        self.main = main;
        self.shadow = shadow;
        self.group = group;
        self.shadow_group = shadow_group;
        self.bound_instances = bound_instances;
        #[cfg(feature = "textures")]
        {
            self.textures = None;
        }
        self.invalidate_shadow_cache();
        #[cfg(feature = "vertex-colors")]
        {
            self.builtin_colors = true;
            // Slot IDs and table contents do not change the PBR shader or layout.
            if self
                .pbr
                .as_ref()
                .is_none_or(|old| old.wraps != bindings.wraps)
            {
                self.vertex_colors = None;
            }
        }
        self.pbr = Some(Box::new(bindings));
        Ok(())
    }

    /// Draw after all depth writers. The same row buffer retains LOD fade tags.
    pub fn draw_blended(&self, pass: &mut w::RenderPass<'_>) {
        let Some(pbr) = self.pbr.as_deref().filter(|p| !p.blended.is_empty()) else {
            return;
        };
        #[cfg(feature = "instance-uv-phase")]
        let has_phases = pbr.has_uv_phases;
        #[cfg(not(feature = "instance-uv-phase"))]
        let has_phases = false;
        #[cfg(feature = "instance-uv-phase")]
        let base_blend = if has_phases {
            pbr.phase_blend.as_ref().or(pbr.blend_pipeline.as_ref())
        } else {
            pbr.blend_pipeline.as_ref()
        };
        #[cfg(not(feature = "instance-uv-phase"))]
        let base_blend = pbr.blend_pipeline.as_ref();
        #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
        let active_blend = pbr
            .forward_ext
            .as_ref()
            .and_then(|ext| ext.active_blend(has_phases))
            .or(base_blend);
        #[cfg(not(any(feature = "forward-hooks", feature = "forward-transmittance")))]
        let active_blend = base_blend;
        let _ = has_phases;
        let (Some(pipeline), Some(rows)) = (active_blend, &self.color.buffer) else {
            return;
        };
        let gpu = lock_scene(&self.scene_gpu);
        if let Some(done) = when_done([gpu.pool.retired.hold()]) {
            pass.on_submitted_work_done(done);
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pbr.bind_pass(pass, &gpu.pool);
        #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
        if let Some(ext) = &pbr.forward_ext {
            pass.set_bind_group(super::pbr_hooks::FORWARD_EXT_GROUP, &ext.group2, &[]);
        }
        pass.set_vertex_buffer(0, gpu.pool.vertices.slice(..));
        pass.set_vertex_buffer(1, rows.slice(..));
        pass.set_index_buffer(gpu.pool.indices.slice(..), w::IndexFormat::Uint32);
        for draw in &pbr.blended {
            let slot = gpu.pool.slot(draw.key);
            let Some(slot) = slot.filter(|slot| slot.index_count != 0) else {
                continue;
            };
            let indices = draw.indices.clone().unwrap_or(0..slot.index_count);
            pass.draw_indexed(
                slot.first_index + indices.start..slot.first_index + indices.end,
                slot.base_vertex as i32,
                draw.instance..draw.instance + 1,
            );
        }
    }
}

impl PbrBindings {
    /// For the fragment stage of the pipelines of a table, see [`MaterialTable::wraps`].
    pub fn map_options(wraps: bool) -> w::PipelineCompilationOptions<'static> {
        if wraps {
            WRAP_PIPELINE_OPTIONS
        } else {
            FAST_PIPELINE_OPTIONS
        }
    }

    pub fn options(&self) -> w::PipelineCompilationOptions<'static> {
        Self::map_options(self.wraps)
    }

    pub fn from_pipelines(
        device: &w::Device,
        format: w::TextureFormat,
        table: MaterialTable,
        pipelines: PbrPipelines,
    ) -> Result<(w::RenderPipeline, w::RenderPipeline, Self), TextureError> {
        let materials = material_buffer(device, &table)?;
        let ids = GeometryPool::storage_buffer(device, "vela material IDs", 1024);
        let need_wraps = table.wraps();
        let compatible = pipelines.format == format && (!need_wraps || pipelines.wraps);
        let wraps = if compatible {
            pipelines.wraps
        } else {
            need_wraps || pipelines.wraps
        };
        let (shader, layout, depth_layout, main, shadow, blend_pipeline) = if compatible {
            (
                pipelines.shader,
                pipelines.layout,
                pipelines.depth_layout,
                pipelines.main,
                pipelines.shadow,
                pipelines.blend,
            )
        } else {
            let main = scene_pipeline(
                device,
                &pipelines.shader,
                Some(format),
                true,
                Some(&pipelines.layout),
                false,
                Self::map_options(wraps),
            );
            let shadow = scene_pipeline(
                device,
                &pipelines.shader,
                None,
                true,
                Some(&pipelines.depth_layout),
                false,
                Self::map_options(wraps),
            );
            (
                pipelines.shader,
                pipelines.layout,
                pipelines.depth_layout,
                main,
                shadow,
                None,
            )
        };
        #[cfg(feature = "instance-uv-phase")]
        let (phase_main, phase_shadow, phase_blend) = if compatible {
            (
                pipelines.phase_main,
                pipelines.phase_shadow,
                pipelines.phase_blend,
            )
        } else {
            (None, None, None)
        };
        let group = Self::bind(device, &main, &table, &materials, &ids);
        let blend_count = table.entries.iter().filter(|m| m.alpha.blends()).count();
        let bindings = Self {
            table,
            materials,
            ids,
            group,
            stamp: None,
            blend_count,
            coverage_dirty: false,
            wraps,
            shader,
            layout,
            depth_layout,
            blend_pipeline,
            blended: Vec::with_capacity(blend_count.min(64)),
            runs: Vec::with_capacity(blend_count.min(64)),
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: None,
            #[cfg(feature = "instance-uv-phase")]
            has_uv_phases: false,
            #[cfg(feature = "instance-uv-phase")]
            phase_main,
            #[cfg(feature = "instance-uv-phase")]
            phase_shadow,
            #[cfg(feature = "instance-uv-phase")]
            phase_blend,
            #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
            forward_ext: None,
        };
        Ok((main, shadow, bindings))
    }

    pub fn blend_spec_for(wraps: bool) -> (w::BlendState, w::PipelineCompilationOptions<'static>) {
        #[cfg(feature = "pbr-glass")]
        {
            (
                w::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                if wraps {
                    GLASS_WRAP_OPTIONS
                } else {
                    GLASS_FAST_OPTIONS
                },
            )
        }
        #[cfg(not(feature = "pbr-glass"))]
        {
            (w::BlendState::ALPHA_BLENDING, Self::map_options(wraps))
        }
    }

    pub fn blend_spec(
        &self,
        format: w::TextureFormat,
    ) -> (w::BlendState, w::PipelineCompilationOptions<'static>) {
        let _ = format;
        Self::blend_spec_for(self.wraps)
    }

    pub fn ensure_blend_pipeline(&mut self, device: &w::Device, format: w::TextureFormat) {
        #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
        if let Some(ext) = &mut self.forward_ext {
            #[cfg(feature = "instance-uv-phase")]
            let has_phases = self.has_uv_phases;
            #[cfg(not(feature = "instance-uv-phase"))]
            let has_phases = false;
            ext.ensure_blend_pipeline(device, format, has_phases);
        }
        let (blend_state, frag_options) = self.blend_spec(format);
        #[cfg(feature = "instance-uv-phase")]
        if self.has_uv_phases {
            self.phase_blend.get_or_insert_with(|| {
                scene_pipeline_with(
                    device,
                    &self.shader,
                    ScenePipelineSpec {
                        format: Some(format),
                        textured: true,
                        layout: Some(&self.layout),
                        blend: Some(blend_state),
                        vertex_options: UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: frag_options,
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )
            });
            return;
        }
        self.blend_pipeline.get_or_insert_with(|| {
            scene_pipeline_with(
                device,
                &self.shader,
                ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(&self.layout),
                    blend: Some(blend_state),
                    vertex_options: FAST_PIPELINE_OPTIONS,
                    fragment_options: frag_options,
                    depth_compare: w::CompareFunction::Greater,
                    depth_write: None,
                },
            )
        });
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn phase_main_pipeline(&self) -> Option<&w::RenderPipeline> {
        self.has_uv_phases
            .then_some(self.phase_main.as_ref())
            .flatten()
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn phase_shadow_pipeline(&self) -> Option<&w::RenderPipeline> {
        self.has_uv_phases
            .then_some(self.phase_shadow.as_ref())
            .flatten()
    }

    pub fn bind(
        device: &w::Device,
        main: &w::RenderPipeline,
        table: &MaterialTable,
        materials: &w::Buffer,
        ids: &w::Buffer,
    ) -> w::BindGroup {
        Self::bind_with_phases(device, main, table, materials, ids, None)
    }

    pub fn bind_with_phases<'a>(
        device: &w::Device,
        main: &w::RenderPipeline,
        table: &'a MaterialTable,
        materials: &w::Buffer,
        ids: &w::Buffer,
        uv_phases: Option<&w::Buffer>,
    ) -> w::BindGroup {
        #[cfg(not(feature = "instance-uv-phase"))]
        let _ = uv_phases;
        // Absent arrays alias the base view; packed IDs prevent sampling it.
        let map = |binding, texture: Option<&'a Texture>| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(&texture.unwrap_or(&table.base).view),
        };
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela PBR maps"),
            layout: &main.get_bind_group_layout(1),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&table.base.view),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&table.base.sampler),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: ids.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: materials.as_entire_binding(),
                },
                map(4, table.normal.as_ref()),
                map(5, table.orm.as_ref()),
                map(6, table.emissive.as_ref()),
                #[cfg(feature = "texture-buckets")]
                map(9, table.buckets[0].as_ref()),
                #[cfg(feature = "texture-buckets")]
                map(10, table.buckets[1].as_ref()),
                #[cfg(feature = "texture-buckets")]
                map(11, table.buckets[2].as_ref()),
                #[cfg(feature = "texture-buckets")]
                map(12, table.buckets[3].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(13, table.buckets_extra[0].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(14, table.buckets_extra[1].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(15, table.buckets_extra[2].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(16, table.buckets_extra[3].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(17, table.buckets_extra[4].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(18, table.buckets_extra[5].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(19, table.buckets_extra[6].as_ref()),
                #[cfg(feature = "texture-buckets-4")]
                map(20, table.buckets_extra[7].as_ref()),
                #[cfg(feature = "instance-uv-phase")]
                w::BindGroupEntry {
                    binding: 21,
                    resource: uv_phases.unwrap_or(ids).as_entire_binding(),
                },
            ],
        })
    }

    pub fn bind_pass(&self, pass: &mut w::RenderPass<'_>, pool: &GeometryPool) {
        if let Some(uvs) = &pool.uvs {
            pass.set_bind_group(1, &self.group, &[]);
            pass.set_vertex_buffer(2, uvs.slice(..));
        }
    }

    /// Replace a shared slot before `prepare`. Only the 32-byte record changes. Returns false
    /// without a change if there is no such slot, or if `entry` does not repeat its maps and
    /// no material of the table the renderer was made with did.
    pub fn set_material(&mut self, queue: &w::Queue, id: u32, entry: PbrMaterial) -> bool {
        if entry.wraps() && !self.wraps {
            return false;
        }
        let Some(slot) = self.table.entries.get_mut(id as usize) else {
            return false;
        };
        self.blend_count -= usize::from(slot.alpha.blends());
        self.blend_count += usize::from(entry.alpha.blends());
        self.coverage_dirty |= slot.alpha != entry.alpha
            || slot.opacity != entry.opacity
            || slot.base_map != entry.base_map
            || slot.wrap != entry.wrap;
        *slot = entry;
        queue.write_buffer(
            &self.materials,
            (u64::from(id) + 1) * 32,
            bytemuck::bytes_of(&self.table.pack(entry)),
        );
        true
    }

    pub fn sync(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        rows: &InstanceTable,
    ) {
        let stamp = rows.row_stamp();
        if self.stamp == Some(stamp) {
            return;
        }
        let bytes = rows.len() as u64 * 4;
        if bytes > self.ids.size() {
            self.ids = GeometryPool::storage_buffer(
                device,
                "vela material IDs",
                bytes.next_power_of_two(),
            );
            self.group = Self::bind(device, main, &self.table, &self.materials, &self.ids);
        }
        write_material_ids(queue, &self.ids, &self.table, rows);
        self.stamp = Some(stamp);
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn sync_with_format(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        surface_format: w::TextureFormat,
        rows: &InstanceTable,
    ) {
        let stamp = rows.row_stamp();
        if self.stamp == Some(stamp) {
            return;
        }
        let mut rebind = false;
        let bytes = rows.len() as u64 * 4;
        if bytes > self.ids.size() {
            self.ids = GeometryPool::storage_buffer(
                device,
                "vela material IDs",
                bytes.next_power_of_two(),
            );
            rebind = true;
        }
        let has_phases = !rows.uv_phases.is_empty();
        if has_phases {
            let phase_bytes = rows.uv_phases.len() as u64 * 4;
            if self
                .uv_phases
                .as_ref()
                .is_none_or(|b| phase_bytes > b.size())
            {
                self.uv_phases = Some(GeometryPool::storage_buffer(
                    device,
                    "vela instance UV phases",
                    phase_bytes.max(4).next_power_of_two(),
                ));
                rebind = true;
            }
            if let Some(buf) = &self.uv_phases {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&rows.uv_phases));
            }
            let wraps = self.wraps;
            self.phase_main.get_or_insert_with(|| {
                scene_pipeline_with(
                    device,
                    &self.shader,
                    ScenePipelineSpec {
                        format: Some(surface_format),
                        textured: true,
                        layout: Some(&self.layout),
                        blend: None,
                        vertex_options: UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: Self::map_options(wraps),
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )
            });
            self.phase_shadow.get_or_insert_with(|| {
                scene_pipeline_with(
                    device,
                    &self.shader,
                    ScenePipelineSpec {
                        format: None,
                        textured: true,
                        layout: Some(&self.depth_layout),
                        blend: None,
                        vertex_options: UV_PHASE_VERTEX_OPTIONS,
                        fragment_options: Self::map_options(wraps),
                        depth_compare: w::CompareFunction::Greater,
                        depth_write: None,
                    },
                )
            });
        }
        #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
        if has_phases && let Some(ext) = &mut self.forward_ext {
            ext.ensure_phase_main(device, surface_format);
        }
        self.has_uv_phases = has_phases;
        if rebind {
            self.group = Self::bind_with_phases(
                device,
                main,
                &self.table,
                &self.materials,
                &self.ids,
                self.uv_phases.as_ref(),
            );
        }
        write_material_ids(queue, &self.ids, &self.table, rows);
        self.stamp = Some(stamp);
    }

    /// Split only mixed batches. CPU-culled cluster runs retain their index
    /// ranges. Opaque-only tables never walk the visible list a second time.
    pub fn partition(&mut self, view: &RenderList, stream: &mut Stream) {
        self.blended.clear();
        if self.blend_count == 0 {
            return;
        }
        let rows = super::StreamInput::from(view).rows;
        let table = &view.table;
        let camera = view.view_matrix();
        let mut blend = |instance: u32, key, indices| {
            let row = (rows[instance as usize] & crate::view::lod::ROW_MASK) as usize;
            let entry = table
                .material_id_of(row)
                .and_then(|i| self.table.entries.get(i as usize));
            if !entry.is_some_and(|m| m.alpha.blends()) {
                return false;
            }
            let center = Vec3::new(table.cx[row], table.cy[row], table.cz[row]);
            self.blended.push(BlendDraw {
                z: camera.transform_point3(center).z,
                key,
                instance,
                indices,
            });
            true
        };
        self.runs.reserve(stream.draws.len());
        self.runs
            .extend(stream.draws.drain(..).zip(stream.draw_bounds.drain(..)));
        for (draw, bounds) in self.runs.drain(..) {
            let mut start = draw.instances.start;
            for i in draw.instances.clone() {
                if blend(i, draw.key, None) {
                    if start < i {
                        stream.draws.push(super::Draw {
                            key: draw.key,
                            instances: start..i,
                        });
                        stream.draw_bounds.push(bounds);
                    }
                    start = i + 1;
                }
            }
            if start < draw.instances.end {
                stream.draws.push(super::Draw {
                    key: draw.key,
                    instances: start..draw.instances.end,
                });
                stream.draw_bounds.push(bounds);
            }
        }
        let mut kept = 0;
        let mut index = 0;
        stream.clusters.retain(|c| {
            let keep = !blend(
                c.instance,
                stream.keys[c.batch as usize],
                Some(c.first_index..c.first_index + c.index_count),
            );
            if keep {
                if !stream.boxes.is_empty() {
                    stream.boxes[kept] = stream.boxes[index];
                }
                kept += 1;
            }
            index += 1;
            keep
        });
        stream.boxes.truncate(kept);
        self.blended
            .sort_unstable_by(|a, b| a.z.total_cmp(&b.z).then(a.instance.cmp(&b.instance)));
    }
}
