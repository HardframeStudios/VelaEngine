//! Bind standard materials once per pass. Mesh rows select immutable-size
//! table slots; changing a slot never invalidates geometry or instance data.
use super::{
    GeometryPool, GpuScene, Renderer, ScenePipelineSpec, SharedGpuScene, Stream, lock_scene,
    scene_pipeline, scene_pipeline_with, wgpu as w,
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
use w::util::DeviceExt;

#[cfg(feature = "pbr-hooks")]
#[path = "gpu_pbr_hooks.rs"]
pub mod hooks;
#[cfg(feature = "pbr-hooks")]
pub use hooks::{
    CompiledForwardPbrHooks, ForwardPbrHookSpec, HOOK_APP_GROUP, compile_forward_pbr_hooks,
};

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

/// Prewarmed forward PBR shader module, layouts, and render pipelines compiled independently of
/// any [`MaterialTable`] texture array allocation (avoids first-frame compilation stalls when
/// switching lazily from Massing to PBR).
#[derive(Clone)]
pub struct PbrPipelines {
    pub format: w::TextureFormat,
    pub wraps: bool,
    pub shader: w::ShaderModule,
    pub layout: w::PipelineLayout,
    pub depth_layout: w::PipelineLayout,
    pub main: w::RenderPipeline,
    pub shadow: w::RenderPipeline,
    pub blend: Option<w::RenderPipeline>,
}

impl PbrPipelines {
    /// Compile forward PBR main and shadow pipelines without allocating texture arrays.
    /// Set `wraps = true` if any future [`MaterialTable`] entry uses mirror or clamp wrapping.
    pub fn new(device: &w::Device, format: w::TextureFormat, wraps: bool) -> Self {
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
        Self {
            format,
            wraps,
            shader,
            layout,
            depth_layout,
            main,
            shadow,
            blend: None,
        }
    }

    /// Also prewarm the blended / glass forward pipeline ahead of transparent draws.
    pub fn with_blend(mut self, device: &w::Device) -> Self {
        let (blend_state, frag_options) = PbrBindings::blend_spec_for(self.wraps);
        self.blend = Some(scene_pipeline_with(
            device,
            &self.shader,
            ScenePipelineSpec {
                format: Some(self.format),
                textured: true,
                layout: Some(&self.layout),
                blend: Some(blend_state),
                vertex_options: FAST_PIPELINE_OPTIONS,
                fragment_options: frag_options,
                depth_compare: None,
                depth_write: None,
            },
        ));
        self
    }
}

pub struct PbrBindings {
    /// Keep arrays and slot count fixed after construction. Use `set_material`
    /// for record edits so CPU classification and the GPU buffer stay in sync.
    pub table: MaterialTable,
    /// Incremented whenever material records change (alpha mode / mask cutoff) for shadow cache invalidation.
    pub shadow_revision: u64,
    pub materials: w::Buffer,
    pub ids: w::Buffer,
    pub group: w::BindGroup,
    pub stamp: Option<(u32, u64, u64, usize)>,
    pub blend_count: usize,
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
    #[cfg(feature = "pbr-hooks")]
    pub app_group: Option<w::BindGroup>,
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
                match rows.row_material_id(row) {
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

    /// Construct a forward PBR renderer by binding `table` to prewarmed [`PbrPipelines`]
    /// without re-compiling shader modules or pipelines (if `table.wraps()` requires mirror/clamp
    /// wraps not compiled into `pipelines`, pipelines are rebuilt with `wraps = true`).
    pub fn with_materials_and_pipelines(
        device: &w::Device,
        shadow_size: u32,
        table: MaterialTable,
        pipelines: &PbrPipelines,
        scene: SharedGpuScene,
    ) -> Result<Self, TextureError> {
        let materials = material_buffer(device, &table)?;
        let ids = GeometryPool::storage_buffer(device, "vela material IDs", 1024);
        let effective = if table.wraps() && !pipelines.wraps {
            let mut rebuilt = PbrPipelines::new(device, pipelines.format, true);
            if pipelines.blend.is_some() {
                rebuilt = rebuilt.with_blend(device);
            }
            std::borrow::Cow::Owned(rebuilt)
        } else {
            std::borrow::Cow::Borrowed(pipelines)
        };
        let group = PbrBindings::bind(device, &effective.main, &table, &materials, &ids);
        let blend_count = table.entries.iter().filter(|m| m.alpha.blends()).count();
        let mut renderer = Self::from_pipelines(
            device,
            effective.format,
            shadow_size,
            effective.main.clone(),
            effective.shadow.clone(),
            scene,
        );
        renderer.pbr = Some(Box::new(PbrBindings {
            table,
            shadow_revision: 0,
            materials,
            ids,
            group,
            stamp: None,
            blend_count,
            wraps: effective.wraps,
            shader: effective.shader.clone(),
            layout: effective.layout.clone(),
            depth_layout: effective.depth_layout.clone(),
            blend_pipeline: effective.blend.clone(),
            blended: Vec::with_capacity(blend_count.min(64)),
            runs: Vec::with_capacity(blend_count.min(64)),
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: None,
            #[cfg(feature = "instance-uv-phase")]
            has_uv_phases: false,
            #[cfg(feature = "instance-uv-phase")]
            phase_main: None,
            #[cfg(feature = "instance-uv-phase")]
            phase_shadow: None,
            #[cfg(feature = "instance-uv-phase")]
            phase_blend: None,
            #[cfg(feature = "pbr-hooks")]
            app_group: None,
        }));
        Ok(renderer)
    }

    pub fn with_materials_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        table: MaterialTable,
        scene: SharedGpuScene,
    ) -> Result<Self, TextureError> {
        let pipelines = PbrPipelines::new(device, format, table.wraps());
        Self::with_materials_and_pipelines(device, shadow_size, table, &pipelines, scene)
    }

    /// Bind an optional application `@group(2)` bind group for [`hooks::ForwardPbrHookSpec`]
    /// pipelines (applied on opaque and blended color passes, never on the shadow depth pass).
    #[cfg(feature = "pbr-hooks")]
    pub fn set_pbr_app_bind_group(&mut self, group: Option<w::BindGroup>) -> &mut Self {
        if let Some(pbr) = self.pbr.as_deref_mut() {
            pbr.app_group = group;
        }
        self
    }

    /// Draw after all depth writers. The same row buffer retains LOD fade tags.
    pub fn draw_blended(&self, pass: &mut w::RenderPass<'_>) {
        let Some(pbr) = self.pbr.as_deref().filter(|p| !p.blended.is_empty()) else {
            return;
        };
        #[cfg(feature = "instance-uv-phase")]
        let active_blend = if pbr.has_uv_phases {
            pbr.phase_blend.as_ref().or(pbr.blend_pipeline.as_ref())
        } else {
            pbr.blend_pipeline.as_ref()
        };
        #[cfg(not(feature = "instance-uv-phase"))]
        let active_blend = pbr.blend_pipeline.as_ref();
        let (Some(pipeline), Some(rows)) = (active_blend, &self.color.buffer) else {
            return;
        };
        let gpu = lock_scene(&self.scene_gpu);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pbr.bind_color_pass(pass, &gpu.pool);
        pass.set_vertex_buffer(0, gpu.pool.vertices.slice(..));
        pass.set_vertex_buffer(1, rows.slice(..));
        pass.set_index_buffer(gpu.pool.indices.slice(..), w::IndexFormat::Uint32);
        for draw in &pbr.blended {
            let Some(slot) = gpu.pool.slot(draw.key) else {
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
                        depth_compare: None,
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
                    depth_compare: None,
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

    pub fn bind_color_pass(&self, pass: &mut w::RenderPass<'_>, pool: &GeometryPool) {
        self.bind_pass(pass, pool);
        #[cfg(feature = "pbr-hooks")]
        if let Some(app) = &self.app_group {
            pass.set_bind_group(HOOK_APP_GROUP, app, &[]);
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
        *slot = entry;
        self.shadow_revision = self.shadow_revision.wrapping_add(1);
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
        let stamp = (
            rows.scene_id,
            rows.mesh_epoch,
            rows.instanced_epoch,
            rows.len(),
        );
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
        let stamp = (
            rows.scene_id,
            rows.mesh_epoch,
            rows.instanced_epoch,
            rows.len(),
        );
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
                        depth_compare: None,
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
                        depth_compare: None,
                        depth_write: None,
                    },
                )
            });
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
                .row_material_id(row)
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
