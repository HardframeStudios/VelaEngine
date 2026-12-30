//! Material arrays for lit meshes. The resolve only needs instance data and the
//! rasterized factors; it never resamples textures across visibility boundaries.
use super::{LightingPipeline, LightingSettings, gpu::LitRenderer};
#[cfg(feature = "hdr-transparency")]
use crate::gpu::{StreamInput, lock_scene};
pub use crate::view::mapped::{MappedMaterials, UntexturedClusters};
use crate::{
    gpu::{BufferTooLarge, GeometryPool, GpuScene, PoolRefusals, pbr, wgpu as w},
    texture::{MaterialTable, Texture, TextureError},
    view::RenderList,
};
use std::sync::Arc;
#[cfg(feature = "hdr-transparency")]
use vela_shader::when_done;

pub struct LightingMaterials {
    pub table: Option<MaterialTable>,
    /// Which entries of [`Self::table`] read maps.
    pub mapped: Option<Arc<MappedMaterials>>,
    pub records: w::Buffer,
    pub ids: w::Buffer,
    pub group: Option<w::BindGroup>,
    pub bound: Option<(w::Buffer, w::Buffer)>,
    pub stamp: Option<crate::view::rows::RowStamp>,
    /// Some material is not opaque. A program that compiles its pipelines before it has the
    /// table sets this first, see [`LightingPipeline::frame_needs`].
    pub has_cutouts: bool,
    #[cfg(feature = "hdr-transparency")]
    pub has_blend: bool,
    #[cfg(feature = "hdr-transparency")]
    pub blended: Vec<pbr::BlendDraw>,
    #[cfg(feature = "hdr-transparency")]
    pub tonemap: bool,
}

impl LightingMaterials {
    pub fn new(renderer: &LitRenderer) -> Self {
        let device = &renderer.device;
        Self {
            table: None,
            mapped: None,
            records: GeometryPool::storage_buffer(device, "vela scalar material", 32),
            ids: GeometryPool::storage_buffer(device, "vela material ids", 1024),
            group: None,
            bound: None,
            stamp: None,
            has_cutouts: false,
            #[cfg(feature = "hdr-transparency")]
            has_blend: false,
            #[cfg(feature = "hdr-transparency")]
            blended: Vec::with_capacity(16),
            #[cfg(feature = "hdr-transparency")]
            tonemap: false,
        }
    }

    /// Have captures into `list` draw whole what would lose its maps by clusters, see
    /// [`UntexturedClusters`]. The pipeline does it with its own list. Call it with
    /// [`RenderList::fit_device`] for a list that you capture yourself: `prepare` returns an
    /// error for one with such a mesh.
    pub fn fit_clusters(&self, list: &mut RenderList) {
        // Clusters culled on the CPU are drawn from the indices of the whole mesh.
        let mapped = self.mapped.as_ref().filter(|_| list.gpu_clusters);
        list.table.set_mapped(mapped);
    }

    /// Refuses a list without [`Self::fit_clusters`] in which a mesh would lose its maps. Looks
    /// only when a mesh or the table changed.
    pub fn check_clusters(&self, view: &RenderList) -> Result<(), UntexturedClusters> {
        let Some(mapped) = self.mapped.as_ref().filter(|_| view.gpu_clusters) else {
            return Ok(());
        };
        let fitted = view.table.kinds.mapped.as_ref();
        if fitted.is_some_and(|fitted| Arc::ptr_eq(fitted, mapped))
            || self.stamp == Some(view.table.row_stamp())
        {
            return Ok(());
        }
        view.find_untextured(mapped).map_or(Ok(()), Err)
    }

    pub fn bind<'a>(
        &'a self,
        renderer: &'a LitRenderer,
        instances: &w::Buffer,
        uvs: &w::Buffer,
    ) -> w::BindGroup {
        let table = self.table.as_ref();
        let fallback = renderer
            .fallback
            .white_texture
            .create_view(&w::TextureViewDescriptor {
                dimension: Some(w::TextureViewDimension::D2Array),
                ..Default::default()
            });
        let base = table.map_or(&fallback, |t| &t.base.view);
        let sampler = table.map_or(&renderer.linear_sampler, |t| &t.base.sampler);
        let map = |binding, texture: Option<&'a Texture>| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(texture.map_or(base, |t| &t.view)),
        };
        renderer.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela lit mesh"),
            layout: &renderer.mesh_bgl,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: instances.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(sampler),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: self.ids.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: self.records.as_entire_binding(),
                },
                map(4, table.and_then(|t| t.normal.as_ref())),
                map(5, table.and_then(|t| t.orm.as_ref())),
                map(6, table.and_then(|t| t.emissive.as_ref())),
                w::BindGroupEntry {
                    binding: 7,
                    resource: uvs.as_entire_binding(),
                },
                map(8, None),
                #[cfg(feature = "texture-buckets")]
                map(9, table.and_then(|t| t.buckets[0].as_ref())),
                #[cfg(feature = "texture-buckets")]
                map(10, table.and_then(|t| t.buckets[1].as_ref())),
                #[cfg(feature = "texture-buckets")]
                map(11, table.and_then(|t| t.buckets[2].as_ref())),
                #[cfg(feature = "texture-buckets")]
                map(12, table.and_then(|t| t.buckets[3].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(13, table.and_then(|t| t.buckets_extra[0].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(14, table.and_then(|t| t.buckets_extra[1].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(15, table.and_then(|t| t.buckets_extra[2].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(16, table.and_then(|t| t.buckets_extra[3].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(17, table.and_then(|t| t.buckets_extra[4].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(18, table.and_then(|t| t.buckets_extra[5].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(19, table.and_then(|t| t.buckets_extra[6].as_ref())),
                #[cfg(feature = "texture-buckets-4")]
                map(20, table.and_then(|t| t.buckets_extra[7].as_ref())),
            ],
        })
    }

    pub fn prepare(
        &mut self,
        renderer: &LitRenderer,
        queue: &w::Queue,
        gpu: &mut GpuScene,
        view: &RenderList,
        settings: LightingSettings,
    ) -> Result<LightingSettings, BufferTooLarge> {
        self.prepare_inner(renderer, queue, gpu, view, settings, None)
    }

    /// Like [`Self::prepare`], skipping transparent geometries that hit a device buffer limit
    /// and recording them in `refused`.
    pub fn prepare_tolerant(
        &mut self,
        renderer: &LitRenderer,
        queue: &w::Queue,
        gpu: &mut GpuScene,
        view: &RenderList,
        settings: LightingSettings,
        refused: &mut PoolRefusals,
    ) -> Result<LightingSettings, BufferTooLarge> {
        self.prepare_inner(renderer, queue, gpu, view, settings, Some(refused))
    }

    pub fn prepare_inner(
        &mut self,
        renderer: &LitRenderer,
        queue: &w::Queue,
        gpu: &mut GpuScene,
        view: &RenderList,
        settings: LightingSettings,
        refused: Option<&mut PoolRefusals>,
    ) -> Result<LightingSettings, BufferTooLarge> {
        #[cfg(not(feature = "hdr-transparency"))]
        let _ = refused;
        let device = &renderer.device;
        let rows = &view.table;
        let bytes = rows.len() as u64 * 4;
        if bytes > self.ids.size() {
            renderer.retired.retire_after_next(&self.ids);
            self.ids = GeometryPool::storage_buffer(
                device,
                "vela material ids",
                bytes.next_power_of_two(),
            );
            self.bound = None;
        }
        if let Some(table) = &self.table {
            let stamp = rows.row_stamp();
            if self.stamp != Some(stamp) {
                pbr::write_material_ids(queue, &self.ids, table, rows);
                self.stamp = Some(stamp);
            }
            gpu.pool.enable_uvs(device, queue);
        }
        #[cfg(feature = "hdr-transparency")]
        let settings =
            self.sort_blends_inner(device, queue, &mut gpu.pool, view, settings, refused)?;
        let uvs = gpu.pool.uvs.as_ref().unwrap_or(&self.records);
        let limit = device.limits().max_storage_buffer_binding_size;
        if uvs.size() > limit {
            return Err(BufferTooLarge {
                required: uvs.size(),
                limit,
            });
        }
        self.bind_buffers(renderer, gpu);
        Ok(settings)
    }

    /// Bind the buffers that the shared scene has now.
    pub fn bind_buffers(&mut self, renderer: &LitRenderer, gpu: &GpuScene) {
        self.bind_buffers_with(renderer, &gpu.instances.buffer, &gpu.pool);
    }

    /// Bind an explicit instance buffer together with `pool`'s current UV buffer.
    pub fn bind_buffers_with(
        &mut self,
        renderer: &LitRenderer,
        instances: &w::Buffer,
        pool: &GeometryPool,
    ) {
        // All-zero material IDs skip vertex UV fetches when no table is installed.
        let uvs = pool.uvs.as_ref().unwrap_or(&self.records);
        let bound = self.bound.as_ref();
        if bound.is_none_or(|(a, b)| a != instances || b != uvs) {
            self.group = Some(self.bind(renderer, instances, uvs));
            self.bound = Some((instances.clone(), uvs.clone()));
        }
    }

    /// Keep transparent surfaces out of Hi-Z and shadow depth. Use the original
    /// indexed mesh even when opaque instances of this batch stream DAG pages:
    /// the compacted triangle stream is unordered and cannot be alpha blended.
    #[cfg(feature = "hdr-transparency")]
    pub fn sort_blends(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        view: &RenderList,
        settings: LightingSettings,
    ) -> Result<LightingSettings, BufferTooLarge> {
        self.sort_blends_inner(device, queue, pool, view, settings, None)
    }

    #[cfg(feature = "hdr-transparency")]
    pub fn sort_blends_inner(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut GeometryPool,
        view: &RenderList,
        mut settings: LightingSettings,
        mut refused: Option<&mut PoolRefusals>,
    ) -> Result<LightingSettings, BufferTooLarge> {
        self.blended.clear();
        self.tonemap = false;
        let Some(table) = self.table.as_ref().filter(|_| {
            self.has_blend
                && settings.hdr.enabled
                && settings.stage_enabled(super::STAGE_HDR)
                && settings.debug_view == super::DebugView::Lit
        }) else {
            return Ok(settings);
        };
        let input = StreamInput::from(view);
        let camera = view.view_matrix();
        let rows = &view.table;
        for batch in input.batches {
            let start = self.blended.len();
            for instance in batch.instances.clone() {
                let row = (input.rows[instance as usize] & crate::view::lod::ROW_MASK) as usize;
                let entry = rows
                    .material_id_of(row)
                    .and_then(|i| table.entries.get(i as usize));
                if entry.is_some_and(|m| m.alpha.blends()) {
                    let center = glam::Vec3::new(rows.cx[row], rows.cy[row], rows.cz[row]);
                    self.blended.push(pbr::BlendDraw {
                        z: camera.transform_point3(center).z,
                        key: batch.geometry.key(),
                        instance,
                        indices: None,
                    });
                }
            }
            if start != self.blended.len() {
                let ok = if let Some(refused) = refused.as_deref_mut() {
                    refused.ensure_base(device, queue, pool, &batch.geometry)
                } else {
                    pool.ensure_base(device, queue, &batch.geometry)?;
                    true
                };
                if !ok {
                    self.blended.truncate(start);
                }
            }
        }
        if !self.blended.is_empty() {
            self.blended
                .sort_unstable_by(|a, b| a.z.total_cmp(&b.z).then(a.instance.cmp(&b.instance)));
            self.tonemap = !settings.hdr.linear_output;
            settings.hdr.linear_output = true;
        }
        Ok(settings)
    }
}

impl LightingPipeline {
    /// Install or replace a validated array table before extraction. Masked
    /// coverage also participates in CSM. Without `hdr-transparency`, Blend
    /// and Glass fall back to a 50% cutout. Reinstall after edits to refresh shadows.
    pub fn set_materials(&mut self, table: MaterialTable) -> Result<&mut Self, TextureError> {
        #[cfg(not(feature = "hdr-transparency"))]
        let table = {
            use crate::texture::AlphaMode;
            let mut table = table;
            for mat in &mut table.entries {
                if mat.alpha.blends() {
                    mat.alpha = AlphaMode::Mask(0.5);
                }
            }
            table
        };
        let records = pbr::material_buffer(&self.renderer.device, &table)?;
        let old = std::mem::replace(&mut self.materials.records, records);
        self.renderer.retired.retire_after_next(&old);
        #[cfg(feature = "hdr-transparency")]
        {
            self.materials.has_blend = table.entries.iter().any(|m| m.alpha.blends());
        }
        self.materials.has_cutouts =
            (table.entries.iter()).any(|m| m.alpha != crate::texture::AlphaMode::Opaque);
        self.renderer.set_map_wraps(table.wraps());
        self.materials.mapped = Some(Arc::new(MappedMaterials::new(&table)));
        self.materials.table = Some(table);
        self.materials.stamp = None;
        self.materials.bound = None;
        #[cfg(all(feature = "hdr-transparency", feature = "post"))]
        self.prepare_transparency();
        self.extractor.invalidate_static_shadows();
        #[cfg(feature = "csm")]
        self.movable_layer_valid.fill(false);
        Ok(self)
    }

    /// Builds what the post chain draws the first transparent surface with, so that its frame
    /// does not wait for the driver. In a browser [`Self::frame_pipelines`] has it.
    #[cfg(all(feature = "hdr-transparency", feature = "post"))]
    pub fn prepare_transparency(&self) {
        if let Some(post) = self.post.as_ref().filter(|_| self.materials.has_blend) {
            post.transparency_pipelines().ahead();
        }
    }

    #[cfg(feature = "hdr-transparency")]
    pub fn draw_transparent(&mut self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        self.draw_transparent_into(encoder, Some(target));
        self.prepared.instances = None;
    }

    #[cfg(feature = "hdr-transparency")]
    pub fn draw_transparent_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
    ) {
        if self.materials.blended.is_empty() {
            return;
        }
        if self.materials.group.is_none() || self.color.buffer.is_none() {
            return;
        }
        #[cfg(feature = "ssr")]
        {
            let copy_hdr = self.settings.stage_enabled(vela_lighting::STAGE_SSR)
                && self.settings.ssr.strength > 0.;
            let _ = self.renderer.prepare_blend_ssr(encoder, copy_hdr);
        }
        let lit = self.renderer.prepare_blend().clone();
        #[cfg(feature = "post")]
        let masks = match &mut self.post {
            // Only in a frame that the chain gets.
            Some(post) if self.post_camera.is_some() && post.reads_transparency() => {
                post.transparent = true;
                true
            }
            _ => false,
        };
        #[cfg(not(feature = "post"))]
        let masks = false;
        let (Some(group), Some(rows)) = (&self.materials.group, &self.color.buffer) else {
            return;
        };
        {
            let gpu = lock_scene(&self.scene_gpu);
            if let Some(done) = when_done(self.holds(&gpu.pool)) {
                encoder.on_submitted_work_done(done);
            }
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela linear HDR transparency"),
                timestamp_writes: self
                    .renderer
                    .timers
                    .as_mut()
                    .and_then(|t| t.render_writes(super::gpu_timers::SLOT_LIGHTING)),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &self.renderer.screen.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: &self.renderer.screen.depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            #[cfg(feature = "baked-light")]
            let baked = self.renderer.baked.get().and_then(|b| b.blend());
            #[cfg(not(feature = "baked-light"))]
            let baked: Option<(&crate::shader::gpu_bridge::LazyRender, &w::BindGroup)> = None;
            pass.set_blend_constant(w::Color {
                a: f64::from(u8::from(masks)),
                ..w::Color::TRANSPARENT
            });
            pass.set_bind_group(0, &lit, &[]);
            // Setting a pipeline builds it: never the one that this frame does not draw with.
            if let Some((pipeline, light)) = baked {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(3, light, &[]);
            } else {
                pass.set_pipeline(&self.renderer.blend_pipeline);
            }
            pass.set_bind_group(1, group, &[]);
            #[cfg(feature = "ssr")]
            if let Some(ssr_bg) = &self.renderer.blend_ssr_bg {
                pass.set_bind_group(2, ssr_bg, &[]);
            }
            pass.set_vertex_buffer(0, gpu.pool.vertices.slice(..));
            pass.set_vertex_buffer(1, rows.slice(..));
            pass.set_index_buffer(gpu.pool.indices.slice(..), w::IndexFormat::Uint32);
            for draw in &self.materials.blended {
                if let Some(slot) = gpu.pool.slot(draw.key) {
                    pass.draw_indexed(
                        slot.first_index..slot.first_index + slot.index_count,
                        slot.base_vertex as i32,
                        draw.instance..draw.instance + 1,
                    );
                }
            }
        }
        #[cfg(feature = "transmission")]
        if self.optics.active {
            return;
        }
        if self.materials.tonemap
            && let Some(target) = target
        {
            self.renderer.encode_tonemap(encoder, target);
        }
        if let Some(timers) = &mut self.renderer.timers {
            timers.finish(encoder);
        }
    }
}
