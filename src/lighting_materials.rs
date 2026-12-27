//! Material arrays for lit meshes. The resolve only needs instance data and the
//! rasterized factors; it never resamples textures across visibility boundaries.
use super::{LightingPipeline, LightingSettings, gpu::LitRenderer};
#[cfg(feature = "hdr-transparency")]
use crate::gpu::{StreamInput, lock_scene};
use crate::{
    gpu::{BufferTooLarge, GeometryPool, GpuScene, pbr, wgpu as w},
    scene::Object,
    texture::{MaterialTable, Texture, TextureError},
    view::RenderList,
};
#[cfg(feature = "hdr-transparency")]
use vela_shader::when_done;

/// A mesh whose material has maps would be drawn from the pages of a cluster hierarchy
/// without texture coordinates, every map from one point. A build without the Cargo feature
/// `textured-geometry` does not read them, and a hierarchy made before
/// [`Geometry::with_uvs`](crate::geometry::Geometry::with_uvs) has none. Without
/// [`Mesh::use_clusters`](crate::geometry::Mesh::use_clusters) the whole mesh is drawn, with
/// its maps.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct UntexturedClusters {
    /// One of the objects with this mesh, if any is in view.
    pub object: Option<Object>,
    /// `Mesh::material_id`, or `Mesh::base_map` of a mesh without one.
    pub material: u32,
}
impl std::fmt::Display for UntexturedClusters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fix = if cfg!(feature = "textured-geometry") {
            "build the clusters after `Geometry::with_uvs`"
        } else {
            "enable the Cargo feature `textured-geometry`"
        };
        let material = self.material;
        write!(f, "material {material} has maps, ")?;
        match self.object {
            Some(id) => write!(f, "but the clusters of {id:?} have no texture coordinates")?,
            None => write!(f, "but the clusters of a mesh have no texture coordinates")?,
        }
        write!(f, ": {fix}, or draw it with `use_clusters = false`")
    }
}
impl std::error::Error for UntexturedClusters {}

pub struct LightingMaterials {
    pub table: Option<MaterialTable>,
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

    /// Refuses what would lose its maps, see [`UntexturedClusters`]. Looks only when a mesh
    /// or the table changed, and at each kind of mesh once.
    pub fn check_clusters(&self, view: &RenderList) -> Result<(), UntexturedClusters> {
        let rows = &view.table;
        let Some(table) = &self.table else {
            return Ok(());
        };
        if !view.gpu_clusters || self.stamp == Some(rows.row_stamp()) {
            return Ok(());
        }
        for (index, kind) in rows.kinds.kinds.iter().enumerate() {
            let entry = (kind.key.material_id).map(|id| (id, table.entries.get(id as usize)));
            let material = match entry {
                // What blends is drawn from the whole mesh.
                Some((id, Some(m))) if m.has_maps() && !m.alpha.blends() => id,
                Some(_) => continue,
                None => match kind.key.base_map {
                    Some(layer) if layer < table.base.texture.depth_or_array_layers() => layer,
                    _ => continue,
                },
            };
            let lost = kind.use_clusters
                && kind.levels.iter().any(|level| {
                    level.geometry.uvs().is_some()
                        && level.geometry.dag().is_some_and(|dag| {
                            #[cfg(feature = "textured-geometry")]
                            let kept = dag.clusters.first().is_none_or(|c| c.has_uvs());
                            #[cfg(not(feature = "textured-geometry"))]
                            let kept = dag.clusters.is_empty();
                            !kept
                        })
                });
            if lost {
                let kind_of = |row: &u32| rows.kind[(row & crate::view::lod::ROW_MASK) as usize];
                let shown = (view.rows().iter()).position(|row| kind_of(row) == index as u32);
                let object = shown.and_then(|i| view.objects().get(i).copied());
                return Err(UntexturedClusters { object, material });
            }
        }
        Ok(())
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
        let settings = self.sort_blends(device, queue, &mut gpu.pool, view, settings)?;
        let instances = &gpu.instances.buffer;
        // All-zero material IDs skip vertex UV fetches when no table is installed.
        let uvs = gpu.pool.uvs.as_ref().unwrap_or(&self.records);
        let limit = device.limits().max_storage_buffer_binding_size;
        if uvs.size() > limit {
            return Err(BufferTooLarge {
                required: uvs.size(),
                limit,
            });
        }
        if self
            .bound
            .as_ref()
            .is_none_or(|(a, b)| a != instances || b != uvs)
        {
            self.group = Some(self.bind(renderer, instances, uvs));
            self.bound = Some((instances.clone(), uvs.clone()));
        }
        Ok(settings)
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
        mut settings: LightingSettings,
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
                    .kind_of(row)
                    .key
                    .material_id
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
            if start != self.blended.len() && !pool.admit(device, queue, &batch.geometry, true) {
                self.blended.truncate(start);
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
        self.materials.table = Some(table);
        self.materials.stamp = None;
        self.materials.bound = None;
        self.extractor.invalidate_static_shadows();
        #[cfg(feature = "csm")]
        self.movable_layer_valid.fill(false);
        Ok(self)
    }

    #[cfg(feature = "hdr-transparency")]
    pub fn draw_transparent(&mut self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        self.draw_transparent_into(encoder, Some(target));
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
