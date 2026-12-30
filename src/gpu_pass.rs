//! Render-pass helpers, forward pipeline builders, and optional shadow-map caching.

use super::{DEPTH_FORMAT, ROW_ATTRIBUTES, VERTEX_ATTRIBUTES, wgpu as w};
use crate::{
    geometry::Vertex,
    scene::Scene,
    shader::{FAST_PIPELINE_OPTIONS, bind_group_layout_from_contract, scene_contract},
    view::{Camera, InstanceTable, RenderList},
};
use glam::{Affine3A, Mat4, Vec3, Vec4};

/// Computed orthographic shadow frustum for [`build_auto_shadow_view`] and [`ShadowCache`].
#[derive(Clone, Copy, Debug)]
pub struct AutoShadowFrustum {
    pub light_world: Affine3A,
    pub projection: Mat4,
    pub view_projection: Mat4,
    pub near: f32,
    pub far: f32,
    pub texel_per_w: f32,
}

/// Opt-in directional shadow-map cache for [`super::Renderer::render`] and
/// [`super::Renderer::render_with_opaque_hook`].
///
/// Reuses the existing shadow map on camera-only flythroughs when neither scene casters,
/// explicit `caster_revision`, nor the light view-projection have changed — skipping
/// caster extraction, upload, cluster resolution, and `draw_shadows`.
#[derive(Clone, Copy, Debug)]
pub struct ShadowCache {
    /// Increment whenever custom shadow casters change without bumping scene epochs
    /// (for example moving doors, procedural cuts, or external caster edits).
    pub caster_revision: u64,
    /// Optional fixed light view-projection matrix. When `None`, the texel-snapped
    /// automatic frustum is compared against the cached frame.
    pub fixed_light_vp: Option<Mat4>,
    pub valid: bool,
    pub scene_id: u32,
    pub caster_version: u64,
    pub mesh_epoch: u64,
    pub instanced_epoch: u64,
    pub shadow_size: u32,
    pub cached_revision: u64,
    pub light_vp: Mat4,
    pub texel_per_w: f32,
    pub hits: u64,
    pub misses: u64,
}

impl Default for ShadowCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowCache {
    pub fn new() -> Self {
        Self {
            caster_revision: 0,
            fixed_light_vp: None,
            valid: false,
            scene_id: 0,
            caster_version: 0,
            mesh_epoch: 0,
            instanced_epoch: 0,
            shadow_size: 0,
            cached_revision: 0,
            light_vp: Mat4::IDENTITY,
            texel_per_w: 0.0,
            hits: 0,
            misses: 0,
        }
    }

    /// Use the same orthographic world-to-clip matrix for culling, drawing and sampling.
    pub fn with_fixed_light_vp(mut self, light_vp: Mat4) -> Self {
        self.fixed_light_vp = Some(light_vp);
        self
    }

    /// Force the next frame to re-extract and re-render the shadow map.
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Advance `caster_revision`, invalidating any cached shadow map.
    pub fn bump_revision(&mut self) -> u64 {
        self.caster_revision = self.caster_revision.wrapping_add(1);
        self.valid = false;
        self.caster_revision
    }

    /// True if the cached shadow map matches the current scene casters and light frustum.
    pub fn matches(&self, list: &RenderList, shadow_size: u32, light_vp: Mat4) -> bool {
        if !self.valid {
            return false;
        }
        let table = &list.table;
        if self.scene_id != list.scene_id
            || self.caster_version != table.caster_version
            || self.mesh_epoch != list.mesh_epoch
            || self.instanced_epoch != list.instanced_epoch
            || self.shadow_size != shadow_size
            || self.cached_revision != self.caster_revision
        {
            return false;
        }
        let a = self.light_vp.to_cols_array();
        let b = light_vp.to_cols_array();
        a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= 1e-5)
    }

    /// Record a freshly rendered shadow map state.
    pub fn record(
        &mut self,
        list: &RenderList,
        shadow_size: u32,
        light_vp: Mat4,
        texel_per_w: f32,
    ) {
        let table = &list.table;
        self.valid = true;
        self.scene_id = list.scene_id;
        self.caster_version = table.caster_version;
        self.mesh_epoch = list.mesh_epoch;
        self.instanced_epoch = list.instanced_epoch;
        self.shadow_size = shadow_size;
        self.cached_revision = self.caster_revision;
        self.light_vp = light_vp;
        self.texel_per_w = texel_per_w;
        self.misses += 1;
    }
}

/// Scale the depth bias for a perspective light, including a fixed light VP.
/// In clip space z = a + b*w. A rigid view preserves the ratio of the two
/// spatial rows, so subtract b*w at the origin to recover a after translation.
pub fn shadow_bias_scale(projection: Mat4, texel_per_w: f32) -> f32 {
    let w = projection.row(3).truncate();
    let norm = w.length_squared();
    if norm == 0.0 {
        return 1.0;
    }
    let b = projection.row(2).truncate().dot(w) / norm;
    let a = projection.w_axis.z - b * projection.w_axis.w;
    a * texel_per_w / crate::view::SHADOW_BIAS
}

impl AutoShadowFrustum {
    pub fn fixed(vp: Mat4, shadow_size: u32) -> Self {
        // The view is already included. Rotation preserves the projection row lengths.
        let scale = vp
            .row(0)
            .truncate()
            .length()
            .min(vp.row(1).truncate().length());
        Self {
            light_world: Affine3A::IDENTITY,
            projection: vp,
            view_projection: vp,
            near: 0.0,
            far: 1.0,
            texel_per_w: 2.0 / (scale.max(1e-6) * shadow_size.max(1) as f32),
        }
    }
}

/// World bounds of shadow casters and receivers in one pass.
/// Without a mix of kinds there is no need to look up each row's kind.
#[inline]
pub fn shadow_bounds<const MIXED: bool>(table: &InstanceTable) -> [(Vec3, Vec3); 2] {
    let mut lo = [[Vec4::splat(f32::INFINITY); 3]; 2];
    let mut hi = [[Vec4::splat(f32::NEG_INFINITY); 3]; 2];
    // One sign per lane. Zero excludes unwritten rows and objects on no layer.
    let classify = |kind: u32| {
        let kind = &table.kinds.kinds[kind as usize];
        if kind.casts_shadow() {
            1.
        } else if kind.layers != 0 {
            -1.
        } else {
            0.
        }
    };
    // Keep the common kinds in one KiB. Four scattered MeshKind lookups
    // per packet dominate the bounds calculation on interleaved meshes.
    let mut flags = [0.; 256];
    if MIXED && table.kinds.kinds.len() <= flags.len() {
        for (i, flag) in flags.iter_mut().enumerate().take(table.kinds.kinds.len()) {
            *flag = classify(i as u32);
        }
    }
    let n = table.len();
    let end = n - n % 4;
    for i in (0..end).step_by(4) {
        let load = |column: &[f32]| Vec4::from_slice(&column[i..]);
        let mut centers = [load(&table.cx), load(&table.cy), load(&table.cz)];
        let halves = [load(&table.hx), load(&table.hy), load(&table.hz)];
        let finite = centers[0].abs().cmplt(Vec4::splat(f32::INFINITY));
        if !finite.all() {
            centers = centers.map(|v| Vec4::select(finite, v, Vec4::ZERO));
        }
        let classes = if MIXED {
            let ids = table.kind.as_chunks::<4>().0[i / 4];
            if table.kinds.kinds.len() <= flags.len() {
                Vec4::from_array(ids.map(|id| flags[id as u8 as usize]))
            } else {
                Vec4::from_array(ids.map(classify))
            }
        } else {
            Vec4::ONE
        };
        let masks = [
            finite & classes.cmpgt(Vec4::ZERO),
            finite & classes.cmplt(Vec4::ZERO),
        ];
        for (index, mask) in masks.into_iter().enumerate() {
            if !mask.any() {
                continue;
            }
            for axis in 0..3 {
                let (low, high) = (&mut lo[index][axis], &mut hi[index][axis]);
                let c = centers[axis];
                // An excluded lane contributes (+infinity, -infinity).
                let h = Vec4::select(mask, halves[axis], Vec4::splat(f32::NEG_INFINITY));
                *low = low.min(c - h);
                *high = high.max(c + h);
            }
        }
    }
    let mut bounds = std::array::from_fn(|i| {
        (
            Vec3::from_array(lo[i].map(Vec4::min_element)),
            Vec3::from_array(hi[i].map(Vec4::max_element)),
        )
    });
    for i in end..n {
        let b = table.bounds(i);
        let class = if MIXED { classify(table.kind[i]) } else { 1. };
        if b.center.x.is_finite() && class != 0. {
            let (low, high) = &mut bounds[usize::from(class < 0.)];
            *low = low.min(b.center - b.half_size);
            *high = high.max(b.center + b.half_size);
        }
    }
    bounds
}

/// Farthest possible shadow receiver inside the column below the map.
pub fn shadow_reach(
    (lo, hi): (Vec3, Vec3),
    center: Vec3,
    radius: f32,
    [right, up, dir]: [Vec3; 3],
) -> Option<f32> {
    // Points under the shadow map are `center - t * dir` give or take `side`. Every axis
    // bounds `t` as it does for a ray against a box.
    let side = radius * (right.abs() + up.abs());
    let (mut first, mut last) = (0.0_f32, f32::INFINITY);
    for axis in 0..3 {
        let (near, far) = (
            center[axis] - side[axis] - hi[axis],
            center[axis] + side[axis] - lo[axis],
        );
        if dir[axis].abs() < 1e-6 {
            if near > 0.0 || far < 0.0 {
                return None;
            }
            continue;
        }
        let (a, b) = (near / dir[axis], far / dir[axis]);
        first = first.max(a.min(b));
        last = last.min(a.max(b));
    }
    (first <= last && last.is_finite()).then_some(last)
}

/// Compute a texel-snapped orthographic shadow frustum around `main_list.table`
/// without extracting casters.
pub fn compute_auto_shadow_frustum(
    main_list: &RenderList,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
) -> Option<AutoShadowFrustum> {
    let table = &main_list.table;
    // The first kind is blank. Avoid a per-row kind lookup in all-caster scenes.
    let mixed = table
        .kinds
        .kinds
        .iter()
        .skip(1)
        .any(|k| k.rows > 0 && !k.casts_shadow());
    let [(min_pt, max_pt), receivers] = if mixed {
        shadow_bounds::<true>(table)
    } else {
        shadow_bounds::<false>(table)
    };
    if !min_pt.is_finite() || !max_pt.is_finite() {
        return None;
    }
    let center = 0.5 * (min_pt + max_pt);
    let radius = if shadow_extent > 0.0 {
        shadow_extent.max(0.25)
    } else {
        ((0.5 * (max_pt - min_pt)).length() * 1.05).max(0.5)
    };
    let dir = dir.normalize_or(Vec3::Y);
    let up_ref = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let right = up_ref.cross(dir).normalize();
    let up = dir.cross(right);
    let texel = (2.0 * radius) / (shadow_size.max(1) as f32);
    let snapped_center = right * ((center.dot(right) / texel).round() * texel)
        + up * ((center.dot(up) / texel).round() * texel)
        + dir * center.dot(dir);
    let near = 0.1_f32;
    let above = radius * 2.0 + 1.0;
    // A receiver may extend the map down the sun axis, never sideways.
    let mut below = above;
    if receivers.0.is_finite()
        && let Some(reach) = shadow_reach(receivers, snapped_center, radius, [right, up, dir])
    {
        below = below.max(reach + 0.1 * radius);
    }
    let far = above + below;
    let eye = snapped_center + dir * above;
    let light_world = Affine3A::from_cols(right.into(), up.into(), dir.into(), eye.into());
    let projection = Camera::orthographic(radius * 2.0, near, far)
        .projection_matrix(1.0)
        .ok()?;
    let view_projection = projection * Mat4::from(light_world.inverse());
    let scale = projection
        .x_axis
        .x
        .abs()
        .min(projection.y_axis.y.abs())
        .max(1e-6);
    let texel_per_w = 2.0 / (scale * shadow_size.max(1) as f32);
    Some(AutoShadowFrustum {
        light_world,
        projection,
        view_projection,
        near,
        far,
        texel_per_w,
    })
}

/// Fit a texel-snapped orthographic shadow frustum around `main_list.table` and extract casters.
pub fn build_auto_shadow_view(
    shadow_list: &mut RenderList,
    scene: &Scene,
    main_list: &RenderList,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
) -> bool {
    let Some(frustum) = compute_auto_shadow_frustum(main_list, dir, shadow_extent, shadow_size)
    else {
        return false;
    };
    shadow_list
        .extract_casters_from_table(
            scene,
            &main_list.table,
            frustum.light_world,
            frustum.projection,
            (frustum.near, frustum.far),
        )
        .is_ok()
        && (!shadow_list.rows().is_empty() || !shadow_list.instances().is_empty())
}

/// Create a reverse-Z `Depth32Float` attachment usable as both depth target and sampled texture.
pub fn depth_texture(device: &w::Device, width: u32, height: u32) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some("vela depth"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub fn depth_attachment(view: &w::TextureView) -> w::RenderPassDepthStencilAttachment<'_> {
    w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations {
            load: w::LoadOp::Clear(0.),
            store: w::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

/// Convenience for a standalone frame. The returned pass is still yours to extend.
pub fn begin_pass<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
) -> w::RenderPass<'a> {
    begin_pass_timed(encoder, target, depth, clear, None)
}

/// Like `begin_pass`, with native pass-boundary timestamps.
pub fn begin_pass_timed<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Store,
    )
}

/// TBDR-friendly pass that discards transient depth after rendering (avoids DRAM writeback).
pub fn begin_pass_fast<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Discard,
    )
}

pub fn begin_pass_opts<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
    depth_store: w::StoreOp,
) -> w::RenderPass<'a> {
    let color = w::Color {
        r: clear.x as f64,
        g: clear.y as f64,
        b: clear.z as f64,
        a: 1.,
    };
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela color"),
        timestamp_writes,
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(color),
                store: w::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Clear(0.),
                store: depth_store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

/// Continue rendering into an already populated color and depth target (e.g. inside
/// [`super::Renderer::render_with_opaque_hook`] or for blended receivers after `draw_opaque`).
///
/// Set `depth_read_only = true` when pipelines disable depth writes (such as blended overlays
/// or `CompareFunction::Equal` passes); this lets WebGPU keep depth read-only.
pub fn begin_load_pass<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    depth_read_only: bool,
) -> w::RenderPass<'a> {
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela color load"),
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: (!depth_read_only).then_some(w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

/// Explicit Group 0 bind-group layout matching `Renderer::group` (`Frame` uniform, shadow map,
/// shadow comparison sampler, and persistent `Instance` storage buffer). Use this when building
/// custom `ScenePipelineSpec` pipelines that reuse `&renderer.group` inside
/// [`super::Renderer::render_with_opaque_hook`].
pub fn scene_frame_layout(device: &w::Device) -> w::BindGroupLayout {
    bind_group_layout_from_contract(device, &scene_contract(), 0, Some("vela scene frame"))
}

/// Explicit Group 0 pipeline layout compatible with `&renderer.group` for standalone scene passes.
pub fn scene_pipeline_layout(device: &w::Device) -> w::PipelineLayout {
    let frame = scene_frame_layout(device);
    device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela scene"),
        bind_group_layouts: &[Some(&frame)],
        immediate_size: 0,
    })
}

/// Explicit Group 0 depth-only pipeline layout compatible with `&renderer.shadow_group`.
pub fn scene_depth_pipeline_layout(device: &w::Device) -> w::PipelineLayout {
    let mut contract = scene_contract();
    contract
        .bindings
        .retain(|b| b.group == 0 && matches!(b.binding, 0 | 3));
    let frame = bind_group_layout_from_contract(device, &contract, 0, Some("vela depth frame"));
    device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela depth"),
        bind_group_layouts: &[Some(&frame)],
        immediate_size: 0,
    })
}

/// The opaque pipeline for a color format, or the depth-only shadow pipeline for `None`.
pub fn pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
) -> w::RenderPipeline {
    pipeline_with_uv(device, shader, format, false)
}

pub fn pipeline_with_uv(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
    textured: bool,
) -> w::RenderPipeline {
    scene_pipeline(
        device,
        shader,
        format,
        textured,
        None,
        false,
        FAST_PIPELINE_OPTIONS,
    )
}

/// Parameters for [`scene_pipeline_with`], supporting optional vertex/fragment override
/// constants, custom blend states, and configurable depth comparison / write control
/// (for example `CompareFunction::Equal` with `depth_write: Some(false)` for blended receivers).
pub struct ScenePipelineSpec<'a> {
    pub format: Option<w::TextureFormat>,
    pub textured: bool,
    pub layout: Option<&'a w::PipelineLayout>,
    pub blend: Option<w::BlendState>,
    pub vertex_options: w::PipelineCompilationOptions<'static>,
    pub fragment_options: w::PipelineCompilationOptions<'static>,
    /// Reverse-Z depth comparison function (`Greater` by default; use `Equal` for re-shade / receiver passes).
    pub depth_compare: w::CompareFunction,
    /// Explicit depth write override (`None` writes depth iff `blend.is_none()`).
    pub depth_write: Option<bool>,
}

impl<'a> ScenePipelineSpec<'a> {
    pub fn opaque(format: Option<w::TextureFormat>, textured: bool) -> Self {
        Self {
            format,
            textured,
            layout: None,
            blend: None,
            vertex_options: FAST_PIPELINE_OPTIONS,
            fragment_options: FAST_PIPELINE_OPTIONS,
            depth_compare: w::CompareFunction::Greater,
            depth_write: None,
        }
    }

    pub fn blended(format: w::TextureFormat, textured: bool, blend: w::BlendState) -> Self {
        Self {
            format: Some(format),
            textured,
            layout: None,
            blend: Some(blend),
            vertex_options: FAST_PIPELINE_OPTIONS,
            fragment_options: FAST_PIPELINE_OPTIONS,
            depth_compare: w::CompareFunction::Greater,
            depth_write: Some(false),
        }
    }

    pub fn with_layout(mut self, layout: &'a w::PipelineLayout) -> Self {
        self.layout = Some(layout);
        self
    }

    pub fn with_depth_compare(mut self, compare: w::CompareFunction) -> Self {
        self.depth_compare = compare;
        self
    }

    pub fn with_depth_write(mut self, write: bool) -> Self {
        self.depth_write = Some(write);
        self
    }
}

/// Build a forward scene or shadow pipeline from a typed [`ScenePipelineSpec`].
pub fn scene_pipeline_with(
    device: &w::Device,
    shader: &w::ShaderModule,
    spec: ScenePipelineSpec<'_>,
) -> w::RenderPipeline {
    scene_pipeline_streams::<false>(device, shader, spec)
}

pub fn scene_pipeline_streams<const COLORS: bool>(
    device: &w::Device,
    shader: &w::ShaderModule,
    spec: ScenePipelineSpec<'_>,
) -> w::RenderPipeline {
    let is_blend = spec.blend.is_some();
    let color = w::VertexBufferLayout {
        array_stride: 4,
        step_mode: w::VertexStepMode::Vertex,
        attributes: &w::vertex_attr_array![4 => Unorm8x4],
    };
    let depth_write_enabled = spec.depth_write.unwrap_or(!is_blend);
    let targets = [spec.format.map(|format| w::ColorTargetState {
        format,
        blend: spec.blend,
        write_mask: w::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(if is_blend {
            "vela blend"
        } else {
            "vela opaque"
        }),
        layout: spec.layout,
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if spec.format.is_some() {
                "vertex"
            } else {
                "depth"
            }),
            compilation_options: spec.vertex_options,
            buffers: &[
                Some(w::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                }),
                Some(w::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: w::VertexStepMode::Instance,
                    attributes: &ROW_ATTRIBUTES,
                }),
                Some(if spec.textured {
                    w::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: w::VertexStepMode::Vertex,
                        attributes: &w::vertex_attr_array![3 => Float32x2],
                    }
                } else {
                    color.clone()
                }),
                Some(color),
            ][..2 + usize::from(spec.textured) + usize::from(COLORS)],
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(spec.depth_compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: (spec.format.is_some() || (spec.textured && spec.layout.is_some())).then_some(
            w::FragmentState {
                module: shader,
                entry_point: Some(if spec.format.is_some() {
                    "fragment"
                } else {
                    "coverage"
                }),
                compilation_options: spec.fragment_options,
                targets: if spec.format.is_some() { &targets } else { &[] },
            },
        ),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Explicit layouts let the PBR coverage, opaque and blend passes share the
/// same material group. The legacy shaders retain automatic layout inference.
pub fn scene_pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
    textured: bool,
    layout: Option<&w::PipelineLayout>,
    blend: bool,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    scene_pipeline_with(
        device,
        shader,
        ScenePipelineSpec {
            format,
            textured,
            layout,
            blend: blend.then_some(w::BlendState::ALPHA_BLENDING),
            vertex_options: FAST_PIPELINE_OPTIONS,
            fragment_options: options,
            depth_compare: w::CompareFunction::Greater,
            depth_write: None,
        },
    )
}

/// Select a cross-platform surface present mode (`Fifo` with vsync, `Immediate`/`Mailbox`/`AutoNoVsync` unlocked).
pub fn pick_present_mode(modes: &[w::PresentMode], vsync: bool) -> w::PresentMode {
    if vsync {
        if modes.contains(&w::PresentMode::Fifo) {
            return w::PresentMode::Fifo;
        }
    } else {
        for pref in [
            w::PresentMode::Immediate,
            w::PresentMode::Mailbox,
            w::PresentMode::AutoNoVsync,
        ] {
            if modes.contains(&pref) {
                return pref;
            }
        }
    }
    modes.first().copied().unwrap_or(w::PresentMode::Fifo)
}
