//! Forward scene render-pass builders, bind groups, depth textures, and [`ScenePipelineSpec`].

use crate::{
    geometry::Vertex,
    gpu::{DEPTH_FORMAT, ROW_ATTRIBUTES, SharedGpuScene, Stream, VERTEX_ATTRIBUTES, wgpu as w},
    scene::Scene,
    shader::FAST_PIPELINE_OPTIONS,
    view::{Camera, InstanceTable, Light, RenderList, ShadowExtractOptions},
};
use glam::{Affine3A, Mat4, Vec3};

/// The scene bind group of the main pipeline and the depth-only one of the
/// shadow pipeline, both over the frame uniform and the instance storage buffer.
pub fn bind_groups(
    device: &w::Device,
    (main, shadow): (&w::RenderPipeline, &w::RenderPipeline),
    (uniform, instances): (&w::Buffer, &w::Buffer),
    (map, sampler): (&w::TextureView, &w::Sampler),
) -> (w::BindGroup, w::BindGroup) {
    let entries = [
        w::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 3,
            resource: instances.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 1,
            resource: w::BindingResource::TextureView(map),
        },
        w::BindGroupEntry {
            binding: 2,
            resource: w::BindingResource::Sampler(sampler),
        },
    ];
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela scene"),
        layout: &main.get_bind_group_layout(0),
        entries: &entries,
    });
    let shadow_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela depth"),
        layout: &shadow.get_bind_group_layout(0),
        entries: &entries[..2],
    });
    (group, shadow_group)
}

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

/// Continue rendering into an existing color & depth target (both `LoadOp::Load`,
/// e.g. for `draw_blended` after an opaque post-pass or `forward-ao`).
pub fn begin_pass_load<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
) -> w::RenderPass<'a> {
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela blended"),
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
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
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
/// constants and custom blend states (e.g. premultiplied forward glass or UV phase).
pub struct ScenePipelineSpec<'a> {
    pub format: Option<w::TextureFormat>,
    pub textured: bool,
    pub layout: Option<&'a w::PipelineLayout>,
    pub blend: Option<w::BlendState>,
    pub vertex_options: w::PipelineCompilationOptions<'static>,
    pub fragment_options: w::PipelineCompilationOptions<'static>,
    /// Override depth compare function (`None` defaults to `CompareFunction::Greater` for Reverse-Z;
    /// pass `Some(w::CompareFunction::Equal)` for Z-prepass or second-pass equal-depth receivers).
    pub depth_compare: Option<w::CompareFunction>,
    /// Override depth write flag (`None` defaults to `!spec.blend.is_some()`).
    pub depth_write: Option<bool>,
}

impl Default for ScenePipelineSpec<'_> {
    fn default() -> Self {
        Self {
            format: None,
            textured: false,
            layout: None,
            blend: None,
            vertex_options: FAST_PIPELINE_OPTIONS,
            fragment_options: FAST_PIPELINE_OPTIONS,
            depth_compare: None,
            depth_write: None,
        }
    }
}

/// Build a forward scene or shadow pipeline from a typed [`ScenePipelineSpec`].
pub fn scene_pipeline_with(
    device: &w::Device,
    shader: &w::ShaderModule,
    spec: ScenePipelineSpec<'_>,
) -> w::RenderPipeline {
    let is_blend = spec.blend.is_some();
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
                Some(w::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &w::vertex_attr_array![3 => Float32x2],
                }),
            ][..if spec.textured { 3 } else { 2 }],
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(spec.depth_write.unwrap_or(!is_blend)),
            depth_compare: Some(spec.depth_compare.unwrap_or(w::CompareFunction::Greater)),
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
            depth_compare: None,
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

/// Callback invoked inside the forward opaque render pass after `draw_opaque`.
pub type OpaqueHook<'a> = &'a mut dyn FnMut(&mut w::RenderPass<'_>, &OpaqueHookContext<'_>);
/// Callback invoked on the command encoder after the opaque pass with read-only depth.
pub type PostOpaqueHook<'a> = &'a mut dyn FnMut(&mut w::CommandEncoder, &PostOpaqueHookContext<'_>);
/// Optional pair of forward opaque and post-opaque callbacks.
pub type RenderHooks<'a> = (Option<OpaqueHook<'a>>, Option<PostOpaqueHook<'a>>);

/// Context passed to [`super::Renderer::render_with_opaque_hook`] inside the opaque render pass,
/// immediately after [`super::Renderer::draw_opaque`] and before clouds / blended draws.
pub struct OpaqueHookContext<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub list: &'a RenderList,
    pub light: Light,
    pub target_size: [u32; 2],
    pub uniform: &'a w::Buffer,
    pub group: &'a w::BindGroup,
    pub shadow_map: &'a w::TextureView,
    pub shadow_sampler: &'a w::Sampler,
    pub color: &'a Stream,
    pub scene_gpu: &'a SharedGpuScene,
}

/// Context passed to [`super::Renderer::render_with_post_opaque_hook`] between the opaque pass and
/// clouds / blended draws, with read-only access to the retained forward depth view.
pub struct PostOpaqueHookContext<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub target: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub list: &'a RenderList,
    pub light: Light,
    pub target_size: [u32; 2],
    pub uniform: &'a w::Buffer,
    pub group: &'a w::BindGroup,
    pub scene_gpu: &'a SharedGpuScene,
}

/// Light-space frustum fitted around the active scene bounds for automatic directional shadows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoShadowFrustum {
    pub light_world: Affine3A,
    pub projection: Mat4,
    pub near: f32,
    pub far: f32,
    pub shadow_vp: Mat4,
    pub texel: f32,
    pub texel_per_w: f32,
}

/// Opt-in shadow-map reuse cache for [`super::Renderer::render`] during camera-only flythroughs.
///
/// Automatically invalidates on caster moves (`InstanceTable::caster_version`), mesh/instance
/// edits, PBR material alpha/cutoff edits, light matrix changes, shadow-size changes, or an
/// explicit caller [`ForwardShadowCache::caster_revision`] bump.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ForwardShadowCache {
    /// Whether shadow-map reuse is enabled. Off by default.
    pub enabled: bool,
    /// Caller-controlled revision for external caster mutations (cuts, doors, custom rigs).
    pub caster_revision: u64,
    /// Whether the retained shadow map currently holds a valid rendered pass.
    pub valid: bool,
    pub table_id: u32,
    pub caster_version: u64,
    pub mesh_epoch: u64,
    pub instanced_epoch: u64,
    pub material_revision: u64,
    pub cached_caster_revision: u64,
    pub shadow_vp: Mat4,
    pub shadow_texel_per_w: f32,
    pub shadow_size: u32,
    /// Cached scene AABB for `(table_id, caster_version, mesh_epoch, instanced_epoch)` to avoid
    /// re-scanning `table` on camera-only flythrough frames.
    pub bounds_valid: bool,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Number of frames that reused the cached shadow map without re-encoding `draw_shadows`.
    pub hits: u64,
    /// Number of frames that rebuilt and re-rendered the shadow map.
    pub misses: u64,
}

impl ForwardShadowCache {
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.bounds_valid = false;
    }
}

/// Shadow upload / uniform state for one prepared frame.
#[derive(Clone, Copy)]
pub enum ShadowFrame<'a> {
    None,
    Render(&'a RenderList),
    Cached { shadow_vp: Mat4, texel_per_w: f32 },
}

pub fn mat4_bits_eq(a: Mat4, b: Mat4) -> bool {
    let ac = a.to_cols_array();
    let bc = b.to_cols_array();
    ac.iter()
        .zip(bc.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Compute the world AABB covering all finite visible rows of `table`.
pub fn table_scene_bounds(table: &InstanceTable) -> Option<(Vec3, Vec3)> {
    let mut min_pt = Vec3::splat(f32::INFINITY);
    let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
    let mut any = false;
    for i in 0..table.len() {
        let cx = table.cx[i];
        if !cx.is_finite() {
            continue;
        }
        let c = Vec3::new(cx, table.cy[i], table.cz[i]);
        let h = Vec3::new(table.hx[i], table.hy[i], table.hz[i]);
        min_pt = min_pt.min(c - h);
        max_pt = max_pt.max(c + h);
        any = true;
    }
    (any && min_pt.is_finite() && max_pt.is_finite()).then_some((min_pt, max_pt))
}

/// Fit a texel-snapped orthographic directional shadow frustum to `(min_pt, max_pt)`.
pub fn compute_auto_shadow_frustum_from_bounds(
    min_pt: Vec3,
    max_pt: Vec3,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
) -> Option<AutoShadowFrustum> {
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
    let far = (radius * 4.0 + 2.0).max(1.0);
    let eye = snapped_center + dir * (radius * 2.0 + 1.0);
    let light_world = Affine3A::from_cols(right.into(), up.into(), dir.into(), eye.into());
    let projection = Camera::orthographic(radius * 2.0, near, far)
        .projection_matrix(1.0)
        .ok()?;
    let shadow_vp = projection * Mat4::from(light_world.inverse());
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
        near,
        far,
        shadow_vp,
        texel,
        texel_per_w,
    })
}

/// Fit a texel-snapped orthographic directional shadow frustum around `table`.
pub fn compute_auto_shadow_frustum(
    table: &InstanceTable,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
) -> Option<AutoShadowFrustum> {
    let (min_pt, max_pt) = table_scene_bounds(table)?;
    compute_auto_shadow_frustum_from_bounds(min_pt, max_pt, dir, shadow_extent, shadow_size)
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
    build_auto_shadow_view_with(
        shadow_list,
        scene,
        main_list,
        dir,
        shadow_extent,
        shadow_size,
        ShadowExtractOptions::default(),
    )
}

/// Like [`build_auto_shadow_view`], with explicit light-space LOD and texel-radius filtering.
pub fn build_auto_shadow_view_with(
    shadow_list: &mut RenderList,
    scene: &Scene,
    main_list: &RenderList,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
    mut options: ShadowExtractOptions,
) -> bool {
    let Some(frustum) =
        compute_auto_shadow_frustum(&main_list.table, dir, shadow_extent, shadow_size)
    else {
        return false;
    };
    if options.texel_size <= 0.0 && options.min_texel_radius > 0.0 {
        options.texel_size = frustum.texel;
    }
    shadow_list
        .extract_casters_from_table_with(
            scene,
            &main_list.table,
            frustum.light_world,
            frustum.projection,
            (frustum.near, frustum.far),
            options,
        )
        .is_ok()
        && (!shadow_list.rows().is_empty() || !shadow_list.instances().is_empty())
}
