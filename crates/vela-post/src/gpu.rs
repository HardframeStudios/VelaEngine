//! One processor per camera. All passes are recorded into the caller's encoder.
use crate::{
    AgxLook, GrainModel, JITTER, PostFrame, PostSettings,
    graph::{BINDING_COUNT, Pipelines, Targets, Topology},
};
use glam::{Mat4, Vec2, Vec3};
use vela_shader::{Journal, PipelineSet, Retired, Submission};
use wgpu as w;

#[derive(Clone, Copy)]
pub struct PostInputs<'a> {
    /// Filterable HDR scene color, without exposure or display encoding.
    pub color: &'a w::TextureView,
    /// Matching single-sample reverse-Z, cleared to zero.
    pub depth: &'a w::TextureView,
    /// Optional unjittered current-minus-previous UV motion, including camera
    /// motion. Supply expected previous reverse depth in Z for moving geometry.
    pub velocity: Option<&'a w::TextureView>,
    /// Distinct render attachment matching the processor's output format.
    pub target: &'a w::TextureView,
}

/// Period (in seconds) at which [`PostProcessor::time`] wraps to prevent `f32` precision drift
/// in procedural shader noise/ripples during multi-hour sessions.
pub const TIME_WRAP_PERIOD: f32 = 4096.0;

/// Metres after which the light bands of [`crate::Underwater::caustics`] repeat along X and Z:
/// every frequency in `composite.glsl` is a multiple of 0.01.
pub const CAUSTICS_PERIOD: f64 = 200. * std::f64::consts::PI;

pub struct PostProcessor {
    /// Origin of the scene in the world. The light bands under water stay in place when it shifts.
    pub origin: [f64; 3],
    #[cfg(feature = "dynamic-resolution")]
    pub resolution: crate::ResolutionController,
    /// Optional GPU timestamp pair spanning the entire post-processing chain
    /// (first pass begin through final composite end).
    pub post_query: Option<(w::QuerySet, u32)>,
    pub settings: PostSettings,
    pub pipelines: Pipelines,
    pub targets: Option<Targets>,
    pub previous: Option<PostFrame>,
    /// The next frame has something transparent in it, and the alpha of its scene color is the
    /// part of the light that this lets through: one where there is nothing. The frame after it
    /// is read the same way. [`Self::encode`] resets it, so set it for each such frame.
    /// A `LightingPipeline` does so for transparent materials. Do it yourself for passes of
    /// your own that multiply the alpha by one minus theirs, like `ParticleBlendMode::AlphaLitMask`
    /// and `SpriteMode::AlphaLitMask`. Without it nothing reads the alpha.
    pub transparent: bool,
    /// The history knows where something transparent was.
    pub marked: bool,
    pub meter_valid: bool,
    pub frame_index: u32,
    pub time: f32,
    /// Takes targets that others replace. A `LightingPipeline` sets it to its own.
    pub retired: Retired,
    /// Frames on their way that wrote the history, and what was before each.
    pub frames: Journal<PostPast>,
}

/// The history that a frame of a [`PostProcessor`] finds.
#[derive(Clone, Copy)]
pub struct PostPast {
    pub previous: Option<PostFrame>,
    /// [`PostProcessor::meter_valid`].
    pub metered: bool,
}

impl PostProcessor {
    pub fn new(device: &w::Device, format: w::TextureFormat, settings: PostSettings) -> Self {
        Self::with_pipelines(Pipelines::new(device, format), settings)
    }

    pub fn with_pipelines(pipelines: Pipelines, settings: PostSettings) -> Self {
        Self {
            settings,
            origin: [0.; 3],
            #[cfg(feature = "dynamic-resolution")]
            resolution: Default::default(),
            post_query: None,
            pipelines,
            targets: None,
            previous: None,
            transparent: false,
            marked: false,
            meter_valid: false,
            frame_index: 0,
            time: 0.,
            retired: Retired::default(),
            frames: Journal::default(),
        }
    }

    /// The next frame makes targets anew.
    pub fn drop_targets(&mut self) {
        if let Some(targets) = self.targets.take() {
            let views = targets.views();
            views.for_each(|view| self.retired.retire_after_next(view));
        }
    }

    /// The passes a frame of `extent` pixels can draw under the current settings. In a
    /// browser, compile them before that frame.
    pub fn frame_pipelines(&self, extent: [u32; 2]) -> PipelineSet {
        let custom = self.pipelines.custom.is_some();
        let topology = Topology::new(&self.settings, extent, custom);
        let mut set = self.pipelines.of(topology);
        if self.transparent {
            set.append(self.transparency_pipelines());
        }
        set
    }

    /// Whether TAA reads from the alpha of the scene color what is transparent, in frames that
    /// have it: see [`Self::transparent`]. The alpha that a pre-tonemap hook writes is its own.
    pub fn reads_transparency(&self) -> bool {
        let temporal = self.settings.temporal;
        temporal.transparency && temporal.taa_enabled() && self.pipelines.custom.is_none()
    }

    /// What the first frame with something transparent draws with besides
    /// [`Self::frame_pipelines`]. A `LightingPipeline` builds it when a transparent material is
    /// installed. For passes of your own, `post.transparency_pipelines().ahead()` while loading
    /// keeps that frame from waiting for the driver.
    pub fn transparency_pipelines(&self) -> PipelineSet {
        #[cfg(feature = "taa")]
        if self.reads_transparency() {
            let mut set = PipelineSet::with_capacity(1);
            let exported = self.settings.temporal.export_motion();
            set.add(self.pipelines.resolve(exported, true));
            return set;
        }
        PipelineSet::default()
    }

    /// Invalidate both temporal filters at a cut. Preserves GPU allocations and glass motion.
    pub fn reset_history(&mut self) {
        self.previous = None;
        self.meter_valid = false;
        self.frames.0.clear();
    }

    /// Go back to the history before the frames whose encoder was dropped.
    pub fn undo_dropped(&mut self) {
        while let Some(past) = self.frames.take_last_dropped() {
            self.frame_index = self.frame_index.wrapping_sub(1);
            self.previous = past.previous;
            self.meter_valid = past.metered;
        }
        // Others were recorded after this one, and read what it never wrote.
        while self.frames.take_dropped().is_some() {
            self.previous = None;
            self.meter_valid = false;
        }
    }

    /// Size of scene color, depth, visibility and external motion. Use this
    /// extent for raster jitter, but keep the camera's display aspect ratio.
    #[cfg(feature = "temporal-upscaling")]
    pub fn render_extent(&self, display: [u32; 2]) -> [u32; 2] {
        if !self.settings.temporal.taa_enabled() {
            return display;
        }
        let scale = self.settings.render_scale;
        #[cfg(feature = "dynamic-resolution")]
        let scale = self
            .settings
            .dynamic_resolution
            .map_or(scale, |config| config.clamp(self.resolution.scale));
        crate::scaled_extent(display, scale)
    }

    /// Install a precompiled WGSL pre-tonemap hook (entries `fullscreen_vs` + `custom_fs`),
    /// for example compiled at build time via `vela-shader` from
    /// [`crate::graph::pre_tonemap_glsl_source`] against [`crate::contracts::pre_tonemap_contract`].
    /// Works without the runtime `glsl` feature. `None` removes the hook.
    pub fn set_pre_tonemap_wgsl(
        &mut self,
        wgsl: Option<&str>,
    ) -> Result<&mut Self, vela_shader::ShaderError> {
        self.pipelines.custom = wgsl
            .map(|src| self.pipelines.custom_tonemap_wgsl(src))
            .transpose()?;
        self.drop_targets();
        self.reset_history();
        Ok(self)
    }

    /// Install an already-created [`w::ShaderModule`] (`fullscreen_vs` + `custom_fs`) as the
    /// pre-tonemap pass without requiring runtime `glsl`. `None` removes the hook.
    pub fn set_pre_tonemap_module(&mut self, module: Option<&w::ShaderModule>) -> &mut Self {
        self.pipelines.custom = module.map(|m| self.pipelines.custom_tonemap_module(m));
        self.drop_targets();
        self.reset_history();
        self
    }

    /// Install a precompiled WGSL display-transform hook (entries `fullscreen_vs` + `composite_fs`),
    /// for example compiled at build time via `vela-shader` from
    /// [`crate::graph::display_transform_glsl_source`] against
    /// [`crate::contracts::display_transform_contract`]. Works without the runtime `glsl` feature.
    /// `None` restores the built-in display transform.
    /// Invalidate cached render-graph plans after changing the display-transform pipeline.
    pub fn invalidate_display_transform(&mut self) {
        if let Some(targets) = &mut self.targets {
            targets.plans = Default::default();
        }
    }

    pub fn set_display_transform_wgsl(
        &mut self,
        wgsl: Option<&str>,
    ) -> Result<&mut Self, vela_shader::ShaderError> {
        self.pipelines.display_transform = wgsl
            .map(|src| self.pipelines.display_transform_wgsl(src))
            .transpose()?;
        self.invalidate_display_transform();
        Ok(self)
    }

    /// Install an already-created [`w::ShaderModule`] (`fullscreen_vs` + `composite_fs`) as the
    /// display-transform composite pass without requiring runtime `glsl`. `None` restores the
    /// built-in display transform.
    pub fn set_display_transform_module(&mut self, module: Option<&w::ShaderModule>) -> &mut Self {
        self.pipelines.display_transform =
            module.map(|m| self.pipelines.display_transform_module(m));
        self.invalidate_display_transform();
        self
    }

    /// Install a display-transform [`w::ShaderModule`] with an optional user `set = 1`
    /// [`w::BindGroupLayout`] for custom gameplay uniforms or textures.
    pub fn set_display_transform_module_with_layout(
        &mut self,
        module: Option<&w::ShaderModule>,
        user_layout: Option<&w::BindGroupLayout>,
    ) -> &mut Self {
        self.pipelines.display_transform = module.map(|m| {
            self.pipelines
                .display_transform_module_with_layout(m, user_layout)
        });
        if module.is_none() {
            self.pipelines.display_user_group = None;
        }
        self.invalidate_display_transform();
        self
    }

    /// Install a pre-tonemap [`w::ShaderModule`] with an optional user `set = 1`
    /// [`w::BindGroupLayout`].
    pub fn set_pre_tonemap_module_with_layout(
        &mut self,
        module: Option<&w::ShaderModule>,
        user_layout: Option<&w::BindGroupLayout>,
    ) -> &mut Self {
        self.pipelines.custom = module.map(|m| {
            self.pipelines
                .custom_tonemap_module_with_layout(m, user_layout)
        });
        if module.is_none() {
            self.pipelines.custom_user_group = None;
        }
        self.drop_targets();
        self.reset_history();
        self
    }

    /// Attach or swap the per-frame `set = 1` [`w::BindGroup`] bound by a custom display-transform
    /// hook without rebuilding cached render-graph plans.
    pub fn set_display_transform_bind_group(&mut self, group: Option<w::BindGroup>) -> &mut Self {
        self.pipelines.display_user_group = group;
        self
    }

    /// Attach or swap the per-frame `set = 1` [`w::BindGroup`] bound by a custom pre-tonemap hook
    /// without rebuilding cached render-graph plans.
    pub fn set_pre_tonemap_bind_group(&mut self, group: Option<w::BindGroup>) -> &mut Self {
        self.pipelines.custom_user_group = group;
        self
    }

    /// Install a pre-chain GLSL function body (e.g. `return radiance / (1.0 + radiance);`).
    /// `None` removes it. Compilation failure leaves the active graph untouched.
    #[cfg(feature = "glsl")]
    pub fn set_pre_tonemap(
        &mut self,
        body: Option<&str>,
    ) -> Result<&mut Self, vela_shader::ShaderError> {
        self.pipelines.custom = body
            .map(|body| self.pipelines.custom_tonemap(body))
            .transpose()?;
        self.pipelines.custom_user_group = None;
        self.drop_targets();
        self.reset_history();
        Ok(self)
    }

    /// Install a display-transform GLSL function body with `vec3 color` and
    /// `vec2 uv` in scope, running once inside the final composite pass after
    /// TAA, metering, bloom, and linear grading, and before grain and gamma.
    /// `None` restores the built-in transform. Compilation failure leaves the
    /// active pipeline and temporal/metering history untouched.
    #[cfg(feature = "glsl")]
    pub fn set_display_transform(
        &mut self,
        body: Option<&str>,
    ) -> Result<&mut Self, vela_shader::ShaderError> {
        self.pipelines.display_transform = body
            .map(|body| self.pipelines.display_transform_pipeline(body))
            .transpose()?;
        self.pipelines.display_user_group = None;
        self.invalidate_display_transform();
        Ok(self)
    }

    /// Generated RGBA16F: current minus previous unjittered UV, previous
    /// reverse depth and validity (zero on cuts/new surfaces). External
    /// velocity takes precedence and suppresses this allocation and pass.
    #[cfg(feature = "motion-vectors")]
    pub fn motion_vectors(&self) -> Option<&w::TextureView> {
        self.previous?;
        self.targets.as_ref()?.velocity.as_ref()
    }

    pub fn jitter_uv(&self, [width, height]: [u32; 2]) -> Vec2 {
        if !self.settings.temporal.taa_enabled() {
            return Vec2::ZERO;
        }
        let jitter = JITTER[self.frame_index as usize % JITTER.len()];
        #[cfg(feature = "temporal-upscaling")]
        let jitter = {
            let scale = self.settings.render_scale;
            #[cfg(feature = "dynamic-resolution")]
            let scale = self
                .settings
                .dynamic_resolution
                .map_or(scale, |config| config.clamp(self.resolution.scale));
            if scale < 0.7 {
                // Four mirrored strata per Halton phase at half resolution.
                let i = self.frame_index & 31;
                let offset = Vec2::new((i >> 3 & 1) as f32, (i >> 4) as f32) - Vec2::splat(0.5);
                (jitter + offset) * 0.5
            } else {
                jitter
            }
        };
        jitter / Vec2::new(width.max(1) as f32, height.max(1) as f32)
    }

    /// Record once per submitted frame. All inputs must be single-sampled
    /// and match scene color. With temporal upscaling the target can be larger;
    /// history and exported motion always use its full resolution.
    pub fn encode(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        inputs: PostInputs<'_>,
        frame: PostFrame,
    ) {
        self.encode_with_objects(queue, encoder, inputs, frame, None);
    }

    /// As [`Self::encode`], with optional sparse object transforms. An explicit
    /// velocity texture takes precedence over visibility-buffer reprojection.
    pub fn encode_with_objects(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        inputs: PostInputs<'_>,
        frame: PostFrame,
        objects: Option<crate::ObjectMotion<'_>>,
    ) {
        self.encode_with_deformation(queue, encoder, inputs, frame, objects, None);
    }

    /// Optional raster-resolution RGBA clip delta, normalized by current W
    /// and using the current jittered projection. An external velocity override
    /// replaces all generated motion. Requires the `deformation` feature.
    pub fn encode_with_deformation(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        inputs: PostInputs<'_>,
        frame: PostFrame,
        objects: Option<crate::ObjectMotion<'_>>,
        deformation: Option<&w::TextureView>,
    ) {
        let size = inputs.color.texture().size();
        #[cfg(feature = "temporal-upscaling")]
        let render_size = size;
        #[cfg(feature = "temporal-upscaling")]
        let size = if self.settings.temporal.taa_enabled() {
            inputs.target.texture().size()
        } else {
            size
        };
        let mut topology = Topology::new(
            &self.settings,
            [size.width, size.height],
            self.pipelines.custom.is_some(),
        );
        #[cfg(feature = "temporal-upscaling")]
        {
            topology.render_extent = [render_size.width, render_size.height];
        }
        topology.export_motion &= inputs.velocity.is_none();
        self.undo_dropped();
        let device = &self.pipelines.device;
        let targets = self.targets.get_or_insert_with(|| {
            self.frames.0.clear();
            self.meter_valid = false;
            self.previous = None;
            Targets::new(device, topology)
        });
        // Spatial-only frames retain exposure and camera data, but not poses.
        // Do not synthesize valid camera-only velocities for moving objects.
        let tracked = targets.topology.tracks_motion();
        #[cfg(feature = "temporal-upscaling")]
        let prior_upscaled = targets.topology.render_extent != targets.topology.extent;
        if targets.topology != topology {
            let old = (self.retired.is_on()).then(|| targets.views().cloned().collect::<Vec<_>>());
            if !targets.reconfigure(device, topology) {
                self.previous = None;
                (self.frames.0.iter_mut()).for_each(|(_, past)| past.previous = None);
            }
            for old in old.iter().flatten() {
                if targets.views().all(|view| view != old) {
                    self.retired.retire_after_next(old);
                }
            }
        }
        let index = self.frame_index as usize & 1;
        let dt = frame.delta_seconds.clamp(0., 0.5);
        self.time = (self.time + dt).rem_euclid(TIME_WRAP_PERIOD);
        let previous = self.previous.filter(|old| {
            old.view.row(2).truncate().dot(frame.view.row(2).truncate()) > 0.7
                && old.projection.z_axis.w == frame.projection.z_axis.w
                && frame.delta_seconds < 0.5
        });
        let generate =
            tracked && previous.is_some() && inputs.velocity.is_none() && topology.tracks_motion();
        let deformation = deformation.filter(|_| cfg!(feature = "deformation") && generate);
        let bindings = &mut self.pipelines.motion;
        let followed = bindings.follow(objects.map(|motion| motion.visibility));
        let buffer = self.retired.is_on().then(|| bindings.buffer.clone());
        let (range, rebind) = objects
            .filter(|_| generate)
            .map_or(([0; 2], false), |motion| {
                bindings.upload(&self.pipelines.device, queue, motion)
            });
        if let Some(old) = buffer.filter(|old| *old != bindings.buffer) {
            self.retired.retire_after_next(&old);
        }
        if followed || rebind {
            targets.plans = Default::default();
        }
        let moving = topology.blur
            && (tracked || inputs.velocity.is_some())
            && previous.is_some_and(|old| {
                inputs.velocity.is_some()
                    || range[0] != 0
                    || deformation.is_some()
                    || old.view != frame.view
                    || old.projection != frame.projection
            });
        // One more frame after the last one with something transparent clears its marks.
        let covered = transparent || (self.marked && topology.taa && self.previous.is_some());
        self.marked = transparent;
        let slot = if deformation.is_some() {
            2
        } else {
            usize::from(moving)
        } + if covered { BINDING_COUNT } else { 0 };
        // Reuse binding 6 during reprojection only. Exported velocity still
        // replaces it for downstream passes, including shutter blur.
        let external = inputs.velocity.is_some();
        let inputs = PostInputs {
            velocity: inputs.velocity.or(deformation),
            ..inputs
        };
        if targets.plans[index][slot]
            .as_ref()
            .is_none_or(|plan| !plan.matches(inputs))
        {
            // The others would keep the images of another screen until their turn comes.
            for plan in targets.plans.iter_mut().flatten() {
                plan.take_if(|plan| !plan.reads(inputs));
            }
            targets.plans[index][slot] = Some(targets.plan(&self.pipelines, inputs, index, moving));
        }
        let mut uniform = FrameUniform::new(
            &self.settings,
            frame,
            previous,
            topology,
            external,
            self.time,
            self.frame_index,
        );
        if topology.meter && self.meter_valid {
            uniform.rates[3] = 2.;
        }
        let past = PostPast {
            previous: self.previous,
            metered: self.meter_valid,
        };
        self.frames.note(&Submission::of(encoder), past);
        self.meter_valid = topology.meter;
        uniform.motion_ids = range;
        // The bands lean with height as in the shader. Wrapped to their own period, no shift shows.
        let [x, y, z] = self.origin;
        uniform.water_absorption[3] = (x + 0.33 * y).rem_euclid(CAUSTICS_PERIOD) as f32;
        uniform.grain_params[3] = (z + 0.18 * y).rem_euclid(CAUSTICS_PERIOD) as f32;
        if deformation.is_some() {
            // Visibility IDs use only 31 bits. Keep the uniform ABI unchanged.
            uniform.motion_ids[1] |= 1 << 31;
        }
        #[cfg(feature = "temporal-upscaling")]
        if prior_upscaled {
            // Upscaled history stores depth aligned to display centers.
            uniform.prior[..2].fill(0.);
        }
        #[cfg(feature = "temporal-upscaling")]
        if topology.render_extent != topology.extent {
            // Reuse the contrast-limited unsharp filter in the display composite.
            let ratio = render_size.width as f32 / size.width as f32;
            uniform.lens[2] = (uniform.lens[2] + (1. - ratio).max(0.) * 1.2).min(2.);
        }
        if !tracked && topology.export_motion {
            // w=0 invalidates the first export without resetting adaptation.
            uniform.previous_from_current = Mat4::ZERO.to_cols_array_2d();
        }
        queue.write_buffer(&self.pipelines.uniform, 0, bytemuck::bytes_of(&uniform));
        if let Some(plan) = &targets.plans[index][slot] {
            plan.encode(
                &self.pipelines,
                encoder,
                inputs.target,
                self.post_query.take(),
            );
        }
        self.previous = Some(frame);
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

/// std140 layout shared by every post pass. The CPU only computes per-view
/// constants (glam's SIMD matrix operations); pixels never leave the GPU.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniform {
    pub previous_from_current: [[f32; 4]; 4],
    pub size: [f32; 4],
    pub clock: [f32; 4],
    pub temporal: [f32; 4],
    pub shutter: [f32; 4],
    pub meter: [f32; 4],
    pub rates: [f32; 4],
    pub bloom: [f32; 4],
    pub response: [f32; 4],
    pub lens: [f32; 4],
    pub film: [f32; 4],
    pub grade: [[f32; 4]; 3],
    pub world_from_clip: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub sun: [f32; 4],
    pub solar: [f32; 4],
    pub glass: [f32; 4],
    pub water: [f32; 4],
    pub optics: [f32; 4],
    pub motion_ids: [u32; 2],
    pub percentiles: [f32; 2],
    pub prior: [f32; 4],
    pub agx: [f32; 4],
    pub water_absorption: [f32; 4],
    pub glass_tint: [f32; 4],
    pub grain_params: [f32; 4],
    pub user_params: [[f32; 4]; 4],
}
const _: () = assert!(size_of::<FrameUniform>() as u64 == crate::contracts::FRAME_BYTES);

impl FrameUniform {
    pub fn new(
        s: &PostSettings,
        frame: PostFrame,
        previous: Option<PostFrame>,
        topology: Topology,
        velocity: bool,
        time: f32,
        index: u32,
    ) -> Self {
        let [w, h] = topology.extent.map(|v| v as f32);
        let p = frame.projection;
        let prior = previous.unwrap_or(frame);
        let transform = previous.map_or(Mat4::IDENTITY, |old| {
            if old.view == frame.view && old.projection == p {
                return Mat4::IDENTITY;
            }
            (old.projection.as_dmat4()
                * (old.view.as_dmat4() * frame.view.as_dmat4().inverse())
                * p.as_dmat4().inverse())
            .as_mat4()
        });
        let sun_clip = p * (frame.view * frame.sun_direction.extend(0.));
        let uv = Vec2::splat(0.5)
            + Vec2::new(0.5, -0.5) * sun_clip.truncate().truncate() / sun_clip.w.max(1e-5);
        let (world_from_clip, eye) = if s.underwater.amount > 0. {
            let world = frame.view.inverse();
            (
                world * p.inverse(),
                world
                    .w_axis
                    .truncate()
                    .extend(s.underwater.caustics.max(0.))
                    .to_array(),
            )
        } else {
            (Mat4::IDENTITY, [0.; 4])
        };
        let intensity = frame.sun_radiance.max_element().max(0.);
        let tint = frame.sun_radiance.max(Vec3::ZERO) / intensity.max(1e-5);
        let flare = if sun_clip.w > 0. && uv.min_element() >= 0. && uv.max_element() <= 1. {
            // Fade before the sun center leaves the sensor, including the
            // occlusion history that would otherwise pop at the viewport edge.
            let edge = uv.min(Vec2::ONE - uv).min_element();
            let fade = (edge * 20.).clamp(0., 1.);
            s.lens.sun_flare.max(0.) * intensity.min(1.) * fade * fade * (3. - 2. * fade)
        } else {
            0.
        };
        let t = s.temporal;
        let e = s.exposure;
        let b = s.bloom;
        let scatter = b.scatter.clamp(0., 1.);
        let wide = b.anamorphic.clamp(0., 1.);
        let energy = (0..topology.levels).fold(0., |sum, _| 1. + scatter * sum);
        let strength = if energy > 0. { b.strength / energy } else { 0. };
        let l = s.lens;
        let c = s.color;
        let g = s.glass;
        let low = e.percentiles[0].clamp(0., 0.99);
        let min_gain = e.min_gain.clamp(1e-4, 65504.);
        Self {
            previous_from_current: transform.to_cols_array_2d(),
            size: [w, h, w.recip(), h.recip()],
            clock: [
                time,
                frame.delta_seconds.clamp(0., 0.5),
                (index % 1024) as f32,
                f32::from(previous.is_some()),
            ],
            temporal: [
                frame.jitter_uv.x,
                frame.jitter_uv.y,
                t.feedback.clamp(0., 0.98),
                t.clip_sigma.clamp(0.1, 4.),
            ],
            shutter: [
                (t.shutter_degrees / 360.).clamp(0., 1.),
                t.max_radius_px.clamp(0., 128.),
                t.max_taps.clamp(1, 17) as f32,
                if topology.export_motion {
                    2.
                } else {
                    f32::from(velocity)
                },
            ],
            meter: [
                e.middle_grey.max(0.),
                min_gain,
                e.max_gain.clamp(min_gain, 65504.),
                frame.exposure.max(0.) * e.compensation_ev.clamp(-16., 16.).exp2(),
            ],
            rates: [
                e.brighten.max(0.),
                e.darken.max(0.),
                12.,
                f32::from(topology.meter),
            ],
            bloom: [b.threshold.max(0.), b.knee.max(0.), strength, scatter],
            // The center and two symmetric pairs always integrate to one.
            response: [
                c.highlight_chroma.clamp(0., 1.),
                1. - 0.72 * wide,
                0.25 * wide,
                0.11 * wide,
            ],
            lens: [
                l.distortion.clamp(-0.3, 1.),
                l.aberration_px,
                l.sharpening.clamp(0., 2.),
                l.vignette.clamp(0., 1.),
            ],
            film: [
                l.grain,
                c.gamma.clamp(0.1, 10.).recip(),
                if c.pbr_neutral {
                    2.
                } else {
                    f32::from(c.filmic)
                },
                c.peak_white.clamp(1., 100.),
            ],
            grade: c.rows(),
            world_from_clip: world_from_clip.to_cols_array_2d(),
            eye,
            sun: [uv.x, uv.y, flare, l.ghosts.max(0.)],
            solar: tint
                .extend((0.5 * h * p.y_axis.y.abs() * frame.sun_radius).max(1.))
                .to_array(),
            glass: [
                g.condensation.clamp(0., 1.),
                g.droplets.clamp(0., 1.),
                g.refraction_px,
                g.speed,
            ],
            water: s
                .underwater
                .tint
                .extend(s.underwater.amount.clamp(0., 1.))
                .to_array(),
            prior: [
                prior.jitter_uv.x,
                prior.jitter_uv.y,
                prior.projection.z_axis.z,
                prior.projection.w_axis.z,
            ],
            motion_ids: [0; 2],
            percentiles: [low, e.percentiles[1].clamp(low + 0.01, 1.)],
            optics: [
                s.underwater.refraction_px,
                p.z_axis.z,
                p.w_axis.z,
                p.z_axis.w,
            ],
            agx: c.agx.map_or([0.; 4], AgxLook::params),
            water_absorption: s
                .underwater
                .absorption
                .max(Vec3::ZERO)
                .extend(0.)
                .to_array(),
            glass_tint: g
                .fog_tint
                .max(Vec3::ZERO)
                .extend(g.ambient_glint.max(0.))
                .to_array(),
            grain_params: [
                s.lens.shadow_grain.clamp(0., 0.5),
                s.lens.chroma_grain.clamp(0., 0.5),
                match s.lens.grain_model {
                    GrainModel::FilmicMidtone => 0.,
                    GrainModel::CmosShadowToe => 1.,
                },
                0.,
            ],
            user_params: s.user_params,
        }
    }
}
