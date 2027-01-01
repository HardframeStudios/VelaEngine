//! Scene bridge for `Dielectric` components. Only the captured high-level
//! renderer owns scene components; the low-level pass is also usable directly.
use super::{DebugView, Light, LightingPipeline, LightingSettings, RenderList, STAGE_HDR, w};
#[cfg(feature = "caustics")]
use crate::optics::photons::{Photon, Receiver};
use crate::{
    optics::{Dielectric, GpuLens, Lens, gpu},
    scene::Scene,
};

pub struct SceneOptics {
    pub enabled: bool,
    /// Optional linear equirectangular sky shared by background and reflection.
    pub panorama: Option<w::TextureView>,
    /// Optional procedural background. The panorama still supplies reflections
    /// and offscreen rays while the HDR snapshot captures this pass.
    pub sky: Option<gpu::SkyPass>,
    pub gain: f32,
    /// World-space distance to sample along the refracted exit ray.
    pub probe_distance: f32,
    #[cfg(feature = "caustics")]
    pub receiver: Option<Receiver>,
    #[cfg(feature = "caustics")]
    pub photons: Vec<Photon>,
    /// The focusing shadow casters of this frame and the photons each one traced on
    /// the worker pool, joined into `photons` in caster order.
    #[cfg(feature = "caustics")]
    pub focusing: Vec<Lens>,
    #[cfg(feature = "caustics")]
    pub beams: Vec<std::sync::Mutex<Vec<Photon>>>,
    pub lenses: Vec<Lens>,
    pub visible: Vec<GpuLens>,
    #[cfg(feature = "post")]
    pub objects: Vec<crate::scene::Object>,
    #[cfg(feature = "post")]
    pub visible_indices: Vec<usize>,
    pub renderer: Option<gpu::Renderer>,
    pub active: bool,
    pub tonemap: bool,
}
impl Default for SceneOptics {
    fn default() -> Self {
        Self {
            enabled: true,
            panorama: None,
            sky: None,
            gain: 1.,
            probe_distance: 5.,
            #[cfg(feature = "caustics")]
            receiver: None,
            #[cfg(feature = "caustics")]
            photons: Vec::with_capacity(0),
            #[cfg(feature = "caustics")]
            focusing: Vec::with_capacity(0),
            #[cfg(feature = "caustics")]
            beams: Vec::with_capacity(0),
            lenses: Vec::with_capacity(0),
            visible: Vec::with_capacity(0),
            #[cfg(feature = "post")]
            objects: Vec::with_capacity(0),
            #[cfg(feature = "post")]
            visible_indices: Vec::with_capacity(0),
            renderer: None,
            active: false,
            tonemap: false,
        }
    }
}
impl LightingPipeline {
    pub fn prepare_optics(
        &mut self,
        scene: &Scene,
        mut settings: LightingSettings,
        _light: Light,
    ) -> LightingSettings {
        let state = &mut self.optics;
        state.lenses.clear();
        state.visible.clear();
        #[cfg(feature = "post")]
        {
            state.objects.clear();
            state.visible_indices.clear();
        }
        #[cfg(feature = "caustics")]
        state.photons.clear();
        #[cfg(feature = "transmission-shadows")]
        {
            self.renderer.optical_shadows.count[0] = 0;
        }
        let lit = settings.hdr.enabled
            && settings.stage_enabled(STAGE_HDR)
            && settings.render_method.uses_hdr_pipeline()
            && settings.debug_view == DebugView::Lit;
        if lit && state.enabled {
            let nodes = scene.iter::<Dielectric>();
            if let Some(store) = scene.components.get::<Dielectric>() {
                state.lenses.reserve(store.values.len());
                #[cfg(feature = "post")]
                state.objects.reserve(store.values.len());
            }
            state.lenses.extend(nodes.filter_map(|(id, material)| {
                let lens = Lens::new(*scene.slot_visible_world(id)?, *material)?;
                #[cfg(feature = "post")]
                state.objects.push(id);
                Some(lens)
            }));
            #[cfg(feature = "transmission-shadows")]
            if !state.lenses.is_empty() {
                let sun = _light.direction;
                let shadows = &mut self.renderer.optical_shadows;
                for (slot, lens) in shadows
                    .casters
                    .iter_mut()
                    .zip(state.lenses.iter().filter(|l| l.material.casts_shadow))
                {
                    let redirect = 0.;
                    #[cfg(feature = "caustics")]
                    let redirect = if state.receiver.is_some() && sun.y > 0. {
                        lens.material.focus.clamp(0., 1.)
                    } else {
                        redirect
                    };
                    *slot = lens.shadow(sun, redirect);
                    shadows.count[0] += 1;
                }
            }
        }
        state.active =
            lit && (!state.lenses.is_empty() || state.panorama.is_some() || state.sky.is_some());
        state.tonemap = state.active && !settings.hdr.linear_output;
        settings.hdr.linear_output |= state.active;
        #[cfg(all(feature = "mip-blur", feature = "rough-transmission"))]
        if state.active && state.lenses.iter().any(|l| l.material.roughness > 0.0) {
            settings.hdr.hdr_blur_mips = true;
        }
        settings
    }
    pub fn draw_optics(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        view: &RenderList,
        light: Light,
    ) {
        let state = &mut self.optics;
        if !state.active {
            return;
        }
        let screen = &self.renderer.screen;
        let device = &self.renderer.device;
        let clip = view.view_projection();
        state.visible.reserve(state.lenses.len());
        #[cfg(feature = "post")]
        let visibility = self
            .post
            .as_ref()
            .filter(|post| post.settings.temporal.tracks_motion())
            .map(|_| &screen.vis_view);
        #[cfg(not(feature = "post"))]
        let visibility = None;
        #[cfg(feature = "post")]
        if visibility.is_some() {
            state.visible_indices.reserve(state.lenses.len());
        }
        #[cfg(feature = "post")]
        let visible = state.lenses.iter().enumerate().filter_map(|(index, lens)| {
            let gpu = lens.gpu(clip)?;
            if visibility.is_some() {
                state.visible_indices.push(index);
            }
            Some(gpu)
        });
        #[cfg(not(feature = "post"))]
        let visible = state.lenses.iter().filter_map(|lens| lens.gpu(clip));
        state.visible.extend(visible);
        #[cfg(feature = "caustics")]
        if let Some(receiver) = state.receiver
            && light.radiance.max_element() > 0.
            && light.direction.y > 0.
        {
            let casters = state
                .lenses
                .iter()
                .filter(|l| l.material.casts_shadow)
                .take(self.renderer.optical_shadows.casters.len())
                .filter(|l| l.material.focus > 0.);
            state.focusing.clear();
            state.focusing.extend(casters.copied());
            let count = state.focusing.len();
            if state.beams.len() < count {
                state.beams.resize_with(count, Default::default);
            }
            // One lens per worker: a trace is a few thousand packets of divisions and
            // square roots, and the lenses do not depend on each other.
            let (focusing, beams, sun) = (&state.focusing, &state.beams, light.direction);
            crate::workers::parallel_for(count, crate::workers::cpu_count(), |i| {
                let mut beam = beams[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                beam.clear();
                receiver.trace_wide(focusing[i], sun, &mut beam);
            });
            for beam in &mut state.beams[..count] {
                let beam = beam
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state.photons.extend_from_slice(beam);
            }
        }
        #[cfg(feature = "caustics")]
        let height = state.receiver.map_or(0., |r| r.y);
        #[cfg(not(feature = "caustics"))]
        let height = 0.;
        let frame = gpu::Frame {
            clip: clip.to_cols_array_2d(),
            unproject: clip.inverse().to_cols_array_2d(),
            sun: light
                .direction
                .extend(if state.panorama.is_some() {
                    state.gain
                } else {
                    0.
                })
                .to_array(),
            energy: light
                .radiance
                .extend(screen.hdr_texture.mip_level_count().saturating_sub(1) as f32)
                .to_array(),
            sky: light.sky.extend(0.).to_array(),
            ground: light.ground.extend(0.).to_array(),
            config: [
                1. / screen.width as f32,
                1. / screen.height as f32,
                state.probe_distance.max(0.),
                height,
            ],
        };
        let renderer = state.renderer.get_or_insert_with(|| {
            let pipelines = self.deferred.glass(device).clone();
            gpu::Renderer::with_pipelines(device, screen.hdr_texture.size(), pipelines)
        });
        let ts = self
            .renderer
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(crate::lighting::gpu_timers::SLOT_OPTICS));
        renderer.encode_targets_timed(
            device,
            queue,
            encoder,
            &frame,
            (
                gpu::Inputs {
                    color: &screen.hdr_view,
                    depth: &screen.depth_view,
                    panorama: state.panorama.as_ref(),
                    sky: state.sky.as_ref(),
                    lenses: &state.visible,
                    #[cfg(feature = "caustics")]
                    photons: &state.photons,
                },
                visibility,
                ts,
            ),
        );
    }
    pub fn finish_optics(&mut self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        self.finish_optics_into(encoder, Some(target));
    }

    pub fn finish_optics_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
    ) {
        if !self.optics.active {
            return;
        }
        if self.optics.tonemap
            && let Some(target) = target
        {
            self.renderer.encode_tonemap(encoder, target);
        }
        if let Some(timers) = &mut self.renderer.timers {
            timers.finish(encoder);
        }
    }
}
