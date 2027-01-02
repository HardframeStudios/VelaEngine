//! Game-thread audio extraction. Call after `Scene::update_world` (e.g. in
//! `Stage::Extract`). Rendering never borrows the scene or the collision world.
use crate::{
    audio::{
        AudioCommand, AudioControl, AudioError, AudioHandle, AudioListener, AudioSource,
        spatial::{Emitter, Listener},
    },
    scene::{Object, Scene},
};
use glam::{Mat3, Quat, Vec3};

/// Optional component on a source. Use layers or `ignore` to exclude the
/// actor's own body; transmission is linear gain through an obstruction.
#[cfg(feature = "audio-occlusion")]
#[derive(Clone, Copy, Debug)]
pub struct Occlusion {
    pub filter: crate::physics::Filter,
    pub transmission: f32,
    /// Source disk radius in world metres. Zero casts just the centre ray;
    /// positive radii also test four points on the listener-facing disk.
    pub radius: f32,
}
#[cfg(feature = "audio-occlusion")]
impl Default for Occlusion {
    fn default() -> Self {
        Self {
            filter: Default::default(),
            transmission: 0.25,
            radius: 0.,
        }
    }
}

/// Opt-in pose & epoch cache and per-frame ray budget for [`AudioScene::sync_occluded`].
#[cfg(feature = "audio-occlusion")]
#[derive(Clone, Copy, Debug)]
pub struct OcclusionCacheConfig {
    /// Enable cached occlusion reuse when listener, emitter, and `obstruction_epoch` stay within `position_epsilon`.
    pub enabled: bool,
    /// Position movement tolerance in metres before invalidating a cached transmission value.
    pub position_epsilon: f32,
    /// Most occlusion raycasts of one `sync_occluded` call (`usize::MAX` = unlimited, 0 = none).
    /// A source with a positive [`Occlusion::radius`] needs 5 rays. Where fewer are left, it
    /// takes those and goes on in the next call (see [`OcclusionProbe`]).
    pub ray_budget: usize,
    /// Attenuation threshold below which distant sources skip occlusion rays (`0.0` disables culling).
    pub cull_gain_threshold: f32,
    /// Upper bound on caller voice gain used to scale the distance-cull test conservatively.
    pub max_source_gain: f32,
}
#[cfg(feature = "audio-occlusion")]
impl Default for OcclusionCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            position_epsilon: 0.02,
            ray_budget: usize::MAX,
            cull_gain_threshold: 1e-4,
            max_source_gain: 1.0,
        }
    }
}

/// Per-frame occlusion query counters recorded by [`AudioScene::sync_occluded`].
#[cfg(feature = "audio-occlusion")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionStats {
    pub cache_hits: usize,
    /// At most `ray_budget`.
    pub rays_cast: usize,
    /// Sources left for later calls, or checked with a part of their rays. New sources go first,
    /// then the one that has waited since the last call: none waits forever unless new sources
    /// take its rays on every call.
    pub deferred: usize,
}

/// The rays of a source whose check is spread over several [`AudioScene::sync_occluded`] calls.
/// Each ray is cast from where the source is at the time, so a source that never rests still
/// gets a result. It is filed under the pose and epoch of the first ray: if anything changed
/// since, the next check starts at once.
#[cfg(feature = "audio-occlusion")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OcclusionProbe {
    pub origin: Vec3,
    pub position: Vec3,
    pub epoch: u64,
    pub rays: u32,
    pub hits: u32,
}

#[cfg(feature = "audio-occlusion")]
impl OcclusionProbe {
    /// Gain by the rays cast so far, `1.0` before the first.
    pub fn gain(&self, transmission: f32) -> f32 {
        let t = transmission.clamp(0., 1.);
        if self.hits == 0 {
            1.
        } else if self.hits == self.rays {
            t
        } else {
            (1. - (1. - t * t) * self.hits as f32 / self.rays as f32).sqrt()
        }
    }
}

#[derive(Clone, Default)]
pub struct Binding {
    pub handle: Option<AudioHandle>,
    pub sent: Option<(Emitter, f32)>,
    pub desired: Option<(Emitter, f32)>,
    /// Previous world position & smoothed derived velocity (for opt-in Doppler derivation).
    pub prev_position: Option<Vec3>,
    pub smoothed_velocity: Vec3,
    #[cfg(feature = "audio-occlusion")]
    pub cached_occlusion: Option<(Vec3, Vec3, u64, f32)>,
    /// A check that ran out of rays and goes on in the next call.
    #[cfg(feature = "audio-occlusion")]
    pub occlusion_probe: Option<OcclusionProbe>,
}

/// A shift of the origin as the derivation of Doppler velocities sees it.
#[derive(Clone, Copy, Debug)]
pub struct OriginShift {
    /// What the shift adds to the position of an anchored object.
    pub shift: Vec3,
    pub dt: f32,
    pub sound_speed: f32,
}
impl OriginShift {
    /// The smoothed velocity after a frame that moved an object from `prev` to `now` and the
    /// origin under it.
    pub fn velocity(
        &self,
        prev: Vec3,
        now: Vec3,
        anchored: bool,
        smoothed: Vec3,
        alpha: f32,
    ) -> Vec3 {
        let shifted = prev + self.shift;
        let mut moved = now - shifted;
        let mut error = prev.abs() + self.shift.abs() + now.abs() + shifted.abs() + moved.abs();
        // Whether the shift moved any other object is for the application to know.
        if !anchored && (now - prev).length_squared() < moved.length_squared() {
            moved = now - prev;
            error = prev.abs() + now.abs() + moved.abs();
        }
        let velocity = moved / self.dt;
        if !velocity.is_finite() {
            return Vec3::ZERO;
        }
        // Far out the rounding of positions feigns motion that the frames around do not show,
        // but only along the coordinates that dwarf it; keep the axes that still show motion.
        let feigned = error * (0.5 * f32::EPSILON / self.dt);
        let velocity = Vec3::select(velocity.abs().cmpgt(feigned), velocity, Vec3::ZERO);
        // By more than sound travels: a jump, which is what most likely shifted the origin.
        if velocity.distance(smoothed) > self.sound_speed {
            return Vec3::ZERO;
        }
        smoothed.lerp(velocity, alpha)
    }
}

/// One binding per logical playback slot. The first listener in scene order
/// wins. Removing a bound source stops that generation, not a later occupant.
pub struct AudioScene {
    pub control: AudioControl,
    pub bindings: Box<[Binding]>,
    pub listener: Listener,
    pub next: usize,
    /// When `> 0.0`, derive smoothed Doppler velocities from `Transform` deltas divided by
    /// `doppler_dt` whenever a listener/source leaves its explicit `velocity == Vec3::ZERO`.
    pub doppler_dt: f32,
    /// Exponential smoothing alpha in `(0, 1]` for derived Doppler velocities (default `0.25`).
    pub doppler_smoothing: f32,
    pub prev_listener_pos: Option<Vec3>,
    pub smoothed_listener_vel: Vec3,
    /// Last synced [`Scene::origin_generation`] to suppress Doppler spikes on floating-origin rebase.
    pub origin_generation: u64,
    /// Last synced [`Scene::origin`] used to compute atomic origin-shift deltas.
    pub origin: [f64; 3],
    /// Whether `origin_generation` / `origin` have been initialized from a scene sync.
    pub synced: bool,
    /// Accumulated floating-origin delta waiting to cross the audio command queue atomically.
    pub pending_origin_shift: Vec3,
    /// Consecutive atomic deferrals under transient queue pressure (capped at 1 to prevent starvation).
    pub defer_count: u8,
    #[cfg(feature = "audio-occlusion")]
    pub occlusion_cache: OcclusionCacheConfig,
    /// Caller-incremented epoch bumped whenever doors/moving colliders change.
    #[cfg(feature = "audio-occlusion")]
    pub obstruction_epoch: u64,
    #[cfg(feature = "audio-occlusion")]
    pub occlusion_cursor: usize,
    #[cfg(feature = "audio-occlusion")]
    pub occlusion_stats: OcclusionStats,
    /// Reusable index scratch buffer (zero steady-state allocations).
    pub order_scratch: Vec<usize>,
}

impl AudioScene {
    pub fn new(control: AudioControl) -> Self {
        let cap = control.live.len();
        Self {
            bindings: vec![Binding::default(); cap].into_boxed_slice(),
            control,
            listener: Listener::default(),
            next: 0,
            doppler_dt: 0.0,
            doppler_smoothing: 0.25,
            prev_listener_pos: None,
            smoothed_listener_vel: Vec3::ZERO,
            origin_generation: 0,
            origin: [0.0; 3],
            synced: false,
            pending_origin_shift: Vec3::ZERO,
            defer_count: 0,
            #[cfg(feature = "audio-occlusion")]
            occlusion_cache: OcclusionCacheConfig::default(),
            #[cfg(feature = "audio-occlusion")]
            obstruction_epoch: 0,
            #[cfg(feature = "audio-occlusion")]
            occlusion_cursor: 0,
            #[cfg(feature = "audio-occlusion")]
            occlusion_stats: OcclusionStats::default(),
            order_scratch: Vec::with_capacity(cap),
        }
    }

    pub fn listener_pose(scene: &Scene) -> Listener {
        let Some((object, &AudioListener(mut listener))) = scene.iter::<AudioListener>().next()
        else {
            return Listener::default();
        };
        if let Some(world) = scene.world_matrix(object) {
            listener.position = world.transform_point3(listener.position);
            // Rebuild rigid axes: parent scale/shear must not skew the panner.
            if let Some(back) = world.transform_vector3(Vec3::Z).try_normalize()
                && let Some(right) = world.transform_vector3(Vec3::Y).cross(back).try_normalize()
            {
                let basis = Mat3::from_cols(right, back.cross(right), back);
                listener.rotation = Quat::from_mat3(&basis).normalize() * listener.rotation;
            }
        }
        listener
    }

    pub fn sync(&mut self, scene: &Scene) -> Result<(), AudioError> {
        self.extract(scene, |_, _, _| 1.)
    }

    /// Increment [`Self::obstruction_epoch`] when doors or dynamic occluders move so cached
    /// occlusion entries refresh on the next [`Self::sync_occluded`].
    #[cfg(feature = "audio-occlusion")]
    pub fn bump_obstruction_epoch(&mut self) -> u64 {
        self.obstruction_epoch = self.obstruction_epoch.wrapping_add(1);
        self.obstruction_epoch
    }

    #[cfg(feature = "audio-occlusion")]
    pub fn sync_occluded(
        &mut self,
        scene: &Scene,
        world: &crate::physics::SpatialWorld,
    ) -> Result<(), AudioError> {
        let cfg = self.occlusion_cache;
        let epoch = self.obstruction_epoch;
        let eps_sq = cfg.position_epsilon.max(0.) * cfg.position_epsilon.max(0.);
        let cull_thresh = cfg.cull_gain_threshold.max(0.);
        let max_gain = cfg.max_source_gain.max(0.);
        let mut stats = OcclusionStats::default();
        let mut first_waiting = None;
        let start = self.occlusion_cursor;
        let obstructions = scene.components.get::<Occlusion>();
        let res = self.extract_ordered(scene, start, true, |binding, object, origin, emitter| {
            let position = emitter.position;
            let probe = binding.occlusion_probe.take();
            let Some(obstruction) = obstructions.and_then(|column| column.get(object)) else {
                binding.cached_occlusion = None;
                return 1.;
            };
            let delta = position - origin;
            // Under opt-in caching, skip occlusion rays for effectively silent distant emitters.
            if cfg.enabled && cull_thresh > 0. && emitter.rolloff > 0. {
                let ref_dist = emitter.reference_distance.max(0.001);
                let dist = delta.length();
                let denom = ref_dist + emitter.rolloff * (dist - ref_dist).max(0.);
                if max_gain * (ref_dist / denom.max(1e-6)) < cull_thresh {
                    stats.cache_hits += 1;
                    return binding.cached_occlusion.map_or(1., |c| c.3);
                }
            }
            if cfg.enabled
                && let Some((c_orig, c_pos, c_epoch, c_gain)) = binding.cached_occlusion
                && c_epoch == epoch
                && origin.distance_squared(c_orig) <= eps_sq
                && position.distance_squared(c_pos) <= eps_sq
            {
                stats.cache_hits += 1;
                return c_gain;
            }
            let left = cfg.ray_budget.saturating_sub(stats.rays_cast);
            if left == 0 {
                stats.deferred += 1;
                binding.occlusion_probe = probe;
                let Some(cached) = binding.cached_occlusion else {
                    return probe.map_or(1., |probe| probe.gain(obstruction.transmission));
                };
                first_waiting.get_or_insert(object);
                return cached.3;
            }
            let radius = obstruction.radius;
            let axis = (radius.is_finite() && radius > 0.)
                .then(|| delta.try_normalize())
                .flatten();
            // The one ray to the centre must not meet a radius that is no number.
            let (needed, radius) = if axis.is_some() { (5, radius) } else { (1, 0.) };
            let mut probe = probe
                .filter(|probe| probe.rays < needed)
                .unwrap_or(OcclusionProbe {
                    origin,
                    position,
                    epoch,
                    rays: 0,
                    hits: 0,
                });
            let rays = (needed - probe.rays).min(u32::try_from(left).unwrap_or(u32::MAX));
            let (u, v) = axis.map_or_else(Default::default, |a| a.any_orthonormal_pair());
            let offsets = [Vec3::ZERO, u, -u, v, -v];
            for &offset in offsets.iter().skip(probe.rays as usize).take(rays as usize) {
                let ray = delta + offset * radius;
                let length = ray.length();
                let blocked = length > 0.
                    && world.raycast_any(origin, ray, length.next_down(), obstruction.filter);
                probe.hits += u32::from(blocked);
            }
            probe.rays += rays;
            stats.rays_cast += rays as usize;
            let gain = probe.gain(obstruction.transmission);
            if probe.rays < needed {
                stats.deferred += 1;
                binding.occlusion_probe = Some(probe);
                return binding.cached_occlusion.map_or(gain, |c| {
                    first_waiting.get_or_insert(object);
                    c.3
                });
            }
            binding.cached_occlusion = Some((probe.origin, probe.position, probe.epoch, gain));
            gain
        });
        // Resume at the first source that waited. Stepping by the number checked would jump over
        // a wide source that cheaper ones behind it overtook. `QueueFull` comes after the checks,
        // so it must not hold the turn either.
        if let Some(object) = first_waiting
            && let Some(sources) = scene.components.get::<AudioSource>()
            && let Some(row) = sources.index(object)
        {
            self.occlusion_cursor = row;
        }
        self.occlusion_stats = stats;
        res
    }

    /// Unchanged poses cost no queue traffic. On `QueueFull`, call again next
    /// frame: retry the blocked slot first, coalescing intervening movement.
    pub fn extract(
        &mut self,
        scene: &Scene,
        mut transmission: impl FnMut(Object, Vec3, Vec3) -> f32,
    ) -> Result<(), AudioError> {
        self.extract_with_binding(scene, |_, object, origin, pos| {
            transmission(object, origin, pos)
        })
    }

    pub fn extract_with_binding(
        &mut self,
        scene: &Scene,
        mut transmission: impl FnMut(&mut Binding, Object, Vec3, Vec3) -> f32,
    ) -> Result<(), AudioError> {
        self.extract_with_binding_offset(scene, 0, |binding, object, origin, emitter| {
            transmission(binding, object, origin, emitter.position)
        })
    }

    pub fn extract_with_binding_offset(
        &mut self,
        scene: &Scene,
        start_offset: usize,
        transmission: impl FnMut(&mut Binding, Object, Vec3, &crate::audio::spatial::Emitter) -> f32,
    ) -> Result<(), AudioError> {
        self.extract_ordered(scene, start_offset, false, transmission)
    }

    /// Single-column extraction pass. When `prioritize_uncached` is true, newly spawned/uncached
    /// sources evaluate before rotated cached loops so fresh one-shots never get deferred behind
    /// cached ambience when `ray_budget` is tight.
    pub fn extract_ordered(
        &mut self,
        scene: &Scene,
        start_offset: usize,
        prioritize_uncached: bool,
        mut transmission: impl FnMut(&mut Binding, Object, Vec3, &crate::audio::spatial::Emitter) -> f32,
    ) -> Result<(), AudioError> {
        self.control.collect();
        let mut listener = Self::listener_pose(scene);
        let derive_vel = self.doppler_dt > 0.0 && self.doppler_dt.is_finite();
        let mut shifted = None;
        if !self.synced {
            self.origin_generation = scene.origin_generation;
            self.origin = scene.origin;
            self.synced = true;
        } else if scene.origin_generation != self.origin_generation {
            let shift = Vec3::new(
                (self.origin[0] - scene.origin[0]) as f32,
                (self.origin[1] - scene.origin[1]) as f32,
                (self.origin[2] - scene.origin[2]) as f32,
            );
            if shift.is_finite() {
                self.pending_origin_shift += shift;
            }
            self.origin_generation = scene.origin_generation;
            self.origin = scene.origin;
            shifted = Some(OriginShift {
                shift,
                dt: self.doppler_dt,
                sound_speed: listener.sound_speed,
            });
            if !derive_vel {
                self.prev_listener_pos = None;
                self.smoothed_listener_vel = Vec3::ZERO;
            }
            for binding in &mut self.bindings {
                if !derive_vel {
                    binding.prev_position = None;
                    binding.smoothed_velocity = Vec3::ZERO;
                }
                // The walls moved along, so what is known of them holds.
                #[cfg(feature = "audio-occlusion")]
                {
                    if let Some((origin, position, ..)) = &mut binding.cached_occlusion {
                        *origin += shift;
                        *position += shift;
                    }
                    if let Some(probe) = &mut binding.occlusion_probe {
                        probe.origin += shift;
                        probe.position += shift;
                    }
                }
            }
        }
        let alpha = if self.doppler_smoothing.is_finite() {
            self.doppler_smoothing.clamp(0.01, 1.0)
        } else {
            0.35
        };
        if derive_vel {
            if listener.velocity == Vec3::ZERO {
                if let Some(prev) = self.prev_listener_pos {
                    let now = listener.position;
                    let smoothed = self.smoothed_listener_vel;
                    self.smoothed_listener_vel = match &shifted {
                        None => smoothed.lerp((now - prev) / self.doppler_dt, alpha),
                        Some(shift) => {
                            let ear = scene.iter::<AudioListener>().next();
                            let anchored = ear.is_some_and(|(id, _)| scene.is_anchored(id));
                            shift.velocity(prev, now, anchored, smoothed, alpha)
                        }
                    };
                }
                listener.velocity = self.smoothed_listener_vel;
            }
            self.prev_listener_pos = Some(listener.position);
        }

        for binding in &mut self.bindings {
            binding.desired = None;
        }

        if let Some(col) = scene.components.get::<AudioSource>() {
            let total = col.values.len();
            if total > 0 {
                let start = start_offset % total;
                self.order_scratch.clear();
                #[cfg(feature = "audio-occlusion")]
                if prioritize_uncached {
                    // Pass 1: newly spawned / uncached sources first!
                    for k in 0..total {
                        let idx = (start + k) % total;
                        let h = col.values[idx].handle;
                        if !self.control.contains(h) {
                            continue;
                        }
                        let b = &self.bindings[h.slot];
                        if b.handle != Some(h) || b.cached_occlusion.is_none() {
                            self.order_scratch.push(idx);
                        }
                    }
                    // Pass 2: rotated cached sources
                    for k in 0..total {
                        let idx = (start + k) % total;
                        let h = col.values[idx].handle;
                        if !self.control.contains(h) {
                            continue;
                        }
                        let b = &self.bindings[h.slot];
                        if b.handle == Some(h) && b.cached_occlusion.is_some() {
                            self.order_scratch.push(idx);
                        }
                    }
                } else {
                    for k in 0..total {
                        let idx = (start + k) % total;
                        if self.control.contains(col.values[idx].handle) {
                            self.order_scratch.push(idx);
                        }
                    }
                }
                #[cfg(not(feature = "audio-occlusion"))]
                {
                    let _ = prioritize_uncached;
                    for k in 0..total {
                        self.order_scratch.push((start + k) % total);
                    }
                }

                for i in 0..self.order_scratch.len() {
                    let idx = self.order_scratch[i];
                    let object = col.ids[idx];
                    let source = col.values[idx];
                    let h = source.handle;
                    if !self.control.contains(h) {
                        continue;
                    }
                    let binding = &mut self.bindings[h.slot];
                    if binding.handle != Some(h) {
                        *binding = Binding {
                            handle: Some(h),
                            ..Default::default()
                        };
                    }
                    let mut emitter = source.emitter;
                    if let Some(world) = scene.world_matrix(object) {
                        emitter.position = world.transform_point3(emitter.position);
                        if derive_vel {
                            if emitter.velocity == Vec3::ZERO {
                                if let Some(prev) = binding.prev_position {
                                    let now = emitter.position;
                                    let smoothed = binding.smoothed_velocity;
                                    binding.smoothed_velocity = match &shifted {
                                        None => {
                                            smoothed.lerp((now - prev) / self.doppler_dt, alpha)
                                        }
                                        Some(shift) => {
                                            let anchored = scene.is_anchored(object);
                                            shift.velocity(prev, now, anchored, smoothed, alpha)
                                        }
                                    };
                                }
                                emitter.velocity = binding.smoothed_velocity;
                            }
                            binding.prev_position = Some(emitter.position);
                        }
                        let gain = transmission(binding, object, listener.position, &emitter);
                        binding.desired = Some((emitter, gain));
                    } else {
                        binding.desired = binding.sent.or(Some((emitter, 0.)));
                        if shifted.is_some() {
                            binding.prev_position = None;
                            binding.smoothed_velocity = Vec3::ZERO;
                        }
                    }
                }
            }
        }

        if !self.pending_origin_shift.is_finite() {
            self.pending_origin_shift = Vec3::ZERO;
        }
        let shift = self.pending_origin_shift;
        let has_shift = shift != Vec3::ZERO;
        let mut dirty = usize::from(has_shift);
        let mut shifted_listener = self.listener;
        if has_shift {
            shifted_listener.position += shift;
        }
        if listener != shifted_listener {
            dirty += 1;
        }
        for binding in &mut self.bindings {
            if let Some(h) = binding.handle {
                if !self.control.contains(h) {
                    *binding = Binding::default();
                } else if let Some(desired) = binding.desired {
                    let mut sent = binding.sent;
                    if has_shift && let Some((emitter, _)) = &mut sent {
                        emitter.position += shift;
                    }
                    if sent != Some(desired) {
                        dirty += 1;
                    }
                } else {
                    dirty += 1;
                }
            }
        }
        if dirty == 0 {
            self.defer_count = 0;
            return Ok(());
        }
        if self.control.commands.is_abandoned() {
            return Err(AudioError::Disconnected);
        }
        let free_slots = self.control.commands.slots();
        let queue_cap = self.control.commands.buffer().capacity();
        // Avoid splitting listener and spatial voices across epochs on transient queue pressure:
        // defer one frame when the full batch fits the empty queue, falling back next tick if still busy.
        if dirty > free_slots && dirty <= queue_cap && self.defer_count == 0 {
            self.defer_count = 1;
            return Err(AudioError::QueueFull);
        }
        if has_shift {
            self.control.send(AudioCommand::ShiftOrigin(shift))?;
            self.listener.position += shift;
            for binding in &mut self.bindings {
                if let Some((emitter, _)) = &mut binding.sent {
                    emitter.position += shift;
                }
            }
            self.pending_origin_shift = Vec3::ZERO;
        }

        let count = self.bindings.len() + 1;
        for _ in 0..count {
            if self.next == 0 {
                if listener != self.listener {
                    self.control.send(AudioCommand::Listener(listener))?;
                    self.listener = listener;
                }
            } else {
                let binding = &mut self.bindings[self.next - 1];
                if let Some(h) = binding.handle {
                    if !self.control.contains(h) {
                        *binding = Binding::default();
                    } else if let Some((emitter, gain)) = binding.desired {
                        if binding.sent != binding.desired {
                            self.control.send(AudioCommand::Spatial(h, emitter, gain))?;
                            binding.sent = binding.desired;
                        }
                    } else {
                        self.control.send(AudioCommand::Stop(h))?;
                        *binding = Binding::default();
                    }
                }
            }
            self.next = (self.next + 1) % count;
        }
        self.defer_count = 0;
        Ok(())
    }
}
