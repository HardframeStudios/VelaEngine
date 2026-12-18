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

#[derive(Clone, Default)]
pub struct Binding {
    pub handle: Option<AudioHandle>,
    pub sent: Option<(Emitter, f32)>,
    pub desired: Option<(Emitter, f32)>,
}

/// One binding per logical playback slot. The first listener in scene order
/// wins. Removing a bound source stops that generation, not a later occupant.
pub struct AudioScene {
    pub control: AudioControl,
    pub bindings: Box<[Binding]>,
    pub listener: Listener,
    pub next: usize,
}
impl AudioScene {
    pub fn new(control: AudioControl) -> Self {
        Self {
            bindings: vec![Binding::default(); control.live.len()].into_boxed_slice(),
            control,
            listener: Listener::default(),
            next: 0,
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

    #[cfg(feature = "audio-occlusion")]
    pub fn sync_occluded(
        &mut self,
        scene: &Scene,
        world: &crate::physics::SpatialWorld,
    ) -> Result<(), AudioError> {
        self.extract(scene, |object, origin, position| {
            let Some(obstruction) = scene.get::<Occlusion>(object) else {
                return 1.;
            };
            let delta = position - origin;
            let blocked = |ray: Vec3| {
                let length = ray.length();
                length > 0.
                    && world
                        .raycast(origin, ray, length.next_down(), obstruction.filter)
                        .is_some()
            };
            let radius = obstruction.radius;
            let mut hits = u32::from(blocked(delta));
            let mut rays = 1;
            if radius.is_finite()
                && radius > 0.
                && let Some(axis) = delta.try_normalize()
            {
                let (u, v) = axis.any_orthonormal_pair();
                for offset in [u, -u, v, -v] {
                    hits += u32::from(blocked(delta + offset * radius));
                }
                rays = 5;
            }
            if hits == 0 {
                return 1.;
            }
            let t = obstruction.transmission.clamp(0., 1.);
            // Equal-area samples represent independent patches of the source.
            // Average power, not amplitude, for partially visible emitters.
            if hits == rays {
                t
            } else {
                (1. - (1. - t * t) * hits as f32 / rays as f32).sqrt()
            }
        })
    }

    /// Unchanged poses cost no queue traffic. On `QueueFull`, call again next
    /// frame: retry the blocked slot first, coalescing intervening movement.
    pub fn extract(
        &mut self,
        scene: &Scene,
        mut transmission: impl FnMut(Object, Vec3, Vec3) -> f32,
    ) -> Result<(), AudioError> {
        self.control.collect();
        let listener = Self::listener_pose(scene);
        for binding in &mut self.bindings {
            binding.desired = None;
        }
        for (object, source) in scene.iter::<AudioSource>() {
            let h = source.handle;
            if !self.control.contains(h) {
                continue;
            }
            let binding = &mut self.bindings[h.slot];
            if binding.handle != Some(h) {
                binding.handle = Some(h);
                binding.sent = None;
            }
            let mut emitter = source.emitter;
            if let Some(world) = scene.world_matrix(object) {
                emitter.position = world.transform_point3(emitter.position);
                let gain = transmission(object, listener.position, emitter.position);
                binding.desired = Some((emitter, gain));
            } else {
                binding.desired = binding.sent.or(Some((emitter, 0.)));
            }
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
        Ok(())
    }
}
