//! Share an immutable skeleton and clips across players. Evaluate one [`Pose`]
//! per distinct playback state, then borrow it for any number of skins or followers.
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

pub mod compiled;
pub use compiled::*;
pub mod track;
pub use track::*;
#[cfg(feature = "blending")]
pub mod mixer;
#[cfg(feature = "blending")]
pub use mixer::*;
#[cfg(feature = "root-motion")]
pub mod motion;
#[cfg(feature = "root-motion")]
pub use motion::*;
#[cfg(feature = "state-machine")]
pub mod state;
#[cfg(feature = "state-machine")]
pub use state::*;
#[cfg(any(feature = "skinning", feature = "morph-targets"))]
pub mod deform;
#[cfg(any(feature = "skinning", feature = "morph-targets"))]
pub use deform::*;
#[cfg(feature = "archive")]
pub mod archive;
#[cfg(feature = "collision")]
pub use vela_physics as collision;
#[cfg(feature = "collision")]
impl vela_physics::JointTransforms for Pose {
    fn joint_matrix(&self, joint: usize) -> Option<Mat4> {
        self.world.get(joint).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationError {
    Hierarchy,
    Transform,
    Track,
    Target,
    Skin,
    Mesh,
    Archive,
    Limit {
        kind: &'static str,
        value: u64,
        limit: u64,
    },
}
impl std::fmt::Display for AnimationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Limit { kind, value, limit } => {
                write!(f, "animation {kind} {value} exceeds limit {limit}")
            }
            _ => write!(f, "invalid animation {self:?}"),
        }
    }
}
impl std::error::Error for AnimationError {}
pub type Result<T, E = AnimationError> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug)]
pub struct Local {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}
impl Default for Local {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}
impl Local {
    pub fn matrix(self) -> Mat4 {
        if self.scale == Vec3::ONE {
            Mat4::from_rotation_translation(self.rotation, self.translation)
        } else {
            Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
        }
    }
}
#[derive(Debug, Default)]
pub struct Joint {
    pub name: String,
    pub parent: Option<u32>,
    pub rest: Local,
}
#[derive(Debug, Default)]
pub struct Skeleton {
    /// Parent-first, including non-deforming helper nodes.
    pub joints: Vec<Joint>,
    #[cfg(feature = "morph-targets")]
    pub weights: Vec<f32>,
}
impl Skeleton {
    pub fn new(joints: Vec<Joint>) -> Result<Self> {
        for (i, j) in joints.iter().enumerate() {
            if j.parent.is_some_and(|p| p as usize >= i) {
                return Err(AnimationError::Hierarchy);
            }
            if !j.rest.translation.is_finite()
                || !j.rest.scale.is_finite()
                || !j.rest.rotation.is_normalized()
            {
                return Err(AnimationError::Transform);
            }
        }
        Ok(Self {
            joints,
            #[cfg(feature = "morph-targets")]
            weights: Vec::default(),
        })
    }

    /// Find the first joint matching `name`.
    pub fn find_joint(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name)
    }

    /// Build a per-joint boolean mask selecting `root_joint` and all of its descendants
    /// in a single O(J) forward pass (exploiting parent-first joint ordering).
    pub fn subtree_mask(&self, root_joint: usize) -> Vec<bool> {
        let mut mask = vec![false; self.joints.len()];
        if root_joint >= self.joints.len() {
            return mask;
        }
        mask[root_joint] = true;
        for i in (root_joint + 1)..self.joints.len() {
            if let Some(p) = self.joints[i].parent
                && mask[p as usize]
            {
                mask[i] = true;
            }
        }
        mask
    }

    /// Build a float layer mask (`1.0` inside `root_joint`'s subtree, `0.0` outside).
    pub fn subtree_weights(&self, root_joint: usize) -> Vec<f32> {
        self.subtree_mask(root_joint)
            .into_iter()
            .map(|on| if on { 1. } else { 0. })
            .collect()
    }
}
#[derive(Debug)]
pub struct Pose {
    pub skeleton: Arc<Skeleton>,
    pub local: Vec<Local>,
    pub world: Vec<Mat4>,
    #[cfg(feature = "morph-targets")]
    pub weights: Vec<f32>,
}
impl Pose {
    pub fn new(skeleton: Arc<Skeleton>) -> Self {
        let mut pose = Self {
            local: skeleton.joints.iter().map(|j| j.rest).collect(),
            world: vec![Mat4::IDENTITY; skeleton.joints.len()],
            #[cfg(feature = "morph-targets")]
            weights: skeleton.weights.clone(),
            skeleton,
        };
        pose.compose();
        pose
    }
    pub fn reset(&mut self) {
        for (l, j) in self.local.iter_mut().zip(&self.skeleton.joints) {
            *l = j.rest;
        }
        #[cfg(feature = "morph-targets")]
        self.weights.copy_from_slice(&self.skeleton.weights);
    }
    /// Run after local sampling, blending and any procedural overrides.
    pub fn compose(&mut self) {
        for (i, (local, joint)) in self.local.iter().zip(&self.skeleton.joints).enumerate() {
            let m = local.matrix();
            self.world[i] = joint.parent.map_or(m, |p| self.world[p as usize] * m);
        }
    }

    /// Traverse joints in parent-first topological order. For each joint `i`, `visit` receives
    /// `(joint_index, parent_index, parent_world, &mut local[i])`. Returning `Some(world_mat)`
    /// writes `self.world[i]` directly (zero inverse/re-compose overhead for full-body ragdolls);
    /// returning `None` composes `parent_world * local[i].matrix()`.
    pub fn solve_topological(
        &mut self,
        mut visit: impl FnMut(usize, Option<usize>, Mat4, &mut Local) -> Option<Mat4>,
    ) {
        let joints = &self.skeleton.joints;
        for i in 0..joints.len() {
            let parent = joints[i].parent.map(|p| p as usize);
            let parent_world = parent.map_or(Mat4::IDENTITY, |p| self.world[p]);
            let local = &mut self.local[i];
            self.world[i] = match visit(i, parent, parent_world, local) {
                Some(world) => world,
                None => parent_world * local.matrix(),
            };
        }
    }

    /// Set a joint's model-space matrix directly and synchronize its parent-relative `local` TRS
    /// from the already-composed `self.world[parent]`. Safe to call down a parent-first chain
    /// without an external caller-side scratch buffer.
    pub fn set_world_from_chain(&mut self, joint: usize, target_world: Mat4) -> Result<()> {
        if joint >= self.world.len() || !target_world.is_finite() {
            return Err(AnimationError::Target);
        }
        if target_world.determinant().abs() <= 1e-12 {
            return Err(AnimationError::Target);
        }
        let parent_world = self.skeleton.joints[joint]
            .parent
            .map_or(Mat4::IDENTITY, |p| self.world[p as usize]);
        self.world[joint] = target_world;
        if parent_world.is_finite() && parent_world.determinant().abs() > 1e-12 {
            let rel = parent_world.inverse() * target_world;
            if let Some(local) = decompose_local_safe(rel) {
                self.local[joint] = local;
            }
        }
        Ok(())
    }

    /// Re-derive all parent-relative `self.local` TRS entries from `self.world` in one pass
    /// (useful when transitioning from a direct-world ragdoll back into keyframe blending).
    pub fn sync_local_from_world(&mut self) {
        let joints = &self.skeleton.joints;
        for i in 0..joints.len() {
            let parent_world = joints[i]
                .parent
                .map_or(Mat4::IDENTITY, |p| self.world[p as usize]);
            if !parent_world.is_finite() || parent_world.determinant().abs() <= 1e-12 {
                continue;
            }
            let rel = parent_world.inverse() * self.world[i];
            if let Some(local) = decompose_local_safe(rel) {
                self.local[i] = local;
            }
        }
    }
}

/// Non-panicking TRS decomposition for arbitrary invertible affine matrices.
pub fn decompose_local_safe(m: Mat4) -> Option<Local> {
    if !m.is_finite() {
        return None;
    }
    let translation = m.w_axis.truncate();
    let c0 = m.x_axis.truncate();
    let c1 = m.y_axis.truncate();
    let c2 = m.z_axis.truncate();
    let mut sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();
    if sx <= 1e-8 || sy <= 1e-8 || sz <= 1e-8 {
        return None;
    }
    let det = c0.dot(c1.cross(c2));
    if !det.is_finite() || det.abs() <= 1e-12 {
        return None;
    }
    if det < 0.0 {
        sx = -sx;
    }
    let rot_mat = glam::Mat3::from_cols(c0 / sx, c1 / sy, c2 / sz);
    let rotation = Quat::from_mat3(&rot_mat).normalize();
    if !rotation.is_finite() {
        return None;
    }
    Some(Local {
        translation,
        rotation,
        scale: Vec3::new(sx, sy, sz),
    })
}

#[derive(Debug, Default)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub tracks: Vec<AnimationTrack>,
}
impl AnimationClip {
    pub fn new(name: impl Into<String>, mut tracks: Vec<AnimationTrack>) -> Self {
        let duration = tracks.iter().map(|t| t.duration).fold(0., f32::max);
        // Group linear rotation tracks contiguously so 4-wide SIMD slerp4 batches
        // hit 100% even when glTF channels arrive interleaved as (T, R, S, ...).
        tracks.sort_by_key(|t| {
            let linear_rot =
                t.channel == Channel::Rotation && t.interpolation == Interpolation::Linear;
            (!linear_rot, t.channel as u8, t.index)
        });
        Self {
            name: name.into(),
            duration,
            tracks,
        }
    }
    pub fn time(&self, seconds: f32, looping: bool) -> f32 {
        if !seconds.is_finite() || self.duration <= 0. {
            0.
        } else if looping {
            seconds.rem_euclid(self.duration)
        } else {
            seconds.clamp(0., self.duration)
        }
    }
    pub fn sample_local(&self, seconds: f32, pose: &mut Pose) -> Result<()> {
        pose.reset();
        let mut cursor = 0;
        let mut tracks = self.tracks.as_slice();
        while let Some((track, next)) = tracks.split_first() {
            #[cfg(all(
                feature = "simd",
                any(
                    all(target_arch = "aarch64", target_feature = "neon"),
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "wasm32", target_feature = "simd128"),
                )
            ))]
            if let Some((batch, rest)) = tracks.split_first_chunk::<4>()
                && batch.iter().all(batchable)
            {
                sample_rotation_batch(batch, seconds, &mut cursor, pose)?;
                tracks = rest;
                continue;
            }
            tracks = next;
            let v = track.sample_with_cursor(seconds, &mut cursor);
            let i = track.index as usize;
            match track.channel {
                Channel::Translation => {
                    pose.local
                        .get_mut(i)
                        .ok_or(AnimationError::Target)?
                        .translation = v.truncate()
                }
                Channel::Scale => {
                    pose.local.get_mut(i).ok_or(AnimationError::Target)?.scale = v.truncate()
                }
                Channel::Rotation => {
                    pose.local
                        .get_mut(i)
                        .ok_or(AnimationError::Target)?
                        .rotation = Quat::from_array(v.to_array())
                }
                #[cfg(feature = "morph-targets")]
                Channel::Weight => *pose.weights.get_mut(i).ok_or(AnimationError::Target)? = v.x,
            }
        }
        Ok(())
    }
    pub fn sample(&self, seconds: f32, pose: &mut Pose) -> Result<()> {
        self.sample_local(seconds, pose)?;
        pose.compose();
        Ok(())
    }
    /// Compile this clip into a self-contained [`CompiledClip`] with deduplicated timelines,
    /// packed constant channels, and interleaved 4-track rotation batches for crowd sampling.
    pub fn compile(&self) -> CompiledClip {
        CompiledClip::new(self)
    }
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
#[inline]
pub fn batchable(track: &AnimationTrack) -> bool {
    track.channel == Channel::Rotation
        && track.interpolation == Interpolation::Linear
        && track.tangents.is_none()
        && track.times.len() > 1
}

/// Sample four consecutive linear rotation tracks in clip order.
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
#[inline]
pub fn sample_rotation_batch(
    tracks: &[AnimationTrack; 4],
    seconds: f32,
    cursor: &mut usize,
    pose: &mut Pose,
) -> Result<()> {
    let mut a = [glam::Vec4::W; 4];
    let mut b = a;
    let mut u = [0.; 4];
    let mut boundary = [None; 4];
    for (i, track) in tracks.iter().enumerate() {
        let hi = track.interval(seconds, cursor);
        let lo = hi.saturating_sub(1);
        let start = track.values.decode(lo);
        if hi == 0 || hi == track.times.len() {
            boundary[i] = Some(start.normalize_or(glam::Vec4::W));
        } else {
            u[i] = (seconds - track.times[lo]) / (track.times[hi] - track.times[lo]);
            a[i] = start;
            b[i] = track.values.decode(hi);
        }
    }
    for ((track, value), endpoint) in tracks
        .iter()
        .zip(slerp4_raw(a, b, glam::Vec4::from_array(u)))
        .zip(boundary)
    {
        pose.local
            .get_mut(track.index as usize)
            .ok_or(AnimationError::Target)?
            .rotation = Quat::from_array(endpoint.unwrap_or(value).to_array());
    }
    Ok(())
}

/// External IK/ragdoll adapters read the composed pose and write local TRS (default)
/// or write `pose.world` directly when [`Self::writes_world`] returns `true`.
/// Bind joint indices once; the host owns simulation and actor transforms.
pub trait PoseSolver {
    fn solve(&mut self, pose: &mut Pose, actor_world: Mat4, dt: f32) -> Result<()>;

    /// Return `true` if [`Self::solve`] populates `pose.world` directly (e.g. via
    /// [`Pose::solve_topological`]), allowing [`Pose::solve`] to skip the redundant
    /// trailing [`Pose::compose`] pass across the whole skeleton.
    fn writes_world(&self) -> bool {
        false
    }
}
impl Pose {
    pub fn solve(&mut self, solver: &mut dyn PoseSolver, actor_world: Mat4, dt: f32) -> Result<()> {
        solver.solve(self, actor_world, dt)?;
        if !solver.writes_world() {
            self.compose();
        }
        Ok(())
    }
}
