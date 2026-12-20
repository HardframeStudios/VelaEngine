use crate::{AnimationError, Result};
use glam::Vec3;
#[cfg(feature = "skinning")]
use {
    crate::Pose,
    glam::{Mat3, Mat4, Vec4},
};

#[derive(Clone, Copy, Default, Debug)]
pub struct SurfacePoint {
    pub position: Vec3,
    pub normal: Vec3,
}

#[cfg(feature = "morph-targets")]
#[derive(Debug, Default)]
pub struct MorphTargets {
    pub vertices: usize,
    /// Target-major position and normal offsets, applied before skinning.
    pub deltas: Vec<SurfacePoint>,
}
#[cfg(feature = "morph-targets")]
impl MorphTargets {
    pub fn apply(
        &self,
        weights: &[f32],
        base: &[SurfacePoint],
        out: &mut [SurfacePoint],
    ) -> Result<()> {
        if base.len() != self.vertices
            || out.len() != base.len()
            || self.vertices == 0
            || self.vertices.checked_mul(weights.len()) != Some(self.deltas.len())
        {
            return Err(AnimationError::Mesh);
        }
        out.copy_from_slice(base);
        for (&w, deltas) in weights.iter().zip(self.deltas.chunks_exact(self.vertices)) {
            if w == 0. {
                continue;
            }
            for (p, d) in out.iter_mut().zip(deltas) {
                p.position += d.position * w;
                p.normal += d.normal * w;
            }
        }
        for p in out {
            p.normal = p.normal.normalize_or(Vec3::Y);
        }
        Ok(())
    }
}

#[cfg(feature = "skinning")]
#[derive(Clone, Copy, Debug)]
pub struct Influence {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}
#[cfg(feature = "skinning")]
impl Influence {
    pub fn normalized(self, count: usize) -> Result<Self> {
        let weights = Vec4::from_array(self.weights);
        let sum = weights.element_sum();
        if !sum.is_finite()
            || sum <= 0.
            || weights.min_element() < 0.
            || self.joints.iter().any(|&j| j as usize >= count)
        {
            return Err(AnimationError::Skin);
        }
        Ok(Self {
            weights: (weights / sum).to_array(),
            ..self
        })
    }
    /// CPU reference for four normalized influences. The inverse transpose
    /// preserves normals under nonuniform scale; degenerate blends use a fallback.
    pub fn deform(self, p: SurfacePoint, bones: &[Mat4]) -> Result<SurfacePoint> {
        let mut m = Mat4::ZERO;
        for (i, w) in self.joints.into_iter().zip(self.weights) {
            m += *bones.get(i as usize).ok_or(AnimationError::Skin)? * w;
        }
        let linear = Mat3::from_mat4(m);
        // Test conditioning relative to the largest coefficient, not world units.
        let scale = linear
            .x_axis
            .abs()
            .max(linear.y_axis.abs())
            .max(linear.z_axis.abs())
            .max_element();
        let linear = linear * scale.max(f32::MIN_POSITIVE).recip();
        let normal = if linear.determinant().abs() > 1e-10 {
            linear.inverse().transpose() * p.normal
        } else {
            linear * p.normal
        };
        Ok(SurfacePoint {
            position: m.transform_point3(p.position),
            normal: normal.normalize_or(Vec3::Y),
        })
    }
}
#[cfg(feature = "skinning")]
#[derive(Debug)]
pub struct Skin {
    /// Local palette order is independent of skeleton traversal order.
    pub joints: Vec<u32>,
    pub inverse_bind: Vec<Mat4>,
}
#[cfg(feature = "skinning")]
impl Skin {
    /// Build inverse binds for a procedural rig in its rest pose.
    pub fn bind(rest: &Pose, joints: Vec<u32>, mesh_world: Mat4) -> Result<Self> {
        if !Self::invertible(mesh_world) {
            return Err(AnimationError::Transform);
        }
        let mut inverse_bind = Vec::with_capacity(joints.len());
        for &j in &joints {
            let m = rest.world.get(j as usize).ok_or(AnimationError::Target)?;
            if !Self::invertible(*m) {
                return Err(AnimationError::Transform);
            }
            let bind = m.inverse() * mesh_world;
            if !Self::invertible(bind) {
                return Err(AnimationError::Transform);
            }
            inverse_bind.push(bind);
        }
        Ok(Self {
            joints,
            inverse_bind,
        })
    }
    #[inline]
    pub fn invertible(m: Mat4) -> bool {
        // For affine binds the determinant only depends on the linear part.
        // Check the translation/row separately; they can be invalid even at unit scale.
        let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
        if x.w == 0. && y.w == 0. && z.w == 0. && m.w_axis.w == 1. {
            // Same operation order as `Mat3::from_mat4(m).determinant()`:
            // determinant = x . (y cross z).
            let det = ((x.x * (y.y * z.z - y.z * z.y)) + (x.y * (y.z * z.x - y.x * z.z)))
                + (x.z * (y.x * z.y - y.y * z.x));
            det.is_finite() && det != 0. && m.w_axis.is_finite()
        } else {
            let det = m.determinant();
            det.is_finite() && det != 0. && m.is_finite()
        }
    }
}
#[cfg(feature = "skinning")]
#[derive(Debug)]
pub struct BonePalette {
    pub current: Vec<Mat4>,
    pub previous: Vec<Mat4>,
    /// Reused so a failed update cannot corrupt either displayed frame.
    pub staging: Vec<Mat4>,
    pub initialized: bool,
}
#[cfg(feature = "skinning")]
impl BonePalette {
    pub fn new(count: usize) -> Self {
        Self {
            current: vec![Mat4::IDENTITY; count],
            previous: vec![Mat4::IDENTITY; count],
            staging: vec![Mat4::IDENTITY; count],
            initialized: false,
        }
    }
    /// Call once per displayed frame, not per view. Pass `None` on a held LOD
    /// frame; reset `initialized` on a cut or when returning from invisibility.
    pub fn update(&mut self, skin: &Skin, pose: Option<&Pose>, mesh_world: Mat4) -> Result<()> {
        if self.previous.len() != self.current.len() || self.staging.len() != self.current.len() {
            return Err(AnimationError::Skin);
        }
        let Some(pose) = pose else {
            self.previous.copy_from_slice(&self.current);
            return Ok(());
        };
        if skin.joints.len() != self.current.len() || skin.inverse_bind.len() != self.current.len()
        {
            return Err(AnimationError::Skin);
        }
        // Already in mesh space for rigs sharing the actor's origin.
        let inv = if mesh_world == Mat4::IDENTITY {
            None
        } else if Skin::invertible(mesh_world) {
            Some(mesh_world.inverse())
        } else {
            return Err(AnimationError::Transform);
        };
        for ((dst, &j), &bind) in self
            .staging
            .iter_mut()
            .zip(&skin.joints)
            .zip(&skin.inverse_bind)
        {
            let &world = pose.world.get(j as usize).ok_or(AnimationError::Skin)?;
            if !Skin::invertible(bind) {
                return Err(AnimationError::Transform);
            }
            let bone = inv.map_or(world, |m| m * world) * bind;
            let finite = bone.x_axis.is_finite_mask()
                & bone.y_axis.is_finite_mask()
                & bone.z_axis.is_finite_mask()
                & bone.w_axis.is_finite_mask();
            if !finite.all() {
                return Err(AnimationError::Transform);
            }
            *dst = bone;
        }
        std::mem::swap(&mut self.current, &mut self.previous);
        std::mem::swap(&mut self.current, &mut self.staging);
        if !self.initialized {
            self.previous.copy_from_slice(&self.current);
            self.initialized = true;
        }
        Ok(())
    }

    /// Fast-path update for immutable skins already validated via [`Skin::bind`] or `.vanim` load,
    /// avoiding per-bone 3x3 determinant checks every frame.
    pub fn update_trusted(
        &mut self,
        skin: &Skin,
        pose: Option<&Pose>,
        mesh_world: Mat4,
    ) -> Result<()> {
        if self.previous.len() != self.current.len() || self.staging.len() != self.current.len() {
            return Err(AnimationError::Skin);
        }
        let Some(pose) = pose else {
            self.previous.copy_from_slice(&self.current);
            return Ok(());
        };
        if skin.joints.len() != self.current.len() || skin.inverse_bind.len() != self.current.len()
        {
            return Err(AnimationError::Skin);
        }
        let inv = if mesh_world == Mat4::IDENTITY {
            None
        } else if Skin::invertible(mesh_world) {
            Some(mesh_world.inverse())
        } else {
            return Err(AnimationError::Transform);
        };
        for ((dst, &j), &bind) in self
            .staging
            .iter_mut()
            .zip(&skin.joints)
            .zip(&skin.inverse_bind)
        {
            let &world = pose.world.get(j as usize).ok_or(AnimationError::Skin)?;
            *dst = inv.map_or(world, |m| m * world) * bind;
        }
        std::mem::swap(&mut self.current, &mut self.previous);
        std::mem::swap(&mut self.current, &mut self.staging);
        if !self.initialized {
            self.previous.copy_from_slice(&self.current);
            self.initialized = true;
        }
        Ok(())
    }
}
