//! Precompute once in bind space. A normalized skinned point is a convex
//! combination of points in the transformed joint boxes. Adding the weighted
//! target intervals *before* transforming keeps even negative morphs inside.
use super::{GpuSkin, SkinSource};
use crate::{
    animation::{AnimationError, BonePalette, Result},
    geometry::{Bounds, Mesh},
    scene::{Object, Scene},
};
use glam::{Affine3A, Mat4, Vec3};

pub struct SkinBounds {
    pub bones: usize,
    pub joints: Vec<(usize, Bounds)>,
    pub targets: Vec<Bounds>,
}
impl SkinBounds {
    pub fn new(input: &SkinSource<'_>) -> Result<Self> {
        let n = input.geometry.vertices().len();
        if input.bones > 65536
            || n == 0
            || input.influences.len() != if input.bones == 0 { 0 } else { n }
        {
            return Err(AnimationError::Mesh);
        }
        let empty = Vec3::splat(f32::INFINITY);
        let mut boxes = vec![(empty, -empty); input.bones.max(1)];
        for (i, v) in input.geometry.vertices().iter().enumerate() {
            let p = Vec3::from(v.position);
            let mut add = |j: usize| -> Result<()> {
                let (low, high) = boxes.get_mut(j).ok_or(AnimationError::Skin)?;
                *low = low.min(p);
                *high = high.max(p);
                Ok(())
            };
            if input.bones == 0 {
                add(0)?;
            } else {
                let f = input.influences[i].normalized(input.bones)?;
                for (joint, w) in f.joints.into_iter().zip(f.weights) {
                    if w > 0. {
                        add(joint as usize)?;
                    }
                }
            }
        }
        let mut joints = Vec::with_capacity(boxes.len());
        for (i, (min, max)) in boxes.into_iter().enumerate() {
            if min.is_finite() {
                joints.push((i, Bounds::from_min_max(min, max)));
            }
        }
        #[cfg(feature = "morph-targets")]
        let targets = if let Some(m) = input.morphs {
            if m.vertices == 0
                || m.vertices != input.geometry.vertices().len()
                || !m.deltas.len().is_multiple_of(m.vertices)
                || m.deltas
                    .iter()
                    .any(|d| !d.position.is_finite() || !d.normal.is_finite())
            {
                return Err(AnimationError::Mesh);
            }
            m.deltas
                .chunks_exact(m.vertices)
                .map(|chunk| {
                    let (min, max) = chunk.iter().fold((empty, -empty), |(a, b), d| {
                        (a.min(d.position), b.max(d.position))
                    });
                    Bounds::from_min_max(min, max)
                })
                .collect()
        } else {
            Vec::default()
        };
        #[cfg(not(feature = "morph-targets"))]
        let targets = Vec::default();
        Ok(Self {
            bones: input.bones,
            joints,
            targets,
        })
    }
    /// O(active joints + morph targets), no vertex readback or per-frame allocation.
    pub fn evaluate(&self, palette: &[Mat4], weights: &[f32]) -> Result<Bounds> {
        if palette.len() != self.bones || weights.len() != self.targets.len() {
            return Err(AnimationError::Skin);
        }
        let (mut offset, mut extent) = (Vec3::ZERO, Vec3::ZERO);
        for (b, &w) in self.targets.iter().zip(weights) {
            offset += b.center * w;
            extent += b.half_size * w.abs();
        }
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = -min;
        for &(i, mut b) in &self.joints {
            b.center += offset;
            b.half_size += extent;
            if !palette.is_empty() {
                let m = *palette.get(i).ok_or(AnimationError::Skin)?;
                b = b.transformed(Affine3A::from_mat4(m));
            }
            if !b.center.is_finite() || !b.half_size.is_finite() {
                return Err(AnimationError::Transform);
            }
            min = min.min(b.center - b.half_size);
            max = max.max(b.center + b.half_size);
        }
        if !min.is_finite() {
            return Err(AnimationError::Mesh);
        }
        let mut bounds = Bounds::from_min_max(min, max);
        bounds.half_size += min.abs().max(max.abs()).max(Vec3::ONE) * (8. * f32::EPSILON);
        Ok(bounds)
    }
}
impl GpuSkin {
    /// Before capturing any view. Re-preparing replaces the unsubmitted pose. Supply every follower
    /// of this skin. Skip on LOD holds; set `history=false` on cuts/teleports.
    /// Then call `dispatch` in the render preparation callback.
    pub fn prepare(
        &mut self,
        scene: &mut Scene,
        followers: &[Object],
        palette: &BonePalette,
        weights: &[f32],
    ) -> Result<Bounds> {
        if palette.current.len() != self.bones || weights.len() != self.targets {
            return Err(AnimationError::Skin);
        }
        let bounds = self.bounds.evaluate(&palette.current, weights)?;
        // Whole-draw GPU occlusion reads Geometry, CPU culling reads Mesh.
        if let Some(b) = &self.geometry.0.pose_bounds {
            *b.write().unwrap_or_else(|e| e.into_inner()) = bounds;
        }
        for &id in followers {
            let mesh = scene
                .get_mut::<Mesh>(id)
                .filter(|m| m.geometry.key() == self.geometry.key())
                .ok_or(AnimationError::Mesh)?;
            let mut b = bounds;
            if let Some(levels) = &mesh.levels {
                for l in levels.iter() {
                    b = b.union(l.geometry.bounds());
                }
            }
            mesh.bounds = b;
            mesh.radius = b.half_size.length();
            mesh.sphere = crate::simd::BoundingSphere::new(b.center, mesh.radius);
        }
        // Retain the actual prior displayed pose, not the previous simulation
        // tick (there may be several ticks per render, or none).
        let (bones, morphs) = self.staging[1..].split_at_mut(self.bones * 6);
        for (dst, now) in bones
            .as_chunks_mut::<6>()
            .0
            .iter_mut()
            .zip(&palette.current)
        {
            let rows = now.transpose().to_cols_array_2d();
            if !self.history {
                dst[3..].copy_from_slice(&rows[..3]);
            } else if !self.pending {
                dst.copy_within(0..3, 3);
            }
            dst[..3].copy_from_slice(&rows[..3]);
        }
        for (dst, &w) in morphs.iter_mut().zip(weights) {
            if !self.history {
                dst[1] = w;
            } else if !self.pending {
                dst[1] = dst[0];
            }
            dst[0] = w;
        }
        self.pending = true;
        Ok(bounds)
    }
}
