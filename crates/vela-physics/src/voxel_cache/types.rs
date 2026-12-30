//! Configuration, patch block, and shape-contact data types for [`super::PlanePatchCache`].
use crate::{Contact, Shape, Sphere};
use glam::{Vec3, Vec3A};

/// Tunable parameters for [`PlanePatchCache`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct PlanePatchConfig {
    /// Edge length of each cubic cache voxel, in world units.
    pub cell_size: f32,
    /// Query padding around each voxel so border spheres see adjacent-edge planes. Spheres with a
    /// larger radius have voxels of their own: [`Self::level`].
    pub query_pad: f32,
    /// Minimum normal dot product required to merge two coplanar triangles into one patch.
    pub normal_cos: f32,
    /// Maximum plane-offset difference (world units) for merging coplanar triangles.
    pub plane_epsilon: f32,
    /// Maximum AABB gap (world units) allowed when merging coplanar faces (prevents bridging doorways).
    pub merge_gap: f32,
    /// Cap on merged patches per voxel. The smallest faces beyond it share patches and are tested
    /// one by one.
    pub max_patches_per_voxel: usize,
    /// Back-side tolerance as a fraction of sphere radius (`d_old >= -radius * factor`).
    pub backside_tolerance_factor: f32,
    /// Maximum behind-plane penetration (`d_now >= -max_back_pen`) allowed for one-sided recovery.
    pub max_back_pen: f32,
    /// Soft cap on cached voxels before resetting table storage to bound memory.
    pub max_voxels: usize,
    /// Hard cap on total cached [`PatchBlock4`] entries (`blocks.len()`) before resetting storage.
    pub max_cached_blocks: usize,
    /// Minimum vertical crest rise `(top_y - p.y)` required to treat a steep face as a climbable wall.
    pub min_wall_rise: f32,
    /// How many patches of a voxel a new face may merge with (prevents O(k²) blowup on high-poly curves).
    pub max_scratch_patches: usize,
}

impl Default for PlanePatchConfig {
    fn default() -> Self {
        Self {
            cell_size: 0.32,
            query_pad: 0.08,
            normal_cos: 0.985,
            plane_epsilon: 0.015,
            merge_gap: 0.02,
            max_patches_per_voxel: 32,
            backside_tolerance_factor: 0.5,
            max_back_pen: 0.25,
            max_voxels: 65_536,
            max_cached_blocks: 131_072,
            min_wall_rise: 0.0,
            max_scratch_patches: 128,
        }
    }
}

/// Voxels for spheres up to one size. Each level looks twice as far past the sides of its voxels as
/// the one before, so a large sphere finds all it touches and a small one still finds little.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelLevel {
    pub index: u8,
    /// The largest sphere of the level, and how far its voxels look past their sides.
    pub pad: f32,
    /// Edge length of its voxels.
    pub cell: f32,
}

impl VoxelLevel {
    #[inline]
    pub fn coord(self, p: Vec3) -> [i32; 3] {
        (p * self.cell.recip()).floor().to_array().map(|c| c as i32)
    }
}

impl PlanePatchConfig {
    /// The level for a sphere of `radius`, the first one for all up to [`Self::query_pad`].
    #[inline]
    pub fn level(&self, radius: f32) -> VoxelLevel {
        let cell = self.cell_size.max(1e-4);
        let mut level = VoxelLevel {
            index: 0,
            pad: self.query_pad,
            cell,
        };
        // Past this there is no world, and the bounds of a voxel would not be finite.
        while level.pad < radius.min(1e30) {
            level.index += 1;
            level.pad = level.pad.max(cell * 0.125) * 2.;
            level.cell = cell.max(level.pad);
        }
        level
    }
}

/// Compact one-sided planar collision patch merged from coplanar static faces.
#[derive(Clone, Copy, Debug)]
pub struct PlanePatch {
    pub normal: Vec3,
    pub d: f32,
    pub min: Vec3,
    pub max: Vec3,
    pub area: f32,
    /// Unclamped top Y coordinate of the source geometry before voxel clipping (for wall crest rise).
    pub top_y: f32,
    /// First and last source triangle, chained by [`super::Extents::links`].
    pub faces: [u32; 2],
}

impl PlanePatch {
    /// Take in `src` and its triangles, which `links` chains.
    pub fn fold(&mut self, src: Self, links: &mut [u32]) {
        if let Some(link) = links.get_mut(self.faces[1] as usize) {
            *link = src.faces[0];
        }
        self.faces[1] = src.faces[1];
        self.normal = (self.normal * self.area + src.normal * src.area).normalize_or(self.normal);
        // Keep strict conservative outer plane offset so thin floors never recess.
        self.d = self.d.max(src.d);
        self.min = self.min.min(src.min);
        self.max = self.max.max(src.max);
        self.area += src.area;
        self.top_y = self.top_y.max(src.top_y);
    }
}

/// Four [`PlanePatch`]es laid out in 16-byte-aligned SoA form for SIMD AABB & plane early-reject.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct PatchBlock4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    pub nx: [f32; 4],
    pub ny: [f32; 4],
    pub nz: [f32; 4],
    pub d: [f32; 4],
    pub top_y: [f32; 4],
    /// What describes a patch that does not fill its box: [`super::EdgeBlock4`]s around a flat one,
    /// [`super::FaceBlock4`]s of a bent one.
    pub extent_start: [u32; 4],
    pub extent_count: [u32; 4],
    pub active_mask: u32,
    /// Sides of the box where only the voxel ends and the patch may go on: [`super::OPEN_MIN`] and
    /// [`super::OPEN_MAX`], shifted by the axis.
    pub open_sides: [u8; 4],
}

impl PatchBlock4 {
    #[inline]
    pub fn bounds(&self, k: usize) -> [Vec3; 2] {
        [
            Vec3::new(self.min_x[k], self.min_y[k], self.min_z[k]),
            Vec3::new(self.max_x[k], self.max_y[k], self.max_z[k]),
        ]
    }

    /// Whether the triangles of lane `k` share one plane. A bent patch leaves its normal at zero.
    #[inline]
    pub fn is_flat(&self, k: usize) -> bool {
        self.nx[k] != 0. || self.ny[k] != 0. || self.nz[k] != 0.
    }

    /// Whether lane `k` may go on where `past`, measured from its box, leaves it.
    #[inline]
    pub fn ends_open(&self, k: usize, past: Vec3, slack: f32) -> bool {
        let left = (past.cmplt(Vec3::splat(-slack)).bitmask() as u8 * super::OPEN_MIN)
            | (past.cmpgt(Vec3::splat(slack)).bitmask() as u8 * super::OPEN_MAX);
        left & !self.open_sides[k] == 0
    }
}

impl Default for PatchBlock4 {
    fn default() -> Self {
        Self {
            min_x: [f32::INFINITY; 4],
            max_x: [f32::NEG_INFINITY; 4],
            min_y: [f32::INFINITY; 4],
            max_y: [f32::NEG_INFINITY; 4],
            min_z: [f32::INFINITY; 4],
            max_z: [f32::NEG_INFINITY; 4],
            nx: [0.; 4],
            ny: [0.; 4],
            nz: [0.; 4],
            d: [0.; 4],
            top_y: [f32::NEG_INFINITY; 4],
            extent_start: [0; 4],
            extent_count: [0; 4],
            active_mask: 0,
            open_sides: [0; 4],
        }
    }
}

/// Cached non-planar static collider (`Sphere` / `Capsule`) overlapping a voxel.
#[derive(Clone, Copy, Debug)]
pub struct NonPlanarStatic {
    pub shape: Shape,
    pub top_y: f32,
}

/// Slice range inside [`PlanePatchCache::blocks`] and [`PlanePatchCache::extras`] for one voxel.
#[derive(Clone, Copy, Debug, Default)]
pub struct VoxelRange {
    pub start: u32,
    pub count: u32,
    pub extra_start: u32,
    pub extra_count: u32,
}

/// Result of resolving a sphere against a [`PlanePatchCache`] voxel (plus live dynamic colliders).
#[derive(Clone, Copy, Debug)]
pub struct PatchResolve {
    pub position: Vec3,
    /// Accumulated normalized contact normal across all active patches/colliders (if any hit).
    pub normal: Option<Vec3>,
    /// Number of patches/colliders that pushed the sphere.
    pub hits: u32,
}

#[inline]
pub fn voxel_hash(key: [i32; 3], mask: usize) -> usize {
    let h = (key[0] as u32).wrapping_mul(73_856_093)
        ^ (key[1] as u32).wrapping_mul(19_349_663)
        ^ (key[2] as u32).wrapping_mul(83_492_791);
    let mixed = h ^ (h >> 16);
    (mixed as usize) & mask
}

/// Evaluate exact sphere contact against any [`Shape`] (used for non-planar static & live dynamic colliders).
#[inline]
pub fn sphere_contact_shape(p: Vec3, radius: f32, shape: Shape) -> Option<(Contact, f32)> {
    let sp = Sphere { center: p, radius };
    match shape {
        Shape::Box(b) => sp.contact_box(b).map(|c| (c, b.center.y + b.half.y)),
        Shape::OrientedBox(obb) => {
            let contact = sp.contact_oriented_box(obb)?;
            let q = obb.rotation.normalize();
            let ax = q * Vec3::X * obb.half.x;
            let ay = q * Vec3::Y * obb.half.y;
            let az = q * Vec3::Z * obb.half.z;
            let top_y = obb.center.y + ax.y.abs() + ay.y.abs() + az.y.abs();
            Some((contact, top_y))
        }
        Shape::Sphere(s) => sp.contact(s).map(|c| (c, s.center.y + s.radius)),
        Shape::Capsule(cap) => {
            let cy = p.y.clamp(
                cap.center.y - cap.half_segment,
                cap.center.y + cap.half_segment,
            );
            let clamped = Sphere {
                center: Vec3::new(cap.center.x, cy, cap.center.z),
                radius: cap.radius,
            };
            sp.contact(clamped)
                .map(|c| (c, cap.center.y + cap.half_segment + cap.radius))
        }
        Shape::OrientedCapsule(cap) => sp
            .contact_oriented_capsule(cap)
            .map(|c| (c, cap.a.y.max(cap.b.y) + cap.radius)),
        Shape::Triangle(tri) => sp
            .contact_triangle(tri)
            .map(|c| (c, tri[0].y.max(tri[1].y).max(tri[2].y))),
    }
}

/// Fast rotation-free conservative broadphase test checking whether `shape` can possibly
/// intersect sphere `(p, radius)` without running quaternion/narrowphase math.
#[inline(always)]
pub fn shape_within_sphere_bound(p: Vec3, radius: f32, shape: Shape) -> bool {
    match shape {
        Shape::Box(b) => (p - b.center)
            .abs()
            .cmple(b.half + Vec3::splat(radius))
            .all(),
        Shape::OrientedBox(obb) => {
            // Exact L1 bound: max axis extent of rotated box <= half.x + half.y + half.z.
            let bound = obb.half.x + obb.half.y + obb.half.z + radius;
            (p - obb.center).abs().max_element() <= bound
        }
        Shape::Sphere(s) => {
            let lim = s.radius + radius;
            (p - s.center).length_squared() <= lim * lim
        }
        Shape::Capsule(cap) => {
            let d = (p - cap.center).abs();
            let rr = cap.radius + radius;
            d.x <= rr && d.z <= rr && d.y <= cap.half_segment + rr
        }
        Shape::OrientedCapsule(cap) => {
            let rr = Vec3::splat(cap.radius + radius);
            let lo = cap.a.min(cap.b) - rr;
            let hi = cap.a.max(cap.b) + rr;
            p.cmpge(lo).all() && p.cmple(hi).all()
        }
        Shape::Triangle([a, b, c]) => {
            let r = Vec3::splat(radius);
            let lo = a.min(b).min(c) - r;
            let hi = a.max(b).max(c) + r;
            p.cmpge(lo).all() && p.cmple(hi).all()
        }
    }
}

/// Parameters for [`PlanePatchCache::support_for_probe`].
#[derive(Clone, Copy, Debug)]
pub struct SupportProbe {
    pub p: Vec3A,
    pub skin: f32,
    pub wall_normal_y: f32,
    pub min_wall_rise: f32,
}
