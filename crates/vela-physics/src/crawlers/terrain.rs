//! Extruded obstacles: bake a compact candidate mask in XZ, then evaluate the
//! actual sphere-to-box distance at contact (including rounded rim normals).
use glam::{Vec2, Vec3A};

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub center: Vec2,
    pub half: Vec2,
    pub height: f32,
}
impl Block {
    pub const fn new(center: [f32; 2], half: [f32; 2], height: f32) -> Self {
        Self {
            center: Vec2::from_array(center),
            half: Vec2::from_array(half),
            height,
        }
    }
    pub fn top(self) -> Vec3A {
        Vec3A::new(self.center.x, self.height, self.center.y)
    }
    /// This block moved by `delta`, whose `y` raises the top.
    pub fn shifted(self, delta: Vec3A) -> Self {
        Self {
            center: self.center + Vec2::new(delta.x, delta.z),
            half: self.half,
            height: self.height + delta.y,
        }
    }
    /// Signed distance and outward unit normal, ignoring the buried underside.
    pub fn surface(self, p: Vec3A) -> (f32, Vec3A) {
        let offset = p - self.top();
        let d = Vec3A::new(
            offset.x.abs() - self.half.x,
            offset.y,
            offset.z.abs() - self.half.y,
        );
        let outside = d.max(Vec3A::ZERO);
        let squared = outside.length_squared();
        if squared > 0. {
            let length = squared.sqrt();
            (length, outside * offset.signum() / length)
        } else if d.y >= d.x.max(d.z) {
            (d.y, Vec3A::Y)
        } else if d.x >= d.z {
            (d.x, Vec3A::X * offset.x.signum())
        } else {
            (d.z, Vec3A::Z * offset.z.signum())
        }
    }
}

/// Walls, floor and block mask of an arena, around its own zero: a world position is passed
/// relative to [`super::Colony::arena`], and so are the blocks.
pub struct Field {
    pub cells: Vec<u32>,
    pub limit: f32,
    pub inv_cell: f32,
    pub radius: f32,
    /// Optional indoor ceiling height (`p.y <= ceiling - radius`).
    pub ceiling: Option<f32>,
}
impl Field {
    pub const SIDE: usize = 128;
    pub const MAX_BLOCKS: usize = u32::BITS as usize;
    pub fn bake(blocks: &[Block], limit: f32, radius: f32) -> Option<Self> {
        if blocks.len() > Self::MAX_BLOCKS || !limit.is_finite() || !(0. < radius && radius < limit)
        {
            return None;
        }
        let mut field = Self {
            cells: vec![0; Self::SIDE * Self::SIDE],
            limit,
            inv_cell: Self::SIDE as f32 * 0.5 / limit,
            radius,
            ceiling: None,
        };
        for (i, b) in blocks.iter().enumerate() {
            let outer = b.half + Vec2::splat(radius * 2.);
            if !b.center.is_finite()
                || !b.half.is_finite()
                || b.half.min_element() <= 0.
                || !b.height.is_finite()
                || b.height <= 0.
                || b.height + radius * 2. > limit
                || (b.center.abs() + b.half).max_element() > limit
            {
                return None;
            }
            let lo = b.center - outer;
            let hi = b.center + outer;
            for z in field.bin(lo.y)..=field.bin(hi.y) {
                for x in field.bin(lo.x)..=field.bin(hi.x) {
                    field.cells[z * Self::SIDE + x] |= 1 << i;
                }
            }
        }
        Some(field)
    }
    #[inline(always)]
    pub fn bin(&self, value: f32) -> usize {
        (((value + self.limit) * self.inv_cell) as usize).min(Self::SIDE - 1)
    }
    #[inline(always)]
    pub fn mask(&self, p: Vec3A) -> u32 {
        let idx = self.bin(p.z) * Self::SIDE + self.bin(p.x);
        // SAFETY: `bin` clamps both coordinates to `< Self::SIDE`, and `cells.len() == SIDE * SIDE`.
        unsafe { *self.cells.get_unchecked(idx) }
    }
    /// Returns the contact normal and signed rise to the top of the obstacle.
    /// Prioritize a loaded wall over the floor at its foot, so the tread can
    /// change direction. The outer containment boundary is not climbable.
    pub fn support(&self, p: Vec3A, blocks: &[Block]) -> Option<(Vec3A, f32)> {
        let skin = self.radius * 1.045;
        let mut mask = self.mask(p);
        while mask != 0 {
            let b = blocks[mask.trailing_zeros() as usize];
            let (distance, normal) = b.surface(p);
            if distance <= skin {
                return Some((normal, b.height - p.y));
            }
            mask &= mask - 1;
        }
        (p.y <= skin).then_some((Vec3A::Y, 0.))
    }
    /// Attach an optional indoor ceiling height (`p.y` clamped to `ceiling - radius`).
    pub fn with_ceiling(mut self, ceiling: Option<f32>) -> Self {
        self.ceiling = ceiling.filter(|c| c.is_finite() && *c > self.radius);
        self
    }
    pub fn project(&self, p: &mut Vec3A, blocks: &[Block]) {
        let wall = self.limit - self.radius;
        let max_y = self
            .ceiling
            .map_or(wall, |c| (c - self.radius).min(wall))
            .max(self.radius);
        *p = p.clamp(
            Vec3A::new(-wall, self.radius, -wall),
            Vec3A::new(wall, max_y, wall),
        );
        let mut mask = self.mask(*p);
        while mask != 0 {
            let b = blocks[mask.trailing_zeros() as usize];
            let (distance, normal) = b.surface(*p);
            *p += normal * (self.radius - distance).max(0.);
            mask &= mask - 1;
        }
    }
}
