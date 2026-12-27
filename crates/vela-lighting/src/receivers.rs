//! Receiver-driven shadow culling. Only transient maps can be cropped to
//! the view: persistent static layers must cover the entire pinned page.
use crate::{
    CameraSliceInput,
    csm::{CascadeConfig, CascadeSlice},
};
use glam::{Mat4, Vec2, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct ReceiverFootprint {
    pub corners: [Vec3; 8],
    /// Inward unit planes, expanded by the filter and reuse margin.
    pub planes: [Vec4; 6],
    pub sun_dot: [f32; 6],
    pub filter: f32,
    /// World-space PCSS filter padding included in `planes` (excluding normal bias and reuse margin).
    pub filter_world: f32,
    /// Tangent of the sun angular radius for exact cone-swept separation (`f32::INFINITY` disables).
    pub sun_cone: f32,
    /// Half-open raster bounds, in shadow texels, with and without reuse padding.
    pub scissor: [u32; 4],
    pub required: [u32; 4],
    /// World to shadow NDC in the two raster axes (orthographic projection).
    pub raster_axes: [Vec4; 2],
    /// Scissor midpoint and half-size in NDC, padded by one texel for rounding.
    pub raster_rect: Vec4,
}

impl ReceiverFootprint {
    pub fn new(cam: &CameraSliceInput, slice: &CascadeSlice, cfg: &CascadeConfig) -> Option<Self> {
        Self::with_margin(cam, slice, cfg, 0.025)
    }

    /// Grow the reusable footprint, not the projection or its texel size.
    pub fn with_margin(
        cam: &CameraSliceInput,
        slice: &CascadeSlice,
        cfg: &CascadeConfig,
        margin: f32,
    ) -> Option<Self> {
        Self::with_cone(cam, slice, cfg, margin, f32::INFINITY)
    }

    /// Like [`Self::with_margin`], also recording `sun_cone = tan(angular_radius)` so [`Self::sweep`]
    /// reports the true minimum blocker-to-receiver travel distance instead of subtracting the
    /// worst-case filter halo from every plane.
    pub fn with_cone(
        cam: &CameraSliceInput,
        slice: &CascadeSlice,
        cfg: &CascadeConfig,
        margin: f32,
        sun_cone: f32,
    ) -> Option<Self> {
        if !cfg.receiver_culling {
            return None;
        }
        let view = Mat4::from(cam.view);
        let projection = cam.projection;
        let clip = projection * view;
        let inv = projection.inverse();
        let world = cam.view.inverse();
        let mut corners = [Vec3::ZERO; 8];
        let mut farthest = 0.0f32;
        let mut lo = Vec2::ONE;
        let mut hi = Vec2::ZERO;
        for (i, p) in corners.iter_mut().enumerate() {
            let z = if i < 4 {
                slice.split_near
            } else {
                slice.split_far
            };
            let h = projection * Vec4::new(0., 0., -z, 1.);
            let x = if i & 1 == 0 { -h.w } else { h.w };
            let y = if i & 2 == 0 { -h.w } else { h.w };
            let v = inv * Vec4::new(x, y, h.z, h.w);
            *p = world.transform_point3(v.truncate() / v.w);
            if !p.is_finite() {
                return None;
            }
            farthest = farthest.max(cam.eye.distance_squared(*p));
            let uv = slice.view_projection.transform_point3(*p).truncate() * Vec2::new(0.5, -0.5)
                + Vec2::splat(0.5);
            lo = lo.min(uv);
            hi = hi.max(uv);
        }
        // Bound forward_lit's distance/texel normal offset, sun offset,
        // PCSS search/filter, bilinear neighbours and edge rounding.
        let texel = slice.texel_size;
        let filter_world = cfg.filter_radius() * texel;
        let filter = (cfg.normal_bias * farthest.sqrt() / projection.x_axis.x.abs().max(1e-6))
            .max(0.0002)
            .max(cfg.texel_normal_bias * texel)
            + filter_world
            + 2. * texel;
        let pad = filter + margin.max(0.) * slice.radius;
        let size = cfg.shadow_size.max(1) as f32;
        let rect = |margin: f32| {
            let border = Vec2::splat(margin / texel);
            let a = (lo * size - border)
                .floor()
                .clamp(Vec2::ZERO, Vec2::splat(size - 1.));
            let b = (hi * size + border)
                .ceil()
                .clamp(Vec2::ONE, Vec2::splat(size));
            [a.x as u32, a.y as u32, b.x as u32, b.y as u32]
        };
        let x = clip.row(0);
        let y = clip.row(1);
        let w = clip.row(3);
        let depth = -view.row(2);
        let planes = [
            depth - Vec4::W * slice.split_near,
            Vec4::W * slice.split_far - depth,
            w + x,
            w - x,
            w + y,
            w - y,
        ]
        .map(|p| p / p.truncate().length() + Vec4::W * pad);
        let sun_dot = planes.map(|p| p.truncate().dot(slice.basis.z_axis));
        let scissor = rect(pad);
        let [l, t, r, b] = scissor.map(|v| v as f32 / size);
        Some(Self {
            corners,
            planes,
            sun_dot,
            filter,
            filter_world,
            sun_cone: sun_cone.max(0.0),
            scissor,
            required: rect(filter),
            raster_axes: [slice.view_projection.row(0), slice.view_projection.row(1)],
            raster_rect: Vec4::new(l + r - 1., 1. - t - b, r - l + 2. / size, b - t + 2. / size),
        })
    }

    /// Sweep the caster AABB away from the sun, intersecting its valid
    /// travel interval with every receiver half-space. Unlike camera culling
    /// this retains off-screen trees whose shadows reach visible ground.
    #[inline]
    pub fn accepts(&self, center: Vec3, half: Vec3) -> bool {
        self.sweep(center, half).is_some()
    }

    /// [`Self::accepts`], returning how far the box travels before it first
    /// touches the receivers: no surface it can shadow is closer to it.
    #[inline]
    pub fn sweep(&self, center: Vec3, half: Vec3) -> Option<f32> {
        let mut enter = 0.0f32;
        let mut exit = f32::INFINITY;
        let mut tight_enter = 0.0f32;
        let has_cone = self.sun_cone.is_finite() && self.filter_world > 0.0;
        for (plane, rate) in self.planes.iter().zip(self.sun_dot) {
            let n = plane.truncate();
            let dist = n.dot(center) + plane.w + n.abs().dot(half);
            if rate > 0. {
                exit = exit.min(dist / rate);
            } else if rate < 0. {
                enter = enter.max(dist / rate);
            } else if dist < 0. {
                return None;
            }
            if enter > exit {
                return None;
            }
            if has_cone {
                let tight_dist = dist - self.filter_world;
                if tight_dist < 0. {
                    let cone_rate = rate - self.sun_cone;
                    if cone_rate < 0. {
                        tight_enter = tight_enter.max(tight_dist / cone_rate);
                    } else {
                        tight_enter = f32::INFINITY;
                    }
                }
            }
        }
        Some(tight_enter.max(enter))
    }

    /// Test the selected cut, not the union of every LOD. Transform the
    /// scissor axes into object space to avoid boxing a rotated tree twice.
    /// No depth test: a distant off-camera blocker can still reach the slice.
    #[inline]
    pub fn overlaps_raster(&self, rows: &[[f32; 4]; 3], center: Vec3, half: Vec3) -> bool {
        let [a, b, c] = rows.map(Vec4::from);
        let axis_overlaps = |axis: Vec4, mid: f32, radius: f32| {
            let local = a * axis.x + b * axis.y + c * axis.z;
            let offset = local.dot(center.extend(1.)) + (axis.w - mid);
            let extent = local.truncate().abs().dot(half);
            offset.abs() <= radius + extent
        };
        let rect = self.raster_rect;
        axis_overlaps(self.raster_axes[0], rect.x, rect.z)
            && axis_overlaps(self.raster_axes[1], rect.y, rect.w)
    }

    /// A staggered layer remains valid only while both the cropped raster
    /// and the original caster volume still cover all current receivers.
    pub fn covers(&self, next: &Self) -> bool {
        let [x, y, r, b] = self.scissor;
        let [nx, ny, nr, nb] = next.required;
        x <= nx
            && y <= ny
            && r >= nr
            && b >= nb
            && self.planes.iter().all(|p| {
                next.corners
                    .iter()
                    .all(|v| p.truncate().dot(*v) + p.w >= next.filter)
            })
    }
}
