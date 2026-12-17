//! Analytical closed dielectrics. A `Dielectric` node represents a local unit
//! sphere; its full world transform (including nonuniform scale) is the lens.
//! No opaque proxy mesh, backface pass or tessellation is needed.
//! The nearest surface samples a single pre-lens HDR snapshot (no recursive
//! lens-on-lens transport). Exit directions outside the viewport see the
//! panorama or hemisphere. The shader bounds internal reflections to four
//! exit tests and uses single scattering, not a multiple-scattering solver.
pub mod contracts;
pub mod gpu;
#[cfg(feature = "caustics")]
pub mod photons;

use glam::{Affine3A, Mat4, Vec2, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Dielectric {
    pub ior: f32,
    pub transmission: f32,
    pub roughness: f32,
    /// Inverse world units, not a surface tint.
    pub absorption: Vec3,
    #[cfg(feature = "dispersion")]
    /// 20 / Abbe number, as in KHR_materials_dispersion.
    pub dispersion: f32,
    #[cfg(feature = "iridescence")]
    pub film_ior: f32,
    #[cfg(feature = "iridescence")]
    pub film_nm: f32,
    #[cfg(feature = "scattering")]
    pub scattering: Vec3,
    #[cfg(feature = "scattering")]
    pub anisotropy: f32,
    /// The first 16 visible casters in component order participate in
    /// directional transmission shadows and optional photon focusing.
    pub casts_shadow: bool,
    #[cfg(feature = "caustics")]
    /// Fraction of the direct transmitted flux redirected into photon splats.
    pub focus: f32,
}

impl Default for Dielectric {
    fn default() -> Self {
        Self {
            ior: 1.5,
            transmission: 1.,
            roughness: 0.,
            absorption: Vec3::ZERO,
            #[cfg(feature = "dispersion")]
            dispersion: 0.,
            #[cfg(feature = "iridescence")]
            film_ior: 1.35,
            #[cfg(feature = "iridescence")]
            film_nm: 0.,
            #[cfg(feature = "scattering")]
            scattering: Vec3::ZERO,
            #[cfg(feature = "scattering")]
            anisotropy: 0.,
            casts_shadow: true,
            #[cfg(feature = "caustics")]
            focus: 0.,
        }
    }
}

impl Dielectric {
    /// Linear transmittance after `distance` world units (Beer–Lambert).
    pub fn attenuate(mut self, color: Vec3, distance: f32) -> Self {
        self.absorption =
            -color.clamp(Vec3::splat(1e-6), Vec3::ONE).map(f32::ln) / distance.max(1e-6);
        self
    }

    pub fn extinction(self) -> Vec3 {
        let a = self.absorption.max(Vec3::ZERO);
        #[cfg(feature = "scattering")]
        let a = a + self.scattering.max(Vec3::ZERO);
        a
    }

    pub fn direct(self) -> f32 {
        let n = self.ior.clamp(1., 4.);
        let reflectance = ((n - 1.) / (n + 1.)).powi(2);
        self.transmission.clamp(0., 1.) * (1. - reflectance).powi(2)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lens {
    pub world: Affine3A,
    pub inverse: Affine3A,
    pub material: Dielectric,
}
impl Lens {
    pub fn new(world: Affine3A, material: Dielectric) -> Option<Self> {
        if !world.is_finite() || world.matrix3.determinant() == 0. {
            return None;
        }
        let inverse = world.inverse();
        inverse.is_finite().then_some(Self {
            world,
            inverse,
            material,
        })
    }

    /// Flatten the directional shadow test to two dot products and a chord.
    pub fn shadow(self, sun: Vec3, redirect: f32) -> [[f32; 4]; 4] {
        let d = self.inverse.transform_vector3(sun);
        let z = d.normalize();
        let (x, y) = z.any_orthonormal_pair();
        let rows = Mat4::from(self.inverse).transpose();
        let axis = |a: Vec3| (rows * a.extend(0.)).to_array();
        [
            axis(x),
            axis(y),
            axis(z),
            (self.material.extinction() / d.length())
                .extend(self.material.direct() * (1. - redirect))
                .to_array(),
        ]
    }

    pub fn gpu(self, clip: Mat4) -> Option<GpuLens> {
        // Conservative homogeneous support intervals; a near-plane crossing
        // falls back to the viewport rather than clipping away the silhouette.
        let m = clip * Mat4::from(self.world);
        let center = m.w_axis;
        let radius = Vec4::from_array(std::array::from_fn(|i| m.row(i).truncate().length()));
        if center.w + radius.w <= 0. || center.z + radius.z < 0. {
            return None;
        }
        let mut lo = Vec2::NEG_ONE;
        let mut hi = Vec2::ONE;
        if center.w > radius.w {
            let a = (center - radius).truncate().truncate();
            let b = (center + radius).truncate().truncate();
            lo = lo.max((a / (center.w - radius.w)).min(a / (center.w + radius.w)));
            hi = hi.min((b / (center.w - radius.w)).max(b / (center.w + radius.w)));
            if lo.cmpge(hi).any() {
                return None;
            }
        }
        let mat = self.material;
        #[cfg(feature = "dispersion")]
        let spread = mat.dispersion.clamp(0., 20.);
        #[cfg(not(feature = "dispersion"))]
        let spread = 0.;
        #[cfg(feature = "iridescence")]
        let film = [
            mat.film_ior.clamp(1., 4.),
            mat.film_nm.clamp(0., 10000.),
            0.,
            0.,
        ];
        #[cfg(feature = "scattering")]
        let scatter = mat
            .scattering
            .max(Vec3::ZERO)
            .extend(mat.anisotropy.clamp(-0.95, 0.95))
            .to_array();
        Some(GpuLens {
            inverse: Mat4::from(self.inverse).to_cols_array_2d(),
            rect: [lo.x, lo.y, hi.x, hi.y],
            surface: [
                mat.ior.clamp(1., 4.),
                mat.transmission.clamp(0., 1.),
                mat.roughness.clamp(0., 1.),
                spread,
            ],
            extinction: mat.extinction().extend(0.).to_array(),
            #[cfg(feature = "scattering")]
            scatter,
            #[cfg(feature = "iridescence")]
            film,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLens {
    pub inverse: [[f32; 4]; 4],
    pub rect: [f32; 4],
    pub surface: [f32; 4],
    pub extinction: [f32; 4],
    #[cfg(feature = "scattering")]
    pub scatter: [f32; 4],
    #[cfg(feature = "iridescence")]
    pub film: [f32; 4],
}
