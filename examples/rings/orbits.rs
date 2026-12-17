//! Restricted two-body motion. Distance in Mm (1,000 km), time in seconds.
//! Fragment size and inclination are enlarged for the fly-through; collisions,
//! self-gravity, Saturn's J2 and moon resonances are not integrated.
use super::{FRAGMENTS_PER_TEXTURE, OBJECTS, Result};
use std::f32::consts::TAU;
use vela::prelude::*;

/// Saturn GM, Mm³/s². The orbital angular frequency is sqrt(GM/r³).
pub const GM: f32 = 0.037_931_21;
pub const SUN: Vec3 = Vec3::new(1., 0.39, 0.24);
pub const RATE: f32 = 360.;

pub struct Orbit {
    pub radius: f32,
    pub omega: f32,
    pub phase: f32,
    pub plane: Quat,
    pub spin: Vec3,
}

pub fn random(mut i: u32) -> f32 {
    i ^= i >> 16;
    i = i.wrapping_mul(0x7feb352d);
    i ^= i >> 15;
    i = i.wrapping_mul(0x846ca68b);
    ((i ^ (i >> 16)) >> 8) as f32 / 16_777_216.
}

/// The same continuous erosion field is sampled at all three LODs. Evaluate
/// gradients in the tangent plane so the longitude seam and poles stay closed.
pub fn fragment(seed: u32, segments: u32, rings: u32) -> Result<Geometry> {
    let sphere = Geometry::sphere_geometry(1., segments, rings)?;
    let phase = Vec3::new(random(seed + 1), random(seed + 2), random(seed + 3)) * TAU;
    let pit = (phase - Vec3::splat(3.)).normalize();
    let surface = |n: Vec3| {
        let p = n * 4. + phase;
        let basin = n.distance(pit) / 0.56;
        let neck = random(seed + 4) * (-8. * n.x * n.x).exp();
        let height = 1.02 - 0.27 * neck
            + 0.19 * (p.y + p.z * 0.48).cos() * p.x.sin()
            + 0.12 * (p.z * 1.5 - p.x * 0.5).sin()
            + 0.057 * (p.x * 2.7 + p.y).sin() * (p.y * 2.2 - p.z).cos()
            + 0.09 * (-20. * (basin - 1.).powi(2)).exp()
            - 0.27 * (1. - basin * basin).max(0.);
        n * height
    };
    let vertices = sphere
        .vertices()
        .iter()
        .map(|v| {
            let n = Vec3::from(v.position);
            let (u, v) = n.any_orthonormal_pair();
            let gradient = |t: Vec3| {
                surface((n + t * 0.073).normalize()) - surface((n - t * 0.073).normalize())
            };
            let normal = gradient(u).cross(gradient(v)).normalize();
            Vertex::new(surface(n), (normal + n * 0.25).normalize())
        })
        .collect();
    Ok(Geometry::new_with_attributes(
        vertices,
        sphere.indices().to_vec(),
        sphere.attributes().clone(),
    )?)
}

pub fn templates() -> Result<Vec<Mesh>> {
    // One different erosion model for each rock sharing a texture. The 13
    // indexed templates together need less than 64 KiB of upload bandwidth.
    let distant = fragment(73, 5, 3)?;
    let mut shapes = Vec::with_capacity(FRAGMENTS_PER_TEXTURE);
    for i in 0..FRAGMENTS_PER_TEXTURE {
        let seed = (i as u32 + 1) * 73;
        shapes.push(
            Mesh::new(fragment(seed, 14, 9)?, Vec3::new(0.84, 0.86, 0.89))
                .with_lod(fragment(seed, 7, 5)?, 0.062)?
                .with_lod(distant.clone(), 0.27)?
                .with_shadows(false),
        );
    }
    Ok(shapes)
}

/// Cold scene: neither transforms nor mesh instances exist until their page arrives.
pub fn world() -> Result<(Scene, [Object; 2])> {
    let mut scene = Scene::new();
    scene.reserve(OBJECTS + 4);
    scene
        .add("Sun")
        .at(SUN.x, SUN.y, SUN.z)
        .with(DirectionalLight::new(Vec3::new(1., 0.84, 0.64), 4.));
    scene.add("Ringshine").with(HemisphereLight::new(
        Vec3::new(0.31, 0.46, 0.72),
        Vec3::new(0.38, 0.48, 0.65),
        0.18,
    ));
    let cameras = ["Survey", "Ring plane"].map(|name| {
        scene
            .add(name)
            // Leave room behind the outer arc even when fitting a high tilt.
            // CPU culling, GPU draws and compositing share this reverse-Z range.
            .with(Camera::perspective(47., 0.05, 640.))
            .id()
    });
    Ok((scene, cameras))
}

pub struct Flight {
    pub seconds: f64,
    pub elapsed: f64,
    pub rate: f32,
    pub zoom: f32,
    pub azimuth: f32,
    pub elevation: f32,
    pub orbit_time: Option<f32>,
    pub manual: Option<usize>,
    pub camera: usize,
    pub paused: bool,
    pub hud: bool,
    pub velocity: bool,
}

impl Flight {
    /// Take over the tour without jumping to a different camera or freezing
    /// the simulation. Logarithmic dolly gives fine control at close range.
    pub fn navigate(&mut self, yaw: f32, pitch: f32, scroll: f32) {
        self.manual.get_or_insert(self.camera);
        self.orbit_time.get_or_insert(self.elapsed as f32);
        self.azimuth = (self.azimuth + yaw).rem_euclid(TAU);
        self.elevation = (self.elevation + pitch).clamp(-0.5, 1.35);
        self.zoom = (self.zoom * (-scroll).exp()).clamp(0.025, 1.9);
    }

    pub fn time_scale(&self) -> f32 {
        // Reduce time acceleration at microscope scales; the physical
        // velocities and relative shear still use the same simulation clock.
        self.rate * self.zoom.min(1.)
    }

    pub fn update(
        &mut self,
        scene: &mut Scene,
        cameras: [Object; 2],
        dt: f64,
        cut: f64,
    ) -> Result<bool> {
        self.elapsed += dt;
        self.seconds += dt * f64::from(self.time_scale());
        let clock = self.orbit_time.unwrap_or(self.elapsed as f32);
        let orbit = Quat::from_rotation_y(self.azimuth + 0.42 * (0.085 * clock).sin());
        for (i, id) in cameras.into_iter().enumerate() {
            let (eye, aim, roll) = if i == 0 {
                (
                    Vec3::new(
                        0.,
                        41. + 11. * (0.19 * clock).sin(),
                        173. + 11. * (0.22 * clock).cos(),
                    ),
                    Vec3::new(29., 0., 0.),
                    0.24,
                )
            } else {
                (
                    Vec3::new(
                        -49.,
                        // Clear the inclined ring and the largest tumbling rocks.
                        5.9 + 0.55 * (0.28 * clock).sin(),
                        116. + 6. * (0.24 * clock).sin(),
                    ),
                    Vec3::new(55., -3., 39.),
                    -0.125,
                )
            };
            // Dolly toward the near arc, never through Saturn. Tilt around
            // the same arc; yaw rotates the whole rig about the polar axis.
            let focus = if i == 0 {
                Vec3::new(18., 0., 102.)
            } else {
                Vec3::new(-26., 0., 101.)
            };
            let arm = eye - focus;
            let radius = arm.length() * self.zoom;
            let tilt = ((arm.y / arm.length()).asin() + self.elevation).clamp(0.035, 1.51);
            let horizontal = Vec3::new(arm.x, 0., arm.z).normalize();
            let mut eye = focus + horizontal * (radius * tilt.cos());
            eye.y = (radius * tilt.sin()).max(1.25);
            let wide = ((self.zoom - 1.) / 0.9).clamp(0., 1.);
            let wide = wide * wide * (3. - 2. * wide);
            let aim = focus.lerp(aim, self.zoom.min(1.).powi(2)) * (1. - wide);
            if wide > 0. {
                // Fit the entire tilted disk, not just the planet. Maximize
                // the four side-plane equations over a 142 Mm cylinder, with
                // 5 Mm of vertical clearance and an 8% screen margin.
                let mut rig = Transform::from_xyz(eye.x, eye.y, eye.z);
                rig.look_at(Vec3::ZERO, Vec3::Y);
                let basis = rig.rotation * Quat::from_rotation_z(roll);
                let projection = scene
                    .get::<Camera>(id)
                    .ok_or(vela::view::ViewError::MissingCamera)?
                    .projection_matrix(
                        super::frame_width() as f32 / super::frame_height() as f32,
                    )?;
                let x = Vec3::X * projection.x_axis.x / 0.92;
                let y = Vec3::Y * projection.y_axis.y / 0.92;
                let fit = [x, -x, y, -y]
                    .into_iter()
                    .map(|axis| {
                        let n = basis * (Vec3::Z + axis);
                        142. * n.x.hypot(n.z) + 5. * n.y.abs()
                    })
                    .fold(eye.length(), f32::max);
                eye = eye.lerp(eye.normalize() * fit, wide);
            }
            let transform = scene.transform_mut(id)?;
            transform.position = orbit * eye;
            transform.look_at(orbit * aim, Vec3::Y);
            transform.rotation *= Quat::from_rotation_z(roll);
        }
        // Keep exact frame boundaries (90, 180, ...) despite summing 1/30 s.
        let tour = self.elapsed + 1e-8;
        self.camera = self.manual.unwrap_or((tour / cut) as usize % 2);
        Ok(self.manual.is_none() && tour % cut >= cut - 0.5)
    }
}
