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

pub fn world() -> Result<(Scene, [Object; 2])> {
    let mut scene = Scene::new();
    scene.reserve(OBJECTS + 4);
    // One different erosion model for each rock sharing a texture. The 13
    // indexed templates fit together in one default 64 KiB upload frame.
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
    // Nearby shards share a texture, not a transform. Streaming selects the
    // largest projected footprint in the group as the camera passes through.
    for id in 0..OBJECTS {
        let material = (id / FRAGMENTS_PER_TEXTURE) as u32;
        let mesh = &shapes[(id + material as usize) % shapes.len()];
        let rand = |k: u32| random(id as u32 * 16 + k);
        let band = random(material * 16 + 12);
        let longitude = random(material * 16 + 13) * TAU;
        let (radius, inclination, size, tint) = if band < 0.10 {
            // Narrow strand of fine debris along the F ring.
            (
                140.05 + 0.37 * rand(2),
                0.009,
                0.05 + 0.2 * rand(9),
                Vec3::ONE,
            )
        } else if band < 0.26 {
            // Darker, tumbling boulders above and below the outer ring.
            (
                126. + 10.7 * rand(2),
                0.024,
                0.13 + 0.49 * rand(9).powi(4),
                Vec3::new(0.84, 0.75, 0.65),
            )
        } else {
            let radius = if band < 0.70 {
                92. + 25.5 * rand(2)
            } else {
                122.3 + 14.4 * rand(2)
            };
            (
                radius,
                0.024,
                0.065 + 0.44 * rand(9).powi(4),
                mesh.material.color,
            )
        };
        let node = rand(3) * TAU;
        let orbit = Orbit {
            radius,
            omega: (GM / radius.powi(3)).sqrt(),
            phase: longitude - node + (rand(4) - 0.5) * 0.18,
            plane: Quat::from_rotation_y(node) * Quat::from_rotation_x(inclination * rand(5)),
            spin: Vec3::new(rand(6), rand(7), rand(8)) * 0.0018,
        };
        let mut fragment = mesh.clone().with_material_id(material);
        let warm = 2. * rand(1) - 1.;
        fragment.material.color =
            tint * (0.62 + 0.44 * rand(0)) * Vec3::new(1. + 0.10 * warm, 1., 1. - 0.13 * warm);
        fragment.material.roughness = 0.81 + 0.18 * rand(13);
        scene
            .add(format!("ice-{id}"))
            .scale(
                Vec3::new(
                    0.7 + rand(10),
                    0.55 + rand(11) * 0.5,
                    0.73 + rand(14) * 0.54,
                ) * size,
            )
            .with(orbit)
            .with(fragment);
    }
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
            .with(Camera::perspective(47., 0.05, 340.))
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
        let t = self.seconds as f32;
        if dt > 0. || self.elapsed == 0. {
            scene.animate::<Orbit>(|_, transform, orbit| {
                let (s, c) = (orbit.phase + t * orbit.omega).sin_cos();
                transform.position =
                    orbit.plane * Vec3::new(s * orbit.radius, 0., c * orbit.radius);
                transform.rotation = Quat::from_scaled_axis(orbit.spin * (t + 2600.));
            });
        }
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
            let aim = focus.lerp(aim, self.zoom.min(1.).powi(2));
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
