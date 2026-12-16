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

/// Split the facets so the ice catches sunlight on distinct fracture planes.
/// Both levels sample the same radial distortion, including at the UV seam.
pub fn fragment(segments: u32, rings: u32) -> Result<Geometry> {
    let sphere = Geometry::sphere_geometry(1., segments, rings)?;
    let count = sphere.indices().len();
    let mut vertices = Vec::with_capacity(count);
    let mut uvs = Vec::with_capacity(count);
    for tri in sphere.indices().as_chunks::<3>().0 {
        let points = tri.map(|i| {
            let n = Vec3::from_array(sphere.vertices()[i as usize].position);
            n * (0.94
                + 0.19 * (n.x * 6. + n.z * 3.).sin() * (5. * n.y).cos()
                + 0.11 * (n.z * 7. - n.y * 4.).sin())
        });
        let face = (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize();
        for (p, i) in points.into_iter().zip(tri) {
            vertices.push(Vertex::new(p, (face + p * 0.25).normalize()));
            uvs.push([
                (*i % (segments + 1)) as f32 / segments as f32,
                (*i / (segments + 1)) as f32 / rings as f32,
            ]);
        }
    }
    Ok(Geometry::new_with_attributes(
        vertices,
        (0..count as u32).collect(),
        VertexAttributes {
            uvs: Some(uvs.into()),
            ..Default::default()
        },
    )?)
}

pub fn world() -> Result<(Scene, [Object; 2])> {
    let mut scene = Scene::new();
    scene.reserve(OBJECTS + 4);
    let mesh = Mesh::new(fragment(9, 6)?, Vec3::new(0.76, 0.84, 0.95))
        .with_lod(fragment(5, 3)?, 0.15)?
        .with_shadows(false);
    // Nearby shards share a texture, not a transform. Streaming selects the
    // largest projected footprint in the group as the camera passes through.
    for id in 0..OBJECTS {
        let material = (id / FRAGMENTS_PER_TEXTURE) as u32;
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
                0.17 + 0.67 * rand(9).powi(4),
                Vec3::new(0.42, 0.34, 0.27),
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
                0.065 + 0.58 * rand(9).powi(4),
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
        fragment.material.color = tint;
        scene
            .add(format!("ice-{id}"))
            .scale(Vec3::new(0.7 + rand(10), 0.55 + rand(11) * 0.5, 1.) * size)
            .with(orbit)
            .with(fragment);
    }
    scene
        .add("Sun")
        .at(SUN.x, SUN.y, SUN.z)
        .with(DirectionalLight::new(Vec3::new(1., 0.84, 0.64), 4.));
    scene.add("Ringshine").with(HemisphereLight::new(
        Vec3::new(0.25, 0.46, 0.8),
        Vec3::new(0.44, 0.56, 0.78),
        0.14,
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
    pub manual: Option<usize>,
    pub camera: usize,
    pub paused: bool,
    pub hud: bool,
    pub velocity: bool,
}

impl Flight {
    pub fn update(
        &mut self,
        scene: &mut Scene,
        cameras: [Object; 2],
        dt: f64,
        cut: f64,
    ) -> Result<bool> {
        self.elapsed += dt;
        self.seconds += dt * f64::from(self.rate);
        let t = self.seconds as f32;
        if dt > 0. || self.elapsed == 0. {
            scene.animate::<Orbit>(|_, transform, orbit| {
                let (s, c) = (orbit.phase + t * orbit.omega).sin_cos();
                transform.position =
                    orbit.plane * Vec3::new(s * orbit.radius, 0., c * orbit.radius);
                transform.rotation = Quat::from_scaled_axis(orbit.spin * (t + 2600.));
            });
        }
        let clock = self.elapsed as f32;
        let orbit = Quat::from_rotation_y(self.azimuth + 0.42 * (0.085 * clock).sin());
        for (i, id) in cameras.into_iter().enumerate() {
            let (eye, aim, roll) = if i == 0 {
                (
                    Vec3::new(
                        0.,
                        41. + 11. * (0.19 * clock).sin(),
                        (173. + 11. * (0.22 * clock).cos()) * self.zoom,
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
                        (116. + 6. * (0.24 * clock).sin()) * self.zoom,
                    ),
                    Vec3::new(55., -3., 39.),
                    -0.125,
                )
            };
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
