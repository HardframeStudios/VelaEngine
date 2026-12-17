//! Fictional Soviet EVA at Mare Imbrium. The foreground is a ring of 12 m
//! sections; the camera and the celestial sphere share a floating origin.
use super::atlas::{hash, noise};
use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{
    physics::{Aabb, Collider, Shape, SpatialWorld},
    prelude::*,
};

pub struct Moon {
    pub sky: Object,
    pub sections: Vec<Object>,
    pub camera: Object,
    pub world: SpatialWorld,
    pub pivot: Vec3,
    pub prints: [Object; 20],
    pub stamp: usize,
    pub planted: [bool; 2],
}
fn terrain() -> Result<Geometry> {
    let height = |x: f32, z: f32| {
        let mut h = 0.;
        for (cx, cz, r) in [
            (1., -3.5, 1.9),
            (-3., -1.8, 0.83),
            (4., 1.8, 0.89),
            (-1., 2.9, 1.34),
            (0., -9., 4.4),
        ] {
            let d = ((x - cx).hypot(z - cz) / r).min(1.5);
            h += r * (0.11 * (-25. * (d - 1.).powi(2)).exp() - 0.17 * (1. - d * d).max(0.));
        }
        let rough = noise(x * 2. / 3., z, 8) * 0.24
            + noise(x * 4., z * 4., 64) * 0.087
            + noise(x * 8., z * 8., 32) * 0.033;
        let fade = ((z.abs() - 0.45) * 1.35).clamp(0., 1.);
        (h + rough) * fade * (1. - (x.abs() - 5.).max(0.)) + 0.005 * noise(x * 8., z * 8., 32)
    };
    let g = Geometry::surface(104, 176, |u, v| {
        let (x, z) = (12. * u - 6., 6. - 22. * v);
        let normal = Vec3::new(
            height(x - 0.05, z) - height(x + 0.05, z),
            0.1,
            height(x, z - 0.05) - height(x, z + 0.05),
        )
        .normalize();
        Vertex::new(Vec3::new(x, height(x, z), z), normal)
    })?;
    let coords = g
        .vertices()
        .iter()
        .map(|v| [v.position[0] * 0.5, v.position[2] * 0.5])
        .collect();
    Ok(g.with_uvs(coords)?)
}
fn heavens(scene: &mut Scene, sky: Object) -> Result<()> {
    // One batch per spectral class, rather than a scene node per star.
    for (class, tint) in [Vec3::new(0.74, 0.86, 1.), Vec3::new(1., 0.91, 0.72)]
        .into_iter()
        .enumerate()
    {
        let mut vertices = Vec::with_capacity(4 * 530);
        let mut indices = Vec::with_capacity(6 * 530);
        for j in 0..530 {
            let i = 2 * j + class as u32;
            let angle = (hash(3 * i) - 0.5) * if j < 350 { 2.2 } else { TAU };
            let (s, c) = angle.sin_cos();
            let size = 0.019 + hash(3 * i + 1).powi(7) * 0.059;
            let center = Vec3::new(s * 78., hash(3 * i + 2) * 40., -c * 78.);
            let dx = Vec3::new(c, 0., s) * size;
            let dy = Vec3::Y * size;
            let k = vertices.len() as u32;
            for d in [-dx - dy, dx - dy, dx + dy, -dx + dy] {
                vertices.push(Vertex::new(center + d, Vec3::Z));
            }
            indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        scene.child(sky, "star field")?.with(
            Mesh::new(
                Geometry::new(vertices, indices)?,
                Material::glow(tint * 1.6),
            )
            .with_shadows(false),
        );
    }
    scene
        .child(sky, "mare floor")?
        .at(0., -0.47, 0.)
        .rotate(Quat::from_rotation_x(-PI * 0.5))
        .with(
            Mesh::new(Geometry::plane_geometry(80., 80.)?, 0x898792u32)
                .with_material_id(1)
                .with_shadows(false),
        );
    scene
        .child(sky, "Earthrise")?
        .at(-2.65, 7.22, -48.)
        .rotate(Quat::from_rotation_y(0.09) * Quat::from_rotation_z(-0.23))
        .with(
            Mesh::new(
                Geometry::sphere_geometry(4.62, 112, 72)?,
                Material::glow(Vec3::splat(1.36)),
            )
            .with_material_id(0)
            .with_shadows(false),
        );
    for i in 0..3 {
        let y = 2.4 - i as f32 * 0.53;
        let r = 36. - i as f32 * 8.;
        let ridge = Geometry::surface(416, 18, |u, v| {
            let (s, c) = (TAU * u).sin_cos();
            let x = 128. * u + 7. * i as f32;
            let h = y
                + noise(x * 0.13, 1., 32) * 3.6
                + noise(x * 0.5, 4., 64) * 1.4
                + noise(x * 2., 0., 256) * 0.68;
            let d = r + v * 5. + noise(x, v * 10., 128) * 1.2;
            let n = Vec3::new(
                -s + noise(x * 2., v * 20., 256) * 2.,
                0.7 + hash((x * 32.) as u32),
                c,
            )
            .normalize();
            Vertex::new(Vec3::new(s * d, -1. + (h + 1.) * v, -c * d), n)
        })?;
        scene.child(sky, "Apennine ridge")?.with(
            Mesh::new(
                ridge,
                Material {
                    emissive: Vec3::new(0.035, 0.047, 0.083) * (1. - i as f32 * 0.35),
                    ..0x656878u32.into()
                },
            )
            .with_material_id(1)
            .with_shadows(false),
        );
    }
    Ok(())
}
// Stencilled Cyrillic lettering built from strokes so it remains legible from
// an orbiting camera without a font atlas or operating system dependencies.
fn stencil(scene: &mut Scene, parent: Object, cube: &Geometry) -> Result<()> {
    for k in 0..4 {
        let x = k as f32 * 0.207 - 0.31;
        let ink = Material::glow(Vec3::new(1.74, 1.13, 0.35));
        for (dx, dy, w, h) in [
            (-0.068, 0., 0.038, 0.225),
            (0., 0.097, 0.16, 0.035),
            (0., if k == 3 { 0. } else { -0.097 }, 0.16, 0.035),
            (0.068, 0.05, 0.035, if k == 3 { 0.115 } else { 0. }),
        ] {
            if h > 0. {
                scene
                    .child(parent, "CCCP")?
                    .at(x + dx, dy - 0.061, 0.015)
                    .scale(Vec3::new(w, h, 0.01))
                    .with(Mesh::new(cube.clone(), ink).with_shadows(false));
            }
        }
    }
    let mut vertices = Vec::with_capacity(11);
    let mut indices = Vec::with_capacity(30);
    vertices.push(Vertex::new(Vec3::ZERO, Vec3::Z));
    for j in 0..10 {
        let (s, c) = (j as f32 * PI * 0.2).sin_cos();
        let p = Vec3::new(-s, c, 0.) * if j % 2 == 0 { 0.105 } else { 0.044 };
        vertices.push(Vertex::new(p, Vec3::Z));
        indices.extend([0, j + 1, (j + 1) % 10 + 1]);
    }
    scene
        .child(parent, "red star insignia")?
        .at(0., 0.165, 0.017)
        .with(
            Mesh::new(
                Geometry::new(vertices, indices)?,
                Material::glow(Vec3::new(2., 1.06, 0.16)),
            )
            .with_shadows(false),
        );
    Ok(())
}
fn outpost(scene: &mut Scene, parent: Object, cube: &Geometry) -> Result<()> {
    let metal = Material {
        metalness: 0.4,
        roughness: 0.37,
        ..0xc4ccdbu32.into()
    };
    let gold = Material {
        metalness: 0.43,
        roughness: 0.39,
        ..0xfbb445u32.into()
    };
    let red = Material {
        emissive: Vec3::new(0.46, 0.002, 0.003),
        ..0xdf0e15u32.into()
    };
    let pole = scene
        .child(parent, "mission standard")?
        .at(2.02, 0., -2.8)
        .rotate(Quat::from_rotation_y(-0.18))
        .id();
    scene
        .child(pole, "titanium staff")?
        .at(0., 1., 0.)
        .scale(Vec3::new(0.027, 2.46, 0.027))
        .with(Mesh::new(cube.clone(), metal));
    let banner = scene
        .child(pole, "Soviet expedition")?
        .at(0.53, 1.9, 0.)
        .id();
    scene
        .child(banner, "stiffened pennant")?
        .scale(Vec3::new(1.06, 0.588, 0.018))
        .with(Mesh::new(cube.clone(), red));
    stencil(scene, banner, cube)?;
    let lk = scene
        .child(parent, "LK • lunar complex")?
        .at(-5.08, 0., -7.25)
        .rotate(Quat::from_rotation_y(0.38))
        .id();
    let orb = Geometry::sphere_geometry(1., 24, 16)?;
    for (r1, r2, h, y, finish) in [
        (0.37, 0.57, 0.44, 0.41, 0x282739u32.into()),
        (1.12, 1.15, 0.48, 0.91, gold),
        (1.19, 1.19, 0.12, 1.2, metal),
        (0.7, 0.95, 0.38, 1.45, gold),
        (0.84, 0.84, 0.2, 2.24, red),
        (0.45, 0.72, 0.22, 2.92, metal),
        (0.28, 0.32, 0.15, 3.1, gold),
    ] {
        scene
            .child(lk, "descent module")?
            .at(0., y, 0.)
            .with(Mesh::new(
                Geometry::cylinder_geometry(r1, r2, h, 12)?,
                finish,
            ));
    }
    scene
        .child(lk, "pressure vessel")?
        .at(0., 2.2, 0.)
        .scale(Vec3::new(0.82, 0.93, 0.82))
        .with(Mesh::new(orb.clone(), 0xe2dbccu32));
    for (z, r, finish) in [(0.78, 0.312, metal), (0.83, 0.245, 0x101625u32.into())] {
        scene
            .child(lk, "hatch")?
            .at(0., 2.42, z)
            .scale(Vec3::new(r, r, 0.08))
            .with(Mesh::new(orb.clone(), finish));
    }
    for j in 0..4 {
        let leg = scene
            .child(lk, "outrigger")?
            .rotate(Quat::from_rotation_y(PI * (0.5 * j as f32 + 0.25)))
            .id();
        for (x, y, angle, length, width) in [
            (1.4, 0.61, 0.71, 1.65, 0.077),
            (1.12, 0.48, 1.06, 1.35, 0.052),
            (1.71, 0.36, 0.71, 0.64, 0.14),
        ] {
            scene
                .child(leg, "strut")?
                .at(x, y, 0.)
                .rotate(Quat::from_rotation_z(angle))
                .scale(Vec3::new(width, length, width))
                .with(Mesh::new(cube.clone(), metal));
        }
        scene
            .child(leg, "pad")?
            .at(1.95, 0.02, 0.)
            .scale(Vec3::new(0.35, 0.1, 0.35))
            .with(Mesh::new(orb.clone(), gold));
        scene
            .child(leg, "tank")?
            .at(0.82, 1.58, 0.)
            .scale(Vec3::new(0.29, 0.46, 0.29))
            .with(Mesh::new(orb.clone(), gold));
    }
    scene
        .child(lk, "telemetry mast")?
        .at(-0.67, 3., 0.)
        .scale(Vec3::new(0.034, 1.75, 0.034))
        .with(Mesh::new(cube.clone(), metal));
    scene
        .child(lk, "high gain antenna")?
        .at(-0.65, 3.64, 0.)
        .rotate(Quat::from_rotation_z(-0.92))
        .with(Mesh::new(
            Geometry::cylinder_geometry(0.44, 0.09, 0.23, 24)?,
            metal,
        ));
    scene
        .child(lk, "acquisition lamp")?
        .at(-0.67, 3.9, 0.)
        .scale(Vec3::splat(0.05))
        .with(Mesh::new(orb, Material::glow(Vec3::new(12., 0.31, 0.04))));
    Ok(())
}
impl Moon {
    pub fn build(scene: &mut Scene) -> Result<Self> {
        scene.background = Vec3::new(0.001, 0.002, 0.009);
        let sky = scene.add("celestial sphere").id();
        heavens(scene, sky)?;
        let tile = terrain()?;
        let cube = Geometry::box_geometry(1., 1., 1.)?;
        let rock = Geometry::sphere_geometry(1., 5, 4)?;
        let mut sections = Vec::with_capacity(8);
        for k in 0..8 {
            let sector = scene
                .add("Mare Imbrium")
                .with(Mesh::new(tile.clone(), 0xbfbcc1u32).with_material_id(1))
                .id();
            sections.push(sector);
            if k % 2 == 0 {
                let offset = if k % 4 == 0 { 0. } else { -5.74 };
                let camp = scene.child(sector, "landing site")?.at(offset, 0., 0.).id();
                outpost(scene, camp, &cube)?;
            }
            for j in 0..115 {
                let i = (k * 115 + j) * 6;
                let x = hash(i) * 12. - 6.;
                let z = if j % 3 == 0 {
                    0.8 + hash(i + 1) * 3.
                } else {
                    -0.83 - hash(i + 1).powi(2) * 11.
                };
                let r = 0.014 + hash(i + 2).powi(6) * (z.abs() * 0.12).min(0.8);
                let tint = Vec3::new(0.26, 0.264, 0.29) * (0.28 + hash(i + 3));
                scene
                    .child(sector, "basalt")?
                    .at(x, 0., z)
                    .rotate(
                        Quat::from_rotation_y(hash(i + 4) * TAU)
                            * Quat::from_rotation_z(hash(i) * 1.7),
                    )
                    .scale(Vec3::new(r, r * 0.62, r * 1.3))
                    .with(Mesh::new(rock.clone(), tint).with_material_id(1));
            }
        }
        scene
            .add("sunlight")
            .at(4., 3., 1.3)
            .with(DirectionalLight::new(Vec3::new(1., 0.934, 0.82), 4.7));
        scene.add("Earthshine").with(HemisphereLight::new(
            Vec3::new(0.32, 0.51, 0.92),
            Vec3::new(0.49, 0.42, 0.44),
            0.58,
        ));
        let pivot = Vec3::new(0.34, 1.04, 0.);
        let camera = scene
            .add("EVA camera")
            .at(1.65, 1.31, 4.4)
            .look_at(pivot)
            .with(Camera::perspective(36., 0.045, 145.))
            .id();
        let world = SpatialWorld::new(vec![Collider::new(
            0,
            Shape::Box(Aabb {
                center: Vec3::new(0., -0.5, 0.),
                half: Vec3::new(128., 0.5, 1.84),
            }),
        )]);
        let mut vertices = Vec::with_capacity(32);
        let mut indices = Vec::with_capacity(48);
        for i in 0..8 {
            let x = i as f32 * 0.04 - 0.14;
            let z = if i == 0 || i == 7 { 0.057 } else { 0.078 };
            for (dx, dz) in [(-0.014, z), (0.014, z), (0.014, -z), (-0.014, -z)] {
                vertices.push(Vertex::new(Vec3::new(x + dx, 0., dz), Vec3::Y));
            }
            let k = i * 4;
            indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
        let tread = Geometry::new(vertices, indices)?;
        let prints = std::array::from_fn(|_| {
            scene
                .add("boot tread")
                .at(0., -10., 0.)
                .with(Mesh::new(tread.clone(), 0x4c4a54u32).with_shadows(false))
                .id()
        });
        Ok(Self {
            prints,
            stamp: 0,
            planted: [true; 2],
            camera,
            sky,
            sections,
            pivot,
            world,
        })
    }
    pub fn track(&mut self, scene: &mut Scene, feet: Vec3, pose: &Pose, cut: bool) -> Result<()> {
        if cut {
            for id in self.prints {
                scene.transform_mut(id)?.position.x -= 96.;
            }
        }
        // Stamp the tread on touchdown, not on a timer or during flight.
        for (was_down, joint) in self.planted.iter_mut().zip([6, 11]) {
            let sole = feet + pose.world[joint].transform_point3(Vec3::new(0.048, -0.11, 0.));
            if sole.y < 0.023 && !*was_down {
                scene.transform_mut(self.prints[self.stamp])?.position =
                    Vec3::new(sole.x, 0.004, sole.z);
                self.stamp = (self.stamp + 1) % self.prints.len();
                *was_down = true;
            } else if sole.y > 0.046 {
                *was_down = false;
            }
        }
        let next = Vec3::new(feet.x + 0.34, 1.04 + feet.y * 0.66, 0.);
        scene.transform_mut(self.camera)?.position += next - self.pivot;
        self.pivot = next;
        scene.transform_mut(self.sky)?.position.x = feet.x;
        for (i, &o) in self.sections.iter().enumerate() {
            let center = i as f32 * 12. + 4.5;
            let x = center + ((feet.x - center) / 96.).round() * 96.;
            if scene.transform(o)?.position.x != x {
                scene.transform_mut(o)?.position.x = x;
            }
        }
        Ok(())
    }
}
