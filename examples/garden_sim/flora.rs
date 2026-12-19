//! Shared botanical meshes. All dimensions in metres, Y up.
use super::world::{Rng, maybe_cluster};
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

/// Card units are one needle, one broad leaf, or a fern blade with its stem.
#[derive(Clone, Copy)]
pub enum Cards {
    Leaf,
    Blade,
    Grass,
    Fern,
}

/// Screen and shadow error thresholds in object metres. Interleave the
/// two crown layers so a tree never changes all its foliage at once.
pub const SHADE_ERRORS: [f32; 8] = [0.013, 0.024, 0.041, 0.063, 0.093, 0.14, 0.22, 0.32];
pub const SUN_ERRORS: [f32; 8] = [0.017, 0.031, 0.049, 0.078, 0.115, 0.17, 0.265, 0.37];
pub const GROUND_ERRORS: [f32; 5] = [0.009, 0.018, 0.032, 0.054, 0.082];

#[derive(Clone, Copy)]
pub enum Layer {
    Shade,
    Sun,
    Ground,
}

pub struct Shape {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}
pub fn radial(angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    Vec3::new(c, 0., s)
}
impl Shape {
    pub fn new(faces: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(faces * 2),
            indices: Vec::with_capacity(faces * 3),
        }
    }
    pub fn tube(&mut self, a: Vec3, b: Vec3, r: f32, end: f32, n: u32) {
        let axis = (b - a).normalize_or(Vec3::Y);
        let x = axis.any_orthonormal_vector();
        let z = axis.cross(x);
        let base = self.vertices.len() as u32;
        for j in 0..n {
            let (s, c) = (j as f32 * TAU / n as f32).sin_cos();
            let dir = x * c + z * s;
            let normal = (dir * (b - a).length() + axis * (r - end)).normalize_or(dir);
            self.vertices.push(Vertex::new(a + dir * r, normal));
            self.vertices.push(Vertex::new(b + dir * end, normal));
            let i = base + j * 2;
            let k = base + ((j + 1) % n) * 2;
            self.indices.extend([i, k, i + 1, i + 1, k, k + 1]);
        }
    }
    // Lighting and shadow pipelines draw both faces. Emit each triangle once.
    pub fn leaf(&mut self, a: Vec3, dir: Vec3, w: f32) {
        let side = dir.cross(Vec3::Y).normalize_or(Vec3::X) * w;
        let mid = a + dir * 0.46 + Vec3::Y * w * 0.54;
        let i = self.vertices.len() as u32;
        let up = side.cross(dir).normalize_or(Vec3::Y);
        let edge = side.normalize_or_zero() * 0.55;
        for (p, n) in [
            (a, up),
            (mid - side, up - edge),
            (mid + side, up + edge),
            (a + dir, up + dir.normalize_or_zero() * 0.42),
        ] {
            self.vertices.push(Vertex::new(p, n.normalize_or(up)));
        }
        self.indices.extend([i, i + 1, i + 2, i + 1, i + 3, i + 2]);
    }
    /// Ellipsoid with shared rings and smooth normals. The lower half sinks into its support.
    pub fn dome(&mut self, center: Vec3, radii: Vec3, sides: u32, bands: u32) {
        let base = self.vertices.len() as u32;
        for i in 0..=bands {
            let v = i as f32 / bands as f32;
            let (y, r) = ((v - 0.5) * TAU * 0.5).sin_cos();
            for j in 0..sides {
                let d = radial(j as f32 * TAU / sides as f32) * r + Vec3::Y * y;
                self.vertices.push(Vertex::new(
                    center + d * radii,
                    (d / radii).normalize_or(Vec3::Y),
                ));
                if i < bands {
                    let a = base + i * sides + j;
                    let b = base + i * sides + (j + 1) % sides;
                    if i > 0 {
                        self.indices.extend([a, a + sides, b]);
                    }
                    if i + 1 < bands {
                        self.indices.extend([b, a + sides, b + sides]);
                    }
                }
            }
        }
    }

    /// Tapered ribbon. The root grows upright, then the blade bends out of
    /// the tuft. Rotate the cross section toward the tip to catch grazing light.
    pub fn grass_blade(&mut self, root: Vec3, lean: Vec3, height: f32, width: f32) {
        let out = lean.normalize_or(Vec3::X);
        let side = out.cross(Vec3::Y);
        let i = self.vertices.len() as u32;
        for t in [0_f32, 0.52, 0.82] {
            let p = root + lean * t * t + Vec3::Y * height * t * (1.45 - 0.45 * t);
            let tangent = lean * (2. * t) + Vec3::Y * height * (1.45 - 0.9 * t);
            let rib = (side + out * t * 0.55).normalize();
            let normal = rib.cross(tangent).normalize_or(Vec3::Y);
            for sign in [-1., 1.] {
                self.vertices.push(Vertex::new(
                    p + rib * (sign * width * (1. - t * t)),
                    (normal + rib * (sign * 0.38)).normalize(),
                ));
            }
        }
        self.vertices.push(Vertex::new(
            root + lean + Vec3::Y * height,
            (Vec3::Y - out * 0.2).normalize(),
        ));
        self.indices
            .extend([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6].map(|j| i + j));
    }
    /// Oval leaf with a bent midrib and different normals on its two halves.
    pub fn blade(&mut self, root: Vec3, dir: Vec3, width: f32) {
        let side = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        let n = side.cross(dir).normalize_or(Vec3::Y);
        let i = self.vertices.len() as u32;
        let mid = root + dir * 0.43 + n * width * 0.29;
        let shoulder = root + dir * 0.76 + n * width * 0.15;
        let along = dir.normalize_or_zero();
        for (p, tilt) in [
            (root, -along * 0.42),
            (mid - side * width, -side * 0.67),
            (mid + side * width, side * 0.67),
            (shoulder - side * width * 0.68, along * 0.2 - side * 0.49),
            (shoulder + side * width * 0.68, along * 0.2 + side * 0.49),
            (root + dir, along * 0.58),
            (mid + n * width * 0.35, Vec3::ZERO),
        ] {
            self.vertices
                .push(Vertex::new(p, (n + tilt).normalize_or(n)));
        }
        self.indices
            .extend([0, 1, 6, 0, 6, 2, 1, 3, 6, 6, 3, 4, 6, 4, 2, 3, 5, 4].map(|j| i + j));
    }
    /// Thin whole botanical units, never individual triangles. Each dyadic
    /// sample is a subset of the previous one, with a different phase per
    /// block to avoid selecting only one side of regularly spaced twigs.
    pub fn card_mesh(self, color: [f32; 3], cards: Cards, layer: Layer) -> Result<Mesh> {
        let errors = match layer {
            Layer::Shade => &SHADE_ERRORS[..],
            Layer::Sun => &SUN_ERRORS[..],
            Layer::Ground => &GROUND_ERRORS[..],
        };
        let (vertices, indices, tip_vertex) = match cards {
            Cards::Leaf => (4, 6, 3),
            Cards::Blade => (7, 18, 5),
            Cards::Grass => (7, 15, 6),
            Cards::Fern => (11, 24, 5),
        };
        anyhow::ensure!(
            self.vertices.len().is_multiple_of(vertices)
                && self.indices.len() / indices == self.vertices.len() / vertices
                && self.indices.len().is_multiple_of(indices),
            "card layout does not match the botanical units"
        );
        let mut mesh = self.mesh(color, None)?;
        for (level, &error) in errors.iter().enumerate() {
            let stride = 2usize << level;
            let source = mesh.geometry();
            let count = (source.vertices().len() / vertices).div_ceil(stride);
            // Beyond the first tier the ridge is sub-pixel. Keep the two
            // shoulders and the tip rather than drawing six tiny triangles.
            // The hairline fern stem also disappears into the leaflets here.
            let simple = level > 0 && !matches!(cards, Cards::Leaf);
            let mut verts = Vec::with_capacity(count * if simple { 4 } else { vertices });
            let mut tris = Vec::with_capacity(count * if simple { 6 } else { indices });
            // Recover much of the lost projected area without inflating the
            // crown by sqrt(stride) in every direction. Ground stays rooted.
            let spread = (stride as f32).powf(0.46);
            let length = if matches!(layer, Layer::Ground) {
                1.
            } else {
                spread.min(4.)
            };
            for (block, chunk) in source.vertices().chunks(vertices * stride).enumerate() {
                let first = block * stride;
                let phase = (first / 128).wrapping_mul(73) ^ 0x55;
                let offset = (phase & (stride - 1)).min(chunk.len() / vertices - 1);
                let unit = &chunk[offset * vertices..(offset + 1) * vertices];
                let mut root = Vec3::from(unit[0].position);
                if matches!(cards, Cards::Grass) {
                    root = root.lerp(Vec3::from(unit[1].position), 0.5);
                }
                let tip = Vec3::from(unit[tip_vertex].position);
                let axis = (tip - root).normalize_or_zero();
                let base = verts.len() as u32;
                let expand = |j: usize| {
                    let v = &unit[j];
                    let p = Vec3::from(v.position);
                    if matches!(cards, Cards::Grass) {
                        // Widen each pair about its own rib, not the straight
                        // root-to-tip chord: thinning must not amplify the bow.
                        let peer =
                            Vec3::from(unit[if j == tip_vertex { j } else { j ^ 1 }].position);
                        let position = p + (p - peer) * (0.5 * (spread - 1.));
                        return Vertex::new(position, Vec3::from(v.normal));
                    }
                    // Keep the attachment point and cap spray length.
                    let along = axis * axis.dot(p - root);
                    let across = p - root - along;
                    let position = root + along * length + across * spread;
                    Vertex::new(position, Vec3::from(v.normal))
                };
                if simple {
                    let edge = if matches!(cards, Cards::Grass) { 2 } else { 1 };
                    verts.push(Vertex::new(root, Vec3::from(unit[0].normal)));
                    verts.extend([edge, edge + 1, tip_vertex].map(expand));
                    tris.extend([0, 1, 2, 1, 3, 2].map(|j| base + j));
                    continue;
                }
                verts.extend((0..unit.len()).map(expand));
                let src = first + offset;
                let start = src * indices;
                let vertex = (src * vertices) as u32;
                tris.extend(
                    source.indices()[start..start + indices]
                        .iter()
                        .map(|&i| base + (i - vertex)),
                );
            }
            mesh.add_level(Geometry::new(verts, tris)?, error)?;
        }
        Ok(mesh)
    }

    pub fn mesh(self, rgb: [f32; 3], cluster: Option<u32>) -> Result<Mesh> {
        let geom = maybe_cluster(Geometry::new(self.vertices, self.indices)?, cluster)?;
        Ok(Mesh::new(
            geom,
            Material {
                color: Vec3::from_array(rgb),
                metalness: 0.,
                roughness: 0.91,
                emissive: Vec3::ZERO,
            },
        ))
    }
}
/// The shapes of one tree, before any of them becomes a mesh. Growing them draws from
/// the shared random sequence and has to happen in order; [`TreeShapes::build`] does
/// not, so the virtual geometry of every tree is built side by side.
pub struct TreeShapes {
    pub kind: usize,
    pub trunk: Shape,
    pub distant_trunk: Shape,
    pub far_trunk: Shape,
    pub shade: Shape,
    pub sun: Shape,
    pub wood: Shape,
    pub twigs: Shape,
    pub limbs: Shape,
    pub markings: Shape,
}
pub fn tree(kind: usize, rng: &mut Rng, cluster: Option<u32>) -> Result<Vec<Mesh>> {
    tree_shapes(kind, rng).build(cluster)
}
pub fn tree_shapes(kind: usize, rng: &mut Rng) -> TreeShapes {
    let fir = kind.is_multiple_of(3);
    let birch = kind % 3 == 1;
    let mut wood = Shape::new(8900);
    let mut limbs = Shape::new(600);
    let mut twigs = Shape::new(3360);
    let mut distant_trunk = Shape::new(72);
    let mut far_trunk = Shape::new(12);
    let mut trunk = Shape::new(3840);
    let mut markings = Shape::new(if birch { 4240 } else { 0 });
    let mut leaves = [Shape::new(24000), Shape::new(24000)];
    let h = [17., 13., 10., 14., 11., 9.5, 18., 11.5, 13., 13., 10., 10.5][kind % 12];
    let r = if birch {
        0.155
    } else if fir {
        0.248
    } else {
        0.34
    };
    let lean = radial(rng.f32() * TAU)
        * if fir {
            0.52
        } else if birch {
            1.65
        } else {
            2.15
        };
    let stem = |v: f32| {
        let bend = if fir { 0.06 } else { 0.26 };
        Vec3::Y * (v * h)
            + lean * (1.42 * v - 0.42 * v * v)
            + Vec3::X * (v * 10.).sin() * bend
            + Vec3::Z * (v * 16.).sin() * bend * 0.48
    };
    for i in 0..6 {
        let a = i as f32 / 6.;
        let b = (i + 1) as f32 / 6.;
        distant_trunk.tube(
            stem(a),
            stem(b),
            r * (1. - a).powf(0.74),
            r * (1. - b).powf(0.74),
            6,
        );
    }
    // Keep the trunk's lean and midpoint once the bark is subpixel.
    far_trunk.tube(stem(0.), stem(0.5), r, r * 0.6, 3);
    far_trunk.tube(stem(0.5), stem(1.), r * 0.6, 0.01, 3);
    // Continuous rings share vertices even where the trunk curves.
    let sides = 40;
    for i in 0..=48 {
        let t = i as f32 / 48.;
        let radius = r * ((1. - t).powf(0.74) + 0.6 * (-t * 40.).exp());
        for j in 0..sides {
            let angle = TAU * j as f32 / sides as f32;
            let dir = radial(angle);
            let ridge = (angle * 13. + t * 4.).sin() * 0.06 + (angle * 7. - t * 3.).cos() * 0.055;
            let p = stem(t) + dir * radius * (1. + ridge);
            let normal = (dir + radial(angle + 1.57) * ridge * 4.).normalize();
            trunk.vertices.push(Vertex::new(p, normal));
            if i < 48 {
                let a = i * sides + j;
                let b = i * sides + (j + 1) % sides;
                trunk
                    .indices
                    .extend([a, a + sides, b, b, a + sides, b + sides]);
            }
        }
    }
    if birch {
        // Horizontal lenticels follow the fluting of the white bark.
        let mut seed = Rng(0xabc624 + kind as u64);
        for _ in 0..128 {
            let t = seed.range(0.018, 0.72);
            let a = seed.range(0., TAU);
            let length = seed.range(0.24, 1.38);
            let w = seed.range(0.005, 0.023);
            let point = |u: f32| {
                let angle = a + u * length;
                let ridge =
                    (angle * 13. + t * 4.).sin() * 0.06 + (angle * 7. - t * 3.).cos() * 0.055;
                let radius = r * ((1. - t).powf(0.74) + 0.6 * (-t * 40.).exp());
                stem(t) + radial(angle) * (radius * (1. + ridge) + 0.003) + Vec3::Y * (0.012 * u)
            };
            for i in 0..4 {
                let u = i as f32 * 0.25;
                markings.tube(point(u), point(u + 0.25), w * (1. - u), w * (0.76 - u), 4);
            }
        }
    }
    let roots = if birch { &mut markings } else { &mut wood };
    for i in 0..10 {
        let d = radial(i as f32 * 2.4);
        roots.tube(
            Vec3::Y * 0.43,
            d * rng.range(0.6, 1.34) - Vec3::Y * 0.15,
            r * 0.76,
            0.024,
            7,
        );
    }
    // Broken lower whorls on mature spruce. Keep the snags on the wood
    // mesh so the small forks disappear with the fine branch tier.
    if fir {
        let mut seed = Rng(0xa507 + kind as u64);
        for j in 0..15 {
            let t = seed.range(0.06, 0.26);
            let dir = radial(j as f32 * 2.4 + seed.range(-0.2, 0.2));
            let base = stem(t);
            let elbow = base + dir * seed.range(0.25, 0.59) - Vec3::Y * 0.12;
            let tip = elbow + dir * seed.range(0.1, 0.61) + Vec3::Y * seed.range(-0.14, 0.18);
            wood.tube(base, elbow, 0.043, 0.022, 5);
            wood.tube(elbow, tip, 0.022, 0.007, 4);
            wood.tube(
                elbow,
                elbow + (dir.cross(Vec3::Y) + dir) * 0.16,
                0.013,
                0.002,
                3,
            );
        }
    }
    // A few thicker scaffolds carry a broad crown; the remaining branches
    // grow from these forks rather than radiating from a perfectly straight pole.
    let fork = |j: usize, t: f32| {
        let parent = 0.16 + 0.034 * (j % 4) as f32;
        let dir = radial((j % 4) as f32 * 2.4 + kind as f32);
        stem(parent).lerp(stem(0.93), t) + dir * (t * (2.6 - t) * 1.18)
    };
    if !fir && !birch {
        for j in 0..4 {
            for k in 0..5 {
                let t = k as f32 * 0.2;
                let a = fork(j, t);
                let b = fork(j, t + 0.2);
                wood.tube(a, b, 0.16 - 0.14 * t, 0.132 - 0.14 * t, 8);
                twigs.tube(a, b, 0.16 - 0.14 * t, 0.132 - 0.14 * t, 5);
                limbs.tube(a, b, 0.16 - 0.14 * t, 0.132 - 0.14 * t, 4);
            }
        }
    }
    let count = if fir { 96 } else { 38 };
    for j in 0..count {
        let t = j as f32 / count as f32;
        let v = if fir {
            0.25 + 0.74 * t
        } else {
            0.31 + 0.66 * t
        };
        let oak = !fir && !birch;
        let a = if oak {
            fork(j, 0.22 + 0.78 * t)
        } else {
            stem(v)
        };
        let axis = if oak {
            (j % 4) as f32 * 2.4 + kind as f32 + 1.3 * (j as f32 * 1.74).sin()
        } else {
            j as f32 * 2.4
        };
        let angle = axis + rng.range(-0.2, 0.2);
        let length = rng.range(1.7, 3.35)
            * if fir {
                (1.09 - t) * (1.05 + 0.18 * (j as f32 * 0.82).cos())
            } else {
                (1. - t * t).sqrt()
            };
        let dir = radial(angle);
        let b = a
            + dir * length
            + Vec3::Y
                * if fir {
                    rng.range(-0.65, 0.15) * length * 0.4
                } else {
                    rng.range(0.9, 2.7)
                };
        let radius = 0.061 * (1. - t) + 0.014;
        wood.tube(a, b, radius, 0.012, 6);
        twigs.tube(a, b, radius, 0.012, 4);
        limbs.tube(a, b, radius, 0.012, 3);
        for k in 0..if fir { 9 } else { 12 } {
            let u = 0.25 + 0.75 * k as f32 / if fir { 8. } else { 11. };
            let start = a.lerp(b, u);
            let side = if k % 2 == 0 { 1. } else { -1. };
            let twig = radial(angle + side * rng.range(0.4, 1.55));
            let tip = if fir {
                start + (twig * (0.50 - 0.29 * u) - Vec3::Y * (0.21 - 0.18 * u)) * length
            } else {
                start + twig * rng.range(0.45, 1.28) + Vec3::Y * rng.range(0.15, 1.1)
            };
            wood.tube(start, tip, 0.019, 0.004, 4);
            if (j + k) % 2 == 0 {
                twigs.tube(start, tip, 0.022, 0.005, 3);
            }
            let layer = usize::from(rng.f32() < 0.24 + t * 0.42);
            for _ in 0..if fir { 6 } else { 14 } {
                let p = start.lerp(tip, rng.f32());
                let d = radial(rng.f32() * TAU);
                if fir {
                    let spray = (d * 0.32 + twig * 0.32 - Vec3::Y * rng.range(0.06, 0.48))
                        * (1.15 - t * 0.65);
                    let side = spray.cross(Vec3::Y).normalize_or(Vec3::X);
                    leaves[layer].leaf(p, spray, 0.053);
                    for sign in [-1., 1.] {
                        leaves[layer].leaf(
                            p + spray * 0.23,
                            spray * 0.63 + side * sign * 0.15 + Vec3::Y * (0.055 * sign),
                            0.043,
                        );
                    }
                } else {
                    let q = p + d * rng.range(0.15, 0.5) + Vec3::Y * rng.range(-0.29, 0.34);
                    leaves[layer].blade(p, (q - p) * 0.93, if birch { 0.091 } else { 0.124 });
                }
            }
        }
    }
    let [shade, sun] = leaves;
    TreeShapes {
        kind,
        trunk,
        distant_trunk,
        far_trunk,
        shade,
        sun,
        wood,
        twigs,
        limbs,
        markings,
    }
}
impl TreeShapes {
    /// Turn the shapes into the meshes of the tree: trunk, two leaf layers, wood and,
    /// on a birch, the bark markings.
    pub fn build(self, cluster: Option<u32>) -> Result<Vec<Mesh>> {
        let Self {
            kind,
            trunk,
            distant_trunk,
            far_trunk,
            shade,
            sun,
            wood,
            twigs,
            limbs,
            markings,
        } = self;
        let fir = kind.is_multiple_of(3);
        let birch = kind % 3 == 1;
        let bark = if birch {
            [0.42, 0.36, 0.273]
        } else {
            [0.16, 0.096, 0.057]
        };
        let (dark, light) = match kind % 6 {
            0 => ([0.024, 0.075, 0.042], [0.065, 0.151, 0.067]),
            3 => ([0.034, 0.088, 0.024], [0.109, 0.207, 0.039]),
            4 => ([0.20, 0.086, 0.015], [0.549, 0.292, 0.036]),
            1 => ([0.105, 0.188, 0.026], [0.27, 0.39, 0.055]),
            2 => ([0.042, 0.12, 0.023], [0.11, 0.255, 0.042]),
            _ => ([0.063, 0.137, 0.032], [0.197, 0.292, 0.041]),
        };
        let mut parts = Vec::with_capacity(4 + usize::from(birch));
        let virtual_part = |shape: Shape, color: [f32; 3]| -> Result<Mesh> {
            let mut mesh = shape.mesh(color, None)?;
            if let Some(size) = cluster
                && mesh.geometry.indices().len() / 3 > size as usize
            {
                mesh = mesh.with_virtual_geometry(size)?;
            }
            Ok(mesh.with_surface_detail(SurfaceDetail::Bark).as_static())
        };
        let cards = if fir { Cards::Leaf } else { Cards::Blade };
        parts.push(
            virtual_part(trunk, bark)?
                .with_lod(
                    Geometry::new(distant_trunk.vertices, distant_trunk.indices)?,
                    0.105,
                )?
                .with_lod(Geometry::new(far_trunk.vertices, far_trunk.indices)?, 0.23)?,
        );
        parts.push(
            shade
                .card_mesh(dark, cards, Layer::Shade)?
                .with_surface_detail(SurfaceDetail::Foliage),
        );
        parts.push(
            sun.card_mesh(light, cards, Layer::Sun)?
                .with_surface_detail(SurfaceDetail::Foliage),
        );
        parts.push(
            virtual_part(wood, bark)?
                .with_lod(Geometry::new(twigs.vertices, twigs.indices)?, 0.038)?
                .with_lod(Geometry::new(limbs.vertices, limbs.indices)?, 0.085)?,
        );
        if birch {
            // Lenticels are millimetres thick: drop them once unresolved and
            // keep only the root silhouette. No extra shadow draw for the stripes.
            let mut roots = Shape::new(48);
            for i in 0..8 {
                roots.tube(
                    Vec3::Y * 0.4,
                    radial(i as f32 * 2.4) * 0.83 - Vec3::Y * 0.13,
                    0.12,
                    0.02,
                    3,
                );
            }
            parts.push(
                virtual_part(markings, [0.082, 0.05, 0.031])?
                    .with_lod(Geometry::new(roots.vertices, roots.indices)?, 0.021)?
                    .with_shadows(false),
            );
        }
        Ok(parts)
    }
}

pub fn grass(rng: &mut Rng, fern: bool) -> Shape {
    let mut shape = Shape::new(if fern { 1584 } else { 1080 });
    for i in 0..if fern { 11 } else { 36 } {
        let angle = i as f32 * 2.4;
        let d = radial(angle);
        if fern {
            let tip = (d + Vec3::Y * rng.range(0.4, 1.5)) * rng.range(0.29, 0.61);
            for j in 0..18 {
                let t = j as f32 / 18.;
                let p = tip * t + Vec3::Y * (t * (1. - t) * 0.62 - 0.045);
                let side = radial(angle + if j % 2 == 0 { 1.17 } else { -1.17 });
                shape.blade(p, side * (0.17 * (1. - t) + 0.03), 0.035 * (1. - t) + 0.012);
                shape.leaf(p, tip / 16. + Vec3::Y * (1. - 2. * t) * 0.034, 0.009);
            }
        } else {
            let root = d * rng.range(0., 0.72) - Vec3::Y * 0.065;
            let h = rng.range(0.21, 0.59);
            for _ in 0..6 {
                let lean = radial(rng.f32() * TAU) * rng.range(0.045, 0.34);
                shape.grass_blade(
                    root + lean * 0.11,
                    lean,
                    h * rng.range(0.62, 1.16),
                    rng.range(0.005, 0.015),
                );
            }
        }
    }
    shape
}

pub fn debris(rng: &mut Rng, cluster: Option<u32>) -> Result<Vec<(&'static str, Mesh)>> {
    let mut log = Shape::new(700);
    let mut stump = Shape::new(700);
    let mut nest = Shape::new(2400);
    let mut stems = Shape::new(2760);
    let mut caps = Shape::new(1920);
    let mut moss = Shape::new(3024);
    let mut far_stems = Shape::new(60);
    let mut far_caps = Shape::new(240);
    let mut far_moss = Shape::new(140);
    let mut far_stones = Shape::new(280);
    let mut sticks = Shape::new(400);
    let y = Vec3::Y;
    log.tube(
        -Vec3::X * 1.6 + y * 0.12,
        Vec3::X * 1.6 + y * 0.17,
        0.22,
        0.14,
        16,
    );
    stump.tube(-y * 0.14, y * 0.51, 0.39, 0.29, 18);
    stump.tube(y * 0.51, y * 0.52, 0.29, 0.001, 18);
    nest.tube(-y * 0.13, y * 0.51, 0.81, 0.21, 24);
    nest.tube(y * 0.51, y * 0.56, 0.21, 0.001, 24);
    for i in 0..220 {
        let d = radial(2.4 * i as f32);
        let r = rng.range(0., 0.72);
        let p = d * r + y * (0.54 - (r - 0.18).max(0.) * 1.05);
        nest.tube(p, p + radial(rng.f32() * TAU) * 0.134, 0.014, 0.007, 4);
    }
    for i in 0..10 {
        let d = radial(2.4 * i as f32);
        stump.tube(y * 0.34, d * 0.64 - y * 0.09, 0.15, 0.037, 7);
        log.tube(
            Vec3::X * rng.range(-1.5, 1.5) + y * 0.18,
            d * 0.53 + y * rng.range(0.2, 0.64),
            0.053,
            0.015,
            6,
        );
        let a = d * rng.f32();
        let b = a + radial(rng.f32() * TAU) * rng.range(0.24, 0.87);
        sticks.tube(a, b + y * 0.067, 0.029, 0.012, 5);
        sticks.tube(a.lerp(b, 0.5), b + d * 0.23, 0.014, 0.003, 5);
        let base = d * rng.range(0.04, 0.44);
        let h = rng.range(0.084, 0.21);
        let p = base + y * h;
        stems.tube(base - y * 0.064, p, h * 0.17, h * 0.11, 8);
        let cap = p + y * h * 0.09;
        let radii = Vec3::new(0.63, 0.28, 0.63) * h;
        caps.dome(cap, radii, 16, 7);
        far_caps.dome(cap, radii, 6, 3);
        far_stems.tube(base - y * 0.064, p, h * 0.18, h * 0.12, 3);
        // Pale scales follow the cap surface.
        for j in 0..13 {
            let u = (j as f32 + 0.5) / 13.;
            let spot = cap
                + (d * 0.02
                    + radial(j as f32 * 2.4) * 0.57 * u.sqrt()
                    + y * 0.28 * (1. - 0.82 * u).sqrt())
                    * h;
            stems.dome(
                spot,
                Vec3::splat(h * (0.035 + 0.013 * (j % 3) as f32)),
                5,
                3,
            );
        }
    }
    for i in 0..42 {
        let p = radial(i as f32 * 2.4) * rng.range(0., 0.59);
        let h = rng.range(0.06, 0.18);
        let radii = Vec3::new(1.38, 0.89, 1.42) * h;
        moss.dome(p, radii, 9, 5);
        if i % 3 == 0 {
            far_moss.dome(p, radii * Vec3::new(1.48, 1., 1.48), 5, 2);
        }
    }
    let mut flowers = Shape::new(900);
    let mut stalks = Shape::new(500);
    let mut stones = Shape::new(1300);
    let mut local = Rng(0x6bad22);
    for j in 0..14 {
        let d = radial(j as f32 * 2.4);
        let root = d * local.range(0.08, 0.55);
        let p = root + y * local.range(0.17, 0.42) + d * 0.053;
        stalks.tube(root - y * 0.08, p, 0.006, 0.003, 4);
        stalks.blade(root.lerp(p, 0.54), d * 0.09 + y * 0.043, 0.021);
        for k in 0..8 {
            flowers.blade(p, radial(k as f32 * TAU / 8.) * 0.046 + y * 0.019, 0.014);
        }
        let r = local.range(0.036, 0.17);
        let radii = Vec3::new(1.34, 0.73, 1.) * r;
        stones.dome(root, radii, 10, 5);
        far_stones.dome(root, radii, 5, 3);
    }
    let mut items = Vec::with_capacity(10);
    for (name, shape, col, distant) in [
        ("snag", log, [0.113, 0.056, 0.023], None),
        ("stump", stump, [0.19, 0.105, 0.041], None),
        ("anthill", nest, [0.125, 0.055, 0.017], None),
        ("stems", stems, [0.78, 0.63, 0.43], Some(far_stems)),
        ("caps", caps, [0.61, 0.081, 0.018], Some(far_caps)),
        ("moss", moss, [0.105, 0.17, 0.021], Some(far_moss)),
        ("sticks", sticks, [0.19, 0.104, 0.039], None),
        ("wildflowers", flowers, [0.95, 0.80, 0.36], None),
        ("stalks", stalks, [0.11, 0.28, 0.024], None),
        ("stones", stones, [0.19, 0.177, 0.147], Some(far_stones)),
    ] {
        let mut mesh = shape.mesh(col, cluster)?.as_static();
        if let Some(far) = distant {
            mesh.add_level(Geometry::new(far.vertices, far.indices)?, 0.017)?;
        }
        items.push((name, mesh));
    }
    Ok(items)
}
