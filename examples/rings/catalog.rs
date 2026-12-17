//! Orbital cells in the same immutable pack as the texture tails. Only the
//! spatial index and reusable mesh templates survive the bake.
use super::{
    FRAGMENTS_PER_TEXTURE, OBJECTS, frame_height, frame_width,
    orbits::{self, GM, Orbit, random},
};
use anyhow::{Context, Result};
use std::{f32::consts::TAU, io::Write};
use vela::{
    asset::{instances::InstanceStream, residency::ResidencyManager},
    prelude::*,
    simd,
};

pub const PER_PAGE: usize = 1024;
pub const PAGE_BYTES: usize = PER_PAGE * 8;
pub const MAIN_PAGES: usize = 512;
pub const SLOTS: usize = 1024;
pub const MESH_COUNT: usize = 16 * FRAGMENTS_PER_TEXTURE;
pub const MESH_PAGES: usize = OBJECTS / MESH_COUNT;
pub const MESH_BYTES: usize = MESH_COUNT * size_of::<MeshRecord>();

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshRecord {
    pub radius: f32,
    pub phase: f32,
    pub node: f32,
    pub tilt: f32,
    pub spin: [f32; 3],
    pub roughness: f32,
    pub scale: [f32; 3],
    pub shape: u32,
    pub color: [f32; 3],
    pub material: u32,
}

// Eight radial rows by 128 longitudes. The window moves through this global
// dataset; revisiting a cell reads the exact original bodies, not new samples.
pub const FIRST_ROW: usize = 1864;
pub const END_ROW: usize = 3512;
pub const COLUMNS: usize = 16384;
pub const FINE_PAGES: usize = (END_ROW - FIRST_ROW) * COLUMNS / PER_PAGE;
pub const PACK_BYTES: usize = (MAIN_PAGES + FINE_PAGES) * PAGE_BYTES + MESH_PAGES * MESH_BYTES;

#[derive(Clone, Copy)]
pub struct Cell {
    pub inner: f32,
    pub outer: f32,
    pub angle: f32,
    pub half_angle: f32,
}
impl Cell {
    /// Angular endpoints shear at different rates. Bound the chord by its
    /// arc length, including out-of-plane motion and the largest boulder.
    pub fn bounds(self, time: f32) -> Bounds {
        let fast = time * (GM / self.inner.powi(3)).sqrt();
        let slow = time * (GM / self.outer.powi(3)).sqrt();
        let (s, c) = (self.angle + (fast + slow) * 0.5).sin_cos();
        let r = (self.inner + self.outer) * 0.5;
        let arc = (self.half_angle + (fast - slow).abs() * 0.5).min(2.);
        let h = (self.outer - r) + r * arc + 4.;
        Bounds {
            center: Vec3::new(r * s, 0., r * c),
            half_size: Vec3::new(h, 7., h),
        }
    }
}

pub struct Catalog {
    pub start: usize,
    pub cells: Vec<Cell>,
    pub boxes: [Vec<f32>; 6],
    pub mask: Vec<u64>,
    pub objects: Vec<Vec<Object>>,
    pub last_seen: Vec<u64>,
    pub templates: Vec<Mesh>,
    pub animated_at: Option<f32>,
}

impl Catalog {
    pub fn bake(file: &mut impl Write, start: usize) -> Result<Self> {
        let n = MAIN_PAGES + MESH_PAGES;
        let mut cells = Vec::with_capacity(n);
        // Store the actual radius (1/25600 Mm), initial longitude (24-bit
        // turn), height and size samples. Bit 23 of radius identifies fines.
        let mut page = [[0u32; 2]; PER_PAGE];
        for (inner, outer, rows) in [
            (92., 117.58, 38),
            (122.17, 136.44, 20),
            (74.7, 92., 5),
            (140.05, 140.42, 1),
        ] {
            for row in 0..rows {
                let dr = (outer - inner) / rows as f32;
                let lo = inner + row as f32 * dr;
                for col in 0..8 {
                    cells.push(Cell {
                        inner: lo,
                        outer: lo + dr + 0.34,
                        angle: TAU * (col as f32 + 0.5) / 8.,
                        half_angle: TAU / 16.,
                    });
                    for (i, record) in page.iter_mut().enumerate() {
                        let id = ((cells.len() - 1) * PER_PAGE + i) as u32 * 4;
                        let mut r = lo + dr * random(id);
                        if (133.42..137.).contains(&r) {
                            r += 0.34;
                        }
                        let lon = (col << 21) | (random(id + 1) * 2097152.) as u32;
                        *record = [
                            (r * 25600.) as u32 | ((random(id + 2) * 256.) as u32) << 24,
                            lon | ((random(id + 3) * 256.) as u32) << 24,
                        ];
                    }
                    file.write_all(bytemuck::cast_slice(&page))?;
                }
            }
        }
        for group in 0..MESH_PAGES {
            let (inner, outer, base, span, inclination) = match group % 20 {
                0..=1 => (140.05, 140.42, 0.05, 0.2, 0.009),
                2..=4 => (126., 136.7, 0.13, 0.49, 0.024),
                5..=13 => (92., 117.5, 0.065, 0.44, 0.024),
                _ => (122.3, 136.7, 0.065, 0.44, 0.024),
            };
            let angle = random(group as u32 + 1921) * TAU;
            cells.push(Cell {
                inner,
                outer,
                angle,
                half_angle: 0.24,
            });
            for i in 0..MESH_COUNT {
                let id = (group * MESH_COUNT + i) as u32;
                let rand = |k| random(id * 16 + k);
                let radius = inner + (outer - inner) * rand(2);
                let node = rand(3) * TAU;
                let size = base + span * rand(9).powi(4);
                let phase = angle
                    + (random(id / FRAGMENTS_PER_TEXTURE as u32 + 7429) - 0.5) * 0.30
                    + (rand(4) - 0.5) * 0.18;
                let warm = 2. * rand(1) - 1.;
                let tint = if group % 20 < 2 {
                    Vec3::ONE
                } else if group % 20 < 5 {
                    Vec3::new(0.84, 0.75, 0.65)
                } else {
                    Vec3::new(0.84, 0.86, 0.89)
                };
                let color = tint
                    * (0.62 + 0.44 * rand(0))
                    * Vec3::new(1. + 0.10 * warm, 1., 1. - 0.13 * warm);
                let record = MeshRecord {
                    radius,
                    phase: phase - node,
                    node,
                    tilt: inclination * rand(5),
                    spin: [rand(6) * 0.0018, rand(7) * 0.0018, rand(8) * 0.0018],
                    roughness: 0.81 + 0.18 * rand(13),
                    scale: [
                        size * (0.7 + rand(10)),
                        size * (0.55 + rand(11) * 0.5),
                        size * (0.73 + rand(14) * 0.54),
                    ],
                    shape: id % FRAGMENTS_PER_TEXTURE as u32,
                    color: color.to_array(),
                    material: id / FRAGMENTS_PER_TEXTURE as u32,
                };
                file.write_all(bytemuck::bytes_of(&record))?;
            }
        }
        for row in (FIRST_ROW..END_ROW).step_by(8) {
            for col in (0..COLUMNS).step_by(128) {
                for (j, strip) in page.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                    let r = (row + j) as u32;
                    for (i, four) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let c = (col + i * 4) as u32;
                        let noise = samples(r * COLUMNS as u32 + c);
                        for (k, (out, bits)) in four.iter_mut().zip(noise).enumerate() {
                            *out = [
                                (1 << 23) | (r << 10) | (bits & 0xff0003ff),
                                ((c + k as u32) << 10)
                                    | ((bits >> 10) & 1023)
                                    | ((bits << 4) & 0xff000000),
                            ];
                        }
                    }
                }
                file.write_all(bytemuck::cast_slice(&page))?;
            }
        }
        Ok(Self {
            start,
            cells,
            boxes: std::array::from_fn(|_| vec![0.; n]),
            mask: Vec::with_capacity(n.div_ceil(64)),
            objects: (0..MESH_PAGES)
                .map(|_| Vec::with_capacity(MESH_COUNT))
                .collect(),
            last_seen: vec![0; MESH_PAGES],
            templates: orbits::templates()?,
            animated_at: None,
        })
    }

    pub fn select(
        &mut self,
        scene: &mut Scene,
        camera: Object,
        seconds: f32,
        stream: &mut InstanceStream,
        manager: &mut ResidencyManager,
    ) -> Result<()> {
        let transform = scene.transform(camera)?;
        let eye = transform.position;
        let projection = scene
            .get::<Camera>(camera)
            .context("missing camera")?
            .projection_matrix(frame_width() as f32 / frame_height() as f32)?;
        let clip = projection * Mat4::from(transform.affine().inverse());
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let planes = [w + x, w - x, w + y, w - y, z, w - z];
        for (i, cell) in self.cells.iter().enumerate() {
            let Bounds {
                center: c,
                half_size: h,
            } = cell.bounds(seconds);
            for (out, value) in self.boxes.iter_mut().zip([c.x, c.y, c.z, h.x, h.y, h.z]) {
                out[i] = value;
            }
        }
        let [cx, cy, cz, hx, hy, hz] = &self.boxes;
        simd::cull_boxes(
            &planes,
            simd::Boxes {
                cx,
                cy,
                cz,
                hx,
                hy,
                hz,
            },
            &mut self.mask,
        );
        let visible = |i: usize| self.mask[i / 64] & (1 << (i % 64)) != 0;
        for i in 0..MAIN_PAGES {
            if visible(i) {
                let center = Vec3::new(cx[i], 0., cz[i]);
                stream.request(
                    self.start + i * PAGE_BYTES,
                    priority(eye, center, &planes, 1.),
                )?;
            }
        }
        if eye.y < 12. {
            self.fines(eye, seconds, &planes, stream)?;
        }
        // Even at a 16 KiB CPU cap leave room for an instance page and mips.
        let batch = (manager.pages.budget / (MESH_BYTES * 3)).clamp(1, 8);
        let mut queued = 0;
        for (group, objects) in self.objects.iter_mut().enumerate() {
            if !visible(group + MAIN_PAGES) {
                if manager.frame - self.last_seen[group] > 30 {
                    for id in objects.drain(..) {
                        scene.remove(id)?;
                    }
                }
                continue;
            }
            self.last_seen[group] = manager.frame;
            if !objects.is_empty() || queued >= batch {
                continue;
            }
            let start = self.start + MAIN_PAGES * PAGE_BYTES + group * MESH_BYTES;
            let Some(bytes) = manager
                .pages
                .window(&stream.source, start..start + MESH_BYTES, 0)?
            else {
                queued += 1;
                continue;
            };
            self.animated_at = None;
            for (i, bytes) in bytes
                .as_chunks::<{ size_of::<MeshRecord>() }>()
                .0
                .iter()
                .enumerate()
            {
                let record = bytemuck::pod_read_unaligned::<MeshRecord>(bytes);
                let orbit = Orbit {
                    radius: record.radius,
                    omega: (GM / record.radius.powi(3)).sqrt(),
                    phase: record.phase,
                    plane: Quat::from_rotation_y(record.node) * Quat::from_rotation_x(record.tilt),
                    spin: record.spin.into(),
                };
                anyhow::ensure!(
                    (record.material as usize) < super::TEXTURES,
                    "invalid orbital material"
                );
                let mut mesh = self
                    .templates
                    .get(record.shape as usize)
                    .context("invalid orbital template")?
                    .clone()
                    .with_material_id(record.material);
                mesh.material.color = record.color.into();
                mesh.material.roughness = record.roughness;
                let id = scene
                    .add(format!("ice-{}", group * MESH_COUNT + i))
                    .scale(record.scale.into())
                    .with(orbit)
                    .with(mesh)
                    .id();
                objects.push(id);
            }
        }
        if self.animated_at.replace(seconds) == Some(seconds) {
            return Ok(());
        }
        scene.animate::<Orbit>(|_, transform, orbit| {
            let (s, c) = (orbit.phase + seconds * orbit.omega).sin_cos();
            transform.position = orbit.plane * Vec3::new(s * orbit.radius, 0., c * orbit.radius);
            transform.rotation = Quat::from_scaled_axis(orbit.spin * (seconds + 2600.));
        });
        Ok(())
    }

    /// Unwind the visible patch into initial longitude, including differential
    /// rotation across each strip. Wrap at the seam, never at the view edge.
    pub fn fines(
        &self,
        eye: Vec3,
        time: f32,
        planes: &[Vec4; 6],
        stream: &mut InstanceStream,
    ) -> Result<()> {
        let radius = eye.x.hypot(eye.z) * 25.;
        let longitude = eye.x.atan2(eye.z);
        let start = self.start + MAIN_PAGES * PAGE_BYTES + MESH_PAGES * MESH_BYTES;
        for row in (FIRST_ROW..END_ROW).step_by(8) {
            if (row as f32 + 4. - radius).abs() > 268. {
                continue;
            }
            let col = |r: usize| {
                (longitude - time * (GM / (r as f32 * 0.04).powi(3)).sqrt())
                    * (COLUMNS as f32 / TAU)
            };
            let first_col = col(row);
            let last_col = col(row + 8);
            let first = ((first_col - 264.) / 128.).floor() as i32;
            let last = ((last_col + 264.) / 128.).floor() as i32;
            let r = (row as f32 + 4.) * 0.04;
            let span = 0.35 + r * (64. + (last_col - first_col) * 0.5) * (TAU / COLUMNS as f32);
            let width = (COLUMNS / 128) as i32;
            for c in first..=last.min(first + width - 1) {
                let index = (row - FIRST_ROW) / 8 * width as usize + c.rem_euclid(width) as usize;
                let delta = c as f32 * 128. + 64. - (first_col + last_col) * 0.5;
                let (sin, cos) = (longitude + delta * (TAU / COLUMNS as f32)).sin_cos();
                let center = Vec3::new(r * sin, 0., r * cos);
                if simd::box_in_planes(planes, center.to_array(), [span, 0.7, span]) {
                    stream.request(
                        start + index * PAGE_BYTES,
                        priority(eye, center, planes, 0.1),
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Prefer pages centered in the view over conservative overlaps behind the
/// camera. Relative body size / distance approximates the pixel footprint.
pub fn priority(eye: Vec3, center: Vec3, planes: &[Vec4; 6], size: f32) -> u32 {
    let inside = simd::box_in_planes(planes, center.to_array(), [0.; 3]);
    (u32::from(inside) << 31) | (size * 1e6 / (1. + eye.distance(center))) as u32
}

/// Four independent, wrapping integer hashes for adjacent catalog entries.
#[inline]
pub fn samples(first: u32) -> [u32; 4] {
    let ids = [first, first + 1, first + 2, first + 3];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        let mut out = [0; 4];
        // SAFETY: compile-time NEON; both arrays are live, disjoint, and the
        // unaligned vector load and store each access exactly four u32s.
        unsafe {
            let x = vld1q_u32(ids.as_ptr());
            let x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<16>(x)), 0x7feb352d);
            let x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<15>(x)), 0x846ca68b);
            vst1q_u32(out.as_mut_ptr(), veorq_u32(x, vshrq_n_u32::<16>(x)));
        }
        out
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    ids.map(|x| {
        let x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
        let x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
        x ^ (x >> 16)
    })
}
