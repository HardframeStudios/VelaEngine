//! A fixed lens makes the view-space cluster bounds constant, even while the
//! camera and lights move. Each 1x1 filter evaluates one cluster against every
//! light. The logits are geometric margins, not trained or pre-recorded masks.
use super::Config;
use crate::{Model, scenes::OrbitSpec};
use anyhow::{Result, ensure};
use half::f16;
use serde_json::{Value, json};
use vela::{
    gpu::wgpu as w,
    lighting::{GpuLocalLight, LightGridConfig, cluster::depth_from_z_slice, gpu::LitRenderer},
    prelude::{Affine3A, Vec3, Vec4},
    view::RenderList,
};

pub const CHANNELS: usize = 5;
// Translate both sides toward the plaza to reduce cancellation in FP16.
pub const ORIGIN: Vec3 = Vec3::new(0.0, 0.0, -30.0);

#[derive(Clone, Copy)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
}

impl Sphere {
    pub fn emitter(light: &GpuLocalLight, view: Affine3A, cutoff: f32) -> Self {
        let [x, y, z, range] = light.world_pos_radius;
        let mut p = Vec3::new(x, y, z);
        let mut radius = range * cutoff;
        let [dx, dy, dz, outer] = light.spot_dir_cos;
        // Tight sphere through the apex and the outer rim of a spherical
        // sector of half-angle <= 45 degrees. Wider cones use the full ball.
        if outer >= std::f32::consts::FRAC_1_SQRT_2 {
            radius /= 2.0 * outer;
            p += radius * Vec3::new(dx, dy, dz);
        }
        Self {
            center: view.transform_point3(p) - ORIGIN,
            radius,
        }
    }

    pub fn features(self) -> [f32; CHANNELS] {
        let Self {
            center: p,
            radius: r,
        } = self;
        [p.x, p.y, p.z, r, r * r - p.length_squared()]
    }

    pub fn filter(self) -> [f32; CHANNELS + 1] {
        // dot(features(L), weights(C)) + bias(C) = (R+r)^2 - |L-C|^2.
        let [x, y, z, r, bias] = self.features();
        [2.0 * x, 2.0 * y, 2.0 * z, 2.0 * r, 1.0, bias]
    }
}

pub struct Cell {
    pub slot: usize,
    pub sphere: Sphere,
}

/// Bounds for the entire orbit, not just the first view. A point in view
/// space projects to world height h + y*cos(pitch) + z*sin(pitch).
pub struct OrbitBounds {
    pub low: f32,
    pub high: f32,
    pub min_pitch: (f32, f32),
    pub max_pitch: (f32, f32),
}

impl OrbitBounds {
    pub fn new(orbit: OrbitSpec) -> Self {
        let low = orbit.height - orbit.height_bob.abs();
        let high = orbit.height + orbit.height_bob.abs();
        let pitch = |h: f32| (h - orbit.target.y).atan2(orbit.radius).sin_cos();
        Self {
            low,
            high,
            min_pitch: pitch(low),
            max_pitch: pitch(high),
        }
    }

    pub fn intersects_plaza(&self, lo: Vec3, hi: Vec3) -> bool {
        let (s0, c0) = self.min_pitch;
        let (s1, c1) = self.max_pitch;
        // Only for this fixture: bottom of floor -0.24, highest lintel < 8.
        let min_y = self.low + lo.z * s1 + (lo.y * c0).min(lo.y * c1);
        let max_y = self.high + hi.z * s0 + (hi.y * c0).max(hi.y * c1);
        min_y <= 8.0 && max_y >= -0.25
    }
}

impl Config {
    pub fn grid(&self) -> LightGridConfig {
        LightGridConfig {
            pixel_size_shift: self.tile_shift,
            z_slices: self.slices,
            log_z_scale: self.slices as f32,
            // All plaza geometry is within 43 m of the origin, the orbit within 32 m.
            max_distance: 76.0,
            ..Default::default()
        }
    }

    pub fn cells(&self, list: &RenderList, orbit: OrbitSpec) -> Result<Vec<Cell>> {
        let bounds = OrbitBounds::new(orbit);
        let grid = self.grid();
        let [w, h] = self.extent;
        let [nx, ny, nz] = grid.grid_dims(w, h);
        let count = grid.total_cells(w, h) as usize;
        ensure!(
            count <= 16_384,
            "too many cells for the projection; increase tile size or reduce slices"
        );
        let mut cells = Vec::with_capacity(count);
        let z = grid.z_params_for_camera(list.near, list.far);
        let tile = 1 << grid.pixel_size_shift;
        let x =
            |i: u32| (2.0 * (i * tile).min(w) as f32 / w as f32 - 1.0) / list.projection.x_axis.x;
        let y =
            |i: u32| (1.0 - 2.0 * (i * tile).min(h) as f32 / h as f32) / list.projection.y_axis.y;
        for k in 0..nz {
            let near = depth_from_z_slice(z, k as f32);
            let far = depth_from_z_slice(z, (k + 1) as f32);
            for j in 0..ny {
                for i in 0..nx {
                    let a = Vec3::new(x(i), y(j + 1), -1.0);
                    let b = Vec3::new(x(i + 1), y(j), -1.0);
                    let lo = (a * near).min(a * far);
                    let hi = (b * near).max(b * far);
                    if bounds.intersects_plaza(lo, hi) {
                        cells.push(Cell {
                            slot: ((k * ny + j) * nx + i) as usize,
                            sphere: Sphere {
                                center: (lo + hi) * 0.5 - ORIGIN,
                                radius: (hi - lo).length() * 0.5 * self.padding,
                            },
                        });
                    }
                }
            }
        }
        Ok(cells)
    }

    pub fn projection(&self) -> Result<Value> {
        self.validate()?;
        let mut plaza = crate::scenes::build_many_lights(self.count)?;
        crate::scenes::set_orbit_camera(
            &mut plaza.scene,
            plaza.camera,
            &plaza.orbit,
            plaza.orbit.initial_angle,
        )?;
        let mut list = RenderList::default();
        list.capture(
            &mut plaza.scene,
            plaza.camera,
            self.extent[0],
            self.extent[1],
        )?;
        let filters: Vec<_> = self
            .cells(&list, plaza.orbit)?
            .into_iter()
            .map(|cell| cell.sphere.filter())
            .collect();
        Ok(json!({"filters":filters,"shape":[1,CHANNELS,1,self.count.next_multiple_of(16)]}))
    }
}

/// The native control does four direct sphere tests at once; an ORT CPU
/// execution alone is not a fair comparison for a simple geometric kernel.
#[derive(Default)]
pub struct Block {
    pub x: Vec4,
    pub y: Vec4,
    pub z: Vec4,
    pub r: Vec4,
}

impl Block {
    pub fn mask(&self, cell: Sphere) -> u32 {
        let x = self.x - cell.center.x;
        let y = self.y - cell.center.y;
        let z = self.z - cell.center.z;
        let r = self.r + cell.radius;
        (x * x + y * y + z * z).cmple(r * r).bitmask()
    }
}

pub struct Grid {
    pub model: Model,
    pub cells: Vec<Cell>,
    pub input: Vec<f16>,
    pub blocks: Vec<Block>,
    pub headers: Vec<[u32; 2]>,
    pub indices: Vec<u32>,
    pub width: usize,
    pub budget: usize,
}

impl Grid {
    pub fn new(config: &Config, list: &RenderList, orbit: OrbitSpec, model: Model) -> Result<Self> {
        let cells = config.cells(list, orbit)?;
        let [w, h] = config.extent;
        let width = config.count.next_multiple_of(16);
        let (out, _) = crate::tensor(model.session.outputs())?;
        ensure!(
            *model.shape == [1, CHANNELS as i64, 1, width as i64]
                && *out == [1, cells.len() as i64, 1, width as i64],
            "projection shape mismatch"
        );
        Ok(Self {
            model,
            headers: vec![[0; 2]; config.grid().total_cells(w, h) as usize],
            indices: Vec::with_capacity(
                (cells.len() * width).min(config.grid().max_culled_entries as usize) + width,
            ),
            input: vec![f16::ZERO; CHANNELS * width],
            blocks: (0..width / 4).map(|_| Block::default()).collect(),
            cells,
            width,
            budget: config.grid().max_culled_entries as usize,
        })
    }

    pub fn inject(
        &mut self,
        renderer: &mut LitRenderer,
        queue: &w::Queue,
        view: Affine3A,
        cutoff: f32,
        native: bool,
    ) -> Result<f64> {
        let lights = &renderer.uploaded_lights;
        ensure!(
            lights.len() <= self.width && lights.len() == renderer.active_local_lights as usize,
            "stale light buffer"
        );
        for (i, light) in lights.iter().enumerate() {
            let s = Sphere::emitter(light, view, cutoff);
            if native {
                let b = &mut self.blocks[i / 4];
                b.x[i % 4] = s.center.x;
                b.y[i % 4] = s.center.y;
                b.z[i % 4] = s.center.z;
                b.r[i % 4] = s.radius;
            } else {
                for (row, v) in self.input.chunks_exact_mut(self.width).zip(s.features()) {
                    row[i] = f16::from_f32(v);
                }
            }
        }
        let start = std::time::Instant::now();
        let prediction = (!native)
            .then(|| self.model.predict(&self.input))
            .transpose()?;
        let infer_ms = if native {
            0.0
        } else {
            start.elapsed().as_secs_f64() * 1e3
        };
        let logits = prediction
            .as_ref()
            .map(|p| p[0].try_extract_tensor::<f16>())
            .transpose()?
            .map(|(_, v)| v);
        let indices = &mut self.indices;
        indices.clear();
        for (id, cell) in self.cells.iter().enumerate() {
            let header = &mut self.headers[cell.slot];
            let start = indices.len();
            if let Some(scores) = logits {
                let row = &scores[id * self.width..][..lights.len()];
                let (groups, tail) = row.as_chunks::<8>();
                for (group, scores) in groups.iter().enumerate() {
                    let mut mask = 0u32;
                    for (bit, score) in scores.iter().enumerate() {
                        mask |= u32::from(!score.is_sign_negative()) << bit;
                    }
                    append_mask(indices, group as u32 * 8, mask);
                }
                for (i, score) in tail.iter().enumerate() {
                    if !score.is_sign_negative() {
                        indices.push((groups.len() * 8 + i) as u32);
                    }
                }
            } else {
                let (groups, _) = self.blocks[..lights.len() / 4].as_chunks::<4>();
                for (i, [a, b, c, d]) in groups.iter().enumerate() {
                    let s = cell.sphere;
                    let mask = a.mask(s) | (b.mask(s) << 4) | (c.mask(s) << 8) | (d.mask(s) << 12);
                    append_mask(indices, (i * 16) as u32, mask);
                }
                for (i, block) in self.blocks[..lights.len().div_ceil(4)]
                    .iter()
                    .enumerate()
                    .skip(groups.len() * 4)
                {
                    let n = (lights.len() - 4 * i).min(4);
                    append_mask(
                        indices,
                        (i * 4) as u32,
                        block.mask(cell.sphere) & ((1 << n) - 1),
                    );
                }
            }
            // Same sentinel as light_grid.glsl: an exhausted pool must not drop lighting.
            if indices.len() > self.budget.min(renderer.indices_capacity as usize) {
                indices.truncate(start);
                *header = [lights.len() as u32, u32::MAX];
            } else {
                *header = [(indices.len() - start) as u32, start as u32];
            }
        }
        queue.write_buffer(
            &renderer.cell_headers,
            0,
            bytemuck::cast_slice(&self.headers),
        );
        if !indices.is_empty() {
            queue.write_buffer(&renderer.cell_indices, 0, bytemuck::cast_slice(indices));
        }
        // prepare() already uploaded frame.grid_dims for the lighting shader.
        // Disable only the GPU producer, not its actual Hybrid consumer.
        renderer.active_grid_dims = [0; 3];
        Ok(infer_ms)
    }
}

pub fn append_mask(indices: &mut Vec<u32>, base: u32, mut mask: u32) {
    while mask != 0 {
        indices.push(base + mask.trailing_zeros());
        mask &= mask - 1;
    }
}
