//! Stage two of a live forecast. Gather from the resident FP16 volume; no
//! framebuffer readback. Each spatial site holds one world direction and 16
//! independent surface sites. The ONNX graph shades those sites and integrates
//! *all* range endpoints of the ray in parallel along the channel axis.
use super::{pack, protocol, protocol::Update};
use crate::{Case, Model, tensor};
use anyhow::{Context, Result, ensure};
use half::f16;
use ort::{environment::Environment, value::TensorElementType};
use std::{io::Read, path::Path, time::Instant};

pub const DEPTHS: usize = 16;
pub const STEPS: usize = 2 * DEPTHS;
pub const SAMPLES: usize = 6;
/// Sun elevation, ray cosine and three linear RGB lights.
pub const LIGHT: usize = 11;
pub const OUTPUTS: usize = 12 * DEPTHS;

pub struct Volume {
    pub span: f32,
    pub floor: f32,
    pub height: f32,
    pub distance: f32,
    pub levels: usize,
}

pub struct Transport {
    pub model: Model,
    pub fog: Option<Model>,
    pub previous: protocol::View,
    pub input: Vec<f16>,
    pub tiles: Vec<u8>,
    pub ambient: bool,
    pub side: usize,
    pub bounds: Volume,
    pub azimuth: Vec<[f32; 2]>,
    pub elevation: Vec<[f32; 2]>,
    pub edge: Vec<f16>,
}

pub fn smooth(v: f32) -> f32 {
    let t = v.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Transport {
    pub fn new(
        env: &Environment,
        case: &Case,
        path: &Path,
        layout: protocol::Layout,
    ) -> Result<Self> {
        let session = case.selection.session(env, path, case.threads)?;
        let (input, t) = tensor(session.inputs())?;
        let (output, u) = tensor(session.outputs())?;
        let side = layout.side as usize;
        let shape = |channels| [1, channels as i64, (side / 8) as i64, (side / 2) as i64];
        let levels = if side == 256 { 4 } else { 10 };
        let ray_channels = SAMPLES * STEPS + LIGHT;
        let channels = (5 + levels) * DEPTHS + ray_channels;
        let ambient = *output == shape(OUTPUTS + 4 * DEPTHS);
        ensure!(
            t == TensorElementType::Float16
                && t == u
                && *input == shape(channels)
                && (ambient || *output == shape(OUTPUTS)),
            "expected FP16 light transport for this weather resolution"
        );
        let fog = if let Some(path) = &case.fog_transport {
            let session = case.selection.session(env, path, case.threads)?;
            let (input, t) = tensor(session.inputs())?;
            let (output, u) = tensor(session.outputs())?;
            ensure!(
                t == TensorElementType::Float16
                    && t == u
                    && *input == shape(ray_channels)
                    && *output == shape(4 * DEPTHS),
                "expected FP16 fog transport for this weather resolution"
            );
            Some(Model::new::<f16>(session, input, output)?)
        } else {
            None
        };
        let bounds = if layout.preset == protocol::TERRAIN {
            Volume {
                span: 1600.,
                floor: -80.,
                height: 135.,
                distance: 710.,
                levels,
            }
        } else {
            Volume {
                span: 128.,
                floor: -0.5,
                height: 5.4,
                distance: 68.,
                levels,
            }
        };
        // Inverse of wx_direction. Shared endpoints close the azimuth seam;
        // concentrate elevation samples at the horizon, not the poles.
        let azimuth = (0..side / 2)
            .map(|i| {
                let q = 4. * i as f32 / (side / 2 - 1) as f32 - 2.;
                let x = 1. - q.abs();
                let z = (1. - x.abs()).copysign(q);
                let norm = (x * x + z * z).sqrt();
                [x / norm, z / norm]
            })
            .collect();
        let elevation = (0..side / 8)
            .map(|j| {
                let q = 2. * j as f32 / (side / 8 - 1) as f32 - 1.;
                let y = q * q.abs();
                [(1. - y * y).sqrt(), y]
            })
            .collect();
        let edge = (0..side / 2)
            .map(|i| f16::from_f32(smooth((i as f32 + 0.5) / (side as f32 * 0.095))))
            .collect();
        Ok(Self {
            model: Model::new::<f16>(session, input, output)?,
            fog,
            previous: Default::default(),
            input: vec![f16::ZERO; channels * side * side / DEPTHS],
            tiles: vec![0; 4 * side * side],
            ambient,
            side,
            bounds,
            azimuth,
            elevation,
            edge,
        })
    }

    /// The normalized ground height never changes during advection.
    pub fn set_ground(&mut self, heights: &[f16]) {
        let pixels = self.side * self.side;
        self.input[4 * pixels..5 * pixels].copy_from_slice(heights);
    }

    pub fn gather(&mut self, values: &[f16], reader: &mut impl Read, update: Update) -> Result<()> {
        let mut raw: protocol::View = Default::default();
        reader.read_exact(raw.as_flattened_mut())?;
        let view = raw.map(f32::from_le_bytes);
        let [ox, oy, oz, sx, sy, sz, ..] = view;
        ensure!(
            view.iter().all(|v| v.is_finite())
                && (sx * sx + sy * sy + sz * sz - 1.0).abs() <= 0.002
                && view[6..]
                    .iter()
                    .all(|v| (0.0..=f16::MAX.to_f32()).contains(v)),
            "invalid transport view"
        );
        ensure!(
            update != Update::Fog || raw[3..] == self.previous[3..],
            "fog-only update cannot change the light"
        );
        let moved = raw[..3] != self.previous[..3];
        self.previous = raw;
        let side = self.side;
        let pixels = side * side;
        let rays = pixels / DEPTHS;
        let width = self.azimuth.len();
        let b = &self.bounds;
        let volume = &values[8 * pixels..];
        let (surface, tail) = self.input.split_at_mut((5 + b.levels) * pixels);
        if update == Update::Full {
            surface[..4 * pixels].copy_from_slice(&values[..4 * pixels]);
            // Drop duplicate slab boundaries when gathering the surface columns.
            for (i, plane) in surface[5 * pixels..].chunks_exact_mut(pixels).enumerate() {
                let start = (i + i.saturating_sub(1) / 3) * pixels;
                plane.copy_from_slice(&volume[start..start + pixels]);
            }
        }
        let (samples, light) = tail.split_at_mut(SAMPLES * STEPS * rays);
        if update != Update::Fog {
            let (elevation, light) = light.split_at_mut(rays);
            elevation.fill(f16::from_f32(sy));
            let (cosines, colors) = light.split_at_mut(rays);
            for (row, &[r, y]) in cosines.chunks_exact_mut(width).zip(&self.elevation) {
                for (dst, &[x, z]) in row.iter_mut().zip(&self.azimuth) {
                    *dst = f16::from_f32((sx * x + sz * z) * r + sy * y);
                }
            }
            for (plane, &v) in colors.chunks_exact_mut(rays).zip(&view[6..]) {
                plane.fill(f16::from_f32(v));
            }
        }
        if update != Update::Full && !moved {
            return Ok(());
        }
        // Two neighbouring slices, their vertical basis weights, box feather
        // and the incident sun lobe. The graph evaluates the density and does
        // the quadrature, including extinction, phase and coloured in-scatter.
        let mut fields = samples.chunks_exact_mut(STEPS * rays);
        let mut plane = || fields.next().context("missing ray input");
        let (low, high, w0, w1, edge, beam) =
            (plane()?, plane()?, plane()?, plane()?, plane()?, plane()?);
        let light = &values[2 * pixels..3 * pixels];
        let scale = side as f32 / b.span;
        let cx = ox * scale + side as f32 * 0.5;
        let cz = oz * scale + side as f32 * 0.5;
        for k in 0..STEPS {
            let t = |i: usize| (i as f32 / STEPS as f32).powi(2);
            let d = b.distance * (0.023 + 0.977 * 0.5 * (t(k) + t(k + 1)));
            for (j, &[r, y]) in self.elevation.iter().enumerate() {
                let start = k * rays + j * width;
                let row = start..start + width;
                let h = (oy + y * d - b.floor) / b.height;
                if !(0.0..1.0).contains(&h) {
                    edge[row].fill(f16::ZERO);
                    continue;
                }
                let level = h * (b.levels - 1) as f32;
                let a = (level as usize).min(b.levels - 2);
                let offset = (a + a / 3) * pixels; // overlapping RGBA slabs
                let fraction = level - a as f32;
                let fade = smooth(h / 0.08) * smooth((1. - h) / 0.19);
                w0[row.clone()].fill(f16::from_f32(fade * (1. - fraction)));
                w1[row].fill(f16::from_f32(fade * fraction));
                let radius = d * scale * r;
                for (i, &[x, z]) in self.azimuth.iter().enumerate() {
                    let out = start + i;
                    let u = cx + radius * x;
                    let v = cz + radius * z;
                    if u < 0. || v < 0. || u >= side as f32 || v >= side as f32 {
                        edge[out] = f16::ZERO;
                        continue;
                    }
                    let (x, z) = (u as usize, v as usize);
                    let index = z * side + x;
                    low[out] = volume[offset + index];
                    high[out] = volume[offset + pixels + index];
                    beam[out] = light[index];
                    edge[out] = self.edge[x.min(z).min(side - 1 - x.max(z))];
                }
            }
        }
        Ok(())
    }

    pub fn predict(&mut self, output: &mut [u8], rows: &mut [f32], update: Update) -> Result<f64> {
        let side = self.side;
        let pixels = side * side;
        let (model, input) = if update == Update::Fog {
            let fog = self.fog.as_mut().context("missing fog transport")?;
            (fog, &self.input[(5 + self.bounds.levels) * pixels..])
        } else {
            (&mut self.model, self.input.as_slice())
        };
        let start = Instant::now();
        let result = model.predict(input)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let (_, data) = result[0].try_extract_tensor::<f16>()?;
        let (lighting, rest) = output.split_at_mut(8 * pixels);
        let (atlas, visibility) = rest.split_at_mut(self.tiles.len());
        let fog = if update == Update::Fog {
            data
        } else {
            let (surface, rest) = data.split_at(lighting.len());
            let (fog, ambient) = rest.split_at(self.tiles.len());
            pack(surface, lighting, rows, side)?;
            if self.ambient {
                pack(ambient, visibility, rows, side)?;
            }
            fog
        };
        pack(fog, &mut self.tiles, rows, side)?;
        // Two columns × eight rows of tiles. Keep bilinear filtering within
        // each rectangle by addressing the first and last texel centres.
        let tile_bytes = 4 * side * side / DEPTHS;
        for (pair, band) in self
            .tiles
            .chunks_exact(2 * tile_bytes)
            .zip(atlas.chunks_exact_mut(2 * tile_bytes))
        {
            let (left, right) = pair.split_at(tile_bytes);
            for ((a, b), row) in left
                .chunks_exact(2 * side)
                .zip(right.chunks_exact(2 * side))
                .zip(band.chunks_exact_mut(4 * side))
            {
                let (l, r) = row.split_at_mut(2 * side);
                l.copy_from_slice(a);
                r.copy_from_slice(b);
            }
        }
        Ok(ms)
    }
}
