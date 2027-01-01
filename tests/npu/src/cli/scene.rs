//! Generate inputs from the actual demo geometry, never a saved frame. The
//! learned FP16 graphs and the three repeatable noise planes are Vela assets.
//! The worker advects the vapour and canopy projections as the wind changes.
use crate::weather::protocol::{INITIAL_CLIMATE, INPUTS, TERRAIN};
use anyhow::{Context, Result, ensure};
use flate2::read::GzDecoder;
use half::f16;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

pub const GROVE: usize = 512;
pub const MOUNTAIN: usize = 1024;
pub const ASSETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets");

pub struct Scene {
    pub program: PathBuf,
    pub preset: u32,
    pub directory: PathBuf,
}

impl Scene {
    pub fn name(preset: u32) -> &'static str {
        if preset == TERRAIN {
            "terrain"
        } else {
            "garden"
        }
    }

    pub fn build(preset: u32, directory: &Path) -> Result<Self> {
        let name = Self::name(preset);
        // Cargo reports the actual artifact even with a custom target dir or target triple.
        let output = Command::new(env!("CARGO"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args([
                "build",
                "--release",
                "--locked",
                "-p",
                "vela-examples",
                "--example",
                name,
                "--message-format=json-render-diagnostics",
            ])
            .stderr(std::process::Stdio::inherit())
            .output()?;
        ensure!(output.status.success(), "building {name} failed");
        let program = output
            .stdout
            .split(|&b| b == b'\n')
            .find_map(|line| {
                let message = serde_json::from_slice::<serde_json::Value>(line).ok()?;
                if message["reason"] != "compiler-artifact" || message["target"]["name"] != name {
                    return None;
                }
                message["executable"].as_str().map(PathBuf::from)
            })
            .context("Cargo did not report an example executable")?;
        Ok(Self {
            program,
            preset,
            directory: directory.to_owned(),
        })
    }

    pub fn demo(&self) -> Result<Command> {
        let mut cmd = Command::new(&self.program);
        cmd.env("VELA_NPU_WORKER", std::env::current_exe()?);
        if self.preset == TERRAIN {
            cmd.args(["--size", "1024"]);
        } else {
            cmd.args(["--lights", "0", "--altitude", "0", "--scale"])
                .arg(self.preset.to_string());
        }
        Ok(cmd)
    }

    /// Requests persist for replay. Another scene, scale or model size prepared
    /// in the same --out directory must never replace their input tensors.
    pub fn artifact(&self, suffix: &str) -> PathBuf {
        let scene = Self::name(self.preset);
        self.directory
            .join(format!("{scene}-{}-{suffix}", self.preset))
    }

    pub fn heights(&self) -> Result<Vec<f32>> {
        let path = self.artifact("heights.f32");
        let status = self.demo()?.arg("--dump-heights").arg(&path).status()?;
        ensure!(status.success(), "failed to export heights");
        let bytes = fs::read(path)?;
        let side = if self.preset == TERRAIN {
            MOUNTAIN
        } else {
            GROVE
        };
        ensure!(
            bytes.len() == 4 * side * side,
            "wrong scene height map size"
        );
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }

    /// Project the tree crowns and trunks at 25 cm per texel.
    pub fn canopy(&self) -> Result<Vec<f32>> {
        let path = self.artifact("crowns.txt");
        let status = self.demo()?.arg("--dump-crowns").arg(&path).status()?;
        ensure!(status.success(), "failed to export tree crowns");
        let mut depth = vec![0.0f32; GROVE * GROVE];
        for line in fs::read_to_string(path)?.lines() {
            let mut words = line.split_whitespace();
            let mut tree = [0.0_f64; 5];
            for value in &mut tree {
                *value = words.next().context("missing tree coordinate")?.parse()?;
            }
            let [x, z, radius, root_x, root_z] = tree;
            for (x, z, r, opacity) in [(x, z, radius, 1.4), (root_x, root_z, 0.48, 2.)] {
                if r <= 0. {
                    continue;
                }
                let range = |p: f64| {
                    ((p - r + 64.) * 4.).floor() as usize
                        ..(((p + r + 64.) * 4.).ceil() as usize).min(GROVE)
                };
                for row in range(z) {
                    let dz = (row as f64 + 0.5) * 0.25 - 64. - z;
                    for col in range(x) {
                        let dx = (col as f64 + 0.5) * 0.25 - 64. - x;
                        let coverage = (1. - (dx * dx + dz * dz) / (r * r)).max(0.);
                        depth[row * GROVE + col] += (opacity * coverage * coverage) as f32;
                    }
                }
            }
        }
        for v in &mut depth {
            *v = -(-*v).exp_m1();
        }
        Ok(depth)
    }

    pub fn weather(&self, noise: &Path, side: usize) -> Result<PathBuf> {
        let mountain = self.preset == TERRAIN;
        let source = if mountain { MOUNTAIN } else { GROVE };
        let h = downsample(&self.heights()?, source, side);
        let scale = side / 256;
        let spacing = if mountain { 1600. } else { 128. } / side as f32;
        let blurred = gaussian(&h, side, 4 * scale);
        let peaks = filter(&h, side, 3 * scale, |line| {
            line.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        });
        let closed = filter(&peaks, side, 3 * scale, |line| {
            line.iter().copied().fold(f32::INFINITY, f32::min)
        });
        let pixels = side * side;
        let mut data = vec![f16::ZERO; INPUTS * pixels];
        // Soil grain, cloud bank and fine mist are the original periodic FP16
        // training inputs, shared by both scenes. No clamped prediction cache.
        let mut noise = GzDecoder::new(fs::File::open(noise)?);
        noise.read_exact(bytemuck::cast_slice_mut(&mut data[5 * pixels..8 * pixels]))?;
        ensure!(noise.read(&mut [0])? == 0, "wrong weather noise resolution");
        let slope_scale = if mountain { 1.25 } else { 0.45 };
        let unit = |x: f32| f16::from_f32(x.clamp(0., 1.));
        for (i, &height) in h.iter().enumerate() {
            let (x, z) = (i % side, i / side);
            let gradient = |axis: usize, step: usize| match axis {
                0 => (h[i + step] - height) / spacing,
                n if n + 1 == side => (height - h[i - step]) / spacing,
                _ => (h[i + step] - h[i - step]) / (2. * spacing),
            };
            let dx: f32 = gradient(x, 1);
            let dz = gradient(z, side);
            let slope = (dx.hypot(dz) / slope_scale).min(1.);
            let bowl = (closed[i] - height) / if mountain { 3. } else { 0.085 };
            let valley = (blurred[i] - height) / if mountain { 7. } else { 0.46 };
            data[i] = f16::from_f32(0.5 + height / if mountain { 200. } else { 5.2 });
            data[pixels + i] = f16::from_f32(slope);
            data[2 * pixels + i] = unit(0.5 + 0.6 * valley);
            data[3 * pixels + i] = unit(bowl + 0.42 * valley + 0.22 * (1. - slope));
            if mountain {
                data[4 * pixels + i] = unit(0.30 + 0.55 * valley + 0.45 * dx - 0.30 * dz);
                data[8 * pixels + i] = unit(0.5 + dx * 0.6);
                data[9 * pixels + i] = unit(0.5 + dz * 0.6);
            }
        }
        if !mountain {
            let density = downsample(&self.canopy()?, GROVE, side);
            let cover = gaussian(&density, side, 3 * scale);
            for (i, d) in density.into_iter().enumerate() {
                data[4 * pixels + i] = unit(1.7 * cover[i]);
                let grain = data[5 * pixels + i].to_f32();
                let aperture = unit(d * 1.8 + (grain - 0.5) * d * 1.7);
                // Project the canopy towards the initial low sun in two height bands.
                let project = |dx: usize, dz: usize| {
                    let x = (i % side + side - dx) % side;
                    let z = (i / side + dz) % side;
                    z * side + x
                };
                data[8 * pixels + project(scale - 1, 7 * scale)] = aperture;
                data[9 * pixels + project(scale, 19 * scale)] = aperture;
            }
        }
        for (plane, value) in data[10 * pixels..]
            .chunks_exact_mut(pixels)
            .zip(INITIAL_CLIMATE)
        {
            plane.fill(f16::from_f32(value));
        }
        let path = self.artifact(&format!("weather-{side}.f16"));
        fs::write(&path, bytemuck::cast_slice(&data))?;
        Ok(path)
    }
}

pub fn downsample(src: &[f32], source: usize, side: usize) -> Vec<f32> {
    let stride = source / side;
    let mut result = vec![0.; side * side];
    for (block, output) in src
        .chunks_exact(source * stride)
        .zip(result.chunks_exact_mut(side))
    {
        for line in block.chunks_exact(source) {
            for (x, group) in line.chunks_exact(stride).enumerate() {
                output[x] += group.iter().sum::<f32>() / (stride * stride) as f32;
            }
        }
    }
    result
}

/// Separable pass on a reflected boundary. Transpose while writing so both
/// passes operate on contiguous rows, including the min/max basin filters.
pub fn filter(src: &[f32], side: usize, radius: usize, reduce: impl Fn(&[f32]) -> f32) -> Vec<f32> {
    let mut row = Vec::with_capacity(side + 2 * radius);
    let mut pass = |input: &[f32]| {
        let mut out = vec![0.; input.len()];
        for (z, values) in input.chunks_exact(side).enumerate() {
            row.clear();
            row.extend(values[..radius].iter().rev().copied());
            row.extend_from_slice(values);
            row.extend(values[side - radius..].iter().rev().copied());
            for (dst, window) in out[z..]
                .iter_mut()
                .step_by(side)
                .zip(row.windows(2 * radius + 1))
            {
                *dst = reduce(window);
            }
        }
        out
    };
    let tmp = pass(src);
    pass(&tmp)
}

pub fn gaussian(src: &[f32], side: usize, sigma: usize) -> Vec<f32> {
    let r = 4 * sigma as i32;
    let mut weights: Vec<_> = (-r..=r)
        .map(|i| (-0.5 * (i as f64 / sigma as f64).powi(2)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum;
    }
    filter(src, side, r as usize, |line| {
        line.iter()
            .zip(&weights)
            .map(|(&v, w)| f64::from(v) * w)
            .sum::<f64>() as f32
    })
}
