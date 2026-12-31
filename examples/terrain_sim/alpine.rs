//! A static range needs no screen-space reprojection. The field is in the
//! terrain's UV space, not the camera's; only the material changes on N.
use crate::{outdoor_fields, outdoors::relief};
use anyhow::{Context, Result};
use vela::{gpu::wgpu as w, lighting::LightingPipeline, prelude::Vec3, texture::MaterialTable};

pub const SIDE: usize = 1024;

/// RGBA = cosine-weighted visibility, grade, signed curvature, elevation.
/// Snow collects on sheltered ledges; exposed strata break up steep faces.
pub fn weathered(u: f32, v: f32, texel: [u8; 4]) -> relief::Sample {
    use relief::noise;
    let [_, grade, curve, level] = texel.map(|c| f32::from(c) / 255.);
    let h = (level - 0.5) * 200.;
    let valley = curve * 2. - 1.;
    // Rotate the strata off the simulation grid and warp them with
    // broad drifts. Altitude alone makes regular stripes on steep faces.
    let drift = noise(u, v, 39);
    let x = 0.8 * u + 0.6 * v + drift * 0.008;
    let z = 0.8 * v - 0.6 * u;
    let grit = noise(x, z, 933);
    let beds = noise(x + h * 0.0008, z * 0.31, 298);
    let scree = noise(u + z, v - x, 359);
    let talus = 0.38 * drift + 0.32 * beds + 0.30 * scree;
    let slope = grade * 2.5;
    let rock = ((slope + talus * 0.46 - 0.68) * 3.6).clamp(0., 1.);
    let snow = ((h + 33. * talus + 24. * valley - 22. * slope - 49.) / 5.).clamp(0., 1.);
    let meadow = Vec3::new(0.009, 0.039, 0.033).lerp(
        Vec3::new(0.15, 0.21, 0.051),
        (talus * 1.7 - 0.32 - valley * 0.53).clamp(0., 1.),
    );
    let stone = Vec3::new(0.014, 0.023, 0.052).lerp(
        Vec3::new(0.225, 0.194, 0.18),
        (beds * 0.68 + grit * 0.87 - 0.40 - valley * 0.38).clamp(0., 1.),
    );
    let ice = Vec3::new(0.32, 0.55, 0.92).lerp(
        Vec3::new(0.81, 0.93, 1.),
        (0.26 + talus - slope * 0.6 - valley).clamp(0., 1.),
    );
    relief::Sample {
        color: meadow.lerp(stone, rock).lerp(ice, snow) * (0.62 + grit * 0.52),
        height: (grit + rock * (beds + scree) + talus) * (1. - 0.76 * snow),
        roughness: 0.94 - 0.18 * rock - 0.26 * snow,
    }
}

pub struct Alternative {
    pub table: MaterialTable,
    pub ao_stages: Option<u32>,
}

impl Alternative {
    pub fn install(
        pipe: &mut LightingPipeline,
        queue: &w::Queue,
        path: &str,
        ao_stages: Option<u32>,
    ) -> Result<Self> {
        let mut field = vec![[0u8; 4]; SIDE * SIDE];
        outdoor_fields::read(path, b"ALP1", 0, field.as_flattened_mut())?;
        let table = relief::material(
            pipe,
            queue,
            SIDE,
            |u, v| {
                let x = (u * SIDE as f32) as usize;
                let z = (v * SIDE as f32) as usize;
                weathered(u, v, field[z * SIDE + x])
            },
            |i| f32::from(field[i][0]) / 255.,
        )?;
        let other = Self {
            table: pipe
                .materials
                .table
                .clone()
                .context("missing terrain material")?,
            ao_stages,
        };
        pipe.set_materials(table)?;
        Ok(other)
    }

    pub fn swap(&mut self, pipe: &mut LightingPipeline) -> Result<()> {
        let old = pipe
            .materials
            .table
            .clone()
            .context("missing terrain material")?;
        pipe.set_materials(self.table.clone())?;
        self.table = old;
        outdoor_fields::swap_ao(&mut pipe.settings, &mut self.ao_stages);
        Ok(())
    }
}
