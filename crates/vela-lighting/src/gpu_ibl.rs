//! Persistent split-sum environments. All of them live in one array of cubes, so a second one
//! costs no binding. Every object names the one it reflects, see `Mesh::environment`. Changing
//! yaw or intensity writes 16 bytes.
use crate::{gpu::LitRenderer, ibl::Probe};
use std::fmt;
use wgpu as w;

/// Environments a scene can hold. `environment.glsl` has the same number.
pub const MAX_ENVIRONMENTS: u32 = 16;
/// Bytes of one environment in [`Environment::uniform`]: nine coefficients and the orientation.
pub const ENVIRONMENT_STRIDE: u64 = 160;

/// What the environments of a scene have in common.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnvironmentLayout {
    /// Width of a face in texels.
    pub size: u32,
    pub format: w::TextureFormat,
    /// Roughness runs over all of them, from a mirror to 1.
    pub mips: u32,
}

/// One environment in memory, made by `Probe` or read from an asset.
#[derive(Clone, Copy, Debug)]
pub struct EnvironmentData<'a> {
    pub layout: EnvironmentLayout,
    /// Largest first, the faces +X -X +Y -Y +Z -Z of a level together, without padding.
    pub levels: &'a [&'a [u8]],
    /// `Probe::diffuse`.
    pub diffuse: &'a [[f32; 4]; 9],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentError {
    /// None, or more than [`MAX_ENVIRONMENTS`] or the layers of a texture on this device.
    Count(u32),
    /// The array has fewer places than this number.
    Place(u32),
    /// Another size, format or number of levels than the array has.
    Layout {
        array: EnvironmentLayout,
        data: EnvironmentLayout,
    },
    /// The device cannot make an array like this.
    Unsupported(EnvironmentLayout),
    /// The bytes of this level do not fill it.
    Level(u32),
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "environment: {self:?}")
    }
}
impl std::error::Error for EnvironmentError {}

impl EnvironmentLayout {
    /// Size of level `mip` in whole blocks, with the bytes of a row of them.
    pub fn level(&self, mip: u32) -> Option<(w::Extent3d, u32)> {
        let (width, height) = self.format.block_dimensions();
        let side = (self.size >> mip).max(1);
        let row = side.div_ceil(width) * self.format.block_copy_size(None)?;
        let extent = w::Extent3d {
            width: side.next_multiple_of(width),
            height: side.next_multiple_of(height),
            depth_or_array_layers: 6,
        };
        Some((extent, row))
    }

    pub fn is_supported(&self, device: &w::Device) -> bool {
        self.size != 0
            && self.size <= device.limits().max_texture_dimension_2d
            && (1..=self.size.ilog2() + 1).contains(&self.mips)
            && self.format.block_copy_size(None).is_some()
            && device.features().contains(self.format.required_features())
    }
}

pub struct Environment {
    /// Cube array with a cube for every place.
    pub cube: w::TextureView,
    /// [`MAX_ENVIRONMENTS`] records of [`ENVIRONMENT_STRIDE`].
    pub uniform: w::Buffer,
    pub layout: EnvironmentLayout,
    pub places: u32,
    /// A bit for every place that holds an environment. Objects of the others get the light of
    /// the hemisphere.
    pub installed: u32,
    /// Nobody else has the texture: it can be destroyed when others replace it. Not so if the
    /// caller made it, see [`Self::over`].
    pub owned: bool,
}

impl Environment {
    /// `places` empty places. [`Self::write`] fills them.
    pub fn new(
        device: &w::Device,
        layout: EnvironmentLayout,
        places: u32,
    ) -> Result<Self, EnvironmentError> {
        let most = MAX_ENVIRONMENTS.min(device.limits().max_texture_array_layers / 6);
        if !(1..=most).contains(&places) {
            return Err(EnvironmentError::Count(places));
        }
        if !layout.is_supported(device) {
            return Err(EnvironmentError::Unsupported(layout));
        }
        Ok(Self::allocate(device, layout, places))
    }

    /// One black texel that nothing reads: the light comes from the hemisphere.
    pub fn none(device: &w::Device) -> Self {
        let layout = EnvironmentLayout {
            size: 1,
            format: w::TextureFormat::Rgba16Float,
            mips: 1,
        };
        Self::allocate(device, layout, 1)
    }

    /// [`Self::new`] without its checks.
    pub fn allocate(device: &w::Device, layout: EnvironmentLayout, places: u32) -> Self {
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela GGX environments"),
            size: w::Extent3d {
                width: layout.size,
                height: layout.size,
                depth_or_array_layers: 6 * places,
            },
            dimension: w::TextureDimension::D2,
            format: layout.format,
            mip_level_count: layout.mips,
            sample_count: 1,
            view_formats: &[],
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
        });
        let owned = true;
        Self {
            owned,
            ..Self::over(device, &texture)
        }
    }

    /// Environments over a texture with six layers for each, all of them empty until
    /// [`Self::set_diffuse`].
    pub fn over(device: &w::Device, texture: &w::Texture) -> Self {
        let size = MAX_ENVIRONMENTS as u64 * ENVIRONMENT_STRIDE;
        Self {
            cube: texture.create_view(&w::TextureViewDescriptor {
                dimension: Some(w::TextureViewDimension::CubeArray),
                ..Default::default()
            }),
            uniform: crate::gpu_layouts::uniform_buffer(device, "vela environments", size),
            layout: EnvironmentLayout {
                size: texture.width(),
                format: texture.format(),
                mips: texture.mip_level_count(),
            },
            places: texture.depth_or_array_layers() / 6,
            installed: 0,
            owned: false,
        }
    }

    pub fn is_installed(&self, place: u32) -> bool {
        place < self.places && self.installed & (1 << place) != 0
    }

    /// Put an environment into a place, over what was there. Yaw and intensity go back to 0 and
    /// 1. The others stay as they are, and so do all bind groups.
    pub fn write(
        &mut self,
        queue: &w::Queue,
        place: u32,
        data: &EnvironmentData<'_>,
    ) -> Result<(), EnvironmentError> {
        if place >= self.places {
            return Err(EnvironmentError::Place(place));
        }
        let (array, data_layout) = (self.layout, data.layout);
        if array != data_layout {
            let data = data_layout;
            return Err(EnvironmentError::Layout { array, data });
        }
        let mut copies = Vec::with_capacity(array.mips as usize);
        for mip in 0..array.mips {
            let fail = EnvironmentError::Level(mip);
            let bytes = *data.levels.get(mip as usize).ok_or(fail)?;
            let (extent, row) = array.level(mip).ok_or(fail)?;
            let rows = extent.height / array.format.block_dimensions().1;
            if bytes.len() != 6 * row as usize * rows as usize {
                return Err(fail);
            }
            copies.push((bytes, extent, row, rows));
        }
        for (mip, (bytes, extent, row, rows)) in (0..).zip(copies) {
            queue.write_texture(
                w::TexelCopyTextureInfo {
                    mip_level: mip,
                    origin: w::Origin3d {
                        z: 6 * place,
                        ..Default::default()
                    },
                    ..self.cube.texture().as_image_copy()
                },
                bytes,
                w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(rows),
                },
                extent,
            );
        }
        self.set_diffuse(queue, place, data.diffuse);
        Ok(())
    }

    /// Declare the cube of a place ready, with its diffuse light. Yaw 0, intensity 1.
    pub fn set_diffuse(&mut self, queue: &w::Queue, place: u32, diffuse: &[[f32; 4]; 9]) {
        if place >= self.places {
            return;
        }
        let at = u64::from(place) * ENVIRONMENT_STRIDE;
        queue.write_buffer(&self.uniform, at, bytemuck::bytes_of(diffuse));
        self.installed |= 1 << place;
        self.set_orientation_of(queue, place, 0., 1.);
    }

    /// Empty a place: its objects get the light of the hemisphere again.
    pub fn remove(&mut self, queue: &w::Queue, place: u32) {
        if self.is_installed(place) {
            self.installed &= !(1 << place);
            let at = u64::from(place) * ENVIRONMENT_STRIDE + 144;
            queue.write_buffer(&self.uniform, at, &[0; 16]);
        }
    }

    /// Yaw and intensity of environment 0.
    pub fn set_orientation(&self, queue: &w::Queue, yaw: f32, intensity: f32) {
        self.set_orientation_of(queue, 0, yaw, intensity);
    }

    /// Nothing happens in an empty place.
    pub fn set_orientation_of(&self, queue: &w::Queue, place: u32, yaw: f32, intensity: f32) {
        if !self.is_installed(place) {
            return;
        }
        let (s, c) = yaw.sin_cos();
        let max_lod = (self.layout.mips - 1) as f32;
        queue.write_buffer(
            &self.uniform,
            u64::from(place) * ENVIRONMENT_STRIDE + 144,
            bytemuck::bytes_of(&[s, c, intensity.max(0.), max_lod]),
        );
    }
}

/// Hand `probe` over as [`EnvironmentData`]. `None` for a malformed chain of levels.
pub fn with_probe<T>(probe: &Probe, read: impl FnOnce(&EnvironmentData<'_>) -> T) -> Option<T> {
    let size = probe.size as usize;
    if !size.is_power_of_two() || probe.texels.len() != 8 * size * size - 2 {
        return None;
    }
    let mips = probe.size.ilog2() + 1;
    let mut levels = Vec::with_capacity(mips as usize);
    let mut rest = probe.texels.as_slice();
    for mip in 0..mips {
        let side = size >> mip;
        let (level, next) = rest.split_at_checked(6 * side * side)?;
        levels.push(bytemuck::cast_slice(level));
        rest = next;
    }
    Some(read(&EnvironmentData {
        layout: EnvironmentLayout {
            size: probe.size,
            format: w::TextureFormat::Rgba16Float,
            mips,
        },
        levels: &levels,
        diffuse: &probe.diffuse,
    }))
}

impl LitRenderer {
    /// Install a baked probe for the whole scene. None restores the original hemisphere
    /// fallback. Reject malformed external mip chains before replacing the active one.
    pub fn set_environment(&mut self, queue: &w::Queue, probe: Option<&Probe>) -> bool {
        let Some(probe) = probe else {
            self.install_environment(Environment::none(&self.device));
            return true;
        };
        with_probe(probe, |data| self.set_environments(queue, &[*data]))
            .is_some_and(|done| done.is_ok())
    }

    /// Replace all environments. They share one size, format and number of levels. An object
    /// reflects the one with the number in `Mesh::environment`.
    pub fn set_environments(
        &mut self,
        queue: &w::Queue,
        all: &[EnvironmentData<'_>],
    ) -> Result<(), EnvironmentError> {
        let first = all.first().ok_or(EnvironmentError::Count(0))?;
        let mut environment = Environment::new(&self.device, first.layout, all.len() as u32)?;
        for (place, data) in (0..).zip(all) {
            environment.write(queue, place, data)?;
        }
        self.install_environment(environment);
        Ok(())
    }

    /// Draw with these environments from now on. They may still be empty: `environment.write`
    /// fills a place at any time, for example when its file arrives.
    pub fn install_environment(&mut self, environment: Environment) {
        let old = std::mem::replace(&mut self.environment, environment);
        self.retired.retire_after_next(&old.uniform);
        if old.owned {
            self.retired.retire_after_next(&old.cube);
        }
        self.rebuild_bind_groups();
    }
}
