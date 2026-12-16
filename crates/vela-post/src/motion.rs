//! Sparse mesh motion. Reuse the renderer's visibility IDs rather than writing
//! and reading a full-resolution velocity attachment. No per-pixel CPU work.
use glam::Mat4;
use wgpu as w;

#[derive(Clone, Copy, Debug)]
pub struct MotionTransform {
    /// Zero-based instance row. The high bit of the visibility ID is reserved.
    pub row: u32,
    /// Unjittered current clip -> object space -> previous clip.
    pub previous_from_current: Mat4,
}

#[derive(Clone, Copy)]
pub struct ObjectMotion<'a> {
    /// Single-sampled uint texture: X = row + 1, zero for background.
    pub visibility: &'a w::TextureView,
    /// Only moving rows. Static surfaces and sky use the camera transform.
    pub transforms: &'a [MotionTransform],
}

pub struct MotionBindings {
    pub visibility: w::TextureView,
    pub buffer: w::Buffer,
    /// Packed row offsets followed by four aligned columns per moving instance.
    pub words: Vec<[u32; 4]>,
}

impl MotionBindings {
    pub fn new(device: &w::Device) -> Self {
        let fallback = device.create_texture(&w::TextureDescriptor {
            label: Some("post empty visibility"),
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::R32Uint,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            visibility: fallback.create_view(&Default::default()),
            buffer: Self::allocate(device, 16),
            words: Vec::with_capacity(32),
        }
    }

    pub fn allocate(device: &w::Device, size: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("post object motion"),
            size,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Return the inclusive visibility ID range and whether cached bindings changed.
    /// Outsize inputs fall back to camera reprojection instead of exceeding GPU limits.
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        motion: ObjectMotion<'_>,
    ) -> ([u32; 2], bool) {
        let Some(first) = motion.transforms.first() else {
            return ([0; 2], false);
        };
        let (lo, hi) = motion
            .transforms
            .iter()
            .fold((first.row, first.row), |(lo, hi), item| {
                (lo.min(item.row), hi.max(item.row))
            });
        if hi >= 0x7fff_ffff {
            return ([0; 2], false);
        }
        let lookup = (hi - lo + 1).div_ceil(4) as usize;
        let bytes = (lookup as u64 + motion.transforms.len() as u64 * 4) * 16;
        let limits = device.limits();
        let cap = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if bytes > cap {
            return ([0; 2], false);
        }
        let mut changed = false;
        if self.visibility != *motion.visibility {
            self.visibility = motion.visibility.clone();
            changed = true;
        }
        if bytes > self.buffer.size() {
            self.buffer = Self::allocate(device, bytes.next_power_of_two().min(cap));
            changed = true;
        }
        self.words.clear();
        self.words.reserve(bytes as usize / 16);
        self.words.resize(lookup, [0; 4]);
        for item in motion.transforms {
            let index = (item.row - lo) as usize;
            self.words[index / 4][index % 4] = self.words.len() as u32;
            self.words.extend(
                item.previous_from_current
                    .to_cols_array_2d()
                    .map(|v| v.map(f32::to_bits)),
            );
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.words));
        ([lo + 1, hi + 1], changed)
    }
}
