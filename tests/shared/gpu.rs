//! GPU setup and read-back used by the `gpu` and the `threads` binary.
//! Set VELA_REQUIRE_GPU=1 to fail when no adapter is available.
use anyhow::Result;
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use vela::gpu::{self, wgpu as w};

/// Tests that hold a device at the same time. More only queue up in the driver
/// and fill video memory with shadow maps.
pub const DEVICES: usize = 8;

pub static FREE_SLOTS: Mutex<usize> = Mutex::new(DEVICES);
pub static SLOT_FREED: Condvar = Condvar::new();

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn record_uncaptured_errors(device: &w::Device) -> Arc<Mutex<Vec<String>>> {
    let errors = Arc::new(Mutex::new(Vec::with_capacity(1)));
    let sink = errors.clone();
    device.on_uncaptured_error(Arc::new(move |error| lock(&sink).push(error.to_string())));
    errors
}

pub fn check_errors(errors: &Mutex<Vec<String>>) -> Result<()> {
    let seen = lock(errors);
    anyhow::ensure!(seen.is_empty(), "uncaptured wgpu errors: {seen:?}");
    Ok(())
}

/// Compute `(psnr_db, mean_abs_diff)` over RGB channels of two RGBA8 images.
pub fn rgb_parity(a: &[u8], b: &[u8]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut abs = 0.0_f64;
    let mut count = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sq += d * d;
            abs += d.abs();
            count += 1;
        }
    }
    let mean = abs / count.max(1) as f64;
    let mse = sq / count.max(1) as f64;
    let psnr = if mse <= 1e-12 {
        100.0
    } else {
        10.0 * (255.0_f64 * 255.0 / mse).log10()
    };
    (psnr, mean)
}

/// The adapter and the right to open devices on it, for the length of one test.
pub struct Lease {
    pub adapter: w::Adapter,
}

impl Drop for Lease {
    fn drop(&mut self) {
        *lock(&FREE_SLOTS) += 1;
        SLOT_FREED.notify_one();
    }
}

/// Wait for a slot. `None` without a GPU: the caller skips its test.
pub fn lease() -> Option<Lease> {
    // One instance per process: the Vulkan loader can crash when two threads
    // create instances at once.
    static ADAPTER: LazyLock<Option<w::Adapter>> = LazyLock::new(|| {
        let result =
            pollster::block_on(w::Instance::default().request_adapter(&Default::default()));
        if let Err(error) = &result {
            assert!(
                std::env::var_os("VELA_REQUIRE_GPU").is_none(),
                "GPU required: {error}"
            );
            eprintln!("skipping GPU tests: {error}");
        }
        let adapter = result.ok()?;
        #[cfg(any(feature = "csm", feature = "hdr"))]
        if adapter.get_info().backend == w::Backend::Metal
            && adapter.features().contains(w::Features::TIMESTAMP_QUERY)
        {
            // Metal on M3 allows 32 live counter sample buffers across devices. A test
            // comparing two renderers holds two timer rings; exceeding the limit loses
            // the device and the next buffer write fails with an unrelated error.
            const COUNTER_BUFFERS: usize = 32;
            const PER_TEST: usize = 2 * vela::lighting::gpu_timers::TIMER_RING;
            *lock(&FREE_SLOTS) = (COUNTER_BUFFERS / PER_TEST).clamp(1, DEVICES);
        }
        Some(adapter)
    });
    let adapter = ADAPTER.clone()?;
    let mut free = lock(&FREE_SLOTS);
    while *free == 0 {
        free = SLOT_FREED
            .wait(free)
            .unwrap_or_else(PoisonError::into_inner);
    }
    *free -= 1;
    Some(Lease { adapter })
}

impl Lease {
    /// A device of its own for one test, as an application gets it from
    /// [`gpu::request_device`]. Keep the third value for as long as the device.
    pub fn open(&self) -> Result<(w::Device, w::Queue, Pipelines)> {
        self.open_with(&gpu::device_descriptor(&self.adapter))
    }

    pub fn open_with(
        &self,
        descriptor: &w::DeviceDescriptor,
    ) -> Result<(w::Device, w::Queue, Pipelines)> {
        let (device, queue) = pollster::block_on(self.adapter.request_device(descriptor))?;
        device.set_device_lost_callback(|reason, message| {
            if reason != w::DeviceLostReason::Destroyed {
                eprintln!("GPU device lost: {reason:?}: {message}");
            }
        });
        let pipelines = Pipelines {
            #[cfg(feature = "pipeline-cache")]
            shared: pipelines::Shared::install(&self.adapter, &device),
        };
        Ok((device, queue, pipelines))
    }
}

/// With `pipeline-cache`, lends a device what other tests and earlier runs
/// compiled, and passes on what it compiled itself when dropped.
pub struct Pipelines {
    #[cfg(feature = "pipeline-cache")]
    pub shared: pipelines::Shared,
}

/// Compiling the lighting pipelines takes seconds and every device starts
/// without them, so the tests hand the driver's compiled code to each other.
#[cfg(feature = "pipeline-cache")]
pub mod pipelines {
    use super::*;
    use std::path::PathBuf;
    use vela_shader::cache::{CURRENT, PipelineLibrary, pipeline_cache_key};

    /// What the driver compiled so far; loaded from disk by the first test.
    pub static DATA: Mutex<Option<Vec<u8>>> = Mutex::new(None);

    pub struct Shared {
        pub library: PipelineLibrary,
        pub path: Option<PathBuf>,
    }

    impl Shared {
        /// Let every pipeline this thread builds on `device` use the shared cache.
        pub fn install(adapter: &w::Adapter, device: &w::Device) -> Self {
            let path = pipeline_cache_key(&adapter.get_info())
                .map(|key| PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(key));
            let mut data = lock(&DATA);
            if data.is_none() {
                *data = path.as_ref().and_then(|path| std::fs::read(path).ok());
            }
            // SAFETY: the bytes come from `PipelineCache::get_data`, written by
            // `drop` below through a rename, so they are never partial. The file
            // is in this build's target directory and named after the driver.
            let library = unsafe { PipelineLibrary::from_trusted_data(device, data.as_deref()) };
            CURRENT.set(Some(library.clone()));
            Self { library, path }
        }
    }

    impl Drop for Shared {
        fn drop(&mut self) {
            CURRENT.with_borrow_mut(|current| {
                current.take_if(|library| library.device == self.library.device);
            });
            let (Some(path), Some(compiled)) = (&self.path, self.library.data()) else {
                return;
            };
            let mut data = lock(&DATA);
            if data
                .as_ref()
                .is_some_and(|known| known.len() >= compiled.len())
            {
                return;
            }
            // Losing the file only costs the next run its head start.
            let partial = path.with_extension(std::process::id().to_string());
            if std::fs::write(&partial, &compiled).is_ok() {
                let _ = std::fs::rename(&partial, path);
            }
            *data = Some(compiled);
        }
    }
}

/// A colour target to render to and read back.
pub fn target(
    device: &w::Device,
    format: w::TextureFormat,
    [width, height]: [u32; 2],
) -> w::Texture {
    device.create_texture(&w::TextureDescriptor {
        label: Some("test target"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Submit `encoder` and read the whole of `buffer`, which must be mappable.
pub fn read_buffer(
    device: &w::Device,
    queue: &w::Queue,
    encoder: w::CommandEncoder,
    buffer: &w::Buffer,
) -> Result<Vec<u8>> {
    queue.submit([encoder.finish()]);
    let (send, done) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(w::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    device.poll(w::PollType::wait_indefinitely())?;
    done.recv()??;
    let bytes = buffer.slice(..).get_mapped_range()?.to_vec();
    buffer.unmap();
    Ok(bytes)
}

/// A rectangle of one mip level as tightly packed rows.
pub fn read_rect(
    device: &w::Device,
    queue: &w::Queue,
    source: w::TexelCopyTextureInfo,
    [width, height]: [u32; 2],
) -> Result<Vec<u8>> {
    let texel = source
        .texture
        .format()
        .block_copy_size(None)
        .ok_or_else(|| anyhow::anyhow!("format has no single copy size"))?;
    let row = width * texel;
    let stride = row.next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("test read-back"),
        size: u64::from(stride) * u64::from(height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        source,
        w::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let mut bytes = read_buffer(device, queue, encoder, &buffer)?;
    if stride != row {
        let (row, stride) = (row as usize, stride as usize);
        for y in 1..height as usize {
            bytes.copy_within(y * stride..y * stride + row, y * row);
        }
        bytes.truncate(row * height as usize);
    }
    Ok(bytes)
}

/// The whole of a texture's first mip level.
pub fn read_pixels(device: &w::Device, queue: &w::Queue, texture: &w::Texture) -> Result<Vec<u8>> {
    read_rect(
        device,
        queue,
        texture.as_image_copy(),
        [texture.width(), texture.height()],
    )
}

/// The `N` bytes of the texel at `(x, y)`.
pub fn read_texel<const N: usize>(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    [x, y]: [u32; 2],
) -> Result<[u8; N]> {
    let mut source = texture.as_image_copy();
    source.origin = w::Origin3d { x, y, z: 0 };
    Ok(read_rect(device, queue, source, [1, 1])?[..].try_into()?)
}

/// RGB lanes of a single RGBA16F texel, as binary16 bit patterns.
pub fn read_f16_rgb(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
    xy: [u32; 2],
) -> Result<[u16; 3]> {
    let [r0, r1, g0, g1, b0, b1, _, _] = read_texel(device, queue, texture, xy)?;
    Ok([[r0, r1], [g0, g1], [b0, b1]].map(u16::from_le_bytes))
}
