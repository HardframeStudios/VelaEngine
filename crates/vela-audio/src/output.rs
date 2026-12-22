//! Optional device sink. Build at `Output::config.sample_rate()`. Return the
//! stream to the owner thread for teardown. Callbacks must not block or allocate.
use crate::Frame;
pub use cpal;
use cpal::{
    Device, Error, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, SupportedStreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

/// Type-erased audio render callback shared across output sample formats.
pub type RenderCallback = Box<dyn FnMut(&mut [Frame]) + Send>;

pub struct Output {
    pub device: Device,
    pub config: SupportedStreamConfig,
}
impl Output {
    pub fn system() -> Result<Self, Error> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or(ErrorKind::DeviceNotAvailable)?;
        let config = device.default_output_config()?;
        Ok(Self { device, config })
    }
    pub fn play(
        &self,
        render: impl FnMut(&mut [Frame]) + Send + 'static,
        on_error: impl FnMut(Error) + Send + 'static,
    ) -> Result<Stream, Error> {
        let render: RenderCallback = Box::new(render);
        let on_error: Box<dyn FnMut(Error) + Send> = Box::new(on_error);
        match self.config.sample_format() {
            SampleFormat::F32 => self.start::<f32>(render, on_error),
            SampleFormat::I16 => self.start::<i16>(render, on_error),
            SampleFormat::I24 => self.start::<cpal::I24>(render, on_error),
            SampleFormat::I32 => self.start::<i32>(render, on_error),
            SampleFormat::U16 => self.start::<u16>(render, on_error),
            SampleFormat::U24 => self.start::<cpal::U24>(render, on_error),
            _ => Err(ErrorKind::UnsupportedConfig.into()),
        }
    }
    /// Device adapter. Both additive and overwriting renderers receive
    /// silence on every chunk, including short tails of a device buffer.
    pub fn render_into<T: SizedSample + FromSample<f32>>(
        data: &mut [T],
        channels: usize,
        scratch: &mut [Frame],
        render: &mut (impl FnMut(&mut [Frame]) + ?Sized),
    ) {
        let chunk_size = channels.saturating_mul(scratch.len());
        if chunk_size == 0 {
            data.fill(T::from_sample(0.));
            return;
        }
        // The 24-bit converters scale by 2^23 into a wider integer without
        // saturating. Keep +1 exclusive only there; native casts saturate.
        let ceiling = match T::FORMAT {
            SampleFormat::I24 | SampleFormat::U24 => 1_f32.next_down(),
            _ => 1.,
        };
        let sample = |x: f32| {
            T::from_sample(if x.is_finite() {
                x.clamp(-1., ceiling)
            } else {
                0.
            })
        };
        let (data, tail) = data.split_at_mut(data.len() - data.len() % channels);
        tail.fill(T::from_sample(0.));
        for chunk in data.chunks_mut(chunk_size) {
            let frames = &mut scratch[..chunk.len() / channels];
            frames.fill([0.; 2]);
            render(frames);
            for (dst, &[l, r]) in chunk.chunks_exact_mut(channels).zip(frames.iter()) {
                if channels == 1 {
                    dst[0] = sample(l.midpoint(r));
                } else {
                    dst[0] = sample(l);
                    dst[1] = sample(r);
                    dst[2..].fill(T::from_sample(0.));
                }
            }
        }
    }
    pub fn start<T: SizedSample + FromSample<f32>>(
        &self,
        mut render: RenderCallback,
        on_error: Box<dyn FnMut(Error) + Send>,
    ) -> Result<Stream, Error> {
        let channels = usize::from(self.config.channels());
        let mut scratch = [[0.; 2]; 512];
        let stream = self.device.build_output_stream(
            self.config.config(),
            move |data: &mut [T], _| Self::render_into(data, channels, &mut scratch, &mut *render),
            on_error,
            None,
        )?;
        stream.play()?;
        Ok(stream)
    }
}

#[cfg(feature = "efx")]
impl Output {
    /// Play an audio stream with a [`crate::efx::SoftLimiter`] applied before device conversion,
    /// eliminating harsh digital clipping on overlapping impacts/gunshots.
    pub fn play_limited(
        &self,
        limiter: crate::efx::SoftLimiter,
        mut render: impl FnMut(&mut [Frame]) + Send + 'static,
        on_error: impl FnMut(Error) + Send + 'static,
    ) -> Result<Stream, Error> {
        self.play(
            move |frames| {
                render(frames);
                limiter.process(frames);
            },
            on_error,
        )
    }

    /// Device adapter variant applying a [`crate::efx::SoftLimiter`] before clamping/converting.
    pub fn render_into_limited<T: SizedSample + FromSample<f32>>(
        data: &mut [T],
        channels: usize,
        scratch: &mut [Frame],
        limiter: crate::efx::SoftLimiter,
        render: &mut (impl FnMut(&mut [Frame]) + ?Sized),
    ) {
        Self::render_into(data, channels, scratch, &mut |frames| {
            render(frames);
            limiter.process(frames);
        });
    }
}
