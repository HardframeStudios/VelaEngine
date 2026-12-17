//! Optional device sink. Build at `Output::config.sample_rate()`. Return the
//! stream to the owner thread for teardown. Callbacks must not block or allocate.
use crate::Frame;
pub use cpal;
use cpal::{
    Device, Error, ErrorKind, FromSample, SampleFormat, SizedSample, Stream, SupportedStreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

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
        match self.config.sample_format() {
            SampleFormat::F32 => self.start::<f32>(render, on_error),
            SampleFormat::I16 => self.start::<i16>(render, on_error),
            SampleFormat::I32 => self.start::<i32>(render, on_error),
            SampleFormat::U16 => self.start::<u16>(render, on_error),
            _ => Err(ErrorKind::UnsupportedConfig.into()),
        }
    }
    /// Device adapter. Both additive and overwriting renderers receive
    /// silence on every chunk, including short tails of a device buffer.
    pub fn render_into<T: SizedSample + FromSample<f32>>(
        data: &mut [T],
        channels: usize,
        scratch: &mut [Frame],
        render: &mut impl FnMut(&mut [Frame]),
    ) {
        let chunk_size = channels.saturating_mul(scratch.len());
        if chunk_size == 0 {
            data.fill(T::from_sample(0.));
            return;
        }
        for chunk in data.chunks_mut(chunk_size) {
            let frames = &mut scratch[..chunk.len() / channels];
            frames.fill([0.; 2]);
            render(frames);
            let mut channels_out = chunk.chunks_exact_mut(channels);
            for (dst, &[l, r]) in channels_out.by_ref().zip(frames.iter()) {
                if channels == 1 {
                    dst[0] = T::from_sample(((l + r) * 0.5).clamp(-1., 1.));
                } else {
                    dst[0] = T::from_sample(l.clamp(-1., 1.));
                    dst[1] = T::from_sample(r.clamp(-1., 1.));
                    dst[2..].fill(T::from_sample(0.));
                }
            }
            channels_out.into_remainder().fill(T::from_sample(0.));
        }
    }
    pub fn start<T: SizedSample + FromSample<f32>>(
        &self,
        mut render: impl FnMut(&mut [Frame]) + Send + 'static,
        on_error: impl FnMut(Error) + Send + 'static,
    ) -> Result<Stream, Error> {
        let channels = usize::from(self.config.channels());
        let mut scratch = [[0.; 2]; 512];
        let stream = self.device.build_output_stream(
            self.config.config(),
            move |data: &mut [T], _| Self::render_into(data, channels, &mut scratch, &mut render),
            on_error,
            None,
        )?;
        stream.play()?;
        Ok(stream)
    }
}
