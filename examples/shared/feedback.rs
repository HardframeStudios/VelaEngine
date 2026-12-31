//! A short, quiet confirmation for discrete dock actions. No output device
//! is opened by captures, benchmarks, or idle windows.
#[cfg(all(feature = "audio-voices", feature = "audio-output"))]
use vela::audio::{
    AudioControl, AudioRenderer, Clip,
    output::{Output, cpal},
};

#[derive(Default)]
pub struct Feedback {
    #[cfg(all(feature = "audio-voices", feature = "audio-output"))]
    pub output: std::cell::OnceCell<Option<(AudioControl, cpal::Stream)>>,
}

impl Feedback {
    #[cfg(all(feature = "audio-voices", feature = "audio-output"))]
    pub fn channel(rate: u32) -> (AudioControl, AudioRenderer) {
        let frames = (0..rate / 24)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let envelope = (t * 800.).min(1.) * (1. - t * 24.).powi(3);
                [0.075 * envelope * (std::f32::consts::TAU * 880. * t).sin(); 2]
            })
            .collect::<Vec<_>>();
        AudioRenderer::channel(rate, [Clip::new(rate, frames)], 4, 4, 8)
    }

    #[cfg(all(feature = "audio-voices", feature = "audio-output"))]
    pub fn open() -> anyhow::Result<(AudioControl, cpal::Stream)> {
        let output = Output::system()?;
        let (control, mut renderer) = Self::channel(output.config.sample_rate());
        let stream = output.play(
            move |block| renderer.render(block),
            |err| eprintln!("audio: {err}"),
        )?;
        Ok((control, stream))
    }

    pub fn click(&mut self) {
        #[cfg(all(feature = "audio-voices", feature = "audio-output"))]
        {
            // Remember unavailable devices too; don't retry on every keypress.
            self.output.get_or_init(|| {
                Self::open()
                    .inspect_err(|err| eprintln!("UI audio unavailable: {err}"))
                    .ok()
            });
            if let Some(Some((control, _))) = self.output.get_mut() {
                // Drop a click rather than blocking if all four voices are busy.
                let _ = control.play(0, Default::default());
            }
        }
    }
}
