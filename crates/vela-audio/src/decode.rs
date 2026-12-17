//! File I/O and packet decoding live exclusively on the producer side. Use
//! `clip` for short effects, `stream` for bounded-memory playback. Keep the
//! worker handle to observe decode failures; drop Music to cancel a blocked writer.
use crate::{
    Clip, Frame,
    resample::{LEFT, Sinc, TAPS},
    stream::Music,
};
use std::{
    fs::File,
    io,
    path::Path,
    thread::{self, JoinHandle},
    time::Duration,
};
use symphonia::core::{
    codecs::{audio::AudioDecoder, registry::CodecRegistry},
    formats::{FormatReader, TrackType, probe::Hint},
    io::{MediaSource, MediaSourceStream},
};

pub struct Decoder {
    pub format: Box<dyn FormatReader>,
    pub codec: Box<dyn AudioDecoder>,
    pub track: u32,
    pub rate: u32,
    pub scratch: Vec<f32>,
    pub packet: Vec<Frame>,
}
impl Decoder {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::new(Box::new(File::open(path)?))
    }
    pub fn new(source: Box<dyn MediaSource>) -> io::Result<Self> {
        let input = MediaSourceStream::new(source, Default::default());
        let format = symphonia::default::get_probe()
            .probe(&Hint::new(), input, Default::default(), Default::default())
            .map_err(io::Error::other)?;
        let track = format
            .default_track(TrackType::Audio)
            .ok_or(io::ErrorKind::InvalidData)?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or(io::ErrorKind::InvalidData)?;
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        #[cfg(feature = "opus")]
        registry.register_audio_decoder::<symphonia_opus::OpusDecoder>();
        let codec = registry
            .make_audio_decoder(params, &Default::default())
            .map_err(io::Error::other)?;
        let mut decoder = Self {
            track: track.id,
            format,
            codec,
            rate: 0,
            scratch: Vec::with_capacity(8192),
            packet: Vec::with_capacity(4096),
        };
        if !decoder.advance()? {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(decoder)
    }
    /// The first packet is ready immediately after opening.
    pub fn advance(&mut self) -> io::Result<bool> {
        self.packet.clear();
        while let Some(packet) = self.format.next_packet().map_err(io::Error::other)? {
            if packet.track_id != self.track {
                continue;
            }
            let decoded = self.codec.decode(&packet).map_err(io::Error::other)?;
            if decoded.is_empty() {
                continue;
            }
            let rate = decoded.spec().rate();
            if rate == 0
                || (self.rate != 0 && self.rate != rate)
                || !(1..=2).contains(&decoded.num_planes())
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "expected fixed-rate mono or stereo",
                ));
            }
            self.rate = rate;
            self.scratch.resize(decoded.samples_interleaved(), 0.);
            decoded.copy_to_slice_interleaved(&mut self.scratch);
            if !self.scratch.iter().all(|s| s.is_finite()) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            if decoded.num_planes() == 1 {
                self.packet.extend(self.scratch.iter().map(|&x| [x; 2]));
            } else {
                self.packet
                    .extend_from_slice(self.scratch.as_chunks::<2>().0);
            }
            return Ok(true);
        }
        Ok(false)
    }
    pub fn clip(mut self) -> io::Result<Clip> {
        let mut frames = Vec::with_capacity(self.packet.len());
        loop {
            frames.extend_from_slice(&self.packet);
            if !self.advance()? {
                break;
            }
        }
        Ok(Clip::new(self.rate, frames))
    }
    pub fn stream(
        mut self,
        output_rate: u32,
        capacity: usize,
    ) -> io::Result<(Music, JoinHandle<io::Result<()>>)> {
        if output_rate == 0 || capacity == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let (mut tx, music) = Music::channel(capacity);
        let worker = thread::Builder::new()
            .name("vela-music".into())
            .spawn(move || {
                let step = f64::from(self.rate) / f64::from(output_rate);
                let sinc = Sinc::new();
                let mut pos = 0.;
                let mut window = Vec::with_capacity(self.packet.len() + TAPS);
                loop {
                    window.extend_from_slice(&self.packet);
                    let eof = !self.advance()?;
                    // Preserve history and lookahead across packet boundaries.
                    let end = if eof {
                        window.len()
                    } else {
                        window.len().saturating_sub(TAPS - LEFT)
                    };
                    while pos < end as f64 {
                        let frame = sinc.sample(&window, pos, step, false);
                        while tx.push(frame).is_err() {
                            if tx.is_abandoned() {
                                return Ok(());
                            }
                            thread::park_timeout(Duration::from_millis(1));
                        }
                        pos += step;
                    }
                    if eof || tx.is_abandoned() {
                        return Ok(());
                    }
                    let consumed = (pos as usize).saturating_sub(LEFT).min(window.len());
                    window.drain(..consumed);
                    pos -= consumed as f64;
                }
            })?;
        Ok((music, worker))
    }
}
