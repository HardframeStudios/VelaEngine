//! File I/O and packet decoding live exclusively on the producer side. Use
//! `clip` for short effects, `stream` for bounded-memory playback. Keep the
//! worker handle to observe decode failures; drop Music to cancel a blocked writer.
use crate::{
    Clip, Frame,
    resample::{PHASES, SHARED, Sinc, TAPS},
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
    errors::Error,
    formats::{FormatReader, TrackType, probe::Hint},
    io::{MediaSource, MediaSourceStream},
};

#[cfg(any(feature = "opus", feature = "vorbis"))]
pub mod ogg;

#[cfg(feature = "flac")]
pub struct FlacClock {
    pub frames: u64,
    pub total: Option<u64>,
}

#[derive(Default)]
pub struct Link {
    pub pre_skip: usize,
    /// Remaining playable frames when the Ogg end granule is known.
    pub remaining: Option<u64>,
    #[cfg(feature = "opus")]
    pub clock: Option<ogg::Clock>,
    #[cfg(feature = "flac")]
    pub flac: Option<FlacClock>,
}

impl Link {
    /// Both EOF and a new logical stream must settle the previous page.
    pub fn finish(&self) -> io::Result<()> {
        #[cfg(feature = "flac")]
        if let Some(clock) = &self.flac
            && clock.total.is_some_and(|total| clock.frames != total)
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        #[cfg(feature = "opus")]
        if let Some(clock) = &self.clock
            && (!clock.eos
                || clock.packets_left != 0
                || self.pre_skip != 0
                // A single-page stream can start at a nonzero timestamp.
                || (clock.delta.is_some() && self.remaining != Some(0)))
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }
}

pub struct Decoder {
    pub format: Box<dyn FormatReader>,
    pub codec: Box<dyn AudioDecoder>,
    pub track: u32,
    pub rate: u32,
    pub link: Link,
    #[cfg(any(feature = "opus", feature = "vorbis"))]
    pub pages: Option<ogg::Pages>,
    pub scratch: Vec<f32>,
    pub packet: Vec<Frame>,
}
impl Decoder {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::new(Box::new(File::open(path)?))
    }
    pub fn new(source: Box<dyn MediaSource>) -> io::Result<Self> {
        #[cfg(any(feature = "opus", feature = "vorbis"))]
        let (source, pages) = ogg::Observer::attach(source);
        let input = MediaSourceStream::new(source, Default::default());
        let format = symphonia::default::get_probe()
            .probe(&Hint::new(), input, Default::default(), Default::default())
            .map_err(io::Error::other)?;
        let (track, codec, link) = Self::select_track(format.as_ref())?;
        #[cfg(any(feature = "opus", feature = "vorbis"))]
        let pages = (format.format_info().format
            == symphonia::core::formats::well_known::FORMAT_ID_OGG)
            .then_some(pages);
        let mut decoder = Self {
            track,
            link,
            #[cfg(any(feature = "opus", feature = "vorbis"))]
            pages,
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

    /// Each Ogg link has independent headers, codec state and encoder delay.
    pub fn select_track(
        format: &dyn FormatReader,
    ) -> io::Result<(u32, Box<dyn AudioDecoder>, Link)> {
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
        // RFC 7845 §4.4: the EOS granule bounds playable Opus audio. Do not
        // rely solely on packet durations: 32–48 frame code-3 aggregates can
        // be undercounted by the Ogg mapper, hiding the final padding.
        let mut link = Link::default();
        if params.codec == symphonia::core::codecs::audio::well_known::CODEC_ID_OPUS {
            link.pre_skip = track.delay.unwrap_or_default() as usize;
            #[cfg(feature = "opus")]
            {
                link.clock = Some(ogg::Clock::default());
            }
        }
        #[cfg(feature = "flac")]
        if params.codec == symphonia::core::codecs::audio::well_known::CODEC_ID_FLAC {
            link.flac = Some(FlacClock {
                frames: 0,
                total: track.num_frames,
            });
        }
        Ok((track.id, codec, link))
    }
    /// The first packet is ready immediately after opening.
    pub fn advance(&mut self) -> io::Result<bool> {
        self.packet.clear();
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => {
                    self.link.finish()?;
                    // Read-ahead may already include another link at a reset.
                    // Only physical EOF requires every observed BOS to be closed.
                    #[cfg(any(feature = "opus", feature = "vorbis"))]
                    if let Some(pages) = &self.pages {
                        pages
                            .lock()
                            .map_err(|_| io::ErrorKind::InvalidData)?
                            .finish()?;
                    }
                    return Ok(false);
                }
                Err(Error::ResetRequired) => {
                    self.link.finish()?;
                    // The demuxer has already installed the next track list.
                    // Keep the output rate and the stream resampler continuous.
                    (self.track, self.codec, self.link) = Self::select_track(self.format.as_ref())?;
                    continue;
                }
                Err(err) => return Err(io::Error::other(err)),
            };
            if packet.track_id != self.track {
                continue;
            }
            #[cfg(feature = "opus")]
            if let (Some(clock), Some(pages)) = (&mut self.link.clock, &self.pages)
                && let Some(budget) = clock.next_packet(pages, self.track)?
            {
                // Consume this budget using actual decoded PCM lengths, not
                // the demuxer's five-bit estimate of the six-bit frame count.
                self.link.remaining = Some(
                    budget
                        .checked_sub(self.link.pre_skip as u64)
                        .ok_or(io::ErrorKind::InvalidData)?,
                );
            }
            let decoded = self.codec.decode(&packet).map_err(io::Error::other)?;
            #[cfg(feature = "flac")]
            if let Some(clock) = &mut self.link.flac {
                // The demuxer can silently skip a damaged block. Check the
                // sample timeline even when STREAMINFO omits the total.
                if u64::try_from(packet.pts.get()).ok() != Some(clock.frames)
                    || packet.dur.get() != decoded.frames() as u64
                {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                clock.frames = clock
                    .frames
                    .checked_add(packet.dur.get())
                    .ok_or(io::ErrorKind::InvalidData)?;
                if clock.total.is_some_and(|total| clock.frames > total) {
                    return Err(io::ErrorKind::InvalidData.into());
                }
            }
            #[cfg(feature = "opus")]
            if let Some(clock) = &mut self.link.clock {
                clock.account(decoded.frames())?;
            }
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
            // Opus returns full packets. Use header pre-skip and the page
            // clock exclusively, even when a mapper estimate happens to fit.
            #[cfg(feature = "opus")]
            let page_timed = self.link.clock.is_some();
            #[cfg(not(feature = "opus"))]
            let page_timed = false;
            if !page_timed
                && self.packet.len() as u64 == packet.block_dur().get()
                && packet.dur != packet.block_dur()
            {
                let start = packet.trim_start.get() as usize;
                let len = packet.dur.get() as usize;
                if len == 0 {
                    self.packet.clear();
                    continue;
                }
                self.packet.copy_within(start..start + len, 0);
                self.packet.truncate(len);
            }
            if self.link.pre_skip > 0 {
                let skip = self.link.pre_skip.min(self.packet.len());
                self.link.pre_skip -= skip;
                self.packet.drain(..skip);
            }
            if let Some(left) = &mut self.link.remaining {
                let count = (*left).min(self.packet.len() as u64);
                self.packet.truncate(count as usize);
                *left -= count;
            }
            if !self.packet.is_empty() {
                return Ok(true);
            }
        }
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
    /// On a full ring, wait at most an eighth of the queued playback time.
    /// Leave the callback free of locks, wakeups and other scheduler calls.
    pub fn retry_delay(output_rate: u32, capacity: usize) -> Duration {
        Duration::from_secs_f64((capacity as f64 / (8. * f64::from(output_rate.max(1)))).min(0.001))
    }
    pub fn stream(
        mut self,
        output_rate: u32,
        capacity: usize,
    ) -> io::Result<(Music, JoinHandle<io::Result<()>>)> {
        if output_rate == 0
            || capacity == 0
            || std::alloc::Layout::array::<Frame>(capacity).is_err()
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let (mut tx, music) = Music::channel(capacity);
        let retry = Self::retry_delay(output_rate, capacity);
        let worker = thread::Builder::new()
            .name("vela-music".into())
            .spawn(move || {
                let step = f64::from(self.rate) / f64::from(output_rate);
                let mut scratch = [[0.; TAPS]; PHASES + 1];
                let phases = SHARED.prepare(step, &mut scratch);
                // Exact rational phase prevents a spurious final frame and
                // accumulated clock drift across many packet boundaries.
                let denominator = u64::from(output_rate);
                let mut phase = 0u64;
                // Native-rate streams start on an integer frame and use
                // direct copies, not the fractional unity-rate interpolator.
                let right = if step == 1. {
                    0
                } else {
                    SHARED.lookahead(step)
                };
                let left = right.saturating_sub(1);
                let mut window = Vec::with_capacity(self.packet.len() + left + right);
                let mut eof = false;
                loop {
                    window.extend_from_slice(&self.packet);
                    // Preserve history and lookahead across packet boundaries.
                    let end = if eof {
                        window.len()
                    } else {
                        window.len().saturating_sub(right)
                    };
                    while phase < end as u64 * denominator {
                        let pos = phase as f64 / f64::from(output_rate);
                        let frame = if step == 1. {
                            window[pos as usize]
                        } else {
                            Sinc::sample_prepared(phases, &window, pos, false)
                        };
                        // Finite PCM can still overflow the interpolation sum.
                        // Never publish a corrupt frame, including in the EOF tail.
                        if !frame[0].is_finite() || !frame[1].is_finite() {
                            return Err(io::ErrorKind::InvalidData.into());
                        }
                        while tx.push(frame).is_err() {
                            if tx.is_abandoned() {
                                return Ok(());
                            }
                            thread::park_timeout(retry);
                        }
                        phase += u64::from(self.rate);
                    }
                    if eof || tx.is_abandoned() {
                        return Ok(());
                    }
                    let consumed = ((phase / denominator) as usize)
                        .saturating_sub(left)
                        .min(window.len());
                    window.drain(..consumed);
                    phase -= consumed as u64 * denominator;
                    // A network read may block. Publish everything that has
                    // sufficient lookahead first, then flush the tail at EOF.
                    eof = !self.advance()?;
                }
            })?;
        Ok((music, worker))
    }
}
