//! Bounded SPSC queue of stereo frames at the bus rate. The producer can be
//! a decoder, network receiver or synthesizer. Starvation never blocks mixing.
use crate::{Frame, Ramps};
pub use rtrb::{Consumer, Producer, RingBuffer};
pub struct Music {
    pub reader: Consumer<Frame>,
    pub gain: f32,
    /// Goes silent over [`Ramps::FRAMES`], keeps its queue, and comes back the same way.
    pub paused: bool,
    /// The last block was filled to its end, so that a pause has something to ramp down.
    pub sounding: bool,
    pub underruns: u64,
    pub previous: Option<Frame>,
    pub ramps: Ramps,
}
impl Music {
    pub fn channel(capacity: usize) -> (Producer<Frame>, Self) {
        let (tx, reader) = RingBuffer::new(capacity.max(1));
        (
            tx,
            Self {
                reader,
                gain: 1.,
                paused: false,
                sounding: false,
                underruns: 0,
                previous: None,
                ramps: Ramps::default(),
            },
        )
    }
    pub fn finished(&self) -> bool {
        self.reader.is_abandoned() && self.reader.is_empty()
    }
    pub fn mix(&mut self, output: &mut [Frame], master: f32) {
        if output.is_empty() {
            return;
        }
        if self.paused {
            return self.pause(output);
        }
        let volume = master * self.gain;
        if !volume.is_finite() {
            self.sounding = false;
            return;
        }
        let available = self.reader.slots().min(output.len());
        if available < output.len() && !self.reader.is_abandoned() {
            self.underruns = self.underruns.saturating_add(1);
        }
        self.sounding = available == output.len();
        self.play(&mut output[..available], [volume; 2]);
    }

    /// Play on for the gain ramp down from the last block, then leave the queue as it is. A
    /// stream that was silent already, or runs dry, has nothing to ramp down.
    #[cold]
    #[inline(never)]
    pub fn pause(&mut self, output: &mut [Frame]) {
        let Some(last) = self.previous else {
            return;
        };
        if self.sounding {
            let left = if last == [0.; 2] {
                self.ramps.gain_left
            } else {
                Ramps::FRAMES
            };
            let frames = output.len().min(left as usize);
            let available = self.reader.slots().min(frames);
            self.play(&mut output[..available], [0.; 2]);
            self.sounding = available == frames && self.ramps.gain_left > 0;
        }
        if !self.sounding {
            self.ramps.gain_left = 0;
            self.previous = Some([0.; 2]);
        }
    }

    /// Mix as many frames as `output` holds. The queue must have them.
    #[inline]
    pub fn play(&mut self, output: &mut [Frame], gain: Frame) {
        // One acquire/release per block, not per sample, even at wrap.
        if !output.is_empty()
            && let Ok(chunk) = self.reader.read_chunk(output.len())
        {
            let (a, b) = chunk.as_slices();
            // Only consumed PCM advances automation. Splitting at the
            // ring seam or waiting on a producer cannot restart a fade.
            if let Some(last) = self.previous.replace(gain) {
                self.ramps.retarget((last, 0.), gain, 0.);
            }
            self.ramps.mix_gain(&mut output[..a.len()], a, gain, false);
            self.ramps.mix_gain(&mut output[a.len()..], b, gain, false);
            chunk.commit_all();
        }
    }
}
