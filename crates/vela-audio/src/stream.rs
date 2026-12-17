//! Bounded SPSC queue of stereo frames at the bus rate. The producer can be
//! a decoder, network receiver or synthesizer. Starvation never blocks mixing.
use crate::Frame;
pub use rtrb::{Consumer, Producer, RingBuffer};
pub struct Music {
    pub reader: Consumer<Frame>,
    pub gain: f32,
    pub paused: bool,
    pub underruns: u64,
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
                underruns: 0,
            },
        )
    }
    pub fn finished(&self) -> bool {
        self.reader.is_abandoned() && self.reader.is_empty()
    }
    pub fn mix(&mut self, output: &mut [Frame], master: f32) {
        let volume = master * self.gain;
        if self.paused || !volume.is_finite() {
            return;
        }
        let gain = [volume; 2];
        let available = self.reader.slots().min(output.len());
        if available < output.len() && !self.reader.is_abandoned() {
            self.underruns = self.underruns.saturating_add(1);
        }
        // One acquire/release per block, not per sample, even at wrap.
        if available > 0
            && let Ok(chunk) = self.reader.read_chunk(available)
        {
            let (a, b) = chunk.as_slices();
            crate::simd::add(output, a, gain);
            crate::simd::add(&mut output[a.len()..], b, gain);
            chunk.commit_all();
        }
    }
}
