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
        if self.paused {
            return;
        }
        let gain = master * self.gain;
        for dst in output {
            let Ok([left, right]) = self.reader.pop() else {
                if !self.reader.is_abandoned() {
                    self.underruns = self.underruns.saturating_add(1);
                }
                break;
            };
            dst[0] += left * gain;
            dst[1] += right * gain;
        }
    }
}
