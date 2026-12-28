//! The part of a voice that goes to the dry output and to the reverb.

/// Dry / auxiliary reverb send gains for a voice or submix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SendGain {
    pub dry: f32,
    pub reverb: f32,
}
impl Default for SendGain {
    fn default() -> Self {
        Self {
            dry: 1.,
            reverb: 0.,
        }
    }
}
impl SendGain {
    pub const fn new(dry: f32, reverb: f32) -> Self {
        Self { dry, reverb }
    }

    /// `[dry, reverb]`, silent where a gain is not finite.
    #[inline]
    pub fn finite(self) -> [f32; 2] {
        [self.dry, self.reverb].map(|gain| if gain.is_finite() { gain } else { 0. })
    }
}
