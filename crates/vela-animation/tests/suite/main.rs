//! Integration tests of this crate, linked once.
pub mod locomotion;
pub mod playback;
pub mod steady;

#[cfg(feature = "archive")]
pub mod vanim;
