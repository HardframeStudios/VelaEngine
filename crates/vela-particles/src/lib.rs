//! Independent CPU simulation, effect composition and GPU compute emitters.
#[cfg(feature = "cpu")]
pub mod cpu;
#[cfg(feature = "cpu")]
pub use cpu::*;
#[cfg(feature = "aetherloom")]
pub mod aetherloom;
#[cfg(feature = "gpu")]
pub mod contract;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub use gpu::*;
