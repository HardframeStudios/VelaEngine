//! Integration tests of this crate, linked once.
#[cfg(feature = "gltf")]
pub mod accessors;
pub mod animation;
pub mod map_filter;
pub mod roundtrip;
#[cfg(feature = "gltf")]
pub mod vertices;
