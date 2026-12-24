//! Integration tests of this crate, linked once.
#[cfg(feature = "gltf")]
pub mod accessors;
pub mod animation;
pub mod roundtrip;
#[cfg(feature = "scene")]
pub mod scene_cameras;
#[cfg(feature = "gltf")]
pub mod scene_levels;
#[cfg(feature = "gltf")]
pub mod second_uv;
#[cfg(feature = "gltf")]
pub mod singular_matrix;
#[cfg(feature = "gltf")]
pub mod skipped_data;
#[cfg(feature = "gltf")]
pub mod vertices;
