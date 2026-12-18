//! Every test that needs no GPU. One binary, because each one links the whole engine.
pub mod afterlight;
pub mod atom;
#[cfg(feature = "audio-scene")]
pub mod audio_scene;
pub mod clusters;
pub mod collision;
pub mod contracts;
pub mod dag;
pub mod dag_budget;
pub mod dag_kernels;
pub mod dag_sheet_topology;
pub mod devtools;
pub mod gameplay;
pub mod lighting;
pub mod lighting_brdf;
pub mod regressions;
#[path = "../shared/scene.rs"]
pub mod scene;
pub mod simulation;
pub mod software_fog_transport;
pub mod swarm;
pub mod threejs;

// The example modules under test name these two by their path from the crate root.
#[cfg(all(feature = "navigation", feature = "events"))]
#[path = "../../examples/swarm/planet.rs"]
pub mod planet;
#[path = "../../examples/atom_sim/pool.rs"]
pub mod pool;
