//! Every test that needs no GPU. One binary, because each one links the whole engine.
pub mod afterlight;
pub mod atom;
#[cfg(feature = "audio-scene")]
pub mod audio_scene;
#[cfg(all(feature = "asset-light", feature = "asset-scene"))]
pub mod baked_light;
#[cfg(feature = "asset-light")]
pub mod cluster_light;
pub mod clusters;
pub mod collision;
pub mod contracts;
pub mod dag;
pub mod dag_budget;
pub mod dag_kernels;
pub mod dag_sheet_topology;
pub mod devtools;
pub mod effects;
pub mod gameplay;
pub mod glsl_words;
pub mod lighting;
pub mod lighting_brdf;
#[cfg(all(feature = "pbr", feature = "texture-encode-bc"))]
pub mod loader_mips;
#[cfg(all(feature = "npu", not(target_arch = "wasm32")))]
pub mod neural_lighting;
pub mod npu_audit_fixes;
#[cfg(all(feature = "onnx", not(target_arch = "wasm32")))]
pub mod onnx;
#[cfg(feature = "packed-vertices")]
pub mod packed_vertices;
pub mod picking_rebase_fixes;
pub mod regressions;
pub mod render_method;
#[cfg(all(feature = "devtools", any(unix, windows)))]
#[path = "../../examples/garden_sim/report.rs"]
pub mod report;
#[cfg(all(feature = "devtools", any(unix, windows)))]
pub mod reports;
pub mod rows;
#[cfg(feature = "sand")]
pub mod sand;
#[path = "../shared/scene.rs"]
pub mod scene;
pub mod shader_semantics_fixes;
pub mod shadow_settle;
pub mod simulation;
pub mod software_fog_transport;
pub mod streaming_audio_fixes;
pub mod swarm;
pub mod threejs;
pub mod weather;
#[cfg(all(
    feature = "crawler-view",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))
))]
pub mod worms;

// The example modules under test name these two by their path from the crate root.
#[cfg(all(feature = "navigation", feature = "events"))]
#[path = "../../examples/swarm/planet.rs"]
pub mod planet;
#[path = "../../examples/atom_sim/pool.rs"]
pub mod pool;

#[cfg(all(feature = "audio-voices", feature = "audio-output"))]
#[path = "../../examples/shared/feedback.rs"]
pub mod feedback;

#[cfg(all(feature = "audio-voices", feature = "audio-output"))]
#[test]
fn example_feedback_plays_then_recycles_without_a_device() -> anyhow::Result<()> {
    for rate in [44100, 48000] {
        let (mut control, mut renderer) = feedback::Feedback::channel(rate);
        let mut block = [[0.; 2]; 2048];
        for _ in 0..6 {
            control.play(0, Default::default())?;
            renderer.render(&mut block);
            assert!(block.iter().any(|[l, _]| l.abs() > 0.01));
            assert!(block.iter().all(|[l, r]| l == r && l.abs() < 0.08));
            assert_eq!(block[2047], [0.; 2]);
        }
    }
    Ok(())
}
