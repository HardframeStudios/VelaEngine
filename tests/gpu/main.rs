//! Every test of the GPU path. One binary, because each one links the engine, wgpu and naga.
pub mod advanced_lighting;
pub mod animation_gpu;
#[cfg(all(
    feature = "gpu-sand",
    feature = "preview",
    feature = "glsl",
    feature = "devtools",
    not(target_arch = "wasm32")
))]
#[path = "../../examples/arakis/main.rs"]
pub mod arakis;
pub mod baked_light;
pub mod baked_virtual;
#[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
pub mod capture;
pub mod cookies;
pub mod coverage;
pub mod dag_residency;
pub mod environments;
pub mod fog_gpu_intervals;
pub mod forward_extensions;
pub mod glass;
pub mod gtao;
pub mod light_grid;
pub mod limits;
#[cfg(all(feature = "gpu-liquid", not(target_arch = "wasm32")))]
pub mod liquid;
#[cfg(all(
    feature = "clouds",
    feature = "motion-vectors",
    feature = "taa",
    feature = "hdr",
    not(target_arch = "wasm32")
))]
pub mod micro_owner;
pub mod optics;
#[cfg(all(
    feature = "packed-vertices",
    feature = "gpu",
    not(target_arch = "wasm32")
))]
pub mod packed_vertices;
pub mod particles;
pub mod post;
pub mod prewarm;
pub mod prewarm_scene;
pub mod renderer;
#[cfg(all(feature = "gpu-sand", not(target_arch = "wasm32")))]
pub mod sand;
pub mod shader_backends;
pub mod shader_layouts;
pub mod shaders;
pub mod shadow_projection;
pub mod shadow_settle;
pub mod ssr;
pub mod surface_shader;
pub mod texture_wrap;
pub mod vertex_colors;
pub mod volumetrics;

/// Device setup and read-back.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[path = "../shared/gpu.rs"]
pub mod support;
