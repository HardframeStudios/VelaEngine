//! Vela — Vector Engine for Live Agents. See the prelude and root examples.
//! Coordinates are right handed, Y up. Cameras look along local -Z.
#![cfg_attr(feature = "software", doc = include_str!("../README.md"))]

/// Sorted, comma-separated Cargo features of this engine build.
pub const ENABLED_FEATURES: &str = env!("VELA_ENGINE_FEATURES");

#[cfg(any(feature = "asset", feature = "gpu"))]
pub use bytemuck;
#[cfg(feature = "hud")]
pub use font8x8;
pub use glam;
#[cfg(feature = "audio")]
pub use vela_audio as audio;
pub use vela_time as time;
#[cfg(feature = "gpu")]
pub use wgpu;
#[cfg(feature = "audio-scene")]
pub mod audio_scene;
#[cfg(feature = "events")]
pub mod events;
#[cfg(feature = "input")]
pub mod input;
#[cfg(feature = "prefab")]
pub mod prefab;
#[cfg(feature = "animation")]
pub use vela_animation as animation;
#[cfg(feature = "fluid")]
pub use vela_fluid as fluid;
#[cfg(feature = "navigation")]
pub use vela_navigation as navigation;
#[cfg(feature = "onnx")]
pub use vela_onnx as onnx;
#[cfg(feature = "transmission")]
pub use vela_optics as optics;
#[cfg(any(feature = "particles", feature = "gpu-particles"))]
pub use vela_particles as particles;
#[cfg(feature = "aetherloom")]
pub use vela_particles::aetherloom;
#[cfg(feature = "sand")]
pub use vela_sand as sand;
#[cfg(feature = "ui")]
pub use vela_ui as ui;
#[cfg(feature = "water")]
pub use vela_water as water;
#[cfg(feature = "collision")]
pub mod collision;
#[cfg(all(target_os = "android", feature = "android-preview"))]
pub use vela_devtools::android_winit as winit;
#[cfg(feature = "collision")]
pub use vela_physics as physics;
#[cfg(feature = "shader")]
pub use vela_shader;
#[cfg(feature = "textures")]
pub use vela_texture as texture;
#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios", target_os = "android"))
))]
pub use winit;
#[cfg(feature = "asset")]
pub mod asset;
#[cfg(feature = "clouds")]
pub mod cloud;
#[cfg(feature = "virtual-geometry")]
pub mod clusters;
#[cfg(feature = "virtual-geometry")]
pub mod dag;
#[cfg(feature = "debug-draw")]
pub mod debug_draw;
#[cfg(feature = "devtools")]
pub mod devtools;
#[cfg(feature = "diagnostics")]
pub mod diagnostics;
pub mod geometry;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "hud")]
pub mod hud;
#[cfg(feature = "ui")]
pub mod hud_kit;
pub mod large_world;
#[cfg(any(feature = "csm", feature = "hdr"))]
pub mod lighting;
pub mod lights;
#[cfg(any(feature = "post", feature = "shader-contracts"))]
pub use vela_post as post;
#[cfg(all(
    feature = "crawler-view",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
pub mod crawlers;
#[cfg(feature = "obj")]
pub mod obj;
#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
pub mod pacing;
#[cfg(all(
    feature = "preview",
    not(any(target_arch = "wasm32", target_os = "ios")),
    any(not(target_os = "android"), feature = "android-preview")
))]
pub mod preview;
pub mod runtime;
pub mod scene;
#[cfg(feature = "shader")]
pub mod shader;
#[cfg(feature = "shader")]
pub mod shader_contracts;
#[cfg(feature = "shader-contracts")]
pub use vela_lighting as lighting_contracts;
pub mod simd;
#[cfg(all(
    feature = "software",
    any(
        feature = "volumetric-fog",
        feature = "mip-blur",
        feature = "sunset-clouds",
        feature = "aerial-perspective"
    )
))]
pub mod simd_volumetric;
#[cfg(feature = "software")]
pub mod software;
pub mod store;
#[cfg(all(feature = "gpu", feature = "virtual-geometry"))]
pub mod streaming;
pub mod surface;
pub mod three;
pub mod view;
pub mod workers;

pub mod prelude {
    #[cfg(feature = "animation-blending")]
    pub use crate::animation::AnimationMixer;
    #[cfg(feature = "morph-targets")]
    pub use crate::animation::MorphTargets;
    #[cfg(feature = "skinning")]
    pub use crate::animation::Skin;
    #[cfg(feature = "animation")]
    pub use crate::animation::{AnimationClip, AnimationTrack, Pose, Skeleton};
    #[cfg(feature = "audio-reverb")]
    pub use crate::audio::reverb::{Reverb, ReverbSettings};
    #[cfg(feature = "audio-spatial")]
    pub use crate::audio::spatial::{Emitter, Listener};
    #[cfg(feature = "audio-voices")]
    pub use crate::audio::{
        AudioBus, AudioCommand, AudioControl, AudioError, AudioHandle, AudioRenderer, Playback,
        TieBreaker, VoiceBudget, VoiceStats,
    };
    #[cfg(feature = "audio")]
    pub use crate::audio::{Clip, Mixer, Voice};
    #[cfg(feature = "audio-occlusion")]
    pub use crate::audio_scene::{Occlusion, OcclusionCacheConfig, OcclusionStats};
    #[cfg(feature = "clouds")]
    pub use crate::cloud::{CloudData, CloudInstance, CloudSphere, Orbital, Sphere, SphereCloud};
    #[cfg(feature = "virtual-geometry")]
    pub use crate::dag::{ClusterDag, DagBuildConfig};
    #[cfg(feature = "events")]
    pub use crate::events::{Events, GameplayEvent, Trigger};
    #[cfg(feature = "input")]
    pub use crate::input::{Actions, Control};
    #[cfg(any(feature = "csm", feature = "hdr"))]
    pub use crate::lighting::{
        FogFalloffCurve, FogSettings, FroxelFogConfig, GodRayConfig, HeightFogLayer, LocalFogShape,
        LocalFogVolume, PhaseModel, WeatherZone, WeatherZoneShape,
    };
    #[cfg(feature = "navigation")]
    pub use crate::navigation::{NavGrid, Pathfinder, Route};
    #[cfg(feature = "transmission")]
    pub use crate::optics::Dielectric;
    #[cfg(feature = "prefab")]
    pub use crate::prefab::Prefab;
    #[cfg(feature = "shader")]
    pub use crate::shader::{CompiledShader, NodeMaterial, ShaderContract, ShaderError, tsl};
    #[cfg(feature = "software")]
    pub use crate::software::Canvas;
    #[cfg(feature = "pbr")]
    pub use crate::texture::{AlphaMode, MaterialTable, PbrMaterial};
    #[cfg(feature = "replay")]
    pub use crate::time::Replay;
    #[cfg(feature = "time")]
    pub use crate::time::TimeScale;
    pub use crate::time::{FixedStep, FramePacing, Interpolation, SimulationTick};
    #[cfg(feature = "ui-kit")]
    pub use crate::ui::kit;
    #[cfg(feature = "ui")]
    pub use crate::ui::{Ui, UiInput, button, column, menu, row, text};
    #[cfg(feature = "clouds")]
    pub use crate::view::CloudBatch;
    #[cfg(feature = "audio-scene")]
    pub use crate::{
        audio::{AudioListener, AudioSource},
        audio_scene::AudioScene,
    };
    pub use crate::{
        geometry::{
            BeveledBoxOptions, Bounds, BoxFace, Color, ColorHex, Geometry, Material, Mesh,
            SurfaceDetail, Vertex, VertexAttributes,
        },
        large_world::WorldPos,
        lights::{DirectionalLight, HemisphereLight, PointLight, RectAreaLight, SpotLight},
        runtime::{App, Hook, Plugin, Resources, Schedule, Stage, Time, World},
        scene::{Object, Scene, SceneError, Transform},
    };
    pub use crate::{
        simd::BoundingSphere,
        three::{Clock, Group, InstancedMesh, Lod, LodGroup, LodGroupEntry, Raycaster},
        view::{Camera, Hit, Light, RenderList, ViewError, frustum_planes},
    };
    pub use glam::{Affine3A, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
}
