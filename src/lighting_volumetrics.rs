//! Scene extraction for [`LocalFogVolume`] and [`WeatherZone`] components with preallocated
//! scratch buffers and SIMD 3-stage `Z -> Y -> X-span` tile culling.

use crate::scene::Scene;
use glam::{Affine3A, Vec3};
#[cfg(feature = "gpu")]
use vela_lighting::volumetric_layouts::GpuFogVolume;
use vela_lighting::{
    CameraSliceInput, FogSettings, LightingSettings, LocalFogVolume, STAGE_FROXEL_FOG,
    STAGE_LOCAL_FOG, STAGE_VOLUMETRICS, WeatherZone,
    simd_fog_cull::{ExtractedFogVolume, FogVolumeTileCuller, MAX_LOCAL_FOG_VOLUMES},
};

/// Reusable per-frame scratch state extracting `WeatherZone`s and `LocalFogVolume`s from a [`Scene`].
pub struct VolumetricExtractState {
    pub clear_color: Vec3,
    pub effective_fog: FogSettings,
    pub effective_god_ray_intensity: f32,
    pub weather_zones: Vec<(Affine3A, WeatherZone)>,
    pub volumes: Vec<ExtractedFogVolume>,
    pub culler: FogVolumeTileCuller,
    #[cfg(feature = "gpu")]
    pub gpu_volumes: Vec<GpuFogVolume>,
    pub visible_volumes: u32,
    /// Volumes in view beyond [`MAX_LOCAL_FOG_VOLUMES`], left out of the picture.
    pub lost_volumes: u32,
    pub active_froxels: u32,
}

/// Empty and allocation-free: `render` swaps it in while the real state is borrowed.
impl Default for VolumetricExtractState {
    fn default() -> Self {
        Self {
            clear_color: Vec3::ZERO,
            effective_fog: FogSettings::default(),
            effective_god_ray_intensity: 0.0,
            weather_zones: Vec::new(),
            volumes: Vec::new(),
            culler: FogVolumeTileCuller::default(),
            #[cfg(feature = "gpu")]
            gpu_volumes: Vec::new(),
            visible_volumes: 0,
            lost_volumes: 0,
            active_froxels: 0,
        }
    }
}

impl VolumetricExtractState {
    pub fn new() -> Self {
        Self {
            clear_color: Vec3::ZERO,
            effective_fog: FogSettings::default(),
            effective_god_ray_intensity: 0.0,
            weather_zones: Vec::with_capacity(16),
            volumes: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            culler: FogVolumeTileCuller::new(),
            #[cfg(feature = "gpu")]
            gpu_volumes: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            visible_volumes: 0,
            lost_volumes: 0,
            active_froxels: 0,
        }
    }

    /// Extract visible weather modifiers and Local Fog Volumes from `scene` and run SIMD tile culling.
    pub fn extract(
        &mut self,
        scene: &Scene,
        cam: &CameraSliceInput,
        settings: &LightingSettings,
        width: u32,
        height: u32,
    ) {
        self.clear_color = scene.background;
        self.effective_fog = settings.fog;
        self.effective_god_ray_intensity = settings.god_rays.intensity;
        self.visible_volumes = 0;
        self.lost_volumes = 0;
        self.active_froxels = 0;
        self.volumes.clear();
        #[cfg(feature = "gpu")]
        self.gpu_volumes.clear();

        let active_vol =
            settings.stages & LightingSettings::compiled_stage_mask() & STAGE_VOLUMETRICS;
        if active_vol == 0 {
            return;
        }

        // 1. Blend iX-Ray-style spatial WeatherZones around camera position.
        self.weather_zones.clear();
        if let Some(zones) = scene.components.get::<WeatherZone>() {
            self.weather_zones.reserve(zones.ids.len());
            for (&id, &zone) in zones.ids.iter().zip(&zones.values) {
                if let Some(&world) = scene.slot_visible_world(id) {
                    self.weather_zones.push((world, zone));
                }
            }
        }
        if !self.weather_zones.is_empty() {
            let (fog, god) = WeatherZone::blend_zones(
                cam.eye,
                &settings.fog,
                settings.god_rays.intensity,
                &self.weather_zones,
            );
            self.effective_fog = fog;
            self.effective_god_ray_intensity = god;
        }
        // The heights of the fog are altitudes of the world, not of the moving origin.
        for layer in &mut self.effective_fog.layers {
            layer.height = (f64::from(layer.height) - scene.origin[1]) as f32;
        }

        // 2. Extract LocalFogVolumes, sort back-to-front via 64-bit key, and run SIMD tile culler.
        if (active_vol & STAGE_LOCAL_FOG) != 0
            && let Some(vols) = scene.components.get::<LocalFogVolume>()
        {
            self.volumes.reserve(vols.ids.len());
            for (&id, &vol) in vols.ids.iter().zip(&vols.values) {
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let idx = self.volumes.len().min(u16::MAX as usize) as u16;
                self.volumes
                    .push(ExtractedFogVolume::from_transform(vol, world, cam.eye, idx));
            }
            if self.volumes.len() > MAX_LOCAL_FOG_VOLUMES {
                // Only volumes that can reach the view may displace a visible one.
                self.culler
                    .prepare_frustum(cam.projection, width, height, 5);
                self.volumes.retain(|v| self.culler.in_view(cam, v));
            }
            if !self.volumes.is_empty() {
                self.volumes.sort_unstable_by_key(|v| v.sort_key);
                let lost = self.volumes.len().saturating_sub(MAX_LOCAL_FOG_VOLUMES);
                self.volumes.drain(..lost);
                self.lost_volumes = lost as u32;
                self.culler
                    .cull_tiles_simd(cam, width, height, 5, &self.volumes);
                #[cfg(feature = "gpu")]
                for ext in &self.volumes {
                    self.gpu_volumes.push(GpuFogVolume::from_extracted(ext));
                }
                self.visible_volumes = self.volumes.len() as u32;
            } else {
                self.culler
                    .prepare_frustum(cam.projection, width, height, 5);
                self.culler.pack_with_2d_dedup();
            }
        }

        if (active_vol & STAGE_FROXEL_FOG) != 0 {
            let dims = settings.froxel_fog.grid_dims(width, height);
            self.active_froxels = dims[0] * dims[1] * dims[2];
        }
    }

    /// Return `settings` overlaid with blended spatial `WeatherZone` overrides, the numbers of
    /// the fog within [`vela_lighting::fog_bounds`].
    #[inline]
    pub fn effective_settings(&self, mut base: LightingSettings) -> LightingSettings {
        base.fog = self.effective_fog.bounded();
        base.god_rays.intensity = self.effective_god_ray_intensity;
        base.god_rays = base.god_rays.bounded();
        base.froxel_fog = base.froxel_fog.bounded();
        base
    }
}
