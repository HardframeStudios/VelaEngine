//! Pure-data lighting shader feature flags (zero `wgpu` dependency).

/// Feature flags controlling conditional `#ifdef` fields inside `LitFrame` and Group 0 bindings.
/// Match these with the enabled `vela-lighting` Cargo features when compiling build-time GLSL effects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LitGroup0Flags {
    pub ssr: bool,
    pub aerial_perspective: bool,
    pub sunset_clouds: bool,
    pub mip_blur: bool,
    pub ibl: bool,
    pub materials: bool,
    pub parallax: bool,
    pub buckets: bool,
    pub buckets_4: bool,
    pub textured_geometry: bool,
    pub hdr_transparency: bool,
    pub transmission: bool,
    pub transmission_shadows: bool,
    pub area_lights: bool,
    pub local_shadows: bool,
    pub spot_cookies: bool,
    pub csm: bool,
    pub clustered_lights: bool,
    pub height_fog: bool,
    pub volumetric_fog: bool,
    pub external_froxels: bool,
}

impl LitGroup0Flags {
    /// Flags matching the Cargo features currently compiled into this `vela-lighting` crate.
    pub const fn compiled() -> Self {
        Self {
            ssr: cfg!(feature = "ssr"),
            aerial_perspective: cfg!(feature = "aerial-perspective"),
            sunset_clouds: cfg!(feature = "sunset-clouds"),
            mip_blur: cfg!(feature = "mip-blur"),
            ibl: cfg!(feature = "ibl"),
            materials: cfg!(feature = "materials"),
            parallax: cfg!(feature = "parallax"),
            buckets: cfg!(feature = "buckets"),
            buckets_4: cfg!(feature = "buckets-4"),
            textured_geometry: cfg!(feature = "textured-geometry"),
            hdr_transparency: cfg!(feature = "hdr-transparency"),
            transmission: cfg!(feature = "transmission"),
            transmission_shadows: cfg!(feature = "transmission-shadows"),
            area_lights: cfg!(feature = "area-lights"),
            local_shadows: cfg!(feature = "local-shadows"),
            spot_cookies: cfg!(feature = "spot-cookies"),
            csm: cfg!(feature = "csm"),
            clustered_lights: cfg!(feature = "clustered-lights"),
            height_fog: cfg!(feature = "height-fog"),
            volumetric_fog: cfg!(feature = "volumetric-fog"),
            external_froxels: cfg!(feature = "external-froxels"),
        }
    }

    /// External volumes carry a camera-relative reprojection matrix in `FogUniform`.
    pub const fn fog_uniform_size(self) -> u64 {
        256 + 64 * self.external_froxels as u64
    }

    /// Preprocessor define pairs suitable for `PreprocessedGlsl::define_enabled`.
    pub const fn defines(self) -> [(bool, &'static str); 21] {
        [
            (self.ssr, "VELA_SSR"),
            (self.aerial_perspective, "VELA_AERIAL"),
            (self.sunset_clouds, "VELA_SUNSET_CLOUDS"),
            (self.mip_blur, "VELA_MIP_BLUR"),
            (self.ibl, "VELA_IBL"),
            (self.materials, "VELA_MATERIALS"),
            (self.parallax, "VELA_PARALLAX"),
            (self.buckets, "VELA_BUCKETS"),
            (self.buckets_4, "VELA_BUCKETS_4"),
            (self.textured_geometry, "VELA_DAG_UVS"),
            (self.hdr_transparency, "VELA_BLEND"),
            (self.hdr_transparency || self.transmission, "VELA_LATE_HDR"),
            (self.transmission_shadows, "VELA_COLORED_SHADOWS"),
            (self.area_lights, "VELA_AREA_LIGHTS"),
            (self.local_shadows, "VELA_LOCAL_SHADOWS"),
            (self.spot_cookies, "VELA_SPOT_COOKIES"),
            // Without them the lit shaders leave out code that no stage can reach.
            (self.csm, "VELA_CSM"),
            (self.clustered_lights, "VELA_CLUSTERED_LIGHTS"),
            (self.height_fog, "VELA_FOG"),
            (self.volumetric_fog, "VELA_VOLUMES"),
            (self.external_froxels, "VELA_EXTERNAL_FROXELS"),
        ]
    }
}
