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
    pub baked_light: bool,
    pub baked_light_packed: bool,
    pub baked_light_resolve: bool,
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
            baked_light: cfg!(feature = "baked-light"),
            baked_light_packed: cfg!(feature = "baked-light-packed"),
            baked_light_resolve: cfg!(feature = "baked-light-resolve"),
        }
    }

    /// Preprocessor define pairs suitable for `PreprocessedGlsl::define_enabled`.
    pub const fn defines(self) -> [(bool, &'static str); 19] {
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
            (self.baked_light, "VELA_BAKED"),
            (self.baked_light_packed, "VELA_BAKED_PACKED"),
            (self.baked_light_resolve, "VELA_BAKED_RESOLVE"),
        ]
    }
}
