//! Stage 4 — Cosine-domain horizon-search GTAO and analytical world Bent Normals.

#[derive(Clone, Copy, Debug)]
pub struct GtaoConfig {
    pub enabled: bool,
    pub bent_normals: bool,
    /// `1` = full resolution, `2` = half-res horizon search with full-depth bilateral filter.
    pub downsample_factor: u32,
    /// Number of symmetric horizon search slices per pixel.
    pub slice_count: u32,
    /// Number of quadratically spaced samples per half-slice.
    pub steps_per_slice: u32,
    /// Maximum horizon search radius as a fraction of viewport width.
    pub max_screen_fraction: f32,
    /// Relative foreground depth rejection thickness as a fraction of view depth.
    pub thickness_fraction: f32,
    /// Exponent controlling smooth falloff of thin foreground occluders.
    pub reject_power: f32,
    /// Run 3x3 depth- and normal-aware bilateral filter over raw AO/bent normals.
    pub spatial_filter: bool,
}

impl Default for GtaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bent_normals: true,
            downsample_factor: 2,
            slice_count: 3,
            steps_per_slice: 4,
            max_screen_fraction: 0.085,
            thickness_fraction: 0.25,
            reject_power: 2.0,
            spatial_filter: true,
        }
    }
}

impl GtaoConfig {
    /// Compute the target GTAO buffer resolution `(width, height)` for a viewport.
    #[inline]
    pub fn target_extent(&self, width: u32, height: u32) -> (u32, u32) {
        let div = self.downsample_factor.clamp(1, 2);
        (width.div_ceil(div).max(1), height.div_ceil(div).max(1))
    }
}
