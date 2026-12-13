//! Stage 5 — Early-out screen-space depth-window contact shadows.

#[derive(Clone, Copy, Debug)]
pub struct ContactShadowConfig {
    pub enabled: bool,
    /// Ray march length: fraction of view depth if `!world_space_length`, or meters if `true`.
    pub ray_length: f32,
    pub world_space_length: bool,
    pub num_steps: u32,
    /// Reverse-Z depth window tolerance scale along each step.
    pub compare_tolerance_scale: f32,
    /// Occlusion strength when a ray hits a surface marked as a contact shadow caster.
    pub casting_intensity: f32,
    /// Occlusion strength when a ray hits a non-casting surface.
    pub non_casting_intensity: f32,
}

impl Default for ContactShadowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ray_length: 0.075,
            world_space_length: false,
            num_steps: 8,
            compare_tolerance_scale: 2.0,
            casting_intensity: 1.0,
            non_casting_intensity: 0.3,
        }
    }
}
