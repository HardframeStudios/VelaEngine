//! Scene lights with the names and meaning of three.js. Add them to objects
//! like any component; `render(scene, camera)` on every backend reads them.
use crate::{scene::Scene, view::Light};
use glam::Vec3;

/// A sun. Its rays travel from the object's world position toward the origin,
/// like a three.js `DirectionalLight` with the default target. Linear RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    pub color: Vec3,
    pub intensity: f32,
}
impl DirectionalLight {
    pub fn new(color: Vec3, intensity: f32) -> Self {
        Self { color, intensity }
    }
}
/// Ambient light that fades from `sky_color` on surfaces facing up to
/// `ground_color` on surfaces facing down, like three.js `HemisphereLight`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemisphereLight {
    pub sky_color: Vec3,
    pub ground_color: Vec3,
    pub intensity: f32,
}
impl HemisphereLight {
    pub fn new(sky_color: Vec3, ground_color: Vec3, intensity: f32) -> Self {
        Self {
            sky_color,
            ground_color,
            intensity,
        }
    }
}
impl Light {
    /// No light at all: what a scene without light objects renders with.
    pub const BLACK: Self = Self {
        direction: Vec3::Y,
        radiance: Vec3::ZERO,
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
    };
    /// The first visible [`DirectionalLight`] and [`HemisphereLight`] of a clean
    /// scene (see [`Scene::update_world`]). A light at the origin shines straight down.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut light = Self::BLACK;
        if let Some((world, sun)) = scene
            .iter::<DirectionalLight>()
            .find_map(|(id, sun)| Some((scene.slot_visible_world(id)?, sun)))
        {
            light.direction = Vec3::from(world.translation).normalize_or(Vec3::Y);
            light.radiance = sun.color * sun.intensity;
        }
        if let Some(sky) = scene
            .iter::<HemisphereLight>()
            .find_map(|(id, sky)| scene.slot_visible_world(id).map(|_| sky))
        {
            light.sky = sky.sky_color * sky.intensity;
            light.ground = sky.ground_color * sky.intensity;
        }
        light
    }
}
