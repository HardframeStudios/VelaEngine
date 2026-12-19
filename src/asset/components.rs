//! V4 scene components. Records reference root nodes with world-space transforms.
use super::{AssetError, Node};
use crate::{
    lights::{DirectionalLight, HemisphereLight, PointLight, SpotLight},
    scene::{Object, Scene, SceneError},
    view::Camera,
};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

pub const SCENE_VERSION: u32 = 4;
pub const SUN: u32 = 1;
pub const POINT: u32 = 2;
pub const SPOT: u32 = 3;
pub const AREA: u32 = 4;
pub const CAMERA: u32 = 5;
pub const WORLD: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Component {
    pub node: u32,
    pub kind: u32,
    pub color: [f32; 3],
    /// Radiant power (W), sun irradiance, background strength or vertical FOV (degrees).
    pub value: f32,
    /// Sun radius, spot half-angle/penumbra, area width/height or near/far.
    pub params: [f32; 2],
    /// Render aspect ratio for perspective cameras; zero otherwise.
    pub aspect: f32,
}
impl Component {
    pub fn validate(&self, node: &Node) -> Result<(), AssetError> {
        let [a, b] = self.params;
        let valid = match self.kind {
            CAMERA => self.aspect > 0. && self.value > 0. && self.value < 180. && a > 0. && b > a,
            SUN => a >= 0.,
            POINT | WORLD => true,
            SPOT => a > 0. && a <= FRAC_PI_2 && (0. ..=1.).contains(&b),
            AREA => a > 0. && b > 0.,
            _ => false,
        };
        if !valid
            || node.parent != 0
            || node.geometry != 0
            || !self
                .color
                .into_iter()
                .chain([self.value, a, b, self.aspect])
                .all(|x| x.is_finite() && x >= 0.)
        {
            return Err(AssetError::Node);
        }
        Ok(())
    }
    pub fn attach(&self, scene: &mut Scene, id: Object, node: &Node) -> Result<(), SceneError> {
        let color = Vec3::from(self.color);
        let [a, b] = self.params;
        match self.kind {
            CAMERA => {
                scene.insert(id, Camera::perspective(self.value, a, b))?;
            }
            SUN => {
                let target =
                    Vec3::from(node.translation) + Quat::from_array(node.rotation) * Vec3::NEG_Z;
                scene.insert(
                    id,
                    DirectionalLight::new(color, self.value)
                        .with_target(target)
                        .with_source_radius(a)
                        .with_shadows(true),
                )?;
            }
            POINT => {
                scene.insert(id, PointLight::new(color, self.value / (4. * PI), 0.))?;
            }
            SPOT => {
                scene.insert(id, SpotLight::new(color, self.value / (4. * PI), 0., a, b))?;
            }
            // Approximate a one-sided Lambertian emitter with a wide cone.
            // Keep its dimensions and flux available for area-aware renderers.
            AREA => {
                scene.insert(id, *self)?;
                scene.insert(
                    id,
                    SpotLight::new(color, self.value / PI, 0., FRAC_PI_2, 1.),
                )?;
            }
            WORLD => {
                scene.insert(id, HemisphereLight::new(color, color, self.value))?;
            }
            _ => {}
        }
        Ok(())
    }
}
