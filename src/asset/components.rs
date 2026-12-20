//! V4 scene components. Records reference root nodes with world-space transforms.
use super::{AssetError, Node};
use crate::{
    lights::{DirectionalLight, HemisphereLight, PointLight, RectAreaLight, SpotLight},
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
pub const VIEW_COLOR: u32 = 7;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ViewTransform {
    #[default]
    Standard = 0,
    Agx = 1,
    Filmic = 2,
    KhronosPbrNeutral = 3,
    Raw = 4,
    Other = 5,
}
impl ViewTransform {
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::Standard),
            1 => Some(Self::Agx),
            2 => Some(Self::Filmic),
            3 => Some(Self::KhronosPbrNeutral),
            4 => Some(Self::Raw),
            5 => Some(Self::Other),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ViewLook {
    #[default]
    None = 0,
    Punchy = 1,
    VeryLowContrast = 2,
    LowContrast = 3,
    MediumLowContrast = 4,
    BaseContrast = 5,
    MediumHighContrast = 6,
    HighContrast = 7,
    VeryHighContrast = 8,
    Other = 9,
}
impl ViewLook {
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Punchy),
            2 => Some(Self::VeryLowContrast),
            3 => Some(Self::LowContrast),
            4 => Some(Self::MediumLowContrast),
            5 => Some(Self::BaseContrast),
            6 => Some(Self::MediumHighContrast),
            7 => Some(Self::HighContrast),
            8 => Some(Self::VeryHighContrast),
            9 => Some(Self::Other),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorManagement {
    pub view_transform: ViewTransform,
    pub look: ViewLook,
    pub exposure: f32,
    pub gamma: f32,
}

#[cfg(feature = "post")]
impl ColorManagement {
    /// Apply exported color management to [`crate::post::PostSettings`].
    pub fn apply(self, settings: &mut crate::post::PostSettings) {
        use crate::post::AgxLook;
        settings.exposure.compensation_ev = self.exposure;
        settings.color.gamma = self.gamma.clamp(0.1, 10.);
        match self.view_transform {
            ViewTransform::Agx => {
                settings.color.filmic = false;
                settings.color.pbr_neutral = false;
                settings.color.agx = Some(match self.look {
                    ViewLook::Punchy => AgxLook::Punchy,
                    ViewLook::VeryLowContrast => AgxLook::VeryLowContrast,
                    ViewLook::LowContrast => AgxLook::LowContrast,
                    ViewLook::MediumLowContrast => AgxLook::MediumLowContrast,
                    ViewLook::MediumHighContrast => AgxLook::MediumHighContrast,
                    ViewLook::HighContrast => AgxLook::HighContrast,
                    ViewLook::VeryHighContrast => AgxLook::VeryHighContrast,
                    ViewLook::None | ViewLook::BaseContrast | ViewLook::Other => AgxLook::Base,
                });
            }
            ViewTransform::KhronosPbrNeutral => {
                settings.color.agx = None;
                settings.color.filmic = false;
                settings.color.pbr_neutral = true;
            }
            ViewTransform::Filmic => {
                settings.color.agx = None;
                settings.color.pbr_neutral = false;
                settings.color.filmic = true;
            }
            ViewTransform::Standard | ViewTransform::Raw | ViewTransform::Other => {
                settings.color.agx = None;
                settings.color.pbr_neutral = false;
                settings.color.filmic = false;
            }
        }
    }
}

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
    pub fn color_management(&self) -> Option<ColorManagement> {
        if self.kind != VIEW_COLOR {
            return None;
        }
        let [vt, lk, pad] = self.color;
        if pad != 0. || !vt.is_finite() || !lk.is_finite() || vt < 0. || lk < 0. {
            return None;
        }
        if vt.fract() != 0. || lk.fract() != 0. {
            return None;
        }
        let view_transform = ViewTransform::from_code(vt as u32)?;
        let look = ViewLook::from_code(lk as u32)?;
        let gamma = self.params[0];
        if !self.value.is_finite()
            || !gamma.is_finite()
            || gamma <= 0.
            || self.params[1] != 0.
            || self.aspect != 0.
        {
            return None;
        }
        Some(ColorManagement {
            view_transform,
            look,
            exposure: self.value,
            gamma,
        })
    }

    pub fn validate(&self, node: &Node) -> Result<(), AssetError> {
        if node.parent != 0 || node.geometry != 0 {
            return Err(AssetError::Node);
        }
        if self.kind == VIEW_COLOR {
            return self.color_management().map(|_| ()).ok_or(AssetError::Node);
        }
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
                scene.insert(
                    id,
                    PointLight::new(color, self.value / (4. * PI), self.aspect),
                )?;
            }
            SPOT => {
                scene.insert(
                    id,
                    SpotLight::new(color, self.value / (4. * PI), self.aspect, a, b),
                )?;
            }
            AREA => {
                scene.insert(id, *self)?;
                let mut rect = RectAreaLight::new(color, self.value, a, b);
                if self.aspect > 0. {
                    rect.distance = self.aspect;
                }
                scene.insert(id, rect)?;
            }
            WORLD => {
                scene.insert(id, HemisphereLight::new(color, color, self.value))?;
            }
            VIEW_COLOR => {
                if let Some(cm) = self.color_management() {
                    scene.insert(id, cm)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}
