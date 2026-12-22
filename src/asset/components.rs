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

/// Low 16 bits of [`Component::kind`] hold the component kind (`1..=7`);
/// upper 16 bits carry additive backward-compatible flags.
pub const KIND_MASK: u32 = 0xFFFF;
/// Opt-in shadow casting flag for `POINT`, `SPOT`, and `AREA` lights.
pub const FLAG_CAST_SHADOW: u32 = 1 << 16;
/// Active/spawn camera marker flag for `CAMERA` components.
pub const FLAG_ACTIVE: u32 = 1 << 17;
/// Explicit shadow-disable flag for `SUN` (which casts shadows by default when unset).
pub const FLAG_NO_SHADOW: u32 = 1 << 18;
pub const KNOWN_FLAGS: u32 = FLAG_CAST_SHADOW | FLAG_ACTIVE | FLAG_NO_SHADOW;

/// Marker component inserted on the active/spawn camera object when a V4 `CAMERA`
/// component carries [`FLAG_ACTIVE`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActiveCamera;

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

/// Packed component kind code (low 16 bits) + V4 flags (upper 16 bits).
///
/// Wrapped as a transparent newtype so `c.kind == CAMERA` fails to compile instead of silently
/// returning `false` when V4 flags such as [`FLAG_ACTIVE`] or [`FLAG_CAST_SHADOW`] are set.
/// Use [`Component::kind_code`] and [`Component::flags`] to inspect components.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq, Eq, Hash)]
pub struct ComponentKind(pub u32);

impl ComponentKind {
    /// Construct from a low-16-bit kind code (e.g. [`CAMERA`], [`POINT`]) with zero flags.
    #[inline]
    pub const fn from_code(code: u32) -> Self {
        Self(code & KIND_MASK)
    }

    /// Construct from a kind code and upper-16-bit flag mask.
    #[inline]
    pub const fn new(code: u32, flags: u32) -> Self {
        Self((code & KIND_MASK) | (flags & !KIND_MASK))
    }

    /// Low-16-bit component kind code.
    #[inline]
    pub const fn kind_code(self) -> u32 {
        self.0 & KIND_MASK
    }

    /// Upper-16-bit flag mask.
    #[inline]
    pub const fn flags(self) -> u32 {
        self.0 & !KIND_MASK
    }

    /// Raw packed `u32` representation (matching on-disk `.vela` V4 layout).
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Component {
    pub node: u32,
    pub kind: ComponentKind,
    pub color: [f32; 3],
    /// Radiant power (W), sun irradiance, background strength or vertical FOV (degrees).
    pub value: f32,
    /// Sun radius, spot half-angle/penumbra, area width/height or near/far.
    pub params: [f32; 2],
    /// Render aspect ratio for perspective cameras; zero otherwise.
    pub aspect: f32,
}
const _: () = assert!(size_of::<Component>() == 36);

impl Component {
    /// Component kind code stripped of upper-16-bit flags.
    #[inline]
    pub const fn kind_code(&self) -> u32 {
        self.kind.kind_code()
    }

    /// Upper-16-bit flag mask stored inside [`Self::kind`].
    #[inline]
    pub const fn flags(&self) -> u32 {
        self.kind.flags()
    }

    /// Whether this light component casts shadows (`SUN` defaults to true unless
    /// [`FLAG_NO_SHADOW`] is set; `POINT`/`SPOT`/`AREA` require [`FLAG_CAST_SHADOW`]).
    #[inline]
    pub const fn cast_shadow(&self) -> bool {
        match self.kind_code() {
            SUN => (self.kind.0 & FLAG_NO_SHADOW) == 0,
            POINT | SPOT | AREA => (self.kind.0 & FLAG_CAST_SHADOW) != 0,
            _ => false,
        }
    }

    /// Whether this `CAMERA` component is marked as the active/spawn camera.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.kind_code() == CAMERA && (self.kind.0 & FLAG_ACTIVE) != 0
    }

    /// Return a copy with shadow-casting flag set or cleared.
    #[inline]
    pub const fn with_cast_shadow(mut self, enabled: bool) -> Self {
        match self.kind_code() {
            SUN => {
                if enabled {
                    self.kind.0 &= !FLAG_NO_SHADOW;
                } else {
                    self.kind.0 |= FLAG_NO_SHADOW;
                }
            }
            POINT | SPOT | AREA => {
                if enabled {
                    self.kind.0 |= FLAG_CAST_SHADOW;
                } else {
                    self.kind.0 &= !FLAG_CAST_SHADOW;
                }
            }
            _ => {}
        }
        self
    }

    /// Return a copy with [`FLAG_ACTIVE`] set or cleared (for `CAMERA` components).
    #[inline]
    pub const fn with_active(mut self, active: bool) -> Self {
        if self.kind_code() == CAMERA {
            if active {
                self.kind.0 |= FLAG_ACTIVE;
            } else {
                self.kind.0 &= !FLAG_ACTIVE;
            }
        }
        self
    }

    pub fn color_management(&self) -> Option<ColorManagement> {
        if self.kind_code() != VIEW_COLOR || self.flags() != 0 {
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
        if (self.flags() & !KNOWN_FLAGS) != 0 {
            return Err(AssetError::Node);
        }
        if self.kind_code() == VIEW_COLOR {
            return self.color_management().map(|_| ()).ok_or(AssetError::Node);
        }
        let [a, b] = self.params;
        let valid = match self.kind_code() {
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
        match self.kind_code() {
            CAMERA => {
                scene.insert(id, Camera::perspective(self.value, a, b))?;
                if self.is_active() {
                    scene.insert(id, ActiveCamera)?;
                }
            }
            SUN => {
                let target =
                    Vec3::from(node.translation) + Quat::from_array(node.rotation) * Vec3::NEG_Z;
                scene.insert(
                    id,
                    DirectionalLight::new(color, self.value)
                        .with_target(target)
                        .with_source_radius(a)
                        .with_shadows(self.cast_shadow()),
                )?;
            }
            POINT => {
                scene.insert(
                    id,
                    PointLight::new(color, self.value / (4. * PI), self.aspect)
                        .with_shadows(self.cast_shadow()),
                )?;
            }
            SPOT => {
                scene.insert(
                    id,
                    SpotLight::new(color, self.value / (4. * PI), self.aspect, a, b)
                        .with_shadows(self.cast_shadow()),
                )?;
            }
            AREA => {
                scene.insert(id, *self)?;
                let mut rect =
                    RectAreaLight::new(color, self.value, a, b).with_shadows(self.cast_shadow());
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
