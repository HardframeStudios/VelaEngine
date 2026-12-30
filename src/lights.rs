//! Scene lights with the names and meaning of three.js. Add them to objects
//! like any component; `render(scene, camera)` on every backend reads them.
use crate::{scene::Scene, view::Light};
use glam::{Affine3A, Vec3};

/// A directional sun light. Its rays travel from the object's world position
/// toward [`DirectionalLight::target`] (origin by default), matching three.js `DirectionalLight`.
///
/// # Visible-light selection order in `gpu::Renderer`
/// [`crate::gpu::Renderer::render`] selects a single primary sun via
/// [`DirectionalLight::primary_from_scene`] (and [`crate::view::Light::from_scene`]) for both
/// direct shading and its single directional shadow pass:
/// 1. Only **visible** lights (`scene.set_visible(id, true)` and all ancestors visible) are
///    considered; hidden lights are skipped.
/// 2. A visible light with `intensity == 0.0` is **still selected** as primary (subsequent visible
///    lights are ignored, and shadows are skipped because radiance is zero). To switch between
///    multiple directional lights (e.g. interior vs exterior suns), toggle visibility via
///    `scene.set_visible` rather than zeroing intensity.
/// 3. After `scene.update_world()`, the component column sorts small light sets (`< 1024`) by
///    ascending `Object::slot` (spawn order when no earlier objects were removed; note `Scene::remove`
///    recycles freed slots LIFO, so keep alternate lights alive and toggle visibility for deterministic
///    selection).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    pub color: Vec3,
    pub intensity: f32,
    /// World-space point the light shines toward (default `Vec3::ZERO`). It moves along when
    /// [`Scene::rebase_origin`] moves the light.
    pub target: Vec3,
    /// Enable directional shadows in [`crate::gpu::Renderer::render`] (default `false`).
    pub cast_shadow: bool,
    /// Half-extent in meters for `gpu::Renderer::render`'s single shadow map (`0.0` = auto-fit).
    pub shadow_extent: f32,
    /// Sun angular radius in radians for soft shadows in `LightingPipeline`.
    pub source_radius: f32,
}
impl DirectionalLight {
    pub fn new(color: Vec3, intensity: f32) -> Self {
        Self {
            color,
            intensity,
            target: Vec3::ZERO,
            cast_shadow: false,
            shadow_extent: 0.0,
            source_radius: 0.00465,
        }
    }
    pub fn with_target(mut self, target: Vec3) -> Self {
        self.target = target;
        self
    }
    pub fn with_shadows(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
    pub fn with_shadow_extent(mut self, half_extent: f32) -> Self {
        self.shadow_extent = half_extent.max(0.0);
        self
    }
    pub fn with_source_radius(mut self, source_radius: f32) -> Self {
        self.source_radius = source_radius.max(0.0);
        self
    }
    /// First visible [`DirectionalLight`] (in dense component order — ascending `Object::slot`
    /// after `scene.update_world()`) in a clean scene along with its world transform.
    /// Hidden lights are skipped; a visible light with `intensity == 0.0` still wins.
    pub fn primary_from_scene(scene: &Scene) -> Option<(Affine3A, Self)> {
        scene
            .iter::<Self>()
            .find_map(|(id, sun)| Some((*scene.slot_visible_world(id)?, *sun)))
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

/// Omnidirectional local light matching three.js `PointLight(color, intensity, distance, decay)`.
///
/// Extracted by `LightingPipeline`'s Forward+ froxel grid alongside `LocalLight`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    pub color: Vec3,
    pub intensity: f32,
    /// Maximum range in meters (`0.0` = automatic energy-based cutoff for froxel culling).
    pub distance: f32,
    /// Radial decay exponent (`2.0` = physically based inverse-square, default).
    pub decay: f32,
    /// Enable local shadow casting when `local-shadows` is enabled (default `false`).
    pub cast_shadow: bool,
}
impl Default for PointLight {
    fn default() -> Self {
        Self::new(Vec3::ONE, 1.0, 0.0)
    }
}
impl PointLight {
    pub fn new(color: Vec3, intensity: f32, distance: f32) -> Self {
        Self {
            color,
            intensity,
            distance: distance.max(0.0),
            decay: 2.0,
            cast_shadow: false,
        }
    }
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.max(0.0);
        self
    }
    pub fn with_shadows(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
    /// Effective finite culling radius in meters (explicit `distance` or energy-derived when `0`).
    #[inline]
    pub fn effective_radius(&self) -> f32 {
        if self.distance > 0.0 {
            self.distance.max(0.05)
        } else {
            let energy = (self.intensity.max(0.0) * self.color.max_element().max(0.0)).max(0.01);
            if self.decay == 2.0 {
                (energy * 100.0).sqrt().clamp(1.0, 500.0)
            } else if self.decay > 0.0 {
                (energy * 100.0).powf(self.decay.recip()).clamp(1.0, 500.0)
            } else {
                500.0
            }
        }
    }
}

/// Directional cone spotlight matching three.js `SpotLight(color, intensity, distance, angle, penumbra, decay)`.
///
/// Shines along local `-Z` unless [`SpotLight::target`] is set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    pub color: Vec3,
    pub intensity: f32,
    /// Maximum range in meters (`0.0` = automatic energy-based cutoff for froxel culling).
    pub distance: f32,
    /// Outer cone half-angle in radians (clamped to `(0.02, PI / 2 - 0.01)`). Above 1.3 the shadow
    /// takes five more slots of `LocalShadowConfig::budget` where no other lamp needs them.
    pub angle: f32,
    /// Soft cone edge fraction in `[0, 1]` (`0` = sharp edge, `1` = full inner falloff).
    pub penumbra: f32,
    /// Radial decay exponent (`2.0` = physically based inverse-square, default).
    pub decay: f32,
    /// Optional world-space target point; when `None`, shines along the node's local `-Z`. It moves
    /// along when [`Scene::rebase_origin`] moves the light.
    pub target: Option<Vec3>,
    /// Enable local shadow casting when `local-shadows` is enabled (default `false`).
    pub cast_shadow: bool,
    /// Optional 0-based layer in the spotlight cookie 2D texture array (`spot-cookies` feature).
    /// The top of the picture is the local `+Y` of the node, also with a [`SpotLight::target`].
    /// Where the light shines along that axis, the local `+Z` takes its place.
    pub cookie_map: Option<u32>,
}
impl Default for SpotLight {
    fn default() -> Self {
        Self::new(Vec3::ONE, 1.0, 0.0, std::f32::consts::FRAC_PI_3, 0.2)
    }
}
impl SpotLight {
    pub fn new(color: Vec3, intensity: f32, distance: f32, angle: f32, penumbra: f32) -> Self {
        Self {
            color,
            intensity,
            distance: distance.max(0.0),
            angle: angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01),
            penumbra: penumbra.clamp(0.0, 1.0),
            decay: 2.0,
            target: None,
            cast_shadow: false,
            cookie_map: None,
        }
    }
    pub fn with_cookie_map(mut self, layer: u32) -> Self {
        self.cookie_map = Some(layer);
        self
    }
    pub fn with_target(mut self, target: Vec3) -> Self {
        self.target = Some(target);
        self
    }
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.max(0.0);
        self
    }
    pub fn with_shadows(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
    /// Effective finite culling radius in meters (explicit `distance` or energy-derived when `0`).
    #[inline]
    pub fn effective_radius(&self) -> f32 {
        if self.distance > 0.0 {
            self.distance.max(0.05)
        } else {
            let energy = (self.intensity.max(0.0) * self.color.max_element().max(0.0)).max(0.01);
            if self.decay == 2.0 {
                (energy * 100.0).sqrt().clamp(1.0, 500.0)
            } else if self.decay > 0.0 {
                (energy * 100.0).powf(self.decay.recip()).clamp(1.0, 500.0)
            } else {
                500.0
            }
        }
    }
}

/// One-sided rectangular area emitter: emits from local `-Z` across
/// `[-width/2, +width/2]` along local `X` and `[-height/2, +height/2]` along local `Y`.
///
/// `intensity` is total radiant flux (watts / lumens), matching Blender `AREA`
/// power. Surface radiance is `L_e = intensity / (PI * width * height)`, so
/// axial far-field irradiance converges to `intensity / (PI * d^2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectAreaLight {
    pub color: Vec3,
    pub intensity: f32,
    pub width: f32,
    pub height: f32,
    /// Maximum influence range from the emitter (`0.0` = energy-derived cutoff).
    pub distance: f32,
    /// Radial falloff exponent (`2.0` = physically based inverse-square, default).
    pub decay: f32,
    /// Enable local shadow casting when `local-shadows` is enabled (default `false`).
    pub cast_shadow: bool,
}
impl Default for RectAreaLight {
    fn default() -> Self {
        Self::new(Vec3::ONE, 10.0, 1.0, 1.0)
    }
}
impl RectAreaLight {
    pub fn new(color: Vec3, intensity: f32, width: f32, height: f32) -> Self {
        Self {
            color,
            intensity: intensity.max(0.0),
            width: width.max(1e-3),
            height: height.max(1e-3),
            distance: 0.0,
            decay: 2.0,
            cast_shadow: false,
        }
    }
    pub fn with_distance(mut self, distance: f32) -> Self {
        self.distance = distance.max(0.0);
        self
    }
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.max(0.0);
        self
    }
    pub fn with_shadows(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }
    /// Surface radiance `L_e = color * intensity / (PI * width * height)`.
    #[inline]
    pub fn radiance(&self) -> Vec3 {
        let area = (self.width.max(1e-3) * self.height.max(1e-3)).max(1e-6);
        self.color * (self.intensity.max(0.0) / (std::f32::consts::PI * area))
    }
    /// Effective bounding sphere radius around the emitter center in unscaled local units.
    ///
    /// Note: under the `area-lights` feature, `decay` controls only the auto-derived range
    /// cutoff when `distance == 0.0` (and the non-`area-lights` spotlight fallback); analytic
    /// solid-angle integration always exhibits physical inverse-square far-field falloff.
    #[inline]
    pub fn effective_radius(&self) -> f32 {
        self.effective_radius_scaled(1.0, 1.0)
    }
    /// Effective bounding sphere radius around the emitter center under node world scale `(scale_x, scale_y)`.
    #[inline]
    pub fn effective_radius_scaled(&self, scale_x: f32, scale_y: f32) -> f32 {
        let w = self.width.max(1e-3) * scale_x.max(1e-4);
        let h = self.height.max(1e-3) * scale_y.max(1e-4);
        let half_diag = 0.5 * (w * w + h * h).sqrt();
        if self.distance > 0.0 {
            (self.distance + half_diag).max(half_diag + 0.05)
        } else {
            let axial = (self.intensity.max(0.0) / std::f32::consts::PI
                * self.color.max_element().max(0.0))
            .max(0.01);
            let range = if self.decay == 2.0 {
                (axial * 100.0).sqrt().clamp(1.0, 500.0)
            } else if self.decay > 0.0 {
                (axial * 100.0).powf(self.decay.recip()).clamp(1.0, 500.0)
            } else {
                500.0
            };
            (range + half_diag).min(500.0 + half_diag)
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
    /// Primary visible [`DirectionalLight`] (aimed toward [`DirectionalLight::target`])
    /// and the sum of all visible [`HemisphereLight`]s in a clean scene.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut light = Self::BLACK;
        if let Some((world, sun)) = DirectionalLight::primary_from_scene(scene) {
            light.direction = (Vec3::from(world.translation) - sun.target).normalize_or(Vec3::Y);
            light.radiance = sun.color * sun.intensity;
        }
        for (id, sky) in scene.iter::<HemisphereLight>() {
            if scene.slot_visible_world(id).is_some() {
                light.sky += sky.sky_color * sky.intensity;
                light.ground += sky.ground_color * sky.intensity;
            }
        }
        light
    }
}
