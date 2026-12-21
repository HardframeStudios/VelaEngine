//! Linear scene capture and sky radiance for the software volumetric resolve.
use super::SoftwareVolumetricScratch;
use crate::{
    lighting::{LightingSettings, SunLight, camera_slice_from_view},
    scene::Scene,
    software::{Canvas, ShadowMap, orient_normal},
    view::{Light, RenderList},
};
use glam::Vec3;

impl SoftwareVolumetricScratch {
    /// Use the same scene extraction, visible-light list, LFV limit and weather blending as the GPU.
    pub fn prepare(
        &mut self,
        scene: &Scene,
        list: &RenderList,
        settings: &LightingSettings,
        width: u32,
        height: u32,
    ) {
        self.extractor.volumetrics.extract(
            scene,
            &camera_slice_from_view(list),
            settings,
            width,
            height,
        );
        #[cfg(feature = "clustered-lights")]
        {
            self.extractor
                .extract_local_lights(scene, list, settings, width, height);
            self.lights.clear();
            self.lights.reserve(self.extractor.local_lights.len());
            for gpu in &self.extractor.local_lights {
                let [x, y, z, radius] = gpu.world_pos_radius;
                let [r, g, b, falloff_exponent] = gpu.color_falloff;
                let [dx, dy, dz, spot_cos_outer] = gpu.spot_dir_cos;
                let (color, decay, cos_outer, inv_diff) = if spot_cos_outer < -2.5 {
                    let area = 4.0 * gpu.attenuation[0].max(1e-3) * gpu.attenuation[2].max(1e-3);
                    (Vec3::new(r, g, b) * area, 2.0, 0.0, 1.0)
                } else {
                    (
                        Vec3::new(r, g, b),
                        gpu.attenuation[0],
                        spot_cos_outer,
                        gpu.attenuation[3],
                    )
                };
                let light = crate::lighting::LocalLight {
                    color,
                    radius,
                    falloff_exponent,
                    decay,
                    spot_direction: None,
                    spot_cos_outer: cos_outer,
                    spot_inv_cos_diff: inv_diff,
                    cast_shadow: false,
                    cookie_map: None,
                };
                self.lights
                    .push((Vec3::new(x, y, z), Vec3::new(dx, dy, dz), light));
            }
        }
    }

    /// Keep scene radiance unbounded until all of the media have been composited.
    pub fn render_hdr(
        &mut self,
        canvas: &mut Canvas,
        list: &RenderList,
        mut light: Light,
        clear: Vec3,
        shadow: Option<&ShadowMap>,
    ) {
        light.direction = light.direction.normalize_or(Vec3::Y);
        #[cfg(feature = "hdr")]
        let sun = crate::lighting::sun_from_light(light, 1.0);
        self.hdr.clear();
        self.hdr.resize(canvas.depth.values.len(), clear);
        canvas
            .depth
            .draw_with_geo(list, |i, instance, p, n, raw_ng| {
                let v = list
                    .parallel()
                    .unwrap_or_else(|| (list.eye() - p).normalize_or_zero());
                let n = orient_normal(n, raw_ng, v);
                let vis = shadow.map_or(1.0, |s| s.visibility_oriented(p, n, light.direction));
                #[cfg(feature = "hdr")]
                {
                    use crate::lighting::software::{SurfacePoint, shade_surface_split};
                    let [r, g, b, metallic] = instance.color_metallic;
                    let [er, eg, eb, roughness] = instance.emission_roughness;
                    let surface = SurfacePoint {
                        position: p,
                        normal: n,
                        view_dir: v,
                        base_color: Vec3::new(r, g, b),
                        metallic: metallic.max(0.0),
                        roughness: roughness.abs(),
                        emission: Vec3::new(er, eg, eb),
                    };
                    let split = shade_surface_split(
                        &surface,
                        &sun,
                        n,
                        #[cfg(feature = "clustered-lights")]
                        &self.lights,
                    );
                    self.hdr[i] = split.compose(vis, Vec3::ONE, 1.0);
                }
                #[cfg(not(feature = "hdr"))]
                {
                    self.hdr[i] = crate::software::shade_hdr(instance, n, v, light, vis);
                }
            });
        #[cfg(feature = "clouds")]
        if list.has_clouds() {
            crate::software::cloud::render_spheres_to(
                canvas,
                list,
                light,
                shadow,
                0.0,
                Some(&mut self.hdr),
            );
        }
    }
}

#[inline]
pub fn smoothstep(start: f32, end: f32, x: f32) -> f32 {
    let t = ((x - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn grain_hash(p: Vec3) -> f32 {
    let v = p * Vec3::new(0.1031, 0.1030, 0.0973);
    let a = v - v.floor();
    let b = a + Vec3::splat(a.dot(Vec3::new(a.y, a.z, a.x) + Vec3::splat(33.33)));
    ((b.x + b.y) * b.z).fract()
}

#[inline]
pub fn grain_noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let d = p - cell;
    let u = d * d * (Vec3::splat(3.0) - 2.0 * d);
    let row = |a: Vec3| (1.0 - u.x) * grain_hash(a) + u.x * grain_hash(a + Vec3::X);
    let plane = |a: Vec3| (1.0 - u.y) * row(a) + u.y * row(a + Vec3::Y);
    (1.0 - u.z) * plane(cell) + u.z * plane(cell + Vec3::Z)
}

/// Same angular disk, horizon tint and directional mist as `forward_lit.glsl`.
#[inline]
pub fn sky_radiance(clear: Vec3, sun: SunLight, ray: Vec3, radius: f32) -> Vec3 {
    if radius <= 0.0 {
        return clear;
    }
    let dusk = 1.0 - smoothstep(0.0, 0.4, sun.direction.y.abs());
    let haze = (-4.5 * ray.y.abs()).exp() * dusk;
    let amber = sun.radiance * Vec3::new(0.147, 0.105, 0.060);
    let mut sky = clear.lerp(amber, haze);
    if ray.y > 0.0 {
        let p = ray * Vec3::new(3.2, 19.0, 3.2);
        let banks = grain_noise(p);
        let streaks = grain_noise(3.1 * p + Vec3::splat(1.8 * banks));
        let mist = smoothstep(0.46, 0.73, 0.67 * banks + 0.33 * streaks);
        sky = sky.lerp(
            Vec3::splat(0.88).lerp(amber * 1.29, dusk),
            mist * 0.38 * smoothstep(0.0, 0.14, ray.y),
        );
    }
    sky + crate::lighting::software::sun_disk_radiance(&sun, ray, radius)
}
