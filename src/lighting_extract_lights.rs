//! Frustum-culled local light extraction (`LocalLight`, `PointLight`, `SpotLight`,
//! `RectAreaLight`) using SIMD sphere culling.

use super::SceneLightingExtractor;
use crate::{
    lighting::LightingSettings, scene::Scene, simd as light_simd, store::Column, view::RenderList,
};
use glam::{Affine3A, Vec3};
use vela_lighting::{STAGE_CLUSTERED_LIGHTS, cluster};

#[cfg(feature = "local-shadows")]
use super::local_shadows::{ShadowLightCandidate, ShadowLightKind};

/// Overwrite the previous frame's rows; append only when the live count grows.
#[inline]
pub fn put<T>(values: &mut Vec<T>, row: usize, value: T) {
    if let Some(slot) = values.get_mut(row) {
        *slot = value;
    } else {
        values.push(value);
    }
}

impl SceneLightingExtractor {
    /// Append culling spheres in column order, keeping the original row for GPU packing.
    #[inline]
    pub fn gather_lights<T>(
        &mut self,
        scene: &Scene,
        lights: &Column<T>,
        kind: u8,
        count: &mut usize,
        energy: impl Fn(&T) -> f32,
        radius: impl Fn(&T, &Affine3A) -> f32,
    ) {
        const MIN_LIGHT_ENERGY: f32 = 1e-6;
        for (row, (&id, light)) in lights.ids.iter().zip(&lights.values).enumerate() {
            let e = energy(light);
            if !e.is_finite() || e <= MIN_LIGHT_ENERGY {
                continue;
            }
            let Some(world) = scene.slot_visible_world(id) else {
                continue;
            };
            let pos = world.translation;
            let i = *count;
            *count += 1;
            let r = radius(light, world);
            put(&mut self.light_cx, i, pos.x);
            put(&mut self.light_cy, i, pos.y);
            put(&mut self.light_cz, i, pos.z);
            put(&mut self.light_r, i, r);
            put(&mut self.light_sources, i, (kind, row as u32));
        }
    }

    pub fn extract_local_lights(
        &mut self,
        scene: &Scene,
        view: &RenderList,
        settings: &LightingSettings,
        width: u32,
        height: u32,
    ) {
        self.local_lights.clear();
        #[cfg(feature = "local-shadows")]
        self.local_shadow_candidates.clear();
        self.telemetry.grid_cells = settings.light_grid.total_cells(width, height);
        if !settings.stage_enabled(STAGE_CLUSTERED_LIGHTS) || !settings.light_grid.enabled {
            self.telemetry.visible_local_lights = 0;
            return;
        }
        let local_col = scene.components.get::<cluster::LocalLight>();
        let point_col = scene.components.get::<crate::lights::PointLight>();
        let spot_col = scene.components.get::<crate::lights::SpotLight>();
        let rect_col = scene.components.get::<crate::lights::RectAreaLight>();
        if local_col.is_none() && point_col.is_none() && spot_col.is_none() && rect_col.is_none() {
            self.telemetry.visible_local_lights = 0;
            return;
        }
        let clip = view.view_projection();
        let planes = crate::view::normalized_frustum_planes(clip);
        let view_affine = view.view_matrix();

        let total_lights = local_col.map_or(0, |c| c.ids.len())
            + point_col.map_or(0, |c| c.ids.len())
            + spot_col.map_or(0, |c| c.ids.len())
            + rect_col.map_or(0, |c| c.ids.len());
        let extra = total_lights.saturating_sub(self.light_sources.len());
        self.light_cx.reserve(extra);
        self.light_cy.reserve(extra);
        self.light_cz.reserve(extra);
        self.light_r.reserve(extra);
        self.light_sources.reserve(extra);
        let mut count = 0;
        if let Some(lights) = local_col {
            self.gather_lights(
                scene,
                lights,
                0,
                &mut count,
                |l| {
                    if l.radius.is_finite() && l.radius > 0.0 {
                        l.color.max_element()
                    } else {
                        0.0
                    }
                },
                |l, _| l.radius,
            );
        }
        if let Some(points) = point_col {
            self.gather_lights(
                scene,
                points,
                1,
                &mut count,
                |l| l.intensity * l.color.max_element(),
                |l, _| l.effective_radius(),
            );
        }
        if let Some(spots) = spot_col {
            self.gather_lights(
                scene,
                spots,
                2,
                &mut count,
                |l| l.intensity * l.color.max_element(),
                |l, _| l.effective_radius(),
            );
        }
        if let Some(rects) = rect_col {
            self.gather_lights(
                scene,
                rects,
                3,
                &mut count,
                |l| l.intensity * l.color.max_element(),
                |l, world| {
                    l.effective_radius_scaled(
                        world.matrix3.x_axis.length(),
                        world.matrix3.y_axis.length(),
                    )
                },
            );
        }
        self.light_cx.truncate(count);
        self.light_cy.truncate(count);
        self.light_cz.truncate(count);
        self.light_r.truncate(count);
        self.light_sources.truncate(count);
        let visible = light_simd::cull_spheres(
            &planes,
            (
                &self.light_cx,
                &self.light_cy,
                &self.light_cz,
                &self.light_r,
            ),
            &mut self.light_mask,
        );
        let out = &mut self.local_lights;
        #[cfg(feature = "local-shadows")]
        let shadow_cands = &mut self.local_shadow_candidates;
        let sources = &self.light_sources;
        out.reserve(visible);
        light_simd::for_each_bit(&self.light_mask, |idx| {
            let (kind, row_u32) = sources[idx];
            let row = row_u32 as usize;
            // Culling already read and validated the transform. Only directional
            // emitters without a target need the world basis again.
            let pos = Vec3::new(self.light_cx[idx], self.light_cy[idx], self.light_cz[idx]);
            let radius = self.light_r[idx];
            #[cfg(feature = "local-shadows")]
            let light_index = out.len();
            #[cfg(feature = "local-shadows")]
            let mut shadow = |id: crate::scene::Object, flux, shape| {
                shadow_cands.push(ShadowLightCandidate {
                    light_index,
                    key_id: (u64::from(kind) << 56)
                        | (u64::from(id.generation & 0x00FF_FFFF) << 32)
                        | u64::from(id.slot),
                    flux,
                    world_pos: pos,
                    kind: shape,
                });
            };
            match kind {
                0 => {
                    let Some(lights) = local_col else { return };
                    let id = lights.ids[row];
                    let light = &lights.values[row];
                    let dir = if light.is_spot() && light.spot_direction.is_none() {
                        let Some(world) = scene.slot_world(id) else {
                            return;
                        };
                        -Vec3::from(world.matrix3.z_axis)
                    } else {
                        Vec3::NEG_Y
                    };
                    let packed = light.pack_gpu(pos, dir, view_affine);
                    out.push(packed);
                    #[cfg(feature = "local-shadows")]
                    if light.cast_shadow {
                        let shape = if light.is_spot() {
                            ShadowLightKind::Spot {
                                pos,
                                dir: Vec3::from_slice(&packed.spot_dir_cos),
                                outer_angle: light.spot_cos_outer.clamp(-1.0, 1.0).acos(),
                                radius,
                            }
                        } else {
                            ShadowLightKind::Point { pos, radius }
                        };
                        shadow(id, light.color.max_element().max(0.0), shape);
                    }
                }
                1 => {
                    let Some(points) = point_col else { return };
                    let pt = &points.values[row];
                    let color = pt.color * pt.intensity.max(0.0);
                    let light = cluster::LocalLight::point(color, radius).with_decay(pt.decay);
                    out.push(light.pack_gpu(pos, Vec3::NEG_Y, view_affine));
                    #[cfg(feature = "local-shadows")]
                    if pt.cast_shadow {
                        shadow(
                            points.ids[row],
                            color.max_element(),
                            ShadowLightKind::Point { pos, radius },
                        );
                    }
                }
                2 => {
                    let Some(spots) = spot_col else { return };
                    let id = spots.ids[row];
                    let sp = &spots.values[row];
                    let outer = sp.angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01);
                    let inner = (outer * (1.0 - sp.penumbra.clamp(0.0, 1.0))).max(0.0);
                    let color = sp.color * sp.intensity.max(0.0);
                    let mut light =
                        cluster::LocalLight::spot(color, radius, inner, outer).with_decay(sp.decay);
                    light.cookie_map = sp.cookie_map;
                    let dir = if let Some(target) = sp.target {
                        target - pos
                    } else {
                        let Some(world) = scene.slot_world(id) else {
                            return;
                        };
                        -Vec3::from(world.matrix3.z_axis)
                    };
                    let packed = light.pack_gpu(pos, dir, view_affine);
                    out.push(packed);
                    #[cfg(feature = "local-shadows")]
                    if sp.cast_shadow {
                        shadow(
                            id,
                            color.max_element(),
                            ShadowLightKind::Spot {
                                pos,
                                dir: Vec3::from_slice(&packed.spot_dir_cos),
                                outer_angle: outer,
                                radius,
                            },
                        );
                    }
                }
                _ => {
                    let Some(rects) = rect_col else { return };
                    let id = rects.ids[row];
                    let rect = &rects.values[row];
                    let Some(world) = scene.slot_world(id) else {
                        return;
                    };
                    let emit_dir = (-Vec3::from(world.matrix3.z_axis)).normalize_or(Vec3::NEG_Y);
                    #[cfg(feature = "area-lights")]
                    let right_axis = Vec3::from(world.matrix3.x_axis);
                    #[cfg(any(feature = "area-lights", feature = "local-shadows"))]
                    let scale_x = Vec3::from(world.matrix3.x_axis).length().max(1e-4);
                    #[cfg(any(feature = "area-lights", feature = "local-shadows"))]
                    let scale_y = Vec3::from(world.matrix3.y_axis).length().max(1e-4);
                    #[cfg(any(feature = "area-lights", feature = "local-shadows"))]
                    let half_w = 0.5 * rect.width.max(1e-3) * scale_x;
                    #[cfg(any(feature = "area-lights", feature = "local-shadows"))]
                    let half_h = 0.5 * rect.height.max(1e-3) * scale_y;
                    #[cfg(feature = "area-lights")]
                    {
                        let area = (4.0 * half_w * half_h).max(1e-6);
                        let radiance =
                            rect.color * (rect.intensity.max(0.0) / (std::f32::consts::PI * area));
                        out.push(cluster::GpuLocalLight::pack_rect_area(
                            pos,
                            emit_dir,
                            right_axis / scale_x,
                            radiance,
                            half_w,
                            half_h,
                            radius,
                        ));
                    }
                    #[cfg(not(feature = "area-lights"))]
                    {
                        // Fallback when `area-lights` is disabled: wide one-sided Lambertian spot.
                        let ll = cluster::LocalLight::spot(
                            rect.color * (rect.intensity.max(0.0) / std::f32::consts::PI),
                            radius,
                            0.0,
                            std::f32::consts::FRAC_PI_2 - 0.01,
                        )
                        .with_decay(rect.decay);
                        out.push(ll.pack_gpu(pos, emit_dir, view_affine));
                    }
                    #[cfg(feature = "local-shadows")]
                    if rect.cast_shadow {
                        let flux = (rect.color * rect.intensity.max(0.0) / std::f32::consts::PI)
                            .max_element();
                        shadow(
                            id,
                            flux,
                            ShadowLightKind::RectArea {
                                pos,
                                dir: emit_dir,
                                half_w,
                                half_h,
                                radius,
                            },
                        );
                    }
                }
            }
        });
        self.telemetry.visible_local_lights = self.local_lights.len() as u32;
    }
}
