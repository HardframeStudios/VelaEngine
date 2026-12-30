//! Frustum-culled local light extraction (`LocalLight`, `PointLight`, `SpotLight`,
//! `RectAreaLight`) using SIMD sphere culling.

use super::SceneLightingExtractor;
use crate::{lighting::LightingSettings, scene::Scene, simd as light_simd, view::RenderList};
use glam::Vec3;
use vela_lighting::{STAGE_CLUSTERED_LIGHTS, cluster};

#[cfg(feature = "local-shadows")]
use super::local_shadows::{ShadowLightCandidate, ShadowLightKind};

impl SceneLightingExtractor {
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
        #[cfg(feature = "local-shadows")]
        {
            self.shadow_lamps_out_of_view = false;
        }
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
        self.light_cx.clear();
        self.light_cy.clear();
        self.light_cz.clear();
        self.light_r.clear();
        self.light_sources.clear();
        self.light_cx.reserve(total_lights);
        self.light_cy.reserve(total_lights);
        self.light_cz.reserve(total_lights);
        self.light_r.reserve(total_lights);
        self.light_sources.reserve(total_lights);
        const MIN_LIGHT_ENERGY: f32 = 1e-6;
        if let Some(lights) = local_col {
            for (row, (&id, light)) in lights.ids.iter().zip(&lights.values).enumerate() {
                let e = light.color.max_element();
                if !e.is_finite()
                    || e <= MIN_LIGHT_ENERGY
                    || (!light.radius.is_finite() || light.radius <= 0.0)
                {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(light.radius);
                self.light_sources.push((0, row as u32));
            }
        }
        if let Some(points) = point_col {
            for (row, (&id, pt)) in points.ids.iter().zip(&points.values).enumerate() {
                let e = pt.intensity * pt.color.max_element();
                if !e.is_finite() || e <= MIN_LIGHT_ENERGY {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(pt.effective_radius());
                self.light_sources.push((1, row as u32));
            }
        }
        if let Some(spots) = spot_col {
            for (row, (&id, sp)) in spots.ids.iter().zip(&spots.values).enumerate() {
                let e = sp.intensity * sp.color.max_element();
                if !e.is_finite() || e <= MIN_LIGHT_ENERGY {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(sp.effective_radius());
                self.light_sources.push((2, row as u32));
            }
        }
        if let Some(rects) = rect_col {
            for (row, (&id, rect)) in rects.ids.iter().zip(&rects.values).enumerate() {
                let e = rect.intensity * rect.color.max_element();
                if !e.is_finite() || e <= MIN_LIGHT_ENERGY {
                    continue;
                }
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let scale_x = Vec3::from(world.matrix3.x_axis).length().max(1e-4);
                let scale_y = Vec3::from(world.matrix3.y_axis).length().max(1e-4);
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r
                    .push(rect.effective_radius_scaled(scale_x, scale_y));
                self.light_sources.push((3, row as u32));
            }
        }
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
            match kind {
                0 => {
                    if let Some(lights) = local_col
                        && let (Some(&id), Some(light)) =
                            (lights.ids.get(row), lights.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let dir = if light.is_spot() && light.spot_direction.is_none() {
                            -Vec3::from(world.matrix3.z_axis)
                        } else {
                            Vec3::NEG_Y
                        };
                        let mut packed = light.pack_gpu(pos, dir, view_affine);
                        let axes = world.matrix3;
                        packed.set_cookie_up(axes.y_axis.into(), axes.z_axis.into());
                        #[cfg(feature = "local-shadows")]
                        let light_index = out.len();
                        out.push(packed);
                        #[cfg(feature = "local-shadows")]
                        if light.cast_shadow {
                            let flux = light.color.max_element().max(0.0);
                            let key_id =
                                (u64::from(id.generation & 0x00FF_FFFF) << 32) | u64::from(id.slot);
                            let s_kind = if light.is_spot() {
                                ShadowLightKind::Spot {
                                    pos,
                                    dir: Vec3::from_slice(&packed.spot_dir_cos),
                                    outer_angle: light.spot_cos_outer.clamp(-1.0, 1.0).acos(),
                                    radius: light.radius,
                                }
                            } else {
                                ShadowLightKind::Point {
                                    pos,
                                    radius: light.radius,
                                }
                            };
                            shadow_cands.push(ShadowLightCandidate {
                                light_index,
                                key_id,
                                flux,
                                world_pos: pos,
                                kind: s_kind,
                            });
                        }
                    }
                }
                1 => {
                    if let Some(points) = point_col {
                        let pt = &points.values[row];
                        // The cull streams already contain the validated world
                        // position and effective radius for this source.
                        let pos =
                            Vec3::new(self.light_cx[idx], self.light_cy[idx], self.light_cz[idx]);
                        let radius = self.light_r[idx];
                        let ll =
                            cluster::LocalLight::point(pt.color * pt.intensity.max(0.0), radius)
                                .with_decay(pt.decay);
                        #[cfg(feature = "local-shadows")]
                        let light_index = out.len();
                        out.push(ll.pack_gpu(pos, Vec3::NEG_Y, view_affine));
                        #[cfg(feature = "local-shadows")]
                        if pt.cast_shadow {
                            let id = points.ids[row];
                            let flux = (pt.color * pt.intensity.max(0.0)).max_element();
                            shadow_cands.push(ShadowLightCandidate {
                                light_index,
                                key_id: (1u64 << 56)
                                    | ((u64::from(id.generation & 0x00FF_FFFF) << 32)
                                        | u64::from(id.slot)),
                                flux,
                                world_pos: pos,
                                kind: ShadowLightKind::Point { pos, radius },
                            });
                        }
                    }
                }
                2 => {
                    if let Some(spots) = spot_col
                        && let (Some(&id), Some(sp)) = (spots.ids.get(row), spots.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let outer = sp.angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01);
                        let inner = (outer * (1.0 - sp.penumbra.clamp(0.0, 1.0))).max(0.0);
                        let radius = self.light_r[idx];
                        let mut ll = cluster::LocalLight::spot(
                            sp.color * sp.intensity.max(0.0),
                            radius,
                            inner,
                            outer,
                        )
                        .with_decay(sp.decay);
                        ll.cookie_map = sp.cookie_map;
                        let dir = match sp.target {
                            Some(target) => target - pos,
                            None => -Vec3::from(world.matrix3.z_axis),
                        };
                        let mut packed = ll.pack_gpu(pos, dir, view_affine);
                        let axes = world.matrix3;
                        packed.set_cookie_up(axes.y_axis.into(), axes.z_axis.into());
                        #[cfg(feature = "local-shadows")]
                        let light_index = out.len();
                        out.push(packed);
                        #[cfg(feature = "local-shadows")]
                        if sp.cast_shadow {
                            let flux = (sp.color * sp.intensity.max(0.0)).max_element();
                            shadow_cands.push(ShadowLightCandidate {
                                light_index,
                                key_id: (2u64 << 56)
                                    | ((u64::from(id.generation & 0x00FF_FFFF) << 32)
                                        | u64::from(id.slot)),
                                flux,
                                world_pos: pos,
                                kind: ShadowLightKind::Spot {
                                    pos,
                                    dir: Vec3::from_slice(&packed.spot_dir_cos),
                                    outer_angle: outer,
                                    radius,
                                },
                            });
                        }
                    }
                }
                _ => {
                    if let Some(rects) = rect_col
                        && let (Some(&id), Some(rect)) = (rects.ids.get(row), rects.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let emit_dir =
                            (-Vec3::from(world.matrix3.z_axis)).normalize_or(Vec3::NEG_Y);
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
                        let radius = self.light_r[idx];
                        #[cfg(feature = "local-shadows")]
                        let light_index = out.len();
                        #[cfg(feature = "area-lights")]
                        {
                            let area = (4.0 * half_w * half_h).max(1e-6);
                            let radiance = rect.color
                                * (rect.intensity.max(0.0) / (std::f32::consts::PI * area));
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
                            let flux = (rect.color * rect.intensity.max(0.0)
                                / std::f32::consts::PI)
                                .max_element();
                            shadow_cands.push(ShadowLightCandidate {
                                light_index,
                                key_id: (3u64 << 56)
                                    | ((u64::from(id.generation & 0x00FF_FFFF) << 32)
                                        | u64::from(id.slot)),
                                flux,
                                world_pos: pos,
                                kind: ShadowLightKind::RectArea {
                                    pos,
                                    dir: emit_dir,
                                    half_w,
                                    half_h,
                                    radius,
                                },
                            });
                        }
                    }
                }
            }
        });
        #[cfg(feature = "local-shadows")]
        {
            self.shadow_lamps_out_of_view = self.local_shadow_candidates.is_empty()
                && self.light_sources.iter().any(|&(kind, row)| {
                    let row = row as usize;
                    match kind {
                        0 => local_col.is_some_and(|c| c.values[row].cast_shadow),
                        1 => point_col.is_some_and(|c| c.values[row].cast_shadow),
                        2 => spot_col.is_some_and(|c| c.values[row].cast_shadow),
                        _ => rect_col.is_some_and(|c| c.values[row].cast_shadow),
                    }
                });
        }
        self.telemetry.visible_local_lights = self.local_lights.len() as u32;
    }
}
