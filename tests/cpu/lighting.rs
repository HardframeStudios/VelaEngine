//! Fast automated contracts for Vela Stages 1-6 lighting algorithms.
#![cfg(feature = "lighting")]

use anyhow::{Context, Result};
#[cfg(feature = "software")]
use vela::lighting::software::{SurfacePoint, shade_surface_split};
use vela::{
    lighting::{
        CameraSliceInput, LightingSettings, STAGE_CSM, STAGE_SHADOW_CACHE, SceneLightingExtractor,
        SunLight,
        cache::{CascadeCacheConfig, ShadowCache},
        cluster::{
            LocalLight, compute_z_params, depth_from_z_slice, evaluate_local_attenuation,
            z_slice_from_depth,
        },
        csm::{
            CascadeConfig, build_cascades, cascade_split_depth, fit_slice_bounding_sphere,
            geometric_split_fraction, light_basis, snap_cascade_to_texel_grid,
        },
        split::{ao_multibounce, compute_specular_occlusion},
    },
    prelude::*,
};

#[test]
fn light_rows_follow_visibility_across_shrink_and_regrowth() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(60., 0.05, 300.))
        .id();
    let lamps = [-1., 0., 1.].map(|x| {
        scene
            .add("lamp")
            .at(x, 0., -5.)
            .with(PointLight::new(Vec3::ONE, 1., 2.).with_shadows(true))
            .id()
    });
    scene
        .add("off")
        .at(0., 0., -5.)
        .with(PointLight::new(Vec3::ONE, 0., 2.));
    let mut view = RenderList::new();
    let mut extractor = SceneLightingExtractor::new();
    let settings = LightingSettings {
        stages: vela::lighting::STAGE_CLUSTERED_LIGHTS,
        ..Default::default()
    };
    for (mask, expected) in [
        (7, &[-1., 0., 1.][..]),
        (4, &[1.]),
        (0, &[]),
        (3, &[-1., 0.]),
    ] {
        for (i, id) in lamps.into_iter().enumerate() {
            scene.set_visible(id, mask & (1 << i) != 0)?;
        }
        view.capture(&mut scene, cam, 640, 360)?;
        extractor.extract_local_lights(&scene, &view, &settings, 640, 360);
        assert_eq!(extractor.light_cx, expected);
        assert_eq!(extractor.local_lights.len(), expected.len());
        for (light, &x) in extractor.local_lights.iter().zip(expected) {
            assert_eq!(light.world_pos_radius, [x, 0., -5., 2.]);
        }
        #[cfg(feature = "local-shadows")]
        assert_eq!(extractor.local_shadow_candidates.len(), expected.len());
    }
    Ok(())
}

#[test]
fn csm_closed_form_splits_circumsphere_and_texel_snapping() -> Result<()> {
    // Linear ratio = 1.0 gives exact uniform fractions.
    for i in 0..=4 {
        let f = geometric_split_fraction(1.0, i, 4);
        assert!((f - i as f32 / 4.0).abs() < 1e-6);
    }
    // Exponential ratio = 4.0 matches exact geometric partial sums (1, 5, 21, 85) / 85.
    assert_eq!(cascade_split_depth(0.1, 85.1, 4.0, 0, 4), 0.1);
    assert!((cascade_split_depth(0.1, 85.1, 4.0, 1, 4) - 1.1).abs() < 1e-4);
    assert!((cascade_split_depth(0.1, 85.1, 4.0, 2, 4) - 5.1).abs() < 1e-4);
    assert!((cascade_split_depth(0.1, 85.1, 4.0, 3, 4) - 21.1).abs() < 1e-4);
    assert!((cascade_split_depth(0.1, 85.1, 4.0, 4, 4) - 85.1).abs() < 1e-4);

    // Frustum slice circumsphere contains all 8 corners and its radius is rotation-invariant.
    let cam_def = Camera::perspective(60., 0.1, 500.0);
    let proj = cam_def.projection_matrix(16.0 / 9.0)?;
    let tx = 1.0 / proj.x_axis.x;
    let ty = 1.0 / proj.y_axis.y;
    let mut base_radius = None;
    for rot in [
        Quat::IDENTITY,
        Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.35, 0.15),
        Quat::from_euler(glam::EulerRot::YXZ, 2.4, 0.62, -0.4),
    ] {
        let eye = Vec3::new(12.3, 4.7, -9.1);
        let world = Affine3A::from_rotation_translation(rot, eye);
        let input = CameraSliceInput::from_matrices(world.inverse(), proj, eye, 0.1, 500.0, false);
        let (center, radius) = fit_slice_bounding_sphere(&input, 5.0, 42.0);
        if let Some(prev) = base_radius {
            assert_eq!(radius, prev, "radius must be invariant under rotation");
        } else {
            base_radius = Some(radius);
        }
        for &z in &[5.0_f32, 42.0] {
            for &sx in &[-1.0_f32, 1.0] {
                for &sy in &[-1.0_f32, 1.0] {
                    let corner = input.eye
                        + input.forward * z
                        + input.right * (sx * tx * z)
                        + input.up * (sy * ty * z);
                    assert!(
                        corner.distance(center) <= radius + 1e-3,
                        "corner outside circumsphere"
                    );
                }
            }
        }
    }

    // Light-space origin snaps to exact integer multiples of shadow texel pitch.
    let basis = light_basis(Vec3::new(0.4, 0.85, 0.3));
    let (w0, ls0, texel) =
        snap_cascade_to_texel_grid(basis, Vec3::new(1.23, 4.56, 7.89), 16.0, 2048, 1);
    let (w1, ls1, _) = snap_cascade_to_texel_grid(
        basis,
        Vec3::new(1.23, 4.56, 7.89) + basis.x_axis * (texel * 0.2),
        16.0,
        2048,
        1,
    );
    let delta_texels = (ls1 - ls0) / texel;
    assert!((delta_texels.x - delta_texels.x.round()).abs() < 1e-4);
    assert!((delta_texels.y - delta_texels.y.round()).abs() < 1e-4);
    assert!(w0.is_finite() && w1.is_finite());
    Ok(())
}

#[test]
fn batched_cascade_culling_matches_scalar_reference_bit_for_bit() -> Result<()> {
    use vela::{
        lighting::cascade_slabs,
        simd::{self, Boxes, Level},
    };
    let cam_def = Camera::perspective(55., 0.1, 600.0);
    let proj = cam_def.projection_matrix(16.0 / 9.0)?;
    let input =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 600.0, false);
    let mut state = 0x0BAD_5EED_u64;
    let mut next_f = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32) * (1.0 / 16777216.0) * 2.0 - 1.0
    };
    for cascade_count in [1, 3, 4] {
        let config = CascadeConfig {
            cascade_count,
            ..CascadeConfig::default()
        };
        let set = build_cascades(&input, Vec3::new(0.35, 0.82, -0.45), &config);
        let slabs = cascade_slabs(&set.simd);
        let n = 1003;
        let mut streams: [Vec<f32>; 6] = Default::default();
        for i in 0..n {
            for (axis, stream) in streams.iter_mut().enumerate() {
                let scale = [450.0, 120.0, 450.0, 12.0, 12.0, 12.0][axis];
                let value = next_f();
                stream.push(if axis < 3 {
                    value * scale
                } else {
                    value.abs() * scale
                });
            }
            if i % 89 == 17 {
                streams[0][i] = f32::NAN;
            }
        }
        let [cx, cy, cz, hx, hy, hz] = &streams;
        let boxes = Boxes {
            cx,
            cy,
            cz,
            hx,
            hy,
            hz,
        };
        let mut expected: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0; n.div_ceil(64)]);
        let mut hits = 0;
        for i in 0..n {
            let (c, h) = (Vec3::from(boxes.center(i)), Vec3::from(boxes.half(i)));
            let mask = set.simd.cull_aabb_scalar(c, h);
            assert_eq!(mask, simd::box_in_slabs(&slabs, c.to_array(), h.to_array()));
            assert_eq!(mask, set.simd.cull_aabb_mask(c, h));
            assert!(mask == 0 || i % 89 != 17, "a NaN center never casts");
            assert_eq!(mask >> cascade_count, 0, "inactive cascades stay empty");
            hits += mask.count_ones();
            for (k, bits) in expected.iter_mut().enumerate() {
                bits[i / 64] |= u64::from((mask >> k) & 1) << (i % 64);
            }
        }
        assert!(hits > 50, "the sample must exercise the cascades");
        for level in Level::ALL {
            let mut bits: [Vec<u64>; 4] = std::array::from_fn(|_| vec![u64::MAX; 2]);
            if simd::cull_boxes_slabs_with(level, &slabs, boxes, &mut bits) {
                assert_eq!(bits, expected, "{} cascades={cascade_count}", level.name());
            } else {
                assert!(!level.available());
            }
        }
        let mut bits: [Vec<u64>; 4] = Default::default();
        simd::cull_boxes_slabs(&slabs, boxes, &mut bits);
        assert_eq!(bits, expected);
    }
    Ok(())
}

#[test]
fn receiver_footprints_keep_offscreen_casters_across_fades() -> Result<()> {
    use vela::lighting::receivers::ReceiverFootprint;
    let cfg = CascadeConfig {
        max_distance: 132.,
        transition_fraction: 0.18,
        ..Default::default()
    };
    for (camera, ortho) in [
        (Camera::perspective(68., 0.1, 200.), false),
        (
            Camera::orthographic_off_center(-4., 3., 3., -2., 0.1, 200.),
            true,
        ),
    ] {
        let cam = CameraSliceInput::from_matrices(
            Affine3A::IDENTITY,
            camera.projection_matrix(1.8)?,
            Vec3::ZERO,
            0.1,
            200.,
            ortho,
        );
        for sun in [Vec3::Y, Vec3::Z, Vec3::new(1., 2., -1.).normalize()] {
            for slice in build_cascades(&cam, sun, &cfg).slices {
                let Some(v) = ReceiverFootprint::new(&cam, &slice, &cfg) else {
                    anyhow::bail!("missing receiver bounds")
                };
                assert!(v.covers(&v));
                let [x, y, r, b] = v.scissor;
                assert!(x < r && y < b && r <= cfg.shadow_size && b <= cfg.shadow_size);
                for corner in v.corners {
                    // The sunward end of every corner ray can cast into this layer.
                    assert!(v.accepts(corner + sun * 100., Vec3::splat(0.01)));
                    let model = Affine3A::from_scale_rotation_translation(
                        Vec3::new(-1., 0.3, 1.7),
                        Quat::from_rotation_y(0.63),
                        corner + sun * 100.,
                    );
                    let rows = vela::view::Instance::new(model, Material::default()).rows;
                    // Off-centre frustum corners can lie outside the finite
                    // texture. Reference the actual scissor, not the sweep.
                    let ndc = slice.view_projection.transform_point3(corner + sun * 100.);
                    let texel =
                        (Vec2::new(ndc.x, -ndc.y) + Vec2::ONE) * (cfg.shadow_size as f32 * 0.5);
                    let inside = texel.x >= x as f32 - 1.
                        && texel.x <= r as f32 + 1.
                        && texel.y >= y as f32 - 1.
                        && texel.y <= b as f32 + 1.;
                    assert_eq!(v.overlaps_raster(&rows, Vec3::ZERO, Vec3::ZERO), inside);
                    // An offset local box may touch the raster despite its
                    // origin being far outside. A small box there must not.
                    let outside = slice.basis.x_axis * (slice.radius * 5.);
                    let local = model.inverse().transform_vector3(outside);
                    assert!(!v.overlaps_raster(&rows, local, Vec3::splat(0.01)));
                    assert!(v.overlaps_raster(&rows, local, local.abs() + Vec3::ONE));
                }
                assert!(!v.accepts(Vec3::new(-1000., 0., 0.), Vec3::ONE));
            }
        }
    }
    Ok(())
}

#[test]
fn shadow_cuts_follow_the_cascade_grid_and_instance_scale() -> Result<()> {
    use vela::{lighting::shadow_geometry, view::Instance};
    let projection = Camera::perspective(68., 0.055, 265.).projection_matrix(16. / 9.)?;
    let cam = CameraSliceInput::from_matrices(
        Affine3A::IDENTITY,
        projection,
        Vec3::ZERO,
        0.055,
        265.,
        false,
    );
    let cfg = CascadeConfig {
        max_distance: 132.,
        distribution_ratio: 2.5,
        shadow_size: 4096,
        ..Default::default()
    };
    let set = build_cascades(&cam, Vec3::Y, &cfg);
    let errors: [f32; 4] = std::array::from_fn(|i| set.slices[i].lod_error(i));
    for pair in set.slices.windows(2) {
        let (near, far) = (pair[0], pair[1]);
        assert_eq!(near.fade_plane, far.split_near);
        assert!(near.split_far <= far.fade_plane);
        assert!((near.fade_plane + near.fade_length * 0.5 - near.raw_far).abs() < 1e-4);
    }
    let last = set.slices[3];
    assert_eq!(last.split_far, cfg.max_distance);
    assert!(last.fade_plane < last.split_far);
    let hard = build_cascades(
        &cam,
        Vec3::Y,
        &CascadeConfig {
            transition_fraction: 0.,
            ..cfg
        },
    );
    assert!(hard.slices.iter().all(|slice| slice.fade_length == 0.));
    assert!(errors.windows(2).all(|pair| pair[0] < pair[1]));
    let mut mesh = Mesh::new(Geometry::sphere_geometry(1., 24, 16)?, 0xffffff);
    for (pair, sides) in errors.windows(2).zip([16, 10, 6]) {
        mesh.add_level(
            Geometry::sphere_geometry(1., sides, sides)?,
            (pair[0] + pair[1]) * 0.5,
        )?;
    }
    let instance = |scale| Instance::new(Affine3A::from_scale(Vec3::splat(scale)), mesh.material);
    let counts = errors.map(|e| shadow_geometry(&mesh, &instance(1.), e).indices().len());
    assert!(counts.windows(2).all(|pair| pair[0] > pair[1]));
    assert_eq!(
        shadow_geometry(&mesh, &instance(0.01), errors[0])
            .indices()
            .len(),
        counts[3]
    );
    assert_eq!(
        shadow_geometry(&mesh, &instance(100.), errors[3])
            .indices()
            .len(),
        counts[0]
    );
    Ok(())
}

#[test]
fn distant_casters_trade_detail_for_their_own_penumbra() -> Result<()> {
    use vela::lighting::{
        casters::{CasterList, ShadowLod},
        receivers::ReceiverFootprint,
    };
    let cfg = CascadeConfig {
        cascade_count: 1,
        max_distance: 20.,
        ..Default::default()
    };
    let cam = CameraSliceInput::from_matrices(
        Affine3A::IDENTITY,
        Camera::perspective(60., 0.1, 100.).projection_matrix(1.6)?,
        Vec3::ZERO,
        0.1,
        100.,
        false,
    );
    let slice = build_cascades(&cam, Vec3::Y, &cfg).movable_slices[0];
    let volume = ReceiverFootprint::new(&cam, &slice, &cfg).context("receiver bounds")?;
    // A box inside the slice can shadow a surface next to it; one high above
    // cannot shadow anything closer than the gap to the top of the slice.
    let inside = Vec3::new(0., 0., -10.);
    assert_eq!(volume.sweep(inside, Vec3::ONE), Some(0.));
    let gap = volume
        .sweep(inside + Vec3::Y * 200., Vec3::ONE)
        .context("sunward caster")?;
    assert!(gap > 150. && gap < 200.);
    assert_eq!(volume.sweep(inside - Vec3::Y * 200., Vec3::ONE), None);

    let fine = Geometry::sphere_geometry(1., 24, 16)?;
    let coarse = Geometry::sphere_geometry(1., 8, 6)?;
    let mesh = Mesh::new(fine.clone(), 0xffffff).with_lod(coarse.clone(), 0.2)?;
    let mut scene = Scene::new();
    let camera = scene.add("camera").with(Camera::default()).id();
    scene.add("near").at(0., 0., -10.).with(mesh.clone());
    scene.add("high").at(0., 200., -10.).with(mesh);
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 64, 64)?;
    let lod = ShadowLod {
        receivers: Some(&volume),
        error: slice.lod_error(0),
        penumbra: cfg.penumbra_lod * 0.02_f32.tan(),
        max_penumbra_error: 1.,
        width: 0.,
        clustered: false,
    };
    assert!(lod.error < 0.2 && lod.penumbra * gap > 0.2);
    let mut casters = CasterList::default();
    for row in 0..2 {
        casters.push_caster(list.table.kind_of(row), &list.table, row, lod);
    }
    let drawn: Vec<usize> = casters.batches.iter().map(|b| b.geometry.key()).collect();
    assert_eq!(drawn, [fine.key(), coarse.key()]);
    // Without the allowance both keep the detail of the layer's texels.
    casters.clear();
    for row in 0..2 {
        let exact = ShadowLod {
            penumbra: 0.,
            ..lod
        };
        casters.push_caster(list.table.kind_of(row), &list.table, row, exact);
    }
    assert_eq!(casters.batches.len(), 1);
    Ok(())
}

#[test]
fn camera_motion_reuses_only_pages_covering_the_filtered_slice() -> Result<()> {
    let cfg = CascadeConfig {
        cascade_count: 1,
        max_distance: 30.,
        ..Default::default()
    };
    let cache_cfg = CascadeCacheConfig::default();
    let proj = Camera::perspective(60., 0.1, 100.).projection_matrix(1.6)?;
    let pose = |y: f32| {
        let eye = Vec3::Y * y;
        CameraSliceInput::from_matrices(
            Affine3A::from_translation(-eye),
            proj,
            eye,
            0.1,
            100.,
            false,
        )
    };
    let mut cache = ShadowCache::new();
    let mut original = build_cascades(&pose(0.), Vec3::Z, &cfg);
    cache.evaluate(&cache_cfg, &cfg, Vec3::Z, 1, &mut original);
    cache.confirm_rendered(1, 1);
    // The top of the bounding sphere moved outside, but the actual top
    // corners of this wide view are still safely inside the page.
    let moved = pose(10.);
    let mut live = build_cascades(&moved, Vec3::Z, &cfg);
    let mut sphere_only = cache;
    assert_eq!(
        sphere_only
            .evaluate(&cache_cfg, &cfg, Vec3::Z, 1, &mut live.clone())
            .frame_hits,
        0
    );
    assert_eq!(
        cache
            .evaluate_view(&cache_cfg, &cfg, Vec3::Z, 1, &mut live, Some(&moved))
            .frame_hits,
        1
    );
    assert_eq!(
        original.slices[0].view_projection,
        live.slices[0].view_projection
    );
    // A receiver near the top edge needs space for normal bias and PCF.
    let edge = pose(original.slices[0].radius - cfg.max_distance / proj.y_axis.y - 0.01);
    let mut live = build_cascades(&edge, Vec3::Z, &cfg);
    assert_eq!(
        cache
            .evaluate_view(&cache_cfg, &cfg, Vec3::Z, 1, &mut live, Some(&edge))
            .frame_hits,
        0
    );
    Ok(())
}

#[test]
fn staggered_shadow_fills_never_hit_or_promote_a_transient_layer() -> Result<()> {
    let proj = Camera::perspective(55., 0.1, 400.).projection_matrix(1.6)?;
    let input =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 400., false);
    let cfg = CascadeConfig::default();
    let budget = CascadeCacheConfig {
        static_fill_budget: 1,
        ..Default::default()
    };
    let mut cache = ShadowCache::new();
    let sun = Vec3::new(0.4, 0.85, 0.35).normalize();
    // Drop the first submission; then advance one page per frame. A scene
    // revision must restart the cycle even if all pages covered this camera.
    for (revision, sequence) in [(1, &[8, 8, 4, 2, 1, 0][..]), (2, &[8, 4, 2, 1, 0][..])] {
        for (step, &page) in sequence.iter().enumerate() {
            let mut set = build_cascades(&input, sun, &cfg);
            let plan = cache.evaluate_view(&budget, &cfg, sun, revision, &mut set, Some(&input));
            assert_eq!(plan.rebuild_static_mask, page);
            assert_eq!(plan.transient_static_mask, page.saturating_sub(1));
            assert_eq!(plan.hit_mask ^ plan.raster_static_mask(), 0xf);
            assert_eq!(plan.frame_misses, plan.raster_static_mask().count_ones());
            for (i, entry) in cache.entries.iter().enumerate() {
                if plan.transient_static_mask & (1 << i) != 0 {
                    assert!(!entry.static_valid && !entry.pending_valid);
                    assert_eq!(
                        set.slices[i].view_projection,
                        set.movable_slices[i].view_projection
                    );
                }
            }
            if revision != 1 || step != 0 {
                cache.confirm_rendered(plan.raster_static_mask(), 1);
            }
        }
    }
    Ok(())
}

#[test]
fn shadow_cache_hits_skips_static_and_invalidates_on_changes() -> Result<()> {
    let cam_def = Camera::perspective(55., 0.1, 400.0);
    let proj = cam_def.projection_matrix(16.0 / 9.0)?;
    let cfg = CascadeConfig::default();
    let cache_cfg = CascadeCacheConfig::default();
    let mut cache = ShadowCache::new();
    let sun = Vec3::new(0.4, 0.85, 0.35).normalize();

    let input =
        CameraSliceInput::from_matrices(Affine3A::IDENTITY, proj, Vec3::ZERO, 0.1, 400.0, false);
    let mut c1 = build_cascades(&input, sun, &cfg);
    let p1 = cache.evaluate(&cache_cfg, &cfg, sun, 1, &mut c1);
    assert_eq!(p1.frame_misses, 4);
    assert_eq!(p1.frame_hits, 0);

    // Bug 1 regression: without `confirm_rendered` (dropped frame), layers stay invalid!
    let mut c_drop = build_cascades(&input, sun, &cfg);
    let p_drop = cache.evaluate(&cache_cfg, &cfg, sun, 1, &mut c_drop);
    assert_eq!(p_drop.frame_misses, 4);
    assert_eq!(p_drop.frame_hits, 0);

    // After GPU shadow encoding confirms static layers, next identical frame gets 4/4 hits.
    cache.confirm_rendered(p_drop.rebuild_static_mask, 1);
    cache.record_composite_state(4, 0);
    let mut c2 = build_cascades(&input, sun, &cfg);
    let p2 = cache.evaluate(&cache_cfg, &cfg, sun, 1, &mut c2);
    assert_eq!(p2.frame_hits, 4);
    assert_eq!(p2.rebuild_static_mask, 0);
    assert_eq!(p2.composite_clean_mask, 0x0F);

    let masked = CascadeConfig {
        shadow_layers: !cfg.shadow_layers,
        ..cfg
    };
    let mut different_layers = c2;
    let mut masked_cache = cache;
    assert_eq!(
        masked_cache
            .evaluate(&cache_cfg, &masked, sun, 1, &mut different_layers)
            .frame_hits,
        0
    );

    // A sub-texel sun change keeps each pinned projection intact. Movable
    // culling still uses a single live basis, never the older page bases.
    let tiny_sun = (sun + Vec3::new(0.000001, 0.0, 0.0)).normalize();
    let mut c_tiny = build_cascades(&input, tiny_sun, &cfg);
    let p_tiny = cache.evaluate(&cache_cfg, &cfg, tiny_sun, 1, &mut c_tiny);
    assert_eq!(p_tiny.frame_hits, 4);
    for i in 0..c_tiny.count {
        assert_eq!(
            c_tiny.slices[i].view_projection,
            c2.slices[i].view_projection
        );
        assert_eq!(c_tiny.movable_slices[i].basis, c_tiny.basis);
    }

    // Bug 2 regression: target texture recreation/resize bumps generation and invalidates cache.
    cache.sync_target_generation(2);
    let mut c_gen = build_cascades(&input, sun, &cfg);
    let p_gen = cache.evaluate(&cache_cfg, &cfg, sun, 1, &mut c_gen);
    assert_eq!(p_gen.frame_misses, 4);
    cache.confirm_rendered(p_gen.rebuild_static_mask, 2);

    // Static revision bump invalidates all 4 cascades.
    let mut c3 = build_cascades(&input, sun, &cfg);
    let p3 = cache.evaluate(&cache_cfg, &cfg, sun, 2, &mut c3);
    assert_eq!(p3.frame_misses, 4);
    cache.confirm_rendered(p3.rebuild_static_mask, 2);

    // Sun rotation invalidates all 4 cascades.
    let rotated_sun = Vec3::new(0.55, 0.78, 0.25).normalize();
    let mut c4 = build_cascades(&input, rotated_sun, &cfg);
    let p4 = cache.evaluate(&cache_cfg, &cfg, rotated_sun, 2, &mut c4);
    assert_eq!(p4.frame_misses, 4);

    // SceneLightingExtractor skips static meshes on cache hit while keeping movable casters.
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 3.0, 12.0)
        .look_at(Vec3::ZERO)
        .with(cam_def)
        .id();
    let cube = Geometry::box_geometry(1.0, 1.0, 1.0)?;
    let static_obj = scene
        .add("pillar")
        .at(0.0, 1.0, 0.0)
        .with(Mesh::new(cube.clone(), Vec3::ONE).as_static())
        .id();
    let movable_obj = scene
        .add("orb")
        .at(2.0, 1.0, 0.0)
        .with(Mesh::new(cube, Vec3::ONE))
        .id();
    scene
        .add("lamp")
        .at(1.0, 2.0, 0.0)
        .with(LocalLight::point(Vec3::new(10.0, 8.0, 4.0), 10.0));
    let mut view = RenderList::new();
    view.capture(&mut scene, cam, 640, 360)?;

    let mut extractor = SceneLightingExtractor::new();
    let settings = LightingSettings {
        stages: STAGE_CSM | STAGE_SHADOW_CACHE | vela::lighting::STAGE_CLUSTERED_LIGHTS,
        ..Default::default()
    };
    let sun_light = SunLight::default();

    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert!(extractor.telemetry.static_shadow_instances > 0);
    assert!(extractor.telemetry.movable_shadow_instances > 0);
    assert_eq!(extractor.telemetry.visible_local_lights, 1);
    extractor.confirm_shadows_rendered(1);

    // The bake lands in the page during that miss. The next still frame
    // must not redraw the stationary caster.
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_hits_frame, 4);
    assert_eq!(extractor.telemetry.static_shadow_instances, 0);
    assert_eq!(extractor.telemetry.movable_shadow_instances, 0);

    // Animating the baked caster invalidates the page and redraws it as movable.
    scene.transform_mut(movable_obj)?.position.x = 2.5;
    view.capture(&mut scene, cam, 640, 360)?;
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_misses_frame, 4);
    assert!(extractor.telemetry.movable_shadow_instances > 0);
    extractor.confirm_shadows_rendered(1);
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_hits_frame, 4);
    assert_eq!(extractor.telemetry.static_shadow_instances, 0);
    assert!(extractor.telemetry.movable_shadow_instances > 0);

    // Bug 4 regression: material-only edit on a static mesh keeps all 4 static shadow layers valid!
    if let Some(m) = scene.get_mut::<Mesh>(static_obj) {
        m.material.roughness = 0.22;
    }
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_hits_frame, 4);

    // Changing a static caster's shadow flag or geometry bumps static_revision and rebuilds.
    if let Some(m) = scene.get_mut::<Mesh>(static_obj) {
        m.cast_shadows = false;
    }
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_misses_frame, 4);
    extractor.confirm_shadows_rendered(1);
    if let Some(m) = scene.get_mut::<Mesh>(static_obj) {
        m.cast_shadows = true;
    }
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_misses_frame, 4);
    extractor.confirm_shadows_rendered(1);

    // Mutate static object transform -> automatic static_revision bump triggers rebuild.
    scene.transform_mut(static_obj)?.position.y = 1.5;
    view.capture(&mut scene, cam, 640, 360)?;
    extractor.extract(&scene, &view, sun_light, &settings, 640, 360);
    assert_eq!(extractor.telemetry.cache_misses_frame, 4);
    assert!(extractor.telemetry.static_shadow_instances > 0);

    // Inner cascade blend band satisfies `fade_plane < split_far` (`L-1`) and `ShadowCache`
    // invalidates when caster depth tail exceeds cached `max_z_ls` (`L-4`).
    let mut cfg_long = cfg;
    cfg_long.caster_back_distance = cfg.caster_back_distance + 120.0;
    let mut c_base = build_cascades(&input, sun, &cfg);
    for sl in c_base.slices.iter().take(c_base.count) {
        assert!(
            sl.fade_plane < sl.split_far,
            "blend must start before split_far"
        );
    }
    let mut cache2 = ShadowCache::new();
    let p_base = cache2.evaluate(&cache_cfg, &cfg, sun, 1, &mut c_base);
    cache2.confirm_rendered(p_base.rebuild_static_mask, 1);
    let mut c_long = build_cascades(&input, sun, &cfg_long);
    let p_long = cache2.evaluate(&cache_cfg, &cfg_long, sun, 1, &mut c_long);
    assert_eq!(
        p_long.frame_misses, 4,
        "longer sun-side caster back distance must invalidate cached cascades"
    );
    Ok(())
}

#[cfg(feature = "software")]
#[test]
fn radiant_split_orthogonality() {
    let surface = SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Y,
        view_dir: Vec3::new(0.0, 0.6, 0.8).normalize(),
        base_color: Vec3::new(0.7, 0.6, 0.5),
        metallic: 0.1,
        roughness: 0.4,
        emission: Vec3::ZERO,
    };
    let sun = SunLight::default();
    let local = [(
        Vec3::new(1.5, 2.0, 0.0),
        Vec3::NEG_Y,
        LocalLight::point(Vec3::new(12.0, 4.0, 2.0), 8.0),
    )];
    let split = shade_surface_split(&surface, &sun, Vec3::Y, &local);

    // GTAO modulates only indirect: `direct` does not take it.
    let ind_full = split.indirect(
        ao_multibounce(1.0, surface.base_color),
        compute_specular_occlusion(0.6, 1.0, 0.4),
    );
    let ind_dark = split.indirect(
        ao_multibounce(0.2, surface.base_color),
        compute_specular_occlusion(0.6, 0.2, 0.4),
    );
    assert!(ind_dark.length() < ind_full.length());
    // Contact shadow modulates only sun direct, leaving local light direct & indirect intact.
    assert!((split.direct(0.0) - (split.local_diffuse + split.local_specular)).length() < 1e-6);
    assert!(split.direct(1.0).length() > split.direct(0.0).length());
}

#[test]
fn froxel_z_bijection_multibounce_and_spot_attenuation() {
    // Multi-bounce AO is never darker than single-bounce AO for any albedo.
    let mb_dark = ao_multibounce(0.4, Vec3::ZERO);
    assert!(mb_dark.x >= 0.4 && mb_dark.y >= 0.4 && mb_dark.z >= 0.4);
    assert!(compute_specular_occlusion(0.6, 1.0, 0.4) > compute_specular_occlusion(0.6, 0.2, 0.4));

    // Logarithmic froxel Z-slicing bijection across 32 and 64 slices (near = 0.5, far = 800).
    for &(slices, near, far) in &[(32u32, 4.0f32, 800.0f32), (64, 0.5, 800.0)] {
        let zp = compute_z_params(slices, near, far);
        assert!(zp.x.is_finite() && zp.y.is_finite() && zp.z.is_finite());
        for s in 0..slices {
            let d_mid =
                0.5 * (depth_from_z_slice(zp, s as f32) + depth_from_z_slice(zp, (s + 1) as f32));
            assert_eq!(z_slice_from_depth(zp, d_mid, slices), s);
        }
    }

    // Spot attenuation is strictly 0 outside outer cone and positive along axis.
    let spot = LocalLight::spot(Vec3::ONE * 10.0, 20.0, 0.2, 0.45);
    assert!(
        evaluate_local_attenuation(&spot, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y, Vec3::ZERO).1
            > 0.0
    );
    assert_eq!(
        evaluate_local_attenuation(
            &spot,
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::NEG_Y,
            Vec3::new(15.0, 5.0, 0.0)
        )
        .1,
        0.0
    );
}

#[test]
fn area_light_axes_round_at_half_steps_and_recover_from_parallel_inputs() {
    use vela::lighting::cluster::{GpuLocalLight, pack_oct_normal_f32};

    // Probe both sides of all 12-bit rounding boundaries in the upper hemisphere.
    // The original scalar round() is the reference; zero maps to a tie.
    for i in 0..4095 {
        let x = (i as f32 + 0.5) / 4095. * 2. - 1.;
        for u in [x.next_down(), x, x.next_up()] {
            let input = Vec3::new(u, 0., 1. - u.abs());
            let axis = input.normalize();
            let projected = axis.x * (axis.x.abs() + axis.z.abs()).recip();
            let q = ((projected * 0.5 + 0.5) * 4095.).round() as u32;
            assert_eq!(pack_oct_normal_f32(input), ((q << 12) | 2048) as f32);
        }
    }

    for (dir, right, fallback) in [
        (Vec3::Y, Vec3::Y, Vec3::X),
        (Vec3::Z, Vec3::NEG_Z, Vec3::NEG_X),
        (Vec3::ZERO, Vec3::ZERO, Vec3::NEG_X),
        (Vec3::NEG_Z, Vec3::NEG_Y, Vec3::NEG_Y),
    ] {
        let packed = GpuLocalLight::pack_rect_area(Vec3::ZERO, dir, right, Vec3::ONE, 1., 1., 4.);
        assert_eq!(packed.attenuation[3], pack_oct_normal_f32(fallback));
    }
}

#[test]
fn rect_area_radiometry_packing_and_color_management() {
    use vela::lighting::cluster::{GpuLocalLight, pack_oct_normal_f32};
    let rect =
        RectAreaLight::new(Vec3::new(1.0, 0.8, 0.6), 31.415_926, 2.0, 0.5).with_shadows(true);
    let rad = rect.radiance();
    let expected_rad = Vec3::new(1.0, 0.8, 0.6) * (rect.intensity / (std::f32::consts::PI * 1.0));
    assert!((rad - expected_rad).length() < 1e-4);
    assert!(rect.effective_radius() > 1.0);
    assert!(rect.cast_shadow);

    let mut gpu = GpuLocalLight::pack_rect_area(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::NEG_Y,
        Vec3::X,
        rad,
        1.0,
        0.25,
        rect.effective_radius(),
    );
    assert!(gpu.is_rect_area());
    assert_eq!(gpu.shadow_slot(), None);
    gpu.set_shadow_slot(Some(5));
    assert_eq!(gpu.shadow_slot(), Some(5));
    assert_eq!(gpu.attenuation[3], pack_oct_normal_f32(Vec3::X));

    #[cfg(all(feature = "asset-scene", feature = "post"))]
    {
        use vela::asset::components::{ColorManagement, ViewLook, ViewTransform};
        use vela::post::{AgxLook, PostSettings};
        let cm = ColorManagement {
            view_transform: ViewTransform::Agx,
            look: ViewLook::MediumHighContrast,
            exposure: -0.75,
            gamma: 1.05,
        };
        let mut settings = PostSettings::default();
        cm.apply(&mut settings);
        assert_eq!(settings.color.agx, Some(AgxLook::MediumHighContrast));
        assert!(!settings.color.filmic);
        assert_eq!(settings.exposure.compensation_ev, -0.75);
        assert!((settings.color.gamma - 1.05).abs() < 1e-6);
    }
}

#[cfg(feature = "local-shadows")]
#[test]
fn local_shadow_reallocation_priority_and_transform_log_rollover() -> Result<()> {
    use vela::lighting::STAGE_CLUSTERED_LIGHTS;
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let cube = Geometry::box_geometry(0.1, 0.1, 0.1)?;
    let block = scene
        .add("block")
        .at(0., 0., -5.)
        .with(Mesh::new(cube.clone(), Vec3::ONE).as_static())
        .id();
    let lamp = scene
        .add("lamp")
        .with(SpotLight::new(Vec3::ONE, 1., 50., 1., 0.2).with_shadows(true))
        .id();
    let mut view = RenderList::new();
    let mut ex = SceneLightingExtractor::new();
    let mut opts = LightingSettings {
        stages: STAGE_CLUSTERED_LIGHTS,
        ..Default::default()
    };
    opts.local_shadows.budget = 1;
    let capture = |ex: &mut SceneLightingExtractor,
                   scene: &mut Scene,
                   view: &mut RenderList,
                   opts: &LightingSettings|
     -> Result<(), anyhow::Error> {
        view.capture(scene, cam, 640, 360)?;
        ex.extract(scene, view, SunLight::default(), opts, 640, 360);
        ex.confirm_shadows_rendered(1);
        Ok(())
    };
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    assert_eq!(ex.telemetry.local_shadow_cache_hits, 1);
    scene.transform_mut(block)?.position.x = 1.;
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    scene.transform_mut(block)?.position.x = 0.;
    scene.update_world();
    for _ in 0..5 {
        scene.transform_mut(cam)?.position.x += 0.01;
        scene.update_world();
    }
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    assert_ne!(
        ex.local_shadows.dirty_mask, 0,
        "returning to A after the transform log rolls over"
    );
    scene.set_visible(lamp, false)?;
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    scene.set_visible(lamp, true)?;
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    assert_ne!(
        ex.local_shadows.dirty_mask, 0,
        "reallocated atlas has no cached depth"
    );
    let bright = scene
        .add("bright")
        .with(SpotLight::new(Vec3::ONE, 100., 50., 1., 0.2).with_shadows(true))
        .id();
    capture(&mut ex, &mut scene, &mut view, &opts)?;
    assert_eq!(ex.local_shadows.last_owners[0].0 as u32, bright.slot);
    Ok(())
}

#[test]
fn extract_at_keeps_scene_epoch_and_camera_only_move_keeps_table_refreshed_zero() -> Result<()> {
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0.0, 0.0, 5.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(60.0, 0.1, 100.0))
        .id();
    let box_a = scene
        .add("box_a")
        .at(0.0, 0.0, 0.0)
        .with(Mesh::new(
            Geometry::box_geometry(1.0, 1.0, 1.0)?,
            Material::from(Vec3::ONE),
        ))
        .id();
    scene.update_world();

    let mut view = RenderList::new();
    view.extract(&scene, cam, 320, 180)?;
    assert_eq!(view.visible.len(), 1);

    let epoch_before = scene.graph.epoch;
    let caster_ver_before = view.table.caster_version;

    // Look away using an explicit camera world transform without touching the scene node.
    let away = glam::Affine3A::from_rotation_translation(
        Quat::from_rotation_y(std::f32::consts::PI),
        Vec3::new(0.0, 0.0, 5.0),
    );
    view.extract_at(&scene, cam, away, 320, 180)?;
    assert_eq!(
        scene.graph.epoch, epoch_before,
        "extract_at must not bump scene.graph.epoch"
    );
    assert_eq!(view.table.caster_version, caster_ver_before);
    assert_eq!(
        view.visible.len(),
        0,
        "looking away via extract_at should cull box_a"
    );

    // Look right at box_a via extract_at from an offset pose.
    let looking = glam::Affine3A::from_translation(Vec3::new(0.5, 0.0, 5.0));
    view.extract_at(&scene, cam, looking, 320, 180)?;
    assert_eq!(scene.graph.epoch, epoch_before);
    assert_eq!(view.visible.len(), 1);
    assert!((view.eye - Vec3::new(0.5, 0.0, 5.0)).length() < 1e-4);

    // Move mesh -> table.refreshed == 1 and table.dirty == [0].
    scene.transform_mut(box_a)?.position.x = 0.25;
    scene.update_world();
    view.extract(&scene, cam, 320, 180)?;
    assert_eq!(view.table.refreshed, 1);
    assert!(!view.table.dirty.is_empty());

    // Subsequent camera-only move -> table.refreshed == 0 so settled shadows are NOT evicted!
    scene.transform_mut(cam)?.position.x += 0.5;
    scene.update_world();
    view.extract(&scene, cam, 320, 180)?;
    assert_eq!(
        view.table.refreshed, 0,
        "camera-only move must report refreshed == 0"
    );
    assert!(view.table.incremental_move_sync);
    Ok(())
}
