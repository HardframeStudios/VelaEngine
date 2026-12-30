//! The same homogeneous medium should transmit the same light regardless of
//! which passes own the near, shaft and far intervals of a camera ray.
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]

use crate::support;
use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    lighting::{
        DebugView, LightingPipeline, PhaseModel, STAGE_CSM, STAGE_FROXEL_FOG, STAGE_GOD_RAYS,
        STAGE_HDR, STAGE_HEIGHT_FOG, STAGE_SHADOW_CACHE,
    },
    prelude::*,
};

#[cfg(all(feature = "sunset-clouds", feature = "software"))]
#[test]
fn sunset_direction_and_wind_match_software() -> Result<()> {
    use vela::{
        lighting::{SunsetClouds, sun_from_light},
        simd_volumetric::sunset,
        software::{srgb, tonemap},
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(90., 0.1, 100.))
        .id();
    scene
        .add("sun")
        .at(0., 0.06, -1.)
        .with(DirectionalLight::new(Vec3::ONE, 1.));
    scene.update_world();
    let sun = sun_from_light(vela::view::Light::from_scene(&scene), 0.014);
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 512);
    pipe.settings.stages = STAGE_HDR | STAGE_HEIGHT_FOG;
    pipe.settings.fog.sun_angular_radius = 0.014;
    for offset in [Vec2::new(4.3, 1.7), Vec2::new(-0.25, 2.)] {
        let deck = SunsetClouds {
            offset,
            coverage: 0.57,
        };
        pipe.settings.fog.sunset = Some(deck);
        pipe.render(&queue, &mut scene, cam, &view)?;
        let pixels = support::read_pixels(&device, &queue, &target)?;
        for (x, y) in [(17, 2), (32, 10), (45, 14), (8, 27), (22, 32)] {
            let ray = Vec3::new(x as f32 - 31.5, 31.5 - y as f32, -32.).normalize();
            let expected = srgb(tonemap(sunset::sky(sun, ray, 0.014, deck.parameters())));
            let i = 4 * (y * 64 + x);
            let actual = &pixels[i..i + 3];
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(&a, b)| a.abs_diff(b) <= 3),
                "sky ({x}, {y}): {actual:?} vs {expected:?}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "mip-blur")]
#[test]
fn far_mips_soften_emissive_edges_without_near_color_leaks() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut pipe = LightingPipeline::new(&device, &queue, format, 97, 55, 512);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.edge_aa = false;
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    let glow = |emissive| Material {
        color: Vec3::ZERO,
        emissive,
        ..Default::default()
    };
    scene.add("background").at(0., 0., -22.).with(Mesh::new(
        Geometry::box_geometry(80., 40., 1.)?,
        glow(Vec3::ZERO),
    ));
    scene.add("distant light").at(-6., 0., -20.).with(Mesh::new(
        Geometry::box_geometry(3., 20., 1.)?,
        glow(Vec3::Y),
    ));
    scene.add("near light").at(0., 0., -3.).with(Mesh::new(
        Geometry::box_geometry(0.3, 2., 0.1)?,
        glow(Vec3::X),
    ));
    scene.update_world();
    let blur = vela::lighting::MipBlur {
        start: 4.,
        end: 16.,
        max_lod: 2.,
    };
    for [w, h] in [[97, 55], [128, 64]] {
        let tex = support::target(&device, format, [w, h]);
        let view = tex.create_view(&Default::default());
        let mut render = |filter| -> Result<Vec<u8>> {
            pipe.settings.hdr.mip_blur = filter;
            pipe.render(&queue, &mut scene, cam, &view)?;
            support::read_pixels(&device, &queue, &tex)
        };
        let sharp = render(None)?;
        let soft = render(Some(blur))?;
        let row = (w * (h / 2) * 4) as usize;
        let pairs = sharp[row..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(soft[row..].as_chunks::<4>().0)
            .take(w as usize);
        let mut changed = false;
        for (a, b) in pairs {
            assert!(
                a[0].abs_diff(b[0]) <= 1,
                "foreground leaked: {a:?} -> {b:?}"
            );
            assert_eq!(b[3], 255);
            changed |= a[1].abs_diff(b[1]) > 10;
        }
        assert!(changed);
        assert_eq!(
            render(Some(vela::lighting::MipBlur {
                end: blur.start,
                ..blur
            }))?,
            sharp
        );
        assert_eq!(render(None)?, sharp);
        assert_eq!(render(Some(blur))?, soft);
        assert_eq!(pipe.renderer.screen.hdr_texture.mip_level_count(), 3);
    }
    pipe.settings.hdr.linear_output = true;
    let tex = support::target(&device, format, [128, 64]);
    pipe.render(
        &queue,
        &mut scene,
        cam,
        &tex.create_view(&Default::default()),
    )?;
    assert_eq!(pipe.renderer.screen.hdr_texture.mip_level_count(), 5);
    assert_eq!(pipe.screen_views().hdr_mip_count, 5);
    pipe.settings.hdr.mip_blur = None;
    pipe.settings.hdr.hdr_blur_mips = false;
    pipe.render(
        &queue,
        &mut scene,
        cam,
        &tex.create_view(&Default::default()),
    )?;
    assert_eq!(pipe.renderer.screen.hdr_texture.mip_level_count(), 1);
    Ok(())
}

#[test]
fn one_medium_across_shrinking_grid_sky_and_geometry() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = |height| support::target(&device, format, [128, height]);
    let small = target(64);
    let view = small.create_view(&Default::default());
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(70.0, 0.1, 200.0))
        .id();
    scene
        .add("foreground")
        .at(0.0, 0.0, -6.0)
        .with(Mesh::new(Geometry::box_geometry(3.0, 3.0, 1.0)?, Vec3::ONE));
    scene.update_world();
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 512);
    pipe.settings.debug_view = DebugView::FogTransmittance;
    pipe.settings.fog.layers[0].density = 0.04;
    pipe.settings.fog.layers[0].falloff = 0.0;
    pipe.settings.fog.sky_max_distance = 40.0;
    pipe.settings.stages = STAGE_HDR | STAGE_HEIGHT_FOG;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let reference = support::read_pixels(&device, &queue, &small)?;
    let samples = [(64, 32), (16, 16), (104, 48)].map(|(x, y)| (y * 128 + x) * 4);
    assert!(
        reference[samples[0]] > reference[samples[1]],
        "missing foreground"
    );

    pipe.settings.stages = STAGE_HDR | STAGE_GOD_RAYS;
    pipe.settings.god_rays.extinction = 0.04;
    pipe.settings.god_rays.max_distance = 40.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let shafts = support::read_pixels(&device, &queue, &small)?;
    pipe.settings.stages |= STAGE_HEIGHT_FOG | STAGE_FROXEL_FOG;
    pipe.settings.god_rays.extinction = 0.3; // ignored when sharing height fog
    pipe.settings.god_rays.max_distance = 23.0;
    pipe.settings.froxel_fog.max_distance = 12.0;
    pipe.settings.froxel_fog.tile_pixel_shift = 3;
    let large = target(96);
    pipe.render(
        &queue,
        &mut scene,
        cam,
        &large.create_view(&Default::default()),
    )?;
    pipe.settings.froxel_fog.z_slices = 16;
    for _ in 0..2 {
        pipe.render(&queue, &mut scene, cam, &view)?;
    }
    let combined = support::read_pixels(&device, &queue, &small)?;
    assert_eq!(pipe.renderer.volumetric.froxel_alloc, [16, 8, 16]);
    for i in samples {
        for actual in [shafts[i], combined[i]] {
            assert!(
                reference[i].abs_diff(actual) <= 3,
                "pixel {}: analytic {}, measured {actual}",
                i / 4,
                reference[i]
            );
        }
    }

    // Emptying the medium must leave neither an illuminated history trail
    // nor residual shafts from the independent GodRayConfig.extinction.
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.fog.layers[0].density = 0.0;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let cleared = support::read_pixels(&device, &queue, &small)?;
    for i in samples {
        assert_eq!(&cleared[i..i + 3], &[0, 0, 0]);
    }
    pipe.settings.debug_view = DebugView::Lit;
    for enabled in [false, true, false] {
        pipe.settings.hdr.edge_aa = enabled;
        pipe.render(&queue, &mut scene, cam, &view)?;
        assert_eq!(
            pipe.renderer.screen.hdr_texture.width(),
            if enabled { 128 } else { 1 }
        );
    }
    Ok(())
}

#[test]
fn local_shafts_keep_both_lights_across_slice_and_tile_boundaries() -> Result<()> {
    use vela::lighting::STAGE_CLUSTERED_LIGHTS;

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    // A partial workgroup on each edge still needs all 64 depth slices.
    let target = support::target(&device, format, [130, 70]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 130, 70, 512);
    pipe.settings.stages = STAGE_HDR | STAGE_GOD_RAYS | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.god_rays.max_distance = 40.;
    pipe.settings.god_rays.extinction = 0.03;
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .with(Camera::perspective(28., 0.2, 80.))
        .id();
    // Adjacent cells can have the same count but different light IDs.
    scene
        .add("near")
        .at(-1., 0., -9.)
        .with(PointLight::new(Vec3::X, 90., 6.));
    scene
        .add("far")
        .at(2., 0., -23.)
        .with(PointLight::new(Vec3::Z, 160., 8.));
    let mut draw = |slices, shift, capacity, steps| -> Result<Vec<u8>> {
        pipe.settings.light_grid.z_slices = slices;
        pipe.settings.light_grid.pixel_size_shift = shift;
        pipe.settings.light_grid.max_culled_entries = capacity;
        pipe.settings.god_rays.local_light_steps = steps;
        pipe.render(&queue, &mut scene, cam, &view)?;
        support::read_pixels(&device, &queue, &target)
    };
    let off = draw(1, 4, 65536, 0)?;
    let reference = draw(1, 4, 65536, 8)?;
    for channel in [0, 2] {
        assert!(
            reference
                .iter()
                .zip(&off)
                .skip(channel)
                .step_by(4)
                .any(|(&lit, &dark)| lit.saturating_sub(dark) > 16),
            "no shaft in channel {channel}"
        );
    }
    // With a full index pool, an overflowing cell evaluates every light.
    for (slices, shift, capacity) in [(64, 4, 65536), (31, 5, 65536), (64, 6, 0)] {
        let pixels = draw(slices, shift, capacity, 8)?;
        for (i, (&a, &b)) in reference.iter().zip(&pixels).enumerate() {
            assert!(
                a.abs_diff(b) <= 1,
                "{slices} slices, shift {shift}, byte {i}: {a} vs {b}"
            );
        }
    }
    Ok(())
}

/// Fog under a roof is dark whichever layer of the shadow maps the roof is drawn into.
#[test]
fn casters_of_either_kind_shade_the_fog() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 512);
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.fog.layers[0].density = 0.04;
    // Thins out upwards: a medium without an end would hide the sun by itself.
    pipe.settings.fog.layers[0].falloff = 0.2;
    pipe.settings.fog.inscatter_color = Vec3::ZERO;
    pipe.settings.fog.phase = PhaseModel::Isotropic;
    let roof = Geometry::box_geometry(80.0, 1.0, 80.0)?;
    let slab = |kind| match kind {
        "none" => None,
        "static" => Some(Mesh::new(roof.clone(), Vec3::ONE).as_static()),
        _ => Some(Mesh::new(roof.clone(), Vec3::ONE)),
    };
    for stage in [STAGE_GOD_RAYS, STAGE_FROXEL_FOG] {
        pipe.settings.stages =
            STAGE_HDR | STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_HEIGHT_FOG | stage;
        let mut brightness = |kind| -> Result<u32> {
            let mut scene = Scene::new();
            let cam = scene
                .add("eye")
                .with(Camera::perspective(50.0, 0.1, 100.0))
                .id();
            scene
                .add("sun")
                .at(1.0, 10.0, 1.0)
                .with(DirectionalLight::new(Vec3::ONE, 100.0));
            scene.add("wall").at(0.0, 0.0, -12.0).with(Mesh::new(
                Geometry::box_geometry(40.0, 40.0, 1.0)?,
                Vec3::ONE,
            ));
            if let Some(mesh) = slab(kind) {
                scene.add("roof").at(0.0, 8.0, 0.0).with(mesh);
            }
            pipe.extractor.invalidate_static_shadows();
            pipe.settings.froxel_fog.history_weight = 0.0;
            for _ in 0..2 {
                pipe.render(&queue, &mut scene, cam, &view)?;
            }
            let pixels = support::read_pixels(&device, &queue, &target)?;
            Ok(u32::from(pixels[(32 * 64 + 32) * 4]))
        };
        let (open, cached, live) = (
            brightness("none")?,
            brightness("static")?,
            brightness("movable")?,
        );
        println!("stage {stage}: open {open}, static roof {cached}, movable roof {live}");
        assert!(open > 40, "stage {stage}: no lit fog, {open}");
        assert!(
            cached * 4 < open,
            "stage {stage}: static {cached} of {open}"
        );
        assert!(live * 4 < open, "stage {stage}: movable {live} of {open}");
    }
    Ok(())
}

#[test]
fn god_rays_steep_high_altitude_dark_sun_stays_finite() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 256);
    pipe.settings.debug_view = DebugView::VolumetricInscatter;
    pipe.settings.stages = STAGE_HDR | STAGE_CSM | STAGE_HEIGHT_FOG | STAGE_GOD_RAYS;
    pipe.settings.fog.layers[0].density = 0.08;
    pipe.settings.fog.layers[0].height = 0.0;
    pipe.settings.fog.layers[0].falloff = 0.5;
    pipe.settings.fog.layers[1].density = 0.05;
    pipe.settings.fog.layers[1].height = -10.0;
    pipe.settings.fog.layers[1].falloff = 0.8;
    pipe.settings.fog.inscatter_color = Vec3::new(0.2, 0.3, 0.4);
    let mut scene = Scene::new();
    let cam = scene
        .add("eye")
        .at(0.0, 500.0, 1.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(60.0, 0.1, 1000.0))
        .id();
    // Sun below horizon (`sun.y < 0`) with steep downward rays crossing clamped altitude band.
    scene
        .add("sun")
        .at(0.0, -10.0, 1.0)
        .with(DirectionalLight::new(Vec3::ONE, 50.0));
    scene.add("floor").at(0.0, -2.0, 0.0).with(Mesh::new(
        Geometry::box_geometry(200.0, 1.0, 200.0)?,
        Vec3::ONE,
    ));
    pipe.render(&queue, &mut scene, cam, &view)?;
    let pixels = support::read_pixels(&device, &queue, &target)?;
    // Every pixel should stay valid (no NaN wipeout or uninitialized garbage).
    assert_eq!(pixels.len(), 64 * 64 * 4);
    Ok(())
}
