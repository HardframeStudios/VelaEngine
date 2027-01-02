#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

#[cfg(feature = "lighting")]
pub mod parity {
    use crate::support::{self, read_pixels, rgb_parity};
    use anyhow::{Result, ensure};
    use vela::{
        gpu::wgpu as w,
        lighting::{
            HybridResolve, LightingPipeline, RenderMethod, STAGE_ALL, STAGE_HEIGHT_FOG,
            gpu::Occlusion,
        },
        prelude::*,
    };

    const W: u32 = 320;
    const H: u32 = 180;
    const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;

    /// Build a sunlit scene with whole meshes, virtualized terrain clusters, and a local light.
    pub fn parity_scene() -> Result<(Scene, Object)> {
        let mut scene = Scene::new();
        scene.background = Vec3::new(0.115, 0.29, 0.54);

        let hills = Geometry::surface(48, 48, |u, v| {
            let (x, z) = ((u - 0.5) * 90.0, (v - 0.5) * 90.0);
            let y = 5.5 * (x * 0.08).sin() * (z * 0.07).cos() - 2.0;
            let slope = Vec3::new(
                -5.5 * 0.08 * (x * 0.08).cos() * (z * 0.07).cos(),
                1.0,
                5.5 * 0.07 * (x * 0.08).sin() * (z * 0.07).sin(),
            );
            Vertex::new(Vec3::new(x, y, z), slope.normalize())
        })?
        .virtualized(32)?;

        scene.add("terrain").with(
            Mesh::new(hills, Color::hex(0x827764))
                .as_static()
                .with_shadows(true)
                .with_clusters_enabled(true),
        );
        scene.add("pillar").at(-3.5, 2.5, -4.0).with(
            Mesh::new(
                Geometry::box_geometry(2.4, 6.0, 2.4)?,
                Material::metal(Color::hex(0xdce2ec), 0.22),
            )
            .as_static()
            .with_shadows(true),
        );
        scene.add("orb").at(3.2, 2.6, -2.5).with(
            Mesh::new(
                Geometry::sphere_geometry(1.5, 24, 16)?,
                Color::hex(0xc9523c),
            )
            .as_static()
            .with_shadows(true),
        );
        scene
            .add("sun")
            .at_position(Vec3::new(0.58, 0.64, 0.50).normalize() * 120.0)
            .with(DirectionalLight::new(Color::hex(0xffcc91), 5.5).with_shadows(true));
        scene.add("sky").with(HemisphereLight::new(
            Vec3::new(0.34, 0.43, 0.62),
            Vec3::new(0.14, 0.10, 0.08),
            1.0,
        ));
        scene
            .add("lamp")
            .at(0.0, 4.5, 1.5)
            .with(PointLight::new(Color::hex(0x46b8ff), 18.0, 18.0));

        let camera = scene
            .add("camera")
            .at(0.0, 8.5, 18.0)
            .look_at(Vec3::new(0.0, 2.0, -4.0))
            .with(Camera::perspective(52.0, 0.2, 300.0))
            .id();
        Ok((scene, camera))
    }

    #[cfg(feature = "render-forward-plus")]
    #[test]
    fn forward_plus_preserves_sun_and_matches_hybrid_fragment_across_modes() -> Result<()> {
        use vela::lighting::{
            FogFalloffCurve, FogSettings, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO,
        };

        let Some(lease) = support::lease() else {
            return Ok(());
        };
        let (device, queue, _pipelines) = lease.open()?;
        let size = [160u32, 96u32];
        let target = support::target(&device, FORMAT, size);
        let view = target.create_view(&Default::default());

        let (mut scene, camera) = parity_scene()?;
        let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, size[0], size[1], 512);
        pipe.renderer.temporal_jitter = false;
        pipe.renderer.occlusion = Some(Occlusion::new(&device));

        let fog = FogSettings {
            curve: FogFalloffCurve::Aerial,
            inscatter_color: Vec3::new(0.26, 0.33, 0.44),
            sky_max_distance: 260.0,
            sky_fade_start: 160.0,
            ..FogSettings::dual_layer_valley(0.002, 0.0, 0.02, 8.0)
        };
        let base_stages = (STAGE_ALL | STAGE_HEIGHT_FOG)
            & !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);

        for edge_aa in [false, true] {
            pipe.settings.fog = fog;
            pipe.settings.hdr.edge_aa = edge_aa;

            // Reference: Hybrid (Fragment resolve, non-HSR) with screen-space GTAO/Contact disabled.
            pipe.settings.stages = base_stages;
            pipe.settings.render_method = RenderMethod::Hybrid;
            pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
            pipe.settings.render_config.hybrid.enable_solid_hsr = false;
            for _ in 0..2 {
                pipe.render(&queue, &mut scene, camera, &view)?;
            }
            let ref_px = read_pixels(&device, &queue, &target)?;

            // Forward+ 1x with STAGE_ALL (GTAO + BentNormal + ContactShadows requested):
            // must clear those stage bits cleanly so sun_vis is never zeroed by 1x1 contact fallback.
            pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
            pipe.settings.render_method = RenderMethod::ForwardPlus;
            pipe.settings.render_config.forward_plus.z_prepass = true;
            pipe.settings.render_config.forward_plus.msaa_samples = 1;
            for _ in 0..2 {
                pipe.render(&queue, &mut scene, camera, &view)?;
            }
            let fp1_all = read_pixels(&device, &queue, &target)?;

            // Forward+ 1x with GTAO/Contact explicitly off must be bit-identical to STAGE_ALL.
            pipe.settings.stages = base_stages;
            pipe.render(&queue, &mut scene, camera, &view)?;
            let fp1_base = read_pixels(&device, &queue, &target)?;
            ensure!(
                fp1_all == fp1_base,
                "edge_aa={edge_aa}: Forward+ STAGE_ALL diverged from non-AO Forward+"
            );

            let (psnr1, mean1) = rgb_parity(&ref_px, &fp1_all);
            let min_psnr1 = if edge_aa { 36.0 } else { 42.0 };
            ensure!(
                psnr1 >= min_psnr1 && mean1 <= 1.5,
                "edge_aa={edge_aa}: Forward+ 1x parity too low (PSNR={psnr1:.2} dB, mean={mean1:.2}/255)"
            );

            // Switch directly from 1x (valid Hi-Z pyramid) to 4x MSAA on a slightly shifted camera:
            // must invalidate Hi-Z before early culling so no virtual clusters disappear.
            pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
            pipe.settings.render_config.forward_plus.msaa_samples = 4;
            pipe.render(&queue, &mut scene, camera, &view)?;
            let fp4 = read_pixels(&device, &queue, &target)?;
            let (psnr4, mean4) = rgb_parity(&ref_px, &fp4);
            ensure!(
                psnr4 >= 26.0 && mean4 <= 4.0,
                "edge_aa={edge_aa}: Forward+ 4x MSAA parity too low (PSNR={psnr4:.2} dB, mean={mean4:.2}/255)"
            );
        }
        Ok(())
    }

    #[test]
    fn all_render_methods_match_reference_and_switch_live_without_errors() -> Result<()> {
        let Some(lease) = support::lease() else {
            return Ok(());
        };
        let (device, queue, _pipelines) = lease.open()?;
        let errors = support::record_uncaptured_errors(&device);

        let (mut scene, cam) = parity_scene()?;
        let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, W, H, 512);
        pipe.renderer.temporal_jitter = false;
        pipe.renderer.occlusion = Some(Occlusion::new(&device));
        pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
        let target = support::target(&device, FORMAT, [W, H]);
        let view = target.create_view(&Default::default());

        let render_once = |pipe: &mut LightingPipeline, scene: &mut Scene| -> Result<Vec<u8>> {
            // Render 2 frames so two-phase Hi-Z settles identically across methods.
            for _ in 0..2 {
                pipe.render(&queue, scene, cam, &view)?;
            }
            read_pixels(&device, &queue, &target)
        };

        // Baseline: Hybrid Exact with fragment resolve and non-HSR prepass.
        pipe.settings.render_method = RenderMethod::Hybrid;
        pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
        pipe.settings.render_config.hybrid.enable_solid_hsr = false;
        let ref_rgba = render_once(&mut pipe, &mut scene)?;

        // Check Hybrid (Auto + HSR) and, when compiled, Hybrid (Compute + HSR).
        let hybrid_checks: &[(&str, HybridResolve, bool, f64)] = &[
            ("Hybrid (Auto + HSR)", HybridResolve::Auto, true, 42.0),
            #[cfg(feature = "render-hybrid")]
            ("Hybrid (Compute + HSR)", HybridResolve::Compute, true, 42.0),
        ];

        for &(label, resolve, hsr, min_psnr) in hybrid_checks {
            pipe.settings.render_method = RenderMethod::Hybrid;
            pipe.settings.render_config.hybrid.resolve = resolve;
            pipe.settings.render_config.hybrid.enable_solid_hsr = hsr;
            let img = render_once(&mut pipe, &mut scene)?;
            let (psnr, mean) = rgb_parity(&ref_rgba, &img);
            ensure!(
                psnr >= min_psnr,
                "{label} PSNR {psnr:.2} dB < {min_psnr:.1} dB (mean diff {mean:.2}/255)"
            );
        }

        // Check Forward+ (1x Z-prepass & 4x MSAA) against Hybrid (Fragment) without screen-space AO/contact.
        #[cfg(feature = "render-forward-plus")]
        {
            use vela::lighting::{STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO};

            let base_stages = (STAGE_ALL | STAGE_HEIGHT_FOG)
                & !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);
            pipe.settings.stages = base_stages;
            pipe.settings.render_method = RenderMethod::Hybrid;
            pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
            pipe.settings.render_config.hybrid.enable_solid_hsr = false;
            let base_ref = render_once(&mut pipe, &mut scene)?;

            pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
            for (msaa, min_psnr) in [(1, 42.0), (4, 26.0)] {
                pipe.settings.render_method = RenderMethod::ForwardPlus;
                pipe.settings.render_config.forward_plus.z_prepass = true;
                pipe.settings.render_config.forward_plus.msaa_samples = msaa;
                let img = render_once(&mut pipe, &mut scene)?;
                let (psnr, mean) = rgb_parity(&base_ref, &img);
                ensure!(
                    psnr >= min_psnr,
                    "ForwardPlus {msaa}x PSNR {psnr:.2} dB < {min_psnr:.1} dB (mean diff {mean:.2}/255)"
                );
            }
        }

        // Real-time frame-by-frame live switching across Hybrid sub-paths and every compiled method.
        pipe.settings.stages = STAGE_ALL | STAGE_HEIGHT_FOG;
        for _ in 0..2 {
            pipe.settings.render_method = RenderMethod::Hybrid;
            pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
            pipe.settings.render_config.hybrid.enable_solid_hsr = false;
            pipe.render(&queue, &mut scene, cam, &view)?;

            pipe.settings.render_config.hybrid.resolve = HybridResolve::Auto;
            pipe.settings.render_config.hybrid.enable_solid_hsr = true;
            pipe.render(&queue, &mut scene, cam, &view)?;

            #[cfg(feature = "render-hybrid")]
            {
                pipe.settings.render_config.hybrid.resolve = HybridResolve::Compute;
                pipe.settings.render_config.hybrid.enable_solid_hsr = true;
                pipe.render(&queue, &mut scene, cam, &view)?;
            }

            #[cfg(feature = "render-forward-plus")]
            for msaa in [1, 4] {
                pipe.settings.render_method = RenderMethod::ForwardPlus;
                pipe.settings.render_config.forward_plus.z_prepass = true;
                pipe.settings.render_config.forward_plus.msaa_samples = msaa;
                pipe.render(&queue, &mut scene, cam, &view)?;
            }

            for &method in RenderMethod::all_available() {
                pipe.settings.render_method = method;
                pipe.render(&queue, &mut scene, cam, &view)?;
            }
        }
        let _ = read_pixels(&device, &queue, &target);

        support::check_errors(&errors)
    }
}

/// `RenderMethod::Hybrid` with `HybridResolve::Compute` falling back to `vis_resolve` with an
/// active `SurfaceShader` on an SDR target must tonemap into the target rather than outputting raw
/// HDR.
#[cfg(all(
    feature = "surface-shader",
    feature = "glsl",
    feature = "render-hybrid",
    feature = "texture-rgba8"
))]
#[test]
pub fn hybrid_compute_surface_shader_sdr_matches_fragment_resolve() -> anyhow::Result<()> {
    use crate::support::{self, read_pixels};
    use anyhow::ensure;
    use vela::{
        gpu::wgpu as w,
        lighting::{
            HybridResolve, HybridTuning, LightingPipeline, RenderMethod, STAGE_HDR,
            gpu_surface::SurfaceInputs, surface_shader::SurfaceShader,
        },
        prelude::*,
        texture::{Texture, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = support::record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let shader = SurfaceShader::compile(
        "Surface app_surface(Surface s, uint id) { s.base.rgb *= vec3(0.9, 0.5, 0.3); return s; }",
    )?;
    let params = device.create_buffer(&w::BufferDescriptor {
        label: Some("h4 params"),
        size: 16,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mask = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8Unorm,
            mip_count: 1,
        },
        &[&[255u8; 16]],
    )?;
    let inputs = SurfaceInputs {
        params,
        maps: mask.view.clone(),
        sampler: mask.sampler.clone(),
    };

    let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 64, 64);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = false;
    pipe.settings.hdr.edge_aa = false;
    pipe.settings.render_method = RenderMethod::Hybrid;
    pipe.settings.render_config.hybrid.tuning = HybridTuning::Tiled;
    pipe.renderer.set_surface_shader(Some((&shader, inputs)));

    let mut scene = Scene::new();
    scene.background = Vec3::new(0.15, 0.25, 0.45);
    let mut mesh = Mesh::new(Geometry::sphere_geometry(1.2, 24, 16)?, 0xffffff);
    mesh.surface_detail = SurfaceDetail::App(0);
    scene.add("sphere").with(mesh);
    scene
        .add("sun")
        .at(2., 3., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 6.0));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.2), 0.6));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [96, 64]);
    let view = target.create_view(&Default::default());

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
    pipe.settings.render_config.hybrid.enable_solid_hsr = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let ref_px = read_pixels(&device, &queue, &target)?;

    for resolve in [HybridResolve::Compute, HybridResolve::Auto] {
        pipe.settings.render_config.hybrid.resolve = resolve;
        pipe.settings.render_config.hybrid.enable_solid_hsr = true;
        pipe.render(&queue, &mut scene, cam, &view)?;
        let got = read_pixels(&device, &queue, &target)?;
        let psnr = support::rgb_parity(&ref_px, &got).0;
        ensure!(
            psnr >= 40.0,
            "Hybrid ({resolve:?}) + surface-shader SDR PSNR {psnr:.2} dB < 40 dB (raw-HDR blowout)"
        );
    }
    support::check_errors(&errors)
}

/// `RenderMethod::Hybrid` with `HybridResolve::Compute` must keep the 3D light grid populated
/// so late transparent surfaces reading `cell_headers` / `cell_indices` receive local lights.
#[cfg(all(
    feature = "render-hybrid",
    feature = "clustered-lights",
    feature = "hdr-transparency",
    feature = "texture-rgba8"
))]
#[test]
pub fn hybrid_compute_transparent_receives_local_light() -> anyhow::Result<()> {
    use crate::support::{self, read_pixels};
    use anyhow::ensure;
    use vela::{
        gpu::wgpu as w,
        lighting::{
            HybridResolve, HybridTuning, LightingPipeline, RenderMethod, STAGE_CLUSTERED_LIGHTS,
            STAGE_HDR,
        },
        prelude::*,
        texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = support::record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let tex = Texture::upload(
        &device,
        &queue,
        TextureLayout {
            size: w::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&[255u8, 255, 255, 200].repeat(4)],
    )?;
    let table = MaterialTable::new(
        tex,
        [PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Blend,
            opacity: 0.8,
            ..Default::default()
        }],
    );

    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.render_method = RenderMethod::Hybrid;
    pipe.settings.render_config.hybrid.tuning = HybridTuning::Tiled;
    pipe.set_materials(table)?;

    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("backdrop")
        .at(0., 0., -1.5)
        .with(Mesh::new(Geometry::plane_geometry(5., 5.)?, 0x303030));
    scene
        .add("glass")
        .with(Mesh::new(Geometry::plane_geometry(3., 3.)?, 0xffffff).with_material_id(0));
    scene
        .add("lamp")
        .at(0., 0., 1.2)
        .with(PointLight::new(Vec3::new(1.0, 0.4, 0.2), 18.0, 10.0));
    let cam = scene
        .add("cam")
        .at(0., 0., 4.)
        .with(Camera::perspective(45., 0.1, 20.))
        .id();
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Fragment;
    pipe.settings.render_config.hybrid.enable_solid_hsr = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let ref_px = read_pixels(&device, &queue, &target)?;

    pipe.settings.render_config.hybrid.resolve = HybridResolve::Compute;
    pipe.settings.render_config.hybrid.enable_solid_hsr = true;
    pipe.render(&queue, &mut scene, cam, &view)?;
    let compute_px = read_pixels(&device, &queue, &target)?;

    let c = (32 * 64 + 32) * 4;
    let psnr = support::rgb_parity(&ref_px, &compute_px).0;
    ensure!(
        compute_px[c] > 80 && psnr >= 45.0,
        "Hybrid (Compute) transparent missed local light: center={:?} vs ref={:?}, PSNR={psnr:.2}",
        &compute_px[c..c + 4],
        &ref_px[c..c + 4]
    );
    support::check_errors(&errors)
}

/// Decals need the surface ids. From the second frame of a view on they come with the prepass of
/// Forward+, not from drawing the scene once more, and the picture stays the same.
#[cfg(all(
    feature = "lighting",
    feature = "decals",
    feature = "render-forward-plus",
    feature = "post"
))]
#[test]
pub fn forward_plus_expects_decals_where_the_last_frame_had_them() -> anyhow::Result<()> {
    use crate::support::{self, read_pixels};
    use vela::{
        gpu::wgpu as w,
        lighting::{
            DecalInstance, HdrDecalsConfig, HdrDecalsPass, LightingPipeline, RenderMethod,
            STAGE_HDR,
        },
        post::PostSettings,
        prelude::*,
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&device, format, [96, 64]);
    let view = target.create_view(&Default::default());
    let decal = DecalInstance::from_surface(
        Vec3::ZERO,
        Vec3::Z,
        Vec3::X,
        Vec3::new(2., 2., 0.6),
        [0.9, 0.1, 0.1, 0.9],
    );
    for samples in [1, 4] {
        for taa in [false, true] {
            let mut pipe = LightingPipeline::new(&device, &queue, format, 96, 64, 64);
            pipe.settings.stages = STAGE_HDR;
            pipe.settings.render_method = RenderMethod::ForwardPlus;
            pipe.settings.render_config.forward_plus.msaa_samples = samples;
            let mut post = PostSettings::linear();
            post.temporal.feedback = if taa { 0.9 } else { 0. };
            pipe.enable_post(post);
            let mut decals = HdrDecalsPass::new(&device, &pipe.renderer.lit_bgl, 4);
            decals.prepare(&device, &queue, &[decal], HdrDecalsConfig::default());
            let mut scene = Scene::new();
            scene
                .add("sky")
                .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
            let wall = Mesh::new(Geometry::box_geometry(6., 4., 0.2)?, Vec3::splat(0.5));
            scene.add("wall").at(0., 0., -0.1).with(wall);
            let mut camera = |x: f32| {
                let camera = scene.add("camera").at(x, 0., 4.);
                camera.with(Camera::perspective(50., 0.1, 20.)).id()
            };
            let cameras = [camera(0.), camera(0.5)];
            let mut first = None;
            // Camera, whether it draws decals, whether the ids are there before them.
            for (frame, (eye, draws, expected)) in [
                (0, true, taa),
                (0, true, true),
                // A view without decals between two that have them.
                (1, false, false),
                (0, true, true),
                (0, false, true),
                (0, false, false),
                (0, true, false),
            ]
            .into_iter()
            .enumerate()
            {
                let mut ready = false;
                pipe.capture_view(&mut scene, cameras[eye], &view)?;
                pipe.render_captured_with_effects(
                    &queue,
                    &mut scene,
                    cameras[eye],
                    &view,
                    (
                        |_, _| Ok(()),
                        |pipe, _, encoder| {
                            ready = !pipe.renderer.lacks_surface_ids();
                            if draws {
                                pipe.draw_decals_hdr(&mut decals, encoder, 1);
                            }
                        },
                    ),
                    |_| {},
                )?;
                let case = format!("{samples}x, TAA {taa}, frame {frame}");
                anyhow::ensure!(ready == expected, "{case}: ids before the decals: {ready}");
                if draws && !taa {
                    let pixels = read_pixels(&device, &queue, &target)?;
                    let middle = (32 * 96 + 48) * 4;
                    let [r, g] = [pixels[middle], pixels[middle + 1]];
                    anyhow::ensure!(r > g.saturating_add(30), "{case}: no decal, {r} {g}");
                    let first = first.get_or_insert_with(|| pixels.clone());
                    anyhow::ensure!(*first == pixels, "{case}: another picture");
                }
            }
        }
    }
    Ok(())
}

/// God rays and froxel fog end at a wall on every path of Forward+, at odd sizes too, whichever
/// way the depth under MSAA is read.
#[cfg(all(
    feature = "lighting",
    feature = "render-forward-plus",
    feature = "volumetric-fog"
))]
#[test]
pub fn forward_plus_rays_end_at_the_scene() -> anyhow::Result<()> {
    use crate::support::{self, read_pixels};
    use vela::{
        gpu::wgpu as w,
        lighting::{
            FogSettings, LightingPipeline, RenderMethod, STAGE_CSM, STAGE_FROXEL_FOG,
            STAGE_GOD_RAYS, STAGE_HDR,
        },
        prelude::*,
    };
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let errors = support::record_uncaptured_errors(&device);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let size = [161, 91];
    let target = support::target(&device, format, size);
    let view = target.create_view(&Default::default());

    let mut scene = Scene::new();
    let wall = Geometry::box_geometry(6., 40., 0.2)?;
    let roof = Geometry::box_geometry(60., 0.2, 20.)?;
    let wall = (scene.add("wall").at(-3., 0., 0.))
        .with(Mesh::new(wall, 0x808080))
        .id();
    (scene.add("roof").at(0., 6., 10.2)).with(Mesh::new(roof, 0x808080).with_shadows(true));
    (scene.add("sun").at(0., 10., 0.1))
        .with(DirectionalLight::new(Vec3::ONE, 200.).with_shadows(true));
    let cam = (scene.add("cam").at(0., 0., 4.))
        .with(Camera::perspective(45., 0.1, 200.))
        .id();

    let mut pipe = LightingPipeline::new(&device, &queue, format, size[0], size[1], 64);
    pipe.settings.render_method = RenderMethod::ForwardPlus;
    pipe.settings.fog = FogSettings::from_koschmieder_visibility(60., Vec3::ONE);
    pipe.settings.god_rays.intensity = 3.;
    pipe.settings.froxel_fog.history_weight = 0.;
    for fog in [0, STAGE_FROXEL_FOG] {
        let mut wanted = Vec::new();
        for (samples, z_prepass, reads) in [
            (1, true, false),
            (4, true, true),
            (4, true, false),
            (4, false, false),
            (1, false, false),
        ] {
            pipe.settings.render_config.forward_plus.msaa_samples = samples;
            pipe.settings.render_config.forward_plus.z_prepass = z_prepass;
            pipe.settings.stages = STAGE_HDR | STAGE_CSM | STAGE_GOD_RAYS | fog;
            // The first frame makes the state of the method.
            for _ in 0..2 {
                pipe.render(&queue, &mut scene, cam, &view)?;
                if let Some(state) = &mut pipe.renderer.forward_plus {
                    state.reads_msaa_depth = reads;
                }
            }
            let pixels = read_pixels(&device, &queue, &target)?;
            // Away from the edge of the wall, where MSAA may differ.
            let far = |i: usize| (i / 4 % size[0] as usize).abs_diff(80) > 3;
            let worst = (pixels.iter().zip(&wanted).enumerate())
                .filter(|(i, _)| far(*i))
                .map(|(_, (a, b)): (usize, (&u8, &u8))| a.abs_diff(*b))
                .max();
            anyhow::ensure!(
                worst.unwrap_or(0) <= 4,
                "fog {fog}, {samples} samples, prepass {z_prepass}, reads {reads}: off by {worst:?}"
            );
            if wanted.is_empty() {
                wanted = pixels;
            }
        }
    }

    // The wall leaves only the last column free. It has no pair to be halved with.
    scene.transform_mut(wall)?.position.x = 2.824 - 3.;
    pipe.settings.stages = STAGE_HDR | STAGE_CSM | STAGE_GOD_RAYS;
    pipe.settings.render_config.forward_plus.z_prepass = true;
    let mut last = [0_u8; 2];
    for (last, samples) in last.iter_mut().zip([1, 4]) {
        pipe.settings.render_config.forward_plus.msaa_samples = samples;
        for _ in 0..2 {
            if let Some(state) = &mut pipe.renderer.forward_plus {
                state.reads_msaa_depth = true;
            }
            pipe.render(&queue, &mut scene, cam, &view)?;
        }
        let pixels = read_pixels(&device, &queue, &target)?;
        let end = (size[1] / 2 * size[0] + size[0] - 1) as usize * 4;
        *last = pixels[end];
    }
    anyhow::ensure!(last[0].abs_diff(last[1]) <= 8, "the last column: {last:?}");
    support::check_errors(&errors)
}
