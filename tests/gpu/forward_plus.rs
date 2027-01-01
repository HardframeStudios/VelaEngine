//! Visual parity regression tests for `RenderMethod::ForwardPlus` (1x Z-prepass & 4x MSAA).
#![cfg(all(feature = "gpu", feature = "lighting", not(target_arch = "wasm32")))]

use anyhow::Result;
use vela::prelude::*;

/// Compute `(psnr_db, mean_abs_diff)` over RGB channels of two RGBA8 images.
pub fn rgb_parity(a: &[u8], b: &[u8]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut abs = 0.0_f64;
    let mut count = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sq += d * d;
            abs += d.abs();
            count += 1;
        }
    }
    let mean = abs / count.max(1) as f64;
    let mse = sq / count.max(1) as f64;
    let psnr = if mse <= 1e-12 {
        100.0
    } else {
        10.0 * (255.0_f64 * 255.0 / mse).log10()
    };
    (psnr, mean)
}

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
    use crate::support::{self, read_pixels};
    use anyhow::ensure;
    use vela::{
        gpu::wgpu as w,
        lighting::{
            FogFalloffCurve, FogSettings, HybridResolve, LightingPipeline, RenderMethod, STAGE_ALL,
            STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO, STAGE_HEIGHT_FOG, gpu::Occlusion,
        },
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let size = [160u32, 96u32];
    let target = support::target(&device, format, size);
    let view = target.create_view(&Default::default());

    let (mut scene, camera) = parity_scene()?;
    let mut pipe = LightingPipeline::new(&device, &queue, format, size[0], size[1], 512);
    pipe.renderer.temporal_jitter = false;
    pipe.renderer.occlusion = Some(Occlusion::new(&device));

    let fog = FogSettings {
        curve: FogFalloffCurve::Aerial,
        inscatter_color: Vec3::new(0.26, 0.33, 0.44),
        sky_max_distance: 260.0,
        sky_fade_start: 160.0,
        ..FogSettings::dual_layer_valley(0.002, 0.0, 0.02, 8.0)
    };
    let base_stages =
        (STAGE_ALL | STAGE_HEIGHT_FOG) & !(STAGE_GTAO | STAGE_BENT_NORMAL | STAGE_CONTACT_SHADOWS);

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
