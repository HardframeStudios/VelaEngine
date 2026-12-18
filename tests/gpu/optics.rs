#![cfg(feature = "transmission")]
use vela::{optics::Lens, prelude::*};

#[test]
fn absorption_and_shadow_chord() -> anyhow::Result<()> {
    let transmittance = Vec3::new(0.25, 0.5, 1.);
    let glass = Dielectric::default().attenuate(transmittance, 4.);
    let world = Affine3A::from_scale_rotation_translation(
        Vec3::new(1., 2., 3.),
        Quat::IDENTITY,
        Vec3::Y * 3.,
    );
    let lens = Lens::new(world, glass).ok_or_else(|| anyhow::anyhow!("invalid lens"))?;
    let rows = lens.shadow(Vec3::Y, 0.);
    assert!((rows[2][3] + 1.5).abs() < 1e-5);
    assert!(
        (Vec4::from(rows[3]).truncate() * -2.)
            .exp()
            .abs_diff_eq(transmittance, 1e-5)
    );
    assert!(Lens::new(Affine3A::from_scale(Vec3::ZERO), glass).is_none());
    assert!(lens.gpu(Mat4::from_translation(Vec3::X * 4.)).is_none());
    Ok(())
}
#[cfg(feature = "caustics")]
#[test]
fn packet_agrees_with_scalar_and_rejects_tir() -> anyhow::Result<()> {
    use vela::optics::photons::Receiver;
    let receiver = Receiver {
        resolution: 31,
        ..Default::default()
    };
    let glass = Dielectric {
        focus: 1.,
        ior: 1.65,
        ..Default::default()
    };
    let world = Affine3A::from_scale_rotation_translation(
        Vec3::new(0.64, 1.2, 0.9),
        Quat::from_rotation_z(0.45),
        Vec3::Y * 2.,
    );
    let lens = Lens::new(world, glass).ok_or_else(|| anyhow::anyhow!("invalid lens"))?;
    let mut scalar = Vec::with_capacity(1024);
    let mut packet = Vec::with_capacity(1024);
    receiver.trace::<f32>(lens, Vec3::Y, &mut scalar);
    receiver.trace::<Vec4>(lens, Vec3::Y, &mut packet);
    assert!(!packet.is_empty() && packet.len() < 800);
    assert_eq!(packet.len(), scalar.len());
    for (a, b) in scalar.iter().zip(&packet) {
        assert!(Vec4::from(a.center).abs_diff_eq(b.center.into(), 1e-4));
        assert!(a.center[2] > 0.);
        assert!(Vec4::from(a.flux).abs_diff_eq(b.flux.into(), 1e-5));
        assert!(a.flux[3] > 0.);
    }
    // The widest lanes of this CPU emit the photons of the four-lane packets bit for
    // bit, also when the last packet of a row is only half inside the aperture.
    for resolution in [31, 36] {
        let receiver = Receiver {
            resolution,
            ..Default::default()
        };
        let (mut packet, mut wide) = (Vec::with_capacity(2048), Vec::with_capacity(2048));
        receiver.trace::<Vec4>(lens, Vec3::Y, &mut packet);
        receiver.trace_wide(lens, Vec3::Y, &mut wide);
        let bits = |p: &vela::optics::photons::Photon| {
            (p.center.map(f32::to_bits), p.flux.map(f32::to_bits))
        };
        assert!(!wide.is_empty());
        assert!(wide.iter().map(bits).eq(packet.iter().map(bits)));
    }
    Ok(())
}

/// A unity-index lens is an analytically solvable color filter. This also
/// checks the orthographic path, stale state after hiding a lens, and reverse Z.
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[test]
fn closed_volume_transmits_hdr_and_respects_opaque_depth() -> anyhow::Result<()> {
    use vela::{
        gpu::wgpu as w,
        lighting::{LightingPipeline, STAGE_HDR},
    };
    let Some(lease) = crate::support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut pipe = LightingPipeline::new(&device, &queue, format, 33, 33, 32);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.hdr.enabled = true;
    pipe.settings.hdr.linear_output = true;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 20000.))
        .id();
    let quad = Geometry::plane_geometry(3., 3.)?;
    scene
        .add("backlight")
        .at(0., 0., -2.)
        .with(Mesh::new(quad.clone(), Material::glow(Vec3::ONE)));
    let glass = Dielectric {
        ior: 1.,
        ..Default::default()
    }
    .attenuate(Vec3::new(0.25, 0.5, 1.), 2.);
    let id = scene.add("filter").with(glass).id();
    let target = crate::support::target(&device, format, [33, 33]).create_view(&Default::default());
    let filtered = [0x3400, 0x3800, 0x3c00];
    for (step, expected) in [filtered, [0x3c00; 3], filtered, [0, 0x3c00, 0]]
        .into_iter()
        .enumerate()
    {
        scene.set_visible(id, step != 1)?;
        // At 10,000 radii the old squared-range discriminant rounds to zero.
        scene.transform_mut(camera)?.position.z = if step == 2 { 10000. } else { 4. };
        if step == 3 {
            scene
                .add("foreground")
                .at(0., 0., 2.)
                .with(Mesh::new(quad.clone(), Material::glow(Vec3::Y)));
        }
        pipe.render(&queue, &mut scene, camera, &target)?;
        #[cfg(feature = "transmission-shadows")]
        assert_eq!(pipe.renderer.optical_shadows.count[0], u32::from(step != 1));
        let hdr = &pipe.renderer.screen.hdr_texture;
        let pixels: [u8; 8] = crate::support::read_texel(&device, &queue, hdr, [16, 16])?;
        let rgb: [u16; 3] =
            std::array::from_fn(|i| u16::from_le_bytes([pixels[2 * i], pixels[2 * i + 1]]));
        assert!(
            rgb.iter().zip(expected).all(|(v, e)| v.abs_diff(e) < 5),
            "step {step}: {rgb:x?}"
        );
    }
    Ok(())
}
