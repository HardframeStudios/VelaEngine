use crate::support;
use anyhow::Result;
use vela::{
    gpu::wgpu as w,
    lighting::{
        CameraSliceInput, DebugView, LightingPipeline, NeuralLighting, NeuralStatus,
        STAGE_FROXEL_FOG, STAGE_HDR, glam::Affine3A,
    },
    onnx::{Target, half::f16},
    prelude::*,
};

#[test]
fn external_volume_replaces_dispatch_then_restores_the_native_pass() -> Result<()> {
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
        .with(Camera::perspective(70., 0.1, 200.))
        .id();
    scene
        .add("wall")
        .at(0., 0., -10.)
        .with(Mesh::new(Geometry::box_geometry(10., 10., 2.)?, Vec3::ONE));
    let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 512);
    pipe.settings.stages = STAGE_HDR;
    pipe.settings.debug_view = DebugView::FogTransmittance;
    // No runtime, no NPU, or a provider rejecting the graph must be nonfatal
    // for Auto. A forced provider cannot silently report the native result.
    let invalid = NeuralLighting {
        model: Some([0u8; 8].into()),
        ..Default::default()
    };
    let strict = NeuralLighting {
        target: Target::Npu,
        ..invalid.clone()
    };
    assert!(pipe.enable_neural_lighting(strict).is_err());
    assert_eq!(pipe.settings.stages, STAGE_HDR);
    assert!(matches!(
        pipe.enable_neural_lighting(invalid)?,
        NeuralStatus::Fallback(_)
    ));
    assert!(pipe.settings.stage_enabled(STAGE_FROXEL_FOG));
    pipe.render(&queue, &mut scene, cam, &view)?;
    let stock = support::read_pixels(&device, &queue, &target)?;
    assert!(pipe.renderer.volumetric.history_valid);
    pipe.disable_neural_lighting();
    assert_eq!(pipe.settings.stages, STAGE_HDR);
    pipe.settings.set_stage(STAGE_FROXEL_FOG, true);
    let texture = device.create_texture(&w::TextureDescriptor {
        label: Some("test external fog"),
        size: w::Extent3d {
            width: 3,
            height: 5,
            depth_or_array_layers: 64,
        },
        dimension: w::TextureDimension::D3,
        format: w::TextureFormat::Rgba16Float,
        mip_level_count: 1,
        sample_count: 1,
        view_formats: &[],
        usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
    });
    let pixels = [[f16::from_f32(0.1); 4]; 3 * 5 * 64];
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&pixels),
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(24),
            rows_per_image: Some(5),
        },
        texture.size(),
    );
    pipe.renderer
        .set_external_froxels(Some(texture.create_view(&Default::default())));
    assert!(pipe.enable_neural_lighting(Default::default()).is_err());
    pipe.render(&queue, &mut scene, cam, &view)?;
    let external = support::read_pixels(&device, &queue, &target)?;
    assert_eq!(pipe.renderer.volumetric.froxel_active_dims[..3], [3, 5, 64]);
    assert_eq!(pipe.renderer.volume_compute_mask(STAGE_FROXEL_FOG), 0);
    assert!(!pipe.renderer.volumetric.history_valid);
    let center = (32 * 64 + 32) * 4;
    assert!(
        external[center] < stock[center] / 2,
        "external texture not composited"
    );
    // A stationary wall seen from a camera to the left lies in the brighter
    // right column of an older volume, not in the current centre column.
    let gradient: [[f16; 4]; 3 * 5 * 64] =
        std::array::from_fn(|i| [f16::from_f32([0.1, 0.5, 0.9][i % 3]); 4]);
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&gradient),
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(24),
            rows_per_image: Some(5),
        },
        texture.size(),
    );
    pipe.render(&queue, &mut scene, cam, &view)?;
    let direct = support::read_pixels(&device, &queue, &target)?;
    let eye = Vec3::new(-4., 0., 0.);
    let source = CameraSliceInput::from_matrices(
        Affine3A::from_translation(-eye),
        Camera::perspective(70., 0.1, 200.).projection_matrix(1.)?,
        eye,
        0.1,
        200.,
        false,
    );
    pipe.renderer
        .set_external_froxels_from(texture.create_view(&Default::default()), source);
    pipe.render(&queue, &mut scene, cam, &view)?;
    let shifted = support::read_pixels(&device, &queue, &target)?;
    assert!(
        shifted[center] > direct[center].saturating_add(15),
        "shifted {} vs direct {}",
        shifted[center],
        direct[center]
    );
    pipe.renderer
        .set_external_froxels(Some(texture.create_view(&Default::default())));
    pipe.render(&queue, &mut scene, cam, &view)?;
    let unshifted = support::read_pixels(&device, &queue, &target)?;
    assert_eq!(unshifted[center], direct[center]);
    pipe.renderer.set_external_froxels(None);
    pipe.render(&queue, &mut scene, cam, &view)?;
    let restored = support::read_pixels(&device, &queue, &target)?;
    assert_eq!(restored[center], stock[center]);
    assert!(pipe.renderer.volumetric.history_valid);
    if std::env::var_os("ORT_DYLIB_PATH").is_some() {
        pipe.enable_neural_lighting(NeuralLighting {
            target: Target::Cpu,
            ..Default::default()
        })?;
        for (paused, submitted) in [(true, 0), (false, 1), (true, 1)] {
            let Some(pass) = pipe.neural.as_mut() else {
                anyhow::bail!("ONNX pass was unloaded");
            };
            pass.paused = paused;
            pipe.render(&queue, &mut scene, cam, &view)?;
            let Some(pass) = &pipe.neural else {
                anyhow::bail!("missing ONNX pass");
            };
            assert_eq!(pass.stats.submissions, submitted);
            assert_eq!(
                pass.transport.as_ref().is_some_and(|t| t.pending.is_some()),
                !paused
            );
            assert!(matches!(pass.status, NeuralStatus::Ready(_)));
            assert!(!pass.stats.using_onnx);
            assert!(pipe.renderer.volumetric.history_valid);
        }
        pipe.disable_neural_lighting();
        assert_eq!(pipe.settings.stages, STAGE_HDR | STAGE_FROXEL_FOG);
    }
    Ok(())
}
