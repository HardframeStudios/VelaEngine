#![cfg(all(feature = "gpu-skinning", not(target_arch = "wasm32")))]
use anyhow::{Context, Result};
use std::sync::Arc;
use vela::{
    animation::{BonePalette, Influence, SurfacePoint},
    gpu::{self, skinning::*, wgpu as w},
    prelude::*,
};

#[test]
fn compute_matches_cpu_across_pool_growth() -> Result<()> {
    let Ok(adapter) =
        pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
    else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let mut pool = gpu::GeometryPool::with_capacity(&device, 64, 128);
    let g = Geometry::sphere_geometry(1., 6, 4)?;
    let n = g.vertices().len();
    let influence = Influence {
        joints: [0, 1, 0, 0],
        weights: [0.25, 0.75, 0., 0.],
    };
    #[cfg(feature = "morph-targets")]
    let morph = MorphTargets {
        vertices: n,
        deltas: vec![
            SurfacePoint {
                position: Vec3::X,
                normal: Vec3::Z * 0.1
            };
            n
        ],
    };
    let mut skin = GpuSkin::new(
        &device,
        Arc::new(SkinningPipeline::new(&device)),
        SkinSource {
            geometry: &g,
            bounds: g.bounds(),
            influences: &vec![influence; n],
            bones: 2,
            #[cfg(feature = "morph-targets")]
            morphs: Some(&morph),
        },
    )?;
    assert_ne!(g.key(), skin.geometry.key());
    let mut palette = BonePalette::new(2);
    palette.current[1] = Mat4::from_scale_rotation_translation(
        Vec3::new(2., 1., 0.5),
        Quat::from_rotation_z(0.6),
        Vec3::Y,
    );
    palette.previous[1] = Mat4::from_translation(Vec3::X);
    let bytes = n as u64 * 24;
    let dst = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: bytes + n as u64 * 16,
        usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let base: Vec<_> = g
        .vertices()
        .iter()
        .map(|v| SurfacePoint {
            position: v.position.into(),
            normal: v.normal.into(),
        })
        .collect();
    #[cfg(feature = "morph-targets")]
    let (points, weights, previous_dx) = {
        let mut points = base.clone();
        morph.apply(&[0.5], &base, &mut points)?;
        (points, [&[0.5][..], &[-0.25][..]], 0.5)
    };
    #[cfg(not(feature = "morph-targets"))]
    let (points, weights, previous_dx) = (&base, [&[][..], &[][..]], 0.75);
    let large = Geometry::sphere_geometry(1., 48, 24)?;
    for extra in [&g, &large] {
        pool.ensure_base(&device, &queue, extra)?;
        pool.ensure_base(&device, &queue, &skin.geometry)?;
        let mut enc = device.create_command_encoder(&Default::default());
        skin.encode(&device, &queue, &mut enc, &pool, &palette, weights)?;
        let offset = pool.slot(skin.geometry.key()).context("slot")?.base_vertex as u64 * 24;
        enc.copy_buffer_to_buffer(&pool.vertices, offset, &dst, 0, bytes);
        enc.copy_buffer_to_buffer(&skin.previous, 0, &dst, bytes, n as u64 * 16);
        queue.submit([enc.finish()]);
        let (send, recv) = std::sync::mpsc::channel();
        dst.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        device.poll(w::PollType::wait_indefinitely())?;
        recv.recv()??;
        let data = dst.slice(..).get_mapped_range()?;
        let (now, old) = data.split_at(bytes as usize);
        let now: &[Vertex] = bytemuck::cast_slice(now);
        let old: &[[f32; 4]] = bytemuck::cast_slice(old);
        for (i, &p) in points.iter().enumerate() {
            let expected = influence.deform(p, &palette.current)?;
            assert!(Vec3::from(now[i].position).abs_diff_eq(expected.position, 1e-5));
            assert!(Vec3::from(now[i].normal).abs_diff_eq(expected.normal, 1e-5));
            assert!(
                Vec4::from(old[i])
                    .truncate()
                    .abs_diff_eq(base[i].position + previous_dx * Vec3::X, 1e-5)
            );
        }
        drop(data);
        dst.unmap();
    }
    Ok(())
}

#[cfg(feature = "morph-targets")]
#[test]
fn automatic_envelope_includes_signed_morphs_before_skinning() -> Result<()> {
    let g = Geometry::box_geometry(1., 2., 3.)?;
    let n = g.vertices().len();
    let influences = vec![
        Influence {
            joints: [0, 1, 0, 0],
            weights: [0.4, 0.6, 0., 0.]
        };
        n
    ];
    let morph = MorphTargets {
        vertices: n,
        deltas: g
            .vertices()
            .iter()
            .map(|v| SurfacePoint {
                position: Vec3::from(v.position) * 2.,
                normal: Vec3::ZERO,
            })
            .collect(),
    };
    let b = SkinBounds::new(&SkinSource {
        geometry: &g,
        bounds: g.bounds(),
        influences: &influences,
        bones: 2,
        morphs: Some(&morph),
    })?;
    let bones = [
        Mat4::from_translation(Vec3::X * 12.),
        Mat4::from_scale_rotation_translation(
            Vec3::new(-2., 1., 0.4),
            Quat::from_rotation_z(1.3),
            Vec3::Z * 6.,
        ),
    ];
    assert!(b.evaluate(&[], &[0.]).is_err());
    assert!(b.evaluate(&bones, &[f32::NAN]).is_err());
    for w in [-1.5, 0., 2.] {
        let bounds = b.evaluate(&bones, &[w])?;
        for (v, d) in g.vertices().iter().zip(&morph.deltas) {
            let p = Vec3::from(v.position) + d.position * w;
            let actual = bones[0].transform_point3(p) * 0.4 + bones[1].transform_point3(p) * 0.6;
            assert!((actual - bounds.center).abs().cmple(bounds.half_size).all());
        }
    }
    Ok(())
}
