//! CPU microbenchmarks for instance expansion and texture coordinate packing.

use super::Stats;
use anyhow::Result;
use std::{hint::black_box, time::Instant};
use vela::{prelude::*, simd::pack};

pub const INSTANCES: usize = 65_537;

/// Rebuild one colored instanced mesh, including an uneven final worker chunk.
pub fn instanced_rebuild_ms() -> Result<f64> {
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mut mesh = InstancedMesh::new(cube, Vec3::ONE, INSTANCES);
    for (i, transform) in mesh.transforms.iter_mut().enumerate() {
        *transform = Affine3A::from_translation(Vec3::new((i % 256) as f32, 0., -(i as f32)));
    }
    mesh.colors = Some(
        (0..mesh.len())
            .map(|i| Vec3::splat((i % 256) as f32 / 255.))
            .collect(),
    );
    let mut table = vela::view::InstanceTable::with_capacity(mesh.len());
    scene.add("stock").at(1., 2., 3.).with(mesh);
    scene.update_world();
    table.force_rebuild = true;
    table.sync(&scene);
    let mut samples = [0.; 30];
    for ms in &mut samples {
        let start = Instant::now();
        black_box(table.sync(&scene));
        *ms = start.elapsed().as_secs_f64() * 1000.;
    }
    Ok(Stats::compute(&mut samples).p50)
}

#[derive(Clone, Debug)]
pub struct UvTimings {
    pub scalar_ms: f64,
    pub active_ms: f64,
    pub speedup: f64,
}

/// Use the same offsets for both kernels, including negative and repeated tiles.
pub fn uv_timings() -> Result<UvTimings> {
    let phases: Vec<_> = (0..INSTANCES)
        .map(|i| {
            Vec2::new(
                (i % 991) as f32 * 0.023 - 11.,
                (i % 499) as f32 * 0.133 - 48.,
            )
        })
        .collect();
    let mut scalar = vec![0; INSTANCES];
    let mut active = vec![0; INSTANCES];
    pack::pack_uv_phases_scalar(&mut scalar, &phases);
    pack::pack_uv_phases_unorm16x2(&mut active, &phases);
    anyhow::ensure!(scalar == active, "SIMD and scalar UV offsets differ");
    let measure = |pack: fn(&mut [u32], &[Vec2]), dst: &mut [u32]| {
        let mut samples = [0.; 30];
        for ms in &mut samples {
            let start = Instant::now();
            pack(black_box(dst), black_box(&phases));
            *ms = start.elapsed().as_secs_f64() * 1000.;
        }
        Stats::compute(&mut samples).p50
    };
    let scalar_ms = measure(pack::pack_uv_phases_scalar, &mut scalar);
    let active_ms = measure(pack::pack_uv_phases_unorm16x2, &mut active);
    Ok(UvTimings {
        scalar_ms,
        active_ms,
        speedup: scalar_ms / active_ms.max(1e-9),
    })
}
