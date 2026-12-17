//! Every engine path that hands raw pointers to pool helpers, sized above its parallel threshold.
//! Run under ThreadSanitizer / AddressSanitizer / Miri (`race small`).
use audit_core::{Res, Rng};
use vela::{
    prelude::*,
    simd::{self, Boxes, Level, Slabs4},
    software::Canvas,
    workers::{parallel_concat, parallel_concat_arc},
};

fn main() -> Res {
    let small = std::env::args().nth(1).as_deref() == Some("small");
    let rounds = if small { 1 } else { 12 };
    let mut r = Rng(42);
    let mut differ = 0usize;
    for round in 0..rounds {
        // InstanceTable::rebuild: 32 768 rows and up.
        if !small {
            let g = Geometry::box_geometry(1., 1., 1.)?;
            let mut scene = Scene::new();
            let cam = scene.add("cam").with(Camera::default()).id();
            for _ in 0..40_000 {
                scene
                    .add("o")
                    .at(r.range(-50., 50.), r.range(-50., 50.), r.range(-50., 50.))
                    .with(Mesh::new(g.clone(), 0xffffff_u32));
            }
            scene.update_world();
            let mut list = RenderList::new();
            for _ in 0..4 {
                list.table.force_rebuild = true;
                list.extract(&scene, cam, 640, 480)?;
            }
            // Parallel classification.
            let mut list = RenderList {
                gpu_clusters: true,
                skip_cpu_instances: true,
                ..RenderList::new()
            };
            scene.transform_mut(cam)?.position = Vec3::Z * 200.;
            list.capture(&mut scene, cam, 640, 480)?;
            let n = 140_000 + round * 13;
            let s: Vec<Vec<f32>> = (0..6)
                .map(|k| {
                    (0..n)
                        .map(|_| if k < 3 { r.range(-50., 50.) } else { r.unit() })
                        .collect()
                })
                .collect();
            let b = Boxes {
                cx: &s[0],
                cy: &s[1],
                cz: &s[2],
                hx: &s[3],
                hy: &s[4],
                hz: &s[5],
            };
            let planes = [
                Vec4::new(1., 0., 0., 20.),
                Vec4::new(-1., 0., 0., 20.),
                Vec4::new(0., 1., 0., 20.),
                Vec4::new(0., -1., 0., 20.),
                Vec4::new(0., 0., 1., 20.),
                Vec4::new(0., 0., -1., 20.),
            ];
            let (mut one, mut many) = (Vec::new(), Vec::new());
            let a = simd::cull_boxes_with(Level::Scalar, &planes, b, &mut one);
            differ +=
                usize::from(a != Some(simd::cull_boxes(&planes, b, &mut many)) || one != many);
            let rows = [Vec3::X, Vec3::Y, Vec3::Z];
            let slabs = Slabs4 {
                rows,
                abs: rows,
                min: [[-20.; 4]; 3],
                max: [[20.; 4]; 3],
                active: 15,
            };
            let (mut one, mut many): ([Vec<u64>; 4], [Vec<u64>; 4]) = Default::default();
            simd::cull_boxes_slabs_with(Level::Scalar, &slabs, b, &mut one);
            simd::cull_boxes_slabs(&slabs, b, &mut many);
            differ += usize::from(one != many);
            let parts: Vec<&[f32]> = s[0]
                .chunks(777)
                .chain(s[1].chunks(1000))
                .chain(s[2].chunks(5))
                .collect();
            differ += usize::from(
                parallel_concat(&parts, 16) != parts.concat()
                    || *parallel_concat_arc(&parts, 16) != *parts.concat(),
            );
            let big = Geometry::sphere_geometry(1., 160, 120)?;
            differ +=
                usize::from(big.virtualized(128)?.indices() != big.virtualized(128)?.indices());
        }
        // Software clouds: projection shards, the phase gate and disjoint tiles.
        let count = if small { 80 } else { 6000 };
        let size = if small { 48 } else { 320 };
        let mut spheres = Vec::with_capacity(count);
        for _ in 0..count {
            spheres.push(CloudSphere::new(
                Vec3::new(r.range(-3., 3.), r.range(-3., 3.), r.range(-3., 3.)),
                r.range(0.01, 0.4),
                Material::from(Vec3::ONE),
            ));
        }
        let mut scene = Scene::new();
        scene
            .add("sky")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
        scene.add("c").with(SphereCloud::from_spheres(spheres));
        let cam = scene.add("cam").at(0., 0., 8.).with(Camera::default()).id();
        let mut images = Vec::with_capacity(6);
        for threads in if small {
            [1, 4, 0, 0, 0, 0]
        } else {
            [1, 2, 3, 8, 32, 0]
        } {
            let mut canvas = Canvas::new(size, size)?;
            canvas.cloud_scratch.threads = threads;
            canvas.render(&mut scene, cam)?;
            images.push(canvas.pixels);
        }
        differ += images.iter().filter(|i| **i != images[0]).count();
    }
    println!("{rounds} rounds, results that differ from the serial or scalar run: {differ}");
    Ok(())
}
