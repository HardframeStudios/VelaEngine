//! Contracts of clustered geometry: same triangles, tight boxes, exact culling.
#![cfg(feature = "virtual-geometry")]

use crate::scene::hills;
use anyhow::{Context, Result};
use vela::{prelude::*, simd, view::ClusterDraw};

#[test]
fn epos_preserves_first_extrema_and_ignores_unordered_projections() {
    let points = [
        [f32::NAN, 1., -0.],
        [1., -2., 3.],
        [2., -1., -4.],
        [-3., 2., 1.],
        [1., -2., 3.],
        [0., f32::NAN, -4.],
        [-3., 2., 1.],
        [0., -0., 0.],
        [f32::INFINITY, 1., 0.],
        [f32::NEG_INFINITY, 0., 1.],
    ];
    for len in 0..=points.len() {
        let mut expected = [0; 14];
        let mut low = [f32::INFINITY; 7];
        let mut high = [f32::NEG_INFINITY; 7];
        for (i, &[x, y, z]) in points[..len].iter().enumerate() {
            let directions = [x, y, z, x + y + z, x + y - z, x - y + z, -x + y + z];
            for (axis, value) in directions.into_iter().enumerate() {
                if value < low[axis] {
                    low[axis] = value;
                    expected[axis * 2] = i;
                }
                if value > high[axis] {
                    high[axis] = value;
                    expected[axis * 2 + 1] = i;
                }
            }
        }
        assert_eq!(
            simd::epos14_extremals(&points[..len]),
            expected,
            "prefix {len}"
        );
    }
}

#[test]
fn conservative_radius_includes_every_lane_tail_and_lower_bound() {
    let center = Vec3::new(0.125, -0.5, 2.);
    let mut points = [center.to_array(); 71];
    points[3] = [f32::NAN; 3];
    for end in 47..=points.len() {
        for i in 32..end {
            points[i] = [4., -1., 5.];
            let expected = Vec3::from(points[i]).distance(center) * (1. + 4. * f32::EPSILON);
            assert_eq!(simd::enclosing_radius(&points[..end], center, 0.), expected);
            points[i] = center.to_array();
        }
        assert_eq!(
            simd::enclosing_radius(&points[..end], center, 25.),
            5. * (1. + 4. * f32::EPSILON)
        );
    }
}

#[test]
fn repeated_sphere_extrema_keep_the_same_seed_across_the_bitset_limit() {
    let mut points = [[0.; 3]; 65];
    points[0] = [-2., 0., 0.];
    points[7] = [0., 2., 0.];
    points[15] = [0., 0., -2.];
    points[63] = [1., -1., 1.];
    let compact = simd::compute_sphere_epos14(&points[..64]);
    let full = simd::compute_sphere_epos14(&points);
    assert_eq!(compact, full);
    for p in points {
        assert!(Vec3::from(p).distance(compact.center_vec()) <= compact.radius);
    }
}

#[test]
fn cone_scan_preserves_xyz_for_each_packed_lane() {
    let axis = Vec3::new(1., 2., 3.).normalize();
    let worst = Vec3::new(-4., -3., -1.).normalize();
    for lane in 0..8 {
        let mut normals = [Vec3::Z.to_array(); 64];
        normals[32 + lane] = worst.to_array();
        assert_eq!(
            simd::cone::least_aligned(&normals, axis),
            (worst.dot(axis), worst),
            "lane {lane}"
        );
    }
}

#[test]
fn cone_scan_keeps_the_first_worst_normal_across_lanes_and_tails() {
    let mut normals = [Vec3::Z.to_array(); 139];
    normals[3] = [f32::NAN; 3];
    normals[7] = [0.6, 0., 0.8];
    normals[16] = [0., 0.6, 0.8];
    normals[64] = [-0.8, 0., 0.6];
    normals[73] = [0., -0.8, 0.6];
    normals[138] = [1., 0., 0.];
    for axis in [Vec3::Z, Vec3::new(0.3, 0.1, 0.7).normalize()] {
        let mut expected = (2., Vec3::ZERO);
        for (i, &n) in normals.iter().enumerate() {
            let face = Vec3::from(n);
            let dot = face.dot(axis);
            if dot < expected.0 {
                expected = (dot, face);
            }
            assert_eq!(
                simd::cone::least_aligned(&normals[..=i], axis),
                expected,
                "face {i}"
            );
        }
    }
}

#[test]
fn packed_cones_match_perspective_bounds_with_mixed_winding_and_degenerate_faces() {
    let up = [[0., 0., 1.]; 3];
    let authored = [up; 137];
    let mut tris = [[[0.; 3]; 3]; 137];
    for (i, face) in tris.iter_mut().enumerate().skip(1) {
        if i % 13 == 0 {
            continue;
        }
        let x = i as f32;
        *face = [
            [x, 0., 0.],
            [x + 1., 0., (x * 0.17).sin() * 0.4],
            [x, 1., 0.],
        ];
        if i % 2 == 0 {
            face.swap(1, 2);
        }
    }
    let uncullable = simd::NormalCone::UNCULLABLE.pack_snorm8x4();
    assert_eq!(simd::compute_packed_normal_cone(&tris, None), uncullable);
    assert_ne!(
        simd::compute_packed_normal_cone(&tris, Some(&authored)),
        uncullable
    );
    for end in [0, 1, 2, 63, 64, 65, 127, 128, 129, 137] {
        for vns in [None, Some(&authored[..end]), Some(&authored[..end / 2])] {
            let full = simd::compute_normal_cone(&tris[..end], vns);
            let packed = simd::compute_packed_normal_cone(&tris[..end], vns);
            assert_eq!(packed, full.pack_snorm8x4(), "prefix {end}");
            if end <= 1 {
                assert_eq!(packed, uncullable);
            }
        }
    }
}

#[test]
fn cluster_boxes_are_tight_across_gpu_descriptor_boundaries() -> Result<()> {
    let source = hills(19)?;
    for budget in [1, 127, 128, 129, 256, 1024] {
        let geometry = source.clustered(budget)?;
        let clusters = geometry.clusters().context("clusters")?;
        let boxes = clusters.boxes();
        let mut gpu = clusters.gpu_clusters.iter();
        for (i, &[first, count]) in clusters.ranges.iter().enumerate() {
            let run = &geometry.indices()[first as usize..(first + count) as usize];
            let mut lo = Vec3::INFINITY;
            let mut hi = Vec3::NEG_INFINITY;
            for &id in run {
                let p = Vec3::from(geometry.vertices()[id as usize].position);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let tight = Bounds::from_min_max(lo, hi);
            assert_eq!(Vec3::from(boxes.center(i)), tight.center);
            assert_eq!(Vec3::from(boxes.half(i)), tight.half_size);
            for sub in run.chunks(3 * vela::clusters::MAX_GPU_CLUSTER_TRIANGLES) {
                let desc = gpu.next().context("missing GPU descriptor")?;
                assert_eq!(desc.tri_count as usize * 3, sub.len());
                if sub.len() == run.len() {
                    assert_eq!(clusters.cones[i], desc.cone);
                } else {
                    assert_eq!(
                        clusters.cones[i],
                        simd::NormalCone::UNCULLABLE.pack_snorm8x4()
                    );
                }
            }
        }
        assert!(gpu.next().is_none());
    }
    Ok(())
}

#[test]
fn clustering_keeps_every_triangle_and_boxes_its_runs() -> Result<()> {
    let source = hills(40)?;
    let geometry = source.clustered(50)?;
    let clusters = geometry.clusters().context("clusters")?;
    assert!(source.clustered(0).is_err());
    let triangles = |g: &Geometry| {
        let mut list: Vec<[u32; 3]> = g.indices().as_chunks::<3>().0.to_vec();
        list.sort_unstable();
        list
    };
    assert_eq!(
        triangles(&geometry),
        triangles(&source),
        "same triangles, same winding"
    );
    assert_eq!(geometry.bounds().half_size, source.bounds().half_size);
    assert_eq!(clusters.len(), (40usize * 40 * 2).div_ceil(50));
    let boxes = clusters.boxes();
    let (mut next, mut volume) = (0, 0.);
    for (i, &[first, count]) in clusters.ranges.iter().enumerate() {
        assert_eq!(first, next, "runs are consecutive");
        assert!(count > 0 && count <= 150 && count % 3 == 0);
        next = first + count;
        let (c, h) = (Vec3::from(boxes.center(i)), Vec3::from(boxes.half(i)));
        for &index in &geometry.indices()[first as usize..next as usize] {
            let p = Vec3::from(geometry.vertices()[index as usize].position);
            assert!(
                ((p - c).abs() - h).max_element() <= 1e-4,
                "cluster {i} holds its vertices"
            );
        }
        volume += h.x * h.z;
    }
    assert_eq!(next as usize, geometry.indices().len());
    // Morton order keeps runs compact: together their footprints barely exceed the mesh's.
    let whole = source.bounds().half_size;
    assert!(volume < 2.5 * whole.x * whole.z, "{volume}");
    Ok(())
}

#[test]
fn a_partly_visible_clustered_mesh_draws_only_its_clusters_in_view() -> Result<()> {
    let mut scene = Scene::new();
    scene.background = Color::hex(0x101820);
    scene
        .add("sun")
        .at(1., 3., 2.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let mesh = Mesh::new(hills(48)?, 0x80a060).with_clusters(64)?;
    let geometry = mesh.geometry().clone();
    let clusters = geometry.clusters().context("clusters")?;
    let ground = scene.add("ground").at(3., 0., -2.).with(mesh).id();
    scene
        .add("box")
        .at(0., 3., -6.)
        .with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, 0xffffff));
    let camera = scene
        .add("camera")
        .at(0., 4., 0.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let mut list = RenderList::new();
    list.capture(&mut scene, camera, 160, 90)?;
    // The reference: every cluster box moved into the world and tested on its own.
    let [x, y, z, w] = list
        .view_projection()
        .transpose()
        .to_cols_array_2d()
        .map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let world = scene.world_matrix(ground).context("world")?;
    let boxes = clusters.boxes();
    let batch = list
        .batches()
        .iter()
        .position(|b| b.geometry.key() == geometry.key())
        .context("ground batch")?;
    let ground_batch = &list.batches()[batch];
    assert_eq!(
        (ground_batch.instances.len(), ground_batch.clustered),
        (1, 1)
    );
    let instance = ground_batch.instances.start;
    assert_eq!(list.objects()[instance as usize], ground);
    let mut expected: Vec<ClusterDraw> = Vec::new();
    let mut triangles = 0;
    for (i, &[first_index, index_count]) in clusters.ranges.iter().enumerate() {
        let bounds = Bounds {
            center: boxes.center(i).into(),
            half_size: boxes.half(i).into(),
        }
        .transformed(world);
        if !simd::box_in_planes(
            &planes,
            bounds.center.to_array(),
            bounds.half_size.to_array(),
        ) {
            continue;
        }
        triangles += u64::from(index_count / 3);
        match expected.last_mut() {
            Some(run) if run.first_index + run.index_count == first_index => {
                run.index_count += index_count
            }
            _ => expected.push(ClusterDraw {
                batch: batch as u32,
                instance,
                first_index,
                index_count,
            }),
        }
    }
    assert_eq!(list.clusters, expected);
    let stats = list.stats();
    assert!(stats.clusters_visible > 0 && stats.clusters_visible < clusters.len());
    assert_eq!(stats.clusters, clusters.len());
    assert_eq!(
        stats.triangles,
        triangles + 12,
        "visible clusters plus the box"
    );
    // The CPU rasterizer draws the same picture with or without clusters.
    #[cfg(feature = "software")]
    {
        let plain = hills(48)?;
        let mut clustered = Canvas::new(160, 90)?;
        clustered.render(&mut scene, camera)?;
        assert!(!clustered.list.clusters.is_empty(), "drawn in part");
        scene.get_mut::<Mesh>(ground).context("mesh")?.geometry = plain;
        let mut whole = Canvas::new(160, 90)?;
        whole.render(&mut scene, camera)?;
        assert!(whole.list.clusters.is_empty());
        assert_eq!(clustered.pixels(), whole.pixels());
        scene.get_mut::<Mesh>(ground).context("mesh")?.geometry = geometry.clone();
    }
    // Entirely in view: nothing to cull, so the mesh is one whole draw again.
    scene.transform_mut(camera)?.position = Vec3::new(3., 120., -2.);
    scene.transform_mut(camera)?.rotation = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    scene.get_mut::<Camera>(camera).context("camera")?.far = 500.;
    list.capture(&mut scene, camera, 160, 90)?;
    let ground_batch = list
        .batches()
        .iter()
        .find(|b| b.geometry.key() == geometry.key())
        .context("ground batch")?;
    assert_eq!(
        (ground_batch.instances.len(), ground_batch.clustered),
        (1, 0)
    );
    assert!(list.clusters.is_empty() && list.stats().clusters == 0);

    // With cluster_group > 0 (CPU occlusion ranges) or gpu_clusters = true, a wholly-in-frustum
    // clustered mesh still takes the clustered path so Hi-Z and GPU culling remain active.
    list.cluster_group = vela::clusters::OCCLUSION_GROUP;
    list.capture(&mut scene, camera, 160, 90)?;
    let ground_batch = list
        .batches()
        .iter()
        .find(|b| b.geometry.key() == geometry.key())
        .context("ground batch with cluster_group")?;
    assert_eq!(
        (ground_batch.instances.len(), ground_batch.clustered),
        (1, 1)
    );
    assert!(!list.clusters.is_empty());

    scene
        .add("duplicate")
        .at(3., 0., -2.)
        .with(Mesh::new(geometry.clone(), Vec3::ONE));
    list.cluster_group = 0;
    list.gpu_clusters = true;
    list.capture(&mut scene, camera, 160, 90)?;
    let ground_batch = list
        .batches()
        .iter()
        .find(|b| b.geometry.key() == geometry.key())
        .context("ground batch with gpu_clusters")?;
    assert_eq!(
        (ground_batch.instances.len(), ground_batch.clustered),
        (2, 2)
    );
    assert!(list.clusters.is_empty());
    assert_eq!(list.stats().clusters, clusters.len() * 2);
    assert_eq!(
        list.stats().triangles,
        12 + 2 * (geometry.indices().len() / 3) as u64
    );
    Ok(())
}

#[test]
fn clustered_and_virtualized_picking_report_original_source_triangle_ids() -> Result<()> {
    let plain = hills(16)?;
    let clustered = plain.clustered(32)?;
    let virtualized = plain.virtualized(32)?;

    let mut plain_scene = Scene::new();
    let cam_tf = |s: &mut Scene| -> Result<Object> {
        let cam = s
            .add("cam")
            .at(0., 18., 22.)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(50., 0.1, 200.))
            .id();
        Ok(cam)
    };
    let c0 = cam_tf(&mut plain_scene)?;
    plain_scene
        .add("hills")
        .with(Mesh::new(plain.clone(), 0x80a060));
    let mut list_plain = RenderList::new();
    list_plain.capture(&mut plain_scene, c0, 320, 240)?;

    let mut cl_scene = Scene::new();
    let c1 = cam_tf(&mut cl_scene)?;
    cl_scene
        .add("hills")
        .with(Mesh::new(clustered.clone(), 0x80a060));
    let mut list_cl = RenderList::new();
    list_cl.capture(&mut cl_scene, c1, 320, 240)?;

    let mut vg_scene = Scene::new();
    let c2 = cam_tf(&mut vg_scene)?;
    vg_scene
        .add("hills")
        .with(Mesh::new(virtualized.clone(), 0x80a060));
    let mut list_vg = RenderList::new();
    list_vg.capture(&mut vg_scene, c2, 320, 240)?;

    let plain_tris = plain.indices().as_chunks::<3>().0;
    let cl_tris = clustered.indices().as_chunks::<3>().0;
    let vg_tris = virtualized.indices().as_chunks::<3>().0;
    let cl_map = clustered
        .clusters()
        .and_then(|c| c.source_triangles.as_deref())
        .context("clustered source_triangles")?;
    let vg_map = virtualized
        .clusters()
        .and_then(|c| c.source_triangles.as_deref())
        .context("virtualized source_triangles")?;
    assert_eq!(cl_map.len(), plain_tris.len());
    assert_eq!(vg_map.len(), plain_tris.len());
    for (r, &orig) in cl_map.iter().enumerate() {
        assert_eq!(cl_tris[r], plain_tris[orig as usize]);
    }
    for (r, &orig) in vg_map.iter().enumerate() {
        assert_eq!(vg_tris[r], plain_tris[orig as usize]);
    }
    let mut hits_checked = 0usize;
    for iy in -3..=3 {
        for ix in -3..=3 {
            // Offset slightly off exact x=0/z=0 grid lines so rays hit triangle interiors unambiguously.
            let ndc = Vec2::new(ix as f32 * 0.22 + 0.037, iy as f32 * 0.22 + 0.019);
            let h0 = list_plain.pick(ndc);
            let h1 = list_cl.pick(ndc);
            let h2 = list_vg.pick(ndc);
            assert_eq!(
                h0.is_some(),
                h1.is_some(),
                "clustered hit mismatch at {ndc:?}"
            );
            assert_eq!(
                h0.is_some(),
                h2.is_some(),
                "virtualized hit mismatch at {ndc:?}"
            );
            if let (Some(p), Some(c), Some(v)) = (h0, h1, h2) {
                hits_checked += 1;
                assert_eq!(
                    c.triangle, p.triangle,
                    "clustered source triangle at {ndc:?}"
                );
                assert_eq!(
                    v.triangle, p.triangle,
                    "virtualized source triangle at {ndc:?}"
                );
                assert_eq!(cl_tris[c.raw_triangle], plain_tris[p.triangle]);
                assert_eq!(vg_tris[v.raw_triangle], plain_tris[p.triangle]);
                assert!((c.position - p.position).length() < 1e-4);
                assert!((v.position - p.position).length() < 1e-4);
            }
        }
    }
    assert!(
        hits_checked >= 15,
        "expected grid rays to hit terrain ({hits_checked})"
    );
    Ok(())
}

#[test]
fn nonfinite_and_mismatched_cone_inputs_stay_uncullable_without_panicking() {
    let uncullable = simd::NormalCone::UNCULLABLE;
    let packed_uncullable = uncullable.pack_snorm8x4();

    let nan_tris = [[[f32::NAN; 3]; 3]; 4];
    assert_eq!(
        simd::compute_packed_normal_cone(&nan_tris, None),
        packed_uncullable
    );
    assert_eq!(simd::compute_normal_cone(&nan_tris, None), uncullable);

    let inf_tris = [[[0., 0., 0.], [1e30, 0., 0.], [0., 1e30, 0.]]; 2];
    assert_eq!(
        simd::compute_packed_normal_cone(&inf_tris, None),
        packed_uncullable
    );
    assert_eq!(simd::compute_normal_cone(&inf_tris, None), uncullable);

    assert!(simd::fit_normal_cone(&[[f32::NAN; 3]; 8]).is_none());
    assert_eq!(simd::perspective_cone(&[], &[[0., 0., 1.]]), uncullable);

    let valid_tris = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 3];
    assert_eq!(
        simd::perspective_cone(&valid_tris, &[[0., 0., 1.]]),
        uncullable
    );
}
