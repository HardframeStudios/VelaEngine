//! Contracts of clustered geometry: same triangles, tight boxes, exact culling.
use anyhow::{Context, Result};
use vela::{prelude::*, simd, view::ClusterDraw};

pub fn hills(n: u32) -> Result<Geometry> {
    Ok(Geometry::surface(n, n, |u, v| {
        let (x, z) = ((u - 0.5) * 40., (v - 0.5) * 40.);
        Vertex::new(Vec3::new(x, (x * 0.4).sin() + (z * 0.3).cos(), z), Vec3::Y)
    })?)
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
        (1, 1)
    );
    assert!(list.clusters.is_empty());
    assert_eq!(list.stats().clusters, clusters.len());
    Ok(())
}
