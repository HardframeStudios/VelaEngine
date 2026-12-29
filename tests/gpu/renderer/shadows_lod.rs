#[cfg(feature = "lighting")]
#[test]
fn clustered_csm_shadows_match_unclustered_shadows() -> Result<()> {
    use vela::lighting::LightingPipeline;
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let ridge = Geometry::surface(48, 48, |u, v| {
        let (x, z) = ((u - 0.5) * 40., (v - 0.5) * 40.);
        let y = 3.0 * (x * 0.25).sin() * (z * 0.25).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?
    .clustered(32)?;
    let mut scene = Scene::new();
    scene.background = Color::hex(0x305070);
    scene
        .add("sun")
        .at(3., 5., 2.)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    let ground_id = scene
        .add("ground")
        .with(Mesh::new(ridge, 0x709050).as_static())
        .id();
    let camera = scene
        .add("camera")
        .at(0., 12., 24.)
        .with(Camera::perspective(50., 0.2, 200.))
        .id();
    scene.transform_mut(camera)?.rotation = Quat::from_rotation_x(-0.35);

    let (tex_a, view_a) = offscreen_target(&device, format, width, height);
    let (tex_b, view_b) = offscreen_target(&device, format, width, height);
    let mut clustered_pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    clustered_pipe.settings.clustered_shadows = true;
    clustered_pipe.render(&queue, &mut scene, camera, &view_a)?;
    let px_clustered = read_pixels(&device, &queue, &tex_a)?;

    scene
        .get_mut::<Mesh>(ground_id)
        .context("mesh")?
        .use_clusters = false;
    let mut whole_pipe = LightingPipeline::new(&device, &queue, format, width, height, 512);
    whole_pipe.settings.clustered_shadows = false;
    whole_pipe.render(&queue, &mut scene, camera, &view_b)?;
    let px_whole = read_pixels(&device, &queue, &tex_b)?;

    assert!(
        px_clustered == px_whole,
        "clustered CSM shadow rendering matches unclustered whole-mesh shadows"
    );
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn shadow_only_lod_blends_on_the_receiver_and_survives_cache_hits() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_CSM, STAGE_HDR, STAGE_SHADOW_CACHE};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (tex, view) = offscreen_target(&device, format, 128, 64);
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 256);
    pipe.settings.csm.cascade_count = 1;
    pipe.settings.csm.max_distance = 8.;
    pipe.settings.csm.shadow_size = 256;
    let mut scene = Scene::new();
    let mut camera = Camera::orthographic(4., 0.1, 20.);
    camera.layers = 1;
    let cam = scene.add("camera").at(0., 0., 4.).with(camera).id();
    scene
        .add("sun")
        .at(0., 0., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    scene
        .add("receiver")
        .with(Mesh::new(Geometry::box_geometry(10., 6., 0.1)?, Vec3::ONE).with_shadows(false));
    let fine = Geometry::box_geometry(3., 3., 0.1)?.virtualized(64)?;
    let coarse = Geometry::box_geometry(1., 1., 0.1)?;
    let mut caster = Mesh::new(fine, Vec3::ONE).with_lod(coarse, 1.)?;
    caster.layers = 2; // The camera sees only the receiver.
    let id = scene.add("caster").at(0., 0., 1.).with(caster).id();
    for (cached, fixed, clustered) in [
        (false, false, false),
        (true, false, true),
        (true, true, true),
    ] {
        pipe.settings.stages = STAGE_HDR | STAGE_CSM;
        pipe.settings.set_stage(STAGE_SHADOW_CACHE, cached);
        pipe.settings.clustered_shadows = clustered;
        scene.get_mut::<Mesh>(id).context("caster")?.static_caster = fixed;
        pipe.render(&queue, &mut scene, cam, &view)?;
        let grids = pipe.extractor.cascades.context("cascade")?;
        let budget = if fixed {
            grids.slices[0]
        } else {
            grids.movable_slices[0]
        }
        .lod_error(0);
        let mut values = [0usize; 4];
        for (i, factor) in [1.2, 1., 1., 0.8].into_iter().enumerate() {
            if i != 2 {
                let mesh = scene.get_mut::<Mesh>(id).context("caster")?;
                std::sync::Arc::make_mut(mesh.levels.as_mut().context("levels")?)[0].error =
                    factor * budget;
            }
            pipe.render(&queue, &mut scene, cam, &view)?;
            if cached && i == 2 {
                assert_eq!(pipe.extractor.cache_plan.hit_mask, 1);
                assert_eq!(pipe.movable_update_mask, 0, "reuse the settled depth layer");
            }
            let frame = read_pixels(&device, &queue, &tex)?;
            let pixels = frame.as_chunks::<4>().0;
            // A strip covered by the fine shadow but not the coarse one.
            values[i] = (24..40)
                .flat_map(|y| (76..84).map(move |x| usize::from(pixels[y * 128 + x][0])))
                .sum();
        }
        let [dark, middle, held, light] = values;
        assert!(dark < middle && middle < light, "{values:?}");
        assert_eq!(middle, held);
    }
    // Even with a long far-layer cadence, turning the camera within the
    // pinned page must refresh the newly exposed part of the movable map.
    scene.get_mut::<Mesh>(id).context("caster")?.static_caster = false;
    pipe.settings.cache.far_movable_start_cascade = 0;
    pipe.settings.cache.far_movable_cadence = 64;
    pipe.render(&queue, &mut scene, cam, &view)?;
    scene.transform_mut(cam)?.rotation = Quat::from_rotation_z(1.0);
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.cache_plan.hit_mask, 1);
    assert_eq!(pipe.movable_update_mask, 1);
    let cropped = read_pixels(&device, &queue, &tex)?;
    pipe.settings.csm.receiver_culling = false;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.movable_update_mask, 1);
    assert!(cropped == read_pixels(&device, &queue, &tex)?);
    pipe.settings.cache.far_movable_cadence = 1;
    scene.transform_mut(id)?.position.x = 50.;
    pipe.render(&queue, &mut scene, cam, &view)?;
    assert_eq!(pipe.extractor.movable_cascade_mask, 0);
    assert!(cropped != read_pixels(&device, &queue, &tex)?);
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn lod_masks_partition_depth_and_reverse_without_history() -> Result<()> {
    use vela::lighting::{LightingPipeline, STAGE_HDR, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let (tex, view) = offscreen_target(&device, format, 128, 64);
    let mut pipe = LightingPipeline::new(&device, &queue, format, 128, 64, 256);
    pipe.renderer.occlusion = Some(Occlusion::new(&device));
    let mut scene = Scene::new();
    scene.background = Color::hex(0x102838);
    let cam = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    // Two perpendicular bars: the middle must never reveal the background;
    // each arm should be half-covered at the error threshold.
    let fine = Geometry::box_geometry(3., 1., 0.2)?.virtualized(64)?;
    let coarse = Geometry::box_geometry(1., 3., 0.2)?.clustered(64)?;
    let mut im = InstancedMesh::new(fine, Vec3::ONE, 1);
    im.mesh.add_level(coarse, 4. / 64.)?;
    let cross = scene.add("cross").with(im).id();
    for hdr in [true, false] {
        pipe.settings.set_stage(STAGE_HDR, hdr);
        let mut midpoint = None;
        for error in [0.8, 1., 1.2, 1.] {
            scene
                .get_mut::<Camera>(cam)
                .context("missing camera")?
                .lod_pixels = error;
            pipe.render(&queue, &mut scene, cam, &view)?;
            let frame = read_pixels(&device, &queue, &tex)?;
            let pixels = frame.as_chunks::<4>().0;
            let occupied = |x: usize, y: usize| pixels[y * 128 + x] != pixels[0];
            let count = |x, y| {
                (y..y + 12)
                    .map(|j| (x..x + 12).filter(|&i| occupied(i, j)).count())
                    .sum::<usize>()
            };
            assert_eq!(count(58, 26), 144);
            let arms = [count(74, 26), count(58, 42)];
            if error == 1. {
                assert!(arms.iter().all(|n| (55..90).contains(n)), "{arms:?}");
                assert_eq!(pipe.list.stats().fading, 1);
                assert_eq!(pipe.list.rows(), &[0, 0]);
                if let Some(previous) = &midpoint {
                    assert!(previous == &frame);
                }
                midpoint = Some(frame);
            } else {
                assert_eq!(arms, if error < 1. { [144, 0] } else { [0, 144] });
                assert!(pipe.list.lod_rows.is_empty());
            }
        }
    }
    if pipe.supports_gpu_cull() {
        // Each stream fits separately, but their sum grows the shared
        // visibility buffer. Both arms must render on that very first frame.
        let cap = pipe.renderer.culler.main_clusters.vis_cap;
        scene
            .get_mut::<InstancedMesh>(cross)
            .context("cross")?
            .transforms
            .resize((cap / 2 + 1) as usize, Affine3A::IDENTITY);
        pipe.render(&queue, &mut scene, cam, &view)?;
        let grown = read_pixels(&device, &queue, &tex)?;
        assert!(pipe.renderer.culler.main_clusters.vis_cap > cap);
        pipe.render(&queue, &mut scene, cam, &view)?;
        assert!(grown == read_pixels(&device, &queue, &tex)?);
    }
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn virtualized_dag_renders_close_up_and_distant_lods_without_cracks() -> Result<()> {
    use vela::lighting::{LightingPipeline, gpu::Occlusion};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;

    let ridge = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
        let y = 8.0 * (x * 0.08).sin() * (z * 0.08).cos() + 2.0 * (x * 0.2).cos();
        let n = Vec3::new(
            -0.64 * (x * 0.08).cos() * (z * 0.08).cos() + 0.4 * (x * 0.2).sin(),
            1.0,
            0.64 * (x * 0.08).sin() * (z * 0.08).sin(),
        )
        .normalize();
        Vertex::new(Vec3::new(x, y, z), n)
    })?
    .virtualized(64)?;
    let dag = ridge.dag().context("dag")?;
    assert!(dag.leaf_clusters > 64);
    let child = &dag.groups[dag.clusters[0].generating_group as usize];
    let child_count = u32::from(child.cluster_count);
    let transition = Vec3::new(0.0, 500.0, 2400.0);
    let focal = height as f32 * 0.5 / 25_f32.to_radians().tan();
    let projected = child.error * focal
        / (transition.distance(child.sphere.center_vec()) - child.sphere.radius);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x203858);
    scene
        .add("sun")
        .at(3.0, 6.0, 2.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.5));
    scene.add("terrain").with(
        Mesh::new(ridge, 0x709858)
            .as_static()
            .with_double_sided(false),
    );
    let camera = scene
        .add("camera")
        .with(Camera::perspective(50.0, 0.2, 4000.0))
        .id();

    let mut plain = LightingPipeline::new(&device, &queue, format, width, height, 256);
    plain.renderer.occlusion = None;
    let mut culled = LightingPipeline::new(&device, &queue, format, width, height, 256);
    culled.renderer.occlusion = Some(Occlusion::new(&device));
    let (tex_a, view_a) = offscreen_target(&device, format, width, height);
    let (tex_b, view_b) = offscreen_target(&device, format, width, height);

    let poses = [
        (Vec3::new(0.0, 14.0, 48.0), -0.25_f32),
        (Vec3::new(0.0, 14.0, 48.0), -0.25_f32),
        (Vec3::new(0.0, 60.0, 220.0), -0.25_f32),
        (Vec3::new(0.0, 60.0, 220.0), -0.25_f32),
        // At budget the parent is gone; at 1.1x budget both levels contribute.
        (transition, -0.20_f32),
        (transition, -0.20_f32),
        (Vec3::new(0.0, 700.0, 3400.0), -0.20_f32),
        (Vec3::new(0.0, 700.0, 3400.0), -0.20_f32),
    ];

    let mut close_cands = 0u32;
    let mut far_cands = u32::MAX;
    for (idx, (pos, pitch)) in poses.into_iter().enumerate() {
        if idx >= 4 {
            scene
                .get_mut::<Camera>(camera)
                .context("camera")?
                .lod_pixels = if idx == 4 { projected } else { projected * 1.1 };
        }
        let tr = scene.transform_mut(camera)?;
        tr.position = pos;
        tr.rotation = Quat::from_rotation_x(pitch);
        plain.render(&queue, &mut scene, camera, &view_a)?;
        culled.render(&queue, &mut scene, camera, &view_b)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let stats = culled.renderer.poll_occlusion_stats();
        let px_a = read_pixels(&device, &queue, &tex_a)?;
        let px_b = read_pixels(&device, &queue, &tex_b)?;
        assert!(
            px_a == px_b,
            "DAG pose {idx}: occlusion culling must match plain DAG rendering bit-for-bit"
        );
        // Verify non-background pixels actually rendered.
        let bg = [0x20u8, 0x38, 0x58, 0xff];
        let lit_px = px_a.as_chunks::<4>().0.iter().filter(|p| **p != bg).count();
        assert!(
            lit_px > 20,
            "DAG pose {idx}: expected lit geometry pixels (got {lit_px})"
        );
        if culled.supports_gpu_cull() {
            assert_eq!(
                stats.early_drawn + stats.late_drawn + stats.skipped,
                stats.candidates
            );
            if idx == 1 {
                close_cands = stats.candidates;
            }
            if idx == 4 {
                assert_eq!(stats.candidates, child_count, "no coarse pixels at budget");
            }
            if idx == 5 {
                assert_eq!(
                    stats.candidates,
                    child_count + 1,
                    "the two cuts must overlap"
                );
            }
            if idx == 7 {
                far_cands = stats.candidates;
            }
        }
    }
    if culled.supports_gpu_cull() {
        assert!(
            far_cands == 1 && far_cands < close_cands,
            "distant DAG view must collapse to root shortcut (close={close_cands}, far={far_cands})"
        );
    }
    Ok(())
}

#[cfg(feature = "lighting")]
#[test]
fn budgeted_lod_streaming_admits_top_down_evicts_leaves_and_never_cracks() -> Result<()> {
    use vela::{lighting::LightingPipeline, streaming::StreamingPolicy};
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let (width, height) = (192u32, 96u32);
    let format = w::TextureFormat::Rgba8UnormSrgb;

    let geo = Geometry::surface(96, 96, |u, v| {
        let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
        let y = 7.0 * (x * 0.08).sin() * (z * 0.08).cos();
        Vertex::new(Vec3::new(x, y, z), Vec3::Y)
    })?
    .virtualized(64)?;
    let total_groups = geo.dag().context("dag")?.groups.len() as u32;
    assert!(total_groups > 8);

    let mut scene = Scene::new();
    scene.background = Color::hex(0x182838);
    scene
        .add("sun")
        .at(3.0, 5.0, 2.0)
        .with(DirectionalLight::new(Vec3::ONE, 3.0));
    scene
        .add("terrain")
        .with(Mesh::new(geo, 0x608850).as_static());
    let camera = scene
        .add("camera")
        .at(0.0, 12.0, 42.0)
        .rotate(Quat::from_rotation_x(-0.25))
        .with(Camera::perspective(50.0, 0.2, 2000.0))
        .id();

    let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 256);
    // Keep the first render's cache valid instead of resizing to the default 2048.
    pipe.settings.csm.shadow_size = 256;
    // Keep the outer cascade coarser than even the first admitted pages.
    pipe.settings.csm.max_distance = 900.;
    {
        let mut g = gpu::lock_scene(&pipe.scene_gpu);
        g.pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: 16 * 1024,
            max_resident_bytes: 96 * 1024,
        };
        g.pool.max_slab_bytes = 64 * 1024;
    }
    let (tex, view) = offscreen_target(&device, format, width, height);

    // Frame 0: only the pinned 1-cluster root group is resident, yet frame renders cleanly!
    pipe.render(&queue, &mut scene, camera, &view)?;
    device.poll(w::PollType::wait_indefinitely())?;
    let px0 = read_pixels(&device, &queue, &tex)?;
    let bg = [0x18u8, 0x28, 0x38, 0xff];
    assert!(
        px0.as_chunks::<4>().0.iter().filter(|p| **p != bg).count() > 20,
        "frame 0 must render cleanly from pinned 1-cluster root"
    );
    {
        let g = gpu::lock_scene(&pipe.scene_gpu);
        assert_eq!(g.pool.streamer.latest_stats.resident_groups, 1);
        assert!(g.pool.streamer.verify_top_down_invariant());
    }

    // Hold the initial pose through the first admission to exercise a hit
    // on the cached root, then move during the multi-frame refinement.
    let mut max_resident = 1u32;
    let mut saw_eviction = false;
    let mut saw_upload = false;
    let mut refreshed_cached_cut = false;
    let mut retained_coarse_cut = false;
    let mut stable_under_pressure = false;
    for f in 0..24 {
        if f == 12 {
            // Fly to a different asset so the old leaves really go cold.
            // A full cache alone must no longer force a visible-page eviction.
            let island = Geometry::surface(96, 96, |u, v| {
                let (x, z) = ((u - 0.5) * 120.0, (v - 0.5) * 120.0);
                Vertex::new(
                    Vec3::new(x, 6. * (x * 0.09).cos() * (z * 0.08).sin(), z),
                    Vec3::Y,
                )
            })?
            .virtualized(64)?;
            scene
                .add("island")
                .at(3000., 0., 0.)
                .with(Mesh::new(island, 0x608850).as_static());
        }
        if f > 0 {
            let tr = scene.transform_mut(camera)?;
            let side = if f >= 12 {
                3000.
            } else if f <= 7 {
                -25.0
            } else {
                25.0
            };
            tr.position = Vec3::new(side, 10.0, 35.0);
            tr.rotation = Quat::from_rotation_x(-0.22);
        }
        pipe.render(&queue, &mut scene, camera, &view)?;
        device.poll(w::PollType::wait_indefinitely())?;

        let g = gpu::lock_scene(&pipe.scene_gpu);
        let st = g.pool.streamer.latest_stats;
        assert!(st.resident_bytes <= 96 * 1024);
        assert!(st.uploaded_bytes_frame <= 16 * 1024);
        assert!(
            g.pool.streamer.verify_top_down_invariant(),
            "frame {f}: top-down parent-before-child residency invariant violated!"
        );
        max_resident = max_resident.max(st.resident_groups);
        if st.uploaded_bytes_frame > 0 && f < 12 {
            saw_upload = true;
            // The one terrain instance has unit stretch. Only layers whose
            // projected cut can reach an admitted group need another pass.
            let slices = pipe.extractor.cascades.context("terrain cascades")?.slices;
            let asset = g.pool.streamer.assets.first().context("terrain DAG")?;
            let frame = g.pool.streamer.frame_counter;
            let changes = asset.changes[(frame % vela::streaming::ADMISSION_FRAMES) as usize];
            assert_eq!(changes.frame, frame);
            for (i, entry) in pipe.extractor.shadow_cache.entries.iter().enumerate() {
                if pipe.static_streams[i].total_dag_tiles == 0 {
                    continue;
                }
                let hit = pipe.extractor.cache_plan.hit_mask & (1 << i) != 0;
                let error = slices[i].lod_error(i);
                if changes.admitted > error {
                    assert!(!entry.static_valid, "never cache a partial page fade");
                    refreshed_cached_cut |= hit;
                } else if hit && changes.admitted.max(changes.evicted) < 0.97 * error {
                    assert!(
                        entry.static_valid,
                        "sub-texel pages must not evict this layer"
                    );
                    retained_coarse_cut = true;
                }
            }
        }
        if (8..12).contains(&f) && st.requested_groups_frame > 0 && st.uploaded_bytes_frame == 0 {
            assert_eq!(st.evicted_groups_frame, 0);
            stable_under_pressure = true;
        }
        if f >= 13 && st.evicted_groups_frame > 0 {
            saw_eviction = true;
        }
    }
    if pipe.supports_gpu_cull() {
        assert!(
            saw_upload && max_resident > 1,
            "expected GPU-demand streaming admission (max_resident={max_resident})"
        );
        assert!(
            saw_eviction,
            "expected LRU leaf-first eviction under 96 KiB cap (max_resident={max_resident})"
        );
        assert!(refreshed_cached_cut);
        assert!(retained_coarse_cut);
        assert!(
            stable_under_pressure,
            "visible pages should settle despite outstanding requests"
        );
        // Let the same view finish loading without eviction pressure.
        gpu::lock_scene(&pipe.scene_gpu).pool.policy = StreamingPolicy::Budgeted {
            upload_bytes_per_frame: 4 * 1024 * 1024,
            max_resident_bytes: 0,
        };
        for _ in 0..vela::streaming::ADMISSION_FRAMES + 3 {
            pipe.render(&queue, &mut scene, camera, &view)?;
            device.poll(w::PollType::wait_indefinitely())?;
        }
        assert_eq!(pipe.extractor.cache_plan.frame_hits, 4);
        // Lazily discovering an ordinary mesh level must not discard the
        // streamed terrain or its outstanding residency feedback.
        let mut g = gpu::lock_scene(&pipe.scene_gpu);
        let bytes = g.pool.streamer.resident_bytes;
        let capacity = g.pool.vertex_capacity;
        let next = Geometry::sphere_geometry(1., 128, 128)?;
        g.pool.ensure(&device, &queue, &next)?;
        assert!(g.pool.vertex_capacity > capacity);
        assert_eq!(g.pool.streamer.resident_bytes, bytes);
        assert!(g.pool.streamer.verify_top_down_invariant());

        // Simulate overlapping updates to one cut without depending on the
        // asynchronous GPU readback schedule. A finer admission must neither
        // hide nor extend an earlier visible fade.
        use vela::lighting::{ShadowPageState as State, shadow_page_state};
        use vela::streaming::ADMISSION_FRAMES;
        let asset = g
            .pool
            .streamer
            .assets
            .first_mut()
            .context("resident terrain")?;
        let stream = gpu::Stream {
            dag_min_errors: vec![(asset.key, 3.), (asset.key, 1.)],
            ..Default::default()
        };
        let start = 2 * ADMISSION_FRAMES;
        asset.changes.fill(Default::default());
        asset.changes[0].record(start, 2., true);
        asset.changes[0].record(start, 0.1, true);
        asset.changes[1].record(start + 1, 0.2, true);
        asset.admitted_frame = Some(start + 1);
        asset.changed_frame = start + 1;
        g.pool.streamer.frame_counter = start + 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.), State::Stable);
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Fading);
        g.pool.streamer.frame_counter = start + ADMISSION_FRAMES - 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Changed);
        g.pool.streamer.frame_counter += 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Stable);
        let now = g.pool.streamer.frame_counter;
        let asset = g
            .pool
            .streamer
            .assets
            .first_mut()
            .context("resident terrain")?;
        asset.changes[0].record(now, 1.5, false);
        asset.changed_frame = now;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.), State::Changed);
        g.pool.streamer.frame_counter += 1;
        assert_eq!(shadow_page_state(&g.pool, &stream, 0.1), State::Stable);
    }
    Ok(())
}
