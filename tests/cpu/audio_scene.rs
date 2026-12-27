use vela::prelude::*;

#[test]
fn poses_follow_parents_and_removal_retries_after_backpressure() -> anyhow::Result<()> {
    let (mut control, mut renderer) = AudioRenderer::channel(8, [Clip::mono(8, &[1.; 8])], 1, 1, 1);
    let h = control.play(
        0,
        Playback {
            looping: true,
            ..Default::default()
        },
    )?;
    let mut audio = AudioScene::new(control);
    let mut scene = Scene::new();
    let body = scene
        .add("actor")
        .at(1., 0., 0.)
        .rotate(Quat::from_rotation_y(1.))
        .id();
    scene
        .child(body, "head")?
        .with(AudioListener::default())
        .id();
    let speaker = scene
        .child(body, "speaker")?
        .at(2., 0., 0.)
        .with(AudioSource::new(h))
        .id();
    scene.update_world();
    assert_eq!(audio.sync(&scene), Err(AudioError::QueueFull));
    renderer.render(&mut []);
    assert_eq!(audio.sync(&scene), Err(AudioError::QueueFull));
    renderer.render(&mut []);
    audio.sync(&scene)?;
    let mut out = [[0.; 2]];
    renderer.render(&mut out);
    assert!(out[0][0] < 0.001 && (out[0][1] - 0.5).abs() < 0.001);
    scene.transform_mut(body)?.position = Vec3::Y;
    scene.update_world();
    assert_eq!(audio.sync(&scene), Err(AudioError::QueueFull));
    renderer.render(&mut []);
    // The source went first this time. Retry the listener, then remove
    // the source with that update still occupying the only queue slot.
    audio.sync(&scene)?;
    scene.remove(speaker)?;
    assert_eq!(audio.sync(&scene), Err(AudioError::QueueFull));
    renderer.render(&mut []);
    assert_eq!(renderer.mixer.bus.listener.position, Vec3::Y);
    audio.sync(&scene)?;
    renderer.render(&mut out);
    assert_eq!(out, [[0.; 2]]);
    assert!(renderer.voice(h).is_none());
    Ok(())
}

#[cfg(feature = "audio-occlusion")]
#[test]
fn filtered_obstruction_uses_only_the_listener_source_segment() -> anyhow::Result<()> {
    use vela::physics::{Aabb, Collider, Shape, SpatialWorld};
    let (mut control, mut renderer) = AudioRenderer::channel(8, [Clip::mono(8, &[1.; 8])], 1, 1, 8);
    let h = control.play(
        0,
        Playback {
            looping: true,
            ..Default::default()
        },
    )?;
    let mut audio = AudioScene::new(control);
    let mut scene = Scene::new();
    let emitter = scene
        .add("source")
        .at(2., 0., 0.)
        .with(AudioSource::new(h))
        .with(Occlusion::default())
        .id();
    scene.update_world();
    let wall = |id, x| {
        Collider::new(
            id,
            Shape::Box(Aabb {
                center: Vec3::X * x,
                half: Vec3::splat(0.1),
            }),
        )
    };
    let world = SpatialWorld::new(vec![wall(1, 1.), wall(2, 3.)]);
    audio.sync_occluded(&scene, &world)?;
    let mut out = [[0.; 2]; 128];
    renderer.render(&mut out);
    assert_eq!(out[0], [0., 0.125]);
    if let Some(occ) = scene.get_mut::<Occlusion>(emitter) {
        occ.radius = 1.;
    }
    audio.sync_occluded(&scene, &world)?;
    renderer.render(&mut out);
    // Only the centre of the disk is blocked by the narrow post.
    let expected = 0.5 * ((4. + 0.25_f32.powi(2)) / 5.).sqrt();
    assert!((out[127][1] - expected).abs() < 1e-6);
    if let Some(occ) = scene.get_mut::<Occlusion>(emitter) {
        occ.filter.ignore = Some(1);
    }
    audio.sync_occluded(&scene, &world)?;
    renderer.render(&mut out);
    assert_eq!(out[127], [0., 0.5]);
    Ok(())
}

#[cfg(feature = "audio-occlusion")]
#[test]
fn occlusion_ray_budget_rotates_round_robin_without_starvation() -> anyhow::Result<()> {
    use vela::physics::{Aabb, Collider, Shape, SpatialWorld};
    use vela::prelude::{
        AudioListener, AudioSource, Occlusion, OcclusionCacheConfig, OcclusionStats, TieBreaker,
    };
    let _tie = TieBreaker::NewestOnset;
    let _stats = OcclusionStats::default();
    let (mut control, mut renderer) =
        AudioRenderer::channel(48_000, [Clip::mono(48_000, &[1.; 64])], 16, 16, 64);
    let mut scene = Scene::new();
    scene.add("listener").with(AudioListener::default());
    for i in 0..3 {
        let h = control.play(
            0,
            Playback {
                looping: true,
                gain: 0.5,
                ..Default::default()
            },
        )?;
        scene
            .add(format!("src_{i}"))
            .at(2., 0., (i as f32) * 0.5)
            .with(AudioSource::new(h))
            .with(Occlusion::default());
    }
    let mut audio = AudioScene::new(control);
    audio.occlusion_cache = OcclusionCacheConfig {
        enabled: true,
        position_epsilon: 0.01,
        ray_budget: 1,
        ..Default::default()
    };
    scene.update_world();
    let world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(1., 0., 0.5),
            half: Vec3::new(0.1, 2., 3.),
        }),
    )]);
    // With ray_budget = 1 across 3 sources, 3 ticks must visit all 3 sources via round-robin cursor
    for _ in 0..3 {
        audio.sync_occluded(&scene, &world)?;
    }
    let cached_count = audio
        .bindings
        .iter()
        .filter(|b| b.cached_occlusion.is_some())
        .count();
    assert_eq!(
        cached_count, 3,
        "round-robin cursor starved later occluded emitters"
    );
    // 4th tick hits cache for all 3 (0 rays cast!)
    audio.sync_occluded(&scene, &world)?;
    assert_eq!(audio.occlusion_stats.rays_cast, 0);
    assert_eq!(audio.occlusion_stats.cache_hits, 3);
    // Bumping epoch invalidates cache cleanly
    let e = audio.bump_obstruction_epoch();
    assert_eq!(e, 1);
    audio.sync_occluded(&scene, &world)?;
    assert_eq!(audio.occlusion_stats.rays_cast, 1);
    let mut out = [[0.; 2]; 32];
    renderer.render(&mut out);
    Ok(())
}

#[cfg(feature = "audio-occlusion")]
#[test]
fn sync_occluded_prioritizes_uncached_oneshots_and_preserves_state_on_queue_full() {
    use vela::audio_scene::{AudioScene, Occlusion};
    use vela::physics::{Aabb, Collider, Shape, SpatialWorld};

    let clip = Clip::mono(48_000, &[0.5; 256]);
    let (mut ctrl, mut renderer) = AudioRenderer::channel(48_000, [clip], 8, 8, 64);
    let h_loop1 = ctrl.play(0, Playback::default()).ok();
    let h_loop2 = ctrl.play(0, Playback::default()).ok();
    let (Some(h_loop1), Some(h_loop2)) = (h_loop1, h_loop2) else {
        panic!("expected handles");
    };
    let mut audio = AudioScene::new(ctrl);
    audio.occlusion_cache.enabled = true;
    audio.occlusion_cache.ray_budget = 4;
    audio.doppler_dt = 1.0 / 60.0;

    let wall = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0.0, 0.0, -2.0),
            half: Vec3::new(5.0, 5.0, 0.2),
        }),
    )]);
    let mut scene = Scene::new();
    scene
        .add("listener")
        .at(0.0, 0.0, 0.0)
        .with(AudioListener::default());
    scene
        .add("loop1")
        .at(0.0, 0.0, -5.0)
        .with(AudioSource::new(h_loop1))
        .with(Occlusion {
            transmission: 0.2,
            ..Default::default()
        });
    scene
        .add("loop2")
        .at(1.0, 0.0, -5.0)
        .with(AudioSource::new(h_loop2))
        .with(Occlusion {
            transmission: 0.2,
            ..Default::default()
        });
    scene.update_world();
    assert!(audio.sync_occluded(&scene, &wall).is_ok());
    let mut buf = [[0.0; 2]; 16];
    renderer.render(&mut buf);

    // Bump epoch (door changed), tighten budget to 1 ray, and spawn a fresh occluded one-shot at the tail!
    audio.bump_obstruction_epoch();
    audio.occlusion_cache.ray_budget = 1;
    let h_shot = audio.control.play(0, Playback::default()).ok();
    let Some(h_shot) = h_shot else {
        panic!("expected oneshot handle");
    };
    scene
        .add("shot")
        .at(-1.0, 0.0, -5.0)
        .with(AudioSource::new(h_shot))
        .with(Occlusion {
            transmission: 0.15,
            ..Default::default()
        });
    scene.update_world();
    assert!(audio.sync_occluded(&scene, &wall).is_ok());

    // The newly spawned one-shot MUST have spent the single ray budget (transmission == 0.15),
    // rather than being deferred with unoccluded 1.0 behind the two cached loops!
    let shot_binding = &audio.bindings[h_shot.slot];
    assert!(
        shot_binding.cached_occlusion.is_some(),
        "uncached one-shot must evaluate before stale cached loops"
    );
    if let Some((_, _, _, gain)) = shot_binding.cached_occlusion {
        assert!(
            (gain - 0.15).abs() < 1e-5,
            "expected occluded 0.15, got {gain}"
        );
    }
}

/// Behind a door that has just closed, every source goes quiet within a bounded number of
/// calls and no call casts more rays than the budget, although a source with a radius needs
/// five and all of them stay stale.
#[cfg(feature = "audio-occlusion")]
#[test]
fn every_ray_budget_reaches_every_source_of_any_radius() -> anyhow::Result<()> {
    use vela::physics::{Aabb, Collider, Shape, SpatialWorld};
    use vela::prelude::{AudioListener, AudioSource, Occlusion};
    let open = SpatialWorld::new(vec![]);
    let closed = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(1.07, 0., 0.),
            half: Vec3::new(0.11, 3.3, 9.7),
        }),
    )]);
    // Bit `i % 5` set: source `i` has a radius.
    for (budget, count, wide) in (1..=6).flat_map(|budget| {
        [1, 4, 7, 10].into_iter().flat_map(move |count| {
            [0b00000, 0b11111, 0b01010, 0b10000].map(move |wide| (budget, count, wide))
        })
    }) {
        let case = format!("ray_budget {budget}, {count} sources, wide {wide:05b}");
        let clip = Clip::mono(48_000, &[0.37; 64]);
        let (mut control, mut renderer) = AudioRenderer::channel(48_000, [clip], 16, 16, 64);
        let mut scene = Scene::new();
        scene.add("listener").with(AudioListener::default());
        for i in 0..count {
            let looping = Playback {
                looping: true,
                ..Default::default()
            };
            let handle = control.play(0, looping)?;
            scene
                .add(format!("source {i}"))
                .at(2.13, 0., i as f32 * 0.29)
                .with(AudioSource::new(handle))
                .with(Occlusion {
                    radius: if wide >> (i % 5) & 1 == 1 { 0.37 } else { 0. },
                    ..Default::default()
                });
        }
        scene.update_world();
        let mut audio = AudioScene::new(control);
        audio.occlusion_cache.enabled = true;
        audio.occlusion_cache.ray_budget = budget;
        // Twice: what began before the door closed is not yet right.
        let rays = |i: usize| if wide >> (i % 5) & 1 == 1 { 5 } else { 1 };
        let calls = 2 * (0..count).map(rays).sum::<usize>().div_ceil(budget);
        let mut out = [[0.; 2]; 32];
        for world in [&open, &closed] {
            for _ in 0..calls {
                audio.bump_obstruction_epoch();
                audio.sync_occluded(&scene, world)?;
                let stats = audio.occlusion_stats;
                assert!(
                    (1..=budget).contains(&stats.rays_cast),
                    "{case}: {} rays in one call",
                    stats.rays_cast
                );
                renderer.render(&mut out);
            }
            let expected = if std::ptr::eq(world, &open) { 1. } else { 0.25 };
            let gains: Vec<_> = audio
                .bindings
                .iter()
                .filter(|b| b.handle.is_some())
                .map(|b| b.cached_occlusion.map(|c| c.3))
                .collect();
            assert_eq!(gains, vec![Some(expected); count], "{case}");
        }
    }
    Ok(())
}

/// A paused loop keeps its slot until its object is removed, then gives it back.
#[test]
fn removing_a_paused_loop_returns_its_slot() -> anyhow::Result<()> {
    let clip = Clip::mono(48_000, &[0.37; 7919]);
    let (control, mut renderer) = AudioRenderer::channel(48_000, [clip], 1, 1, 8);
    let mut audio = AudioScene::new(control);
    let mut scene = Scene::new();
    let looping = Playback {
        looping: true,
        ..Default::default()
    };
    let h = audio.control.play(0, looping)?;
    let id = scene.add("beacon").with(AudioSource::new(h)).id();
    scene.update_world();
    audio.sync(&scene)?;
    audio.control.send(AudioCommand::Pitch(h, 0.))?;
    let mut out = [[0.; 2]; 479];
    renderer.render(&mut out);
    audio.control.collect();
    assert!(audio.control.contains(h), "a pause alone ended the voice");
    scene.remove(id)?;
    audio.sync(&scene)?;
    renderer.render(&mut out);
    audio.control.play(0, looping)?;
    Ok(())
}
