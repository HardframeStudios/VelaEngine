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
