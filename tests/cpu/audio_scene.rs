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

#[test]
fn audio_scene_rebase_origin_resets_doppler_velocity_without_spike() -> anyhow::Result<()> {
    let clip = Clip::mono(48_000, &[0.5; 256]);
    let (mut control, mut renderer) = AudioRenderer::channel(48_000, [clip], 8, 8, 64);
    let mut scene = Scene::new();
    scene
        .spawn_at_world("listener", [600.0, 0.0, 0.0])
        .with(AudioListener::default());

    let mut handles = Vec::with_capacity(4);
    let mut objects = Vec::with_capacity(4);
    for i in 0..4 {
        let h = control.play(
            0,
            Playback {
                looping: true,
                ..Default::default()
            },
        )?;
        let id = scene
            .spawn_at_world(format!("src_{i}"), [602.0 + i as f64, 0.0, 0.0])
            .with(AudioSource::new(h))
            .id();
        handles.push(h);
        objects.push(id);
    }

    let mut audio = AudioScene::new(control);
    audio.doppler_dt = 1.0 / 60.0;
    audio.doppler_smoothing = 0.25;

    let mut out = [[0.; 2]; 32];
    scene.update_world();
    audio.sync(&scene)?;
    renderer.render(&mut out);

    // Rebase origin by 1024 m along +X; local positions jump by -1024 m.
    assert!(scene.rebase_origin([1024.0, 0.0, 0.0], 1024.0));
    assert_eq!(scene.origin_generation, 1);
    scene.update_world();
    audio.sync(&scene)?;
    renderer.render(&mut out);

    assert_eq!(audio.origin_generation, 1);
    assert!(
        renderer.mixer.bus.listener.velocity.length() < 1e-4,
        "fake listener Doppler spike after rebase: {:?}",
        renderer.mixer.bus.listener.velocity
    );
    let listener_pos = renderer.mixer.bus.listener.position;
    for (i, &h) in handles.iter().enumerate() {
        let emitter = renderer
            .voice(h)
            .and_then(|v| v.emitter)
            .ok_or_else(|| anyhow::anyhow!("missing emitter for voice {i}"))?;
        assert!(
            emitter.velocity.length() < 1e-4,
            "fake source Doppler spike after rebase: {:?}",
            emitter.velocity
        );
        let rel = emitter.position - listener_pos;
        assert!(
            (rel - Vec3::new(2.0 + i as f32, 0.0, 0.0)).length() < 1e-3,
            "source {i} relative pose drifted after rebase: {rel:?}"
        );
    }

    // Subsequent genuine motion resumes smooth Doppler derivation without residual jump.
    scene.transform_mut(objects[0])?.position.x += 0.5;
    scene.update_world();
    audio.sync(&scene)?;
    renderer.render(&mut out);
    let moved = renderer
        .voice(handles[0])
        .and_then(|v| v.emitter)
        .ok_or_else(|| anyhow::anyhow!("missing emitter 0"))?;
    assert!(
        (moved.velocity.x - 7.5).abs() < 0.05,
        "expected smooth 7.5 m/s post-rebase velocity, got {:?}",
        moved.velocity
    );
    Ok(())
}

#[test]
fn audio_scene_rebase_and_queue_pressure_keep_all_spatial_voices_coherent() -> anyhow::Result<()> {
    // 1. Rebase with 16 active spatial voices when only 1 command slot remains free:
    //    atomic ShiftOrigin updates listener + all 16 voices together without stranding any voice 1024 m away.
    let clip = Clip::mono(48_000, &[0.5; 256]);
    let (mut control, mut renderer) = AudioRenderer::channel(48_000, [clip.clone()], 16, 16, 32);
    let mut scene = Scene::new();
    scene
        .spawn_at_world("listener", [600.0, 0.0, 0.0])
        .with(AudioListener::default());

    let mut handles = Vec::with_capacity(16);
    for i in 0..16 {
        let h = control.play(
            0,
            Playback {
                looping: true,
                ..Default::default()
            },
        )?;
        scene
            .spawn_at_world(format!("voice_{i}"), [601.0 + i as f64, 0.0, 0.0])
            .with(AudioSource::new(h));
        handles.push(h);
    }

    let mut audio = AudioScene::new(control);
    let mut out = [[0.; 2]; 16];
    scene.update_world();
    // Drain Play commands first, then sync initial poses.
    renderer.render(&mut out);
    audio.sync(&scene)?;
    renderer.render(&mut out);

    // Fill 31 of 32 command slots, leaving just 1 slot free when rebase_origin fires.
    for _ in 0..31 {
        audio
            .control
            .send(AudioCommand::BusGain(AudioBus::Dialogue, 1.0))?;
    }
    assert_eq!(audio.control.commands.slots(), 1);
    assert!(scene.rebase_origin([1024.0, 0.0, 0.0], 1024.0));
    scene.update_world();
    audio.sync(&scene)?;
    renderer.render(&mut out);

    let listener_pos = renderer.mixer.bus.listener.position;
    assert!((listener_pos.x - (-424.0)).abs() < 1e-3);
    for (i, &h) in handles.iter().enumerate() {
        let emitter = renderer
            .voice(h)
            .and_then(|v| v.emitter)
            .ok_or_else(|| anyhow::anyhow!("missing voice {i}"))?;
        let rel = emitter.position - listener_pos;
        assert!(
            (rel - Vec3::new(1.0 + i as f32, 0.0, 0.0)).length() < 1e-3,
            "voice {i} stranded after rebase under queue pressure: rel={rel:?}"
        );
    }

    // 2. Non-rebase mass move of listener + 16 sources under transient queue pressure (9 free of 32):
    //    must defer atomically instead of moving listener while dropping 8/16 spatial voices, then apply all 17 next tick.
    let (mut control2, mut renderer2) = AudioRenderer::channel(48_000, [clip], 16, 16, 32);
    let mut scene2 = Scene::new();
    let listener_id = scene2
        .add("listener")
        .at(0.0, 0.0, 0.0)
        .with(AudioListener::default())
        .id();
    let mut handles2 = Vec::with_capacity(16);
    let mut ids2 = Vec::with_capacity(16);
    for i in 0..16 {
        let h = control2.play(
            0,
            Playback {
                looping: true,
                ..Default::default()
            },
        )?;
        let id = scene2
            .add(format!("src_{i}"))
            .at(1.0 + i as f32, 0.0, 0.0)
            .with(AudioSource::new(h))
            .id();
        handles2.push(h);
        ids2.push(id);
    }
    let mut audio2 = AudioScene::new(control2);
    scene2.update_world();
    renderer2.render(&mut out);
    audio2.sync(&scene2)?;
    renderer2.render(&mut out);

    // Pre-fill 23 slots so only 9 free slots remain (< 17 dirty updates, <= 32 capacity).
    for _ in 0..23 {
        audio2
            .control
            .send(AudioCommand::BusGain(AudioBus::Dialogue, 1.0))?;
    }
    assert_eq!(audio2.control.commands.slots(), 9);
    scene2.transform_mut(listener_id)?.position.x = 500.0;
    for (i, &id) in ids2.iter().enumerate() {
        scene2.transform_mut(id)?.position.x = 501.0 + i as f32;
    }
    scene2.update_world();
    assert_eq!(audio2.sync(&scene2), Err(AudioError::QueueFull));

    // Audio thread drains the 23 prior commands: listener and all 16 voices stay coherent at old epoch (0 m).
    renderer2.render(&mut out);
    assert!((renderer2.mixer.bus.listener.position.x - 0.0).abs() < 1e-3);
    for (i, &h) in handles2.iter().enumerate() {
        let emitter = renderer2
            .voice(h)
            .and_then(|v| v.emitter)
            .ok_or_else(|| anyhow::anyhow!("missing voice2 {i}"))?;
        assert!((emitter.position.x - (1.0 + i as f32)).abs() < 1e-3);
    }

    // Next tick has full queue capacity: listener + all 16 spatial updates land together atomically.
    audio2.sync(&scene2)?;
    renderer2.render(&mut out);
    assert!((renderer2.mixer.bus.listener.position.x - 500.0).abs() < 1e-3);
    for (i, &h) in handles2.iter().enumerate() {
        let emitter = renderer2
            .voice(h)
            .and_then(|v| v.emitter)
            .ok_or_else(|| anyhow::anyhow!("missing voice2 {i} after retry"))?;
        assert!(
            (emitter.position.x - (501.0 + i as f32)).abs() < 1e-3,
            "voice {i} missed spatial update after queue drain: {:?}",
            emitter.position
        );
    }
    Ok(())
}

/// Pitch of every block of a car that passes the listener at 30 m/s and may stop in block 40, in
/// which the origin first shifts.
fn passing_car(stop: bool, shifts: usize, smoothing: f32, jump: f64) -> anyhow::Result<Vec<f64>> {
    let clip = Clip::mono(48_000, &vec![0.5; 96_000]);
    let (mut control, mut renderer) = AudioRenderer::channel(48_000, [clip], 1, 1, 64);
    let handle = control.play(0, Playback::default())?;
    let mut scene = Scene::new();
    let ear = scene
        .spawn_at_world("ear", [0.; 3])
        .with(AudioListener::default())
        .id();
    let car = scene
        .spawn_at_world("car", [0., 0., -60.])
        .with(AudioSource::new(handle))
        .id();
    let mut audio = AudioScene::new(control);
    (audio.doppler_dt, audio.doppler_smoothing) = (1. / 60., smoothing);
    let mut block = [[0.; 2]; 160];
    (0..56)
        .map(|i| {
            let step = if stop { i.min(39) } else { i };
            let x = if i < 40 { 0. } else { jump };
            scene.set_world_pos(ear, [x, 0., 0.])?;
            scene.set_world_pos(car, [x, 0., -60. + 0.5 * step as f64])?;
            if (40..40 + shifts).contains(&i) {
                let cells = (i - 39) as f64;
                anyhow::ensure!(scene.rebase_origin([jump + 256. * cells, 0., 0.], 256.));
            }
            scene.update_world();
            audio.sync(&scene)?;
            let start = renderer.mixer.voices[0].cursor;
            renderer.render(&mut block);
            Ok((renderer.mixer.voices[0].cursor - start) / 160.)
        })
        .collect()
}

#[test]
fn origin_shifts_change_no_doppler_pitch() -> anyhow::Result<()> {
    for smoothing in [0.25, 1.] {
        for stop in [false, true] {
            let steady = passing_car(stop, 0, smoothing, 0.)?;
            for shifts in [1, 2, 8] {
                let shifted = passing_car(stop, shifts, smoothing, 0.)?;
                for (i, (a, b)) in shifted.iter().zip(&steady).enumerate() {
                    let cents = 1200. * (a / b).log2();
                    anyhow::ensure!(
                        cents.abs() < 0.5,
                        "stop={stop} shifts={shifts} smoothing={smoothing}: block {i} is off by {cents} cents"
                    );
                }
            }
        }
        // A jump that shifts the origin is no motion: the car is silent about it, as if it stopped.
        let stopped = passing_car(true, 0, 1., 0.)?;
        let jumped = passing_car(true, 1, smoothing, 5_000.)?;
        for (a, b) in jumped.iter().zip(&stopped).skip(40) {
            let cents = 1200. * (a / b).log2();
            anyhow::ensure!(cents.abs() < 0.5, "a jump is heard: {cents} cents");
        }
    }
    Ok(())
}

/// A shift far out, or one while no velocities are derived, leaves no motion to a car that stands.
#[test]
fn origin_shifts_leave_no_stale_velocity() -> anyhow::Result<()> {
    for (x, paused) in [(0., true), (20_000., false), (1_000_000., false)] {
        let (mut control, _renderer) =
            AudioRenderer::channel(48_000, [Clip::mono(48_000, &[0.5; 64])], 1, 1, 64);
        let handle = control.play(0, Playback::default())?;
        let mut scene = Scene::new();
        scene
            .spawn_at_world("ear", [x, 0., 0.])
            .with(AudioListener::default());
        let car = scene
            .spawn_at_world("car", [x, 0., -60.])
            .with(AudioSource::new(handle))
            .id();
        let mut audio = AudioScene::new(control);
        (audio.doppler_dt, audio.doppler_smoothing) = (1. / 60., 1.);
        for i in 0..4 {
            scene.set_world_pos(car, [x, 0., -60. + 0.5 * f64::from(i)])?;
            scene.update_world();
            audio.sync(&scene)?;
        }
        let speed = |audio: &AudioScene| audio.bindings[0].smoothed_velocity.length();
        anyhow::ensure!((speed(&audio) - 30.).abs() < 0.1, "the car does not move");
        if paused {
            audio.doppler_dt = 0.;
        }
        anyhow::ensure!(scene.rebase_origin([x + 256., 0., 0.], 256.));
        scene.update_world();
        audio.sync(&scene)?;
        audio.doppler_dt = 1. / 60.;
        if paused {
            audio.sync(&scene)?;
        }
        let sent = audio.bindings[0].sent.map(|(emitter, _)| emitter.velocity);
        anyhow::ensure!(
            speed(&audio) == 0. && sent == Some(Vec3::ZERO),
            "x={x} paused={paused}: {sent:?}"
        );
    }
    Ok(())
}

/// A shift far out filters the rounding of its own axis only: a translated listener and source
/// that stand stay still, and motion on the same or another axis keeps its velocity.
#[test]
fn origin_shifts_keep_translated_axis_motion() -> anyhow::Result<()> {
    const FAR: f64 = 1_048_576.0;
    let far = |axis: usize| {
        let mut pos = [0.; 3];
        pos[axis] = FAR;
        pos
    };
    // (translated axis, listener velocity, source velocity)
    let cases: [(usize, [f32; 3], [f32; 3]); 8] = [
        (0, [0.; 3], [0.; 3]),
        (1, [0.; 3], [0.; 3]),
        (2, [0.; 3], [0.; 3]),
        (0, [15., 0., 0.], [15., 0., 0.]),
        (0, [0., 15., 0.], [0., 0., 15.]),
        (1, [0., 15., 0.], [15., 0., 0.]),
        (1, [0., 0., 15.], [0., 15., 0.]),
        (2, [15., 0., 0.], [0., 0., 15.]),
    ];
    let dt = 1. / 60.;
    for (axis, listener_vel, source_vel) in cases {
        let (mut control, _renderer) =
            AudioRenderer::channel(48_000, [Clip::mono(48_000, &[0.5; 64])], 1, 1, 64);
        let handle = control.play(0, Playback::default())?;
        let mut scene = Scene::new();
        let base = far(axis);
        let listener = scene
            .spawn_at_world("ear", base)
            .with(AudioListener::default())
            .id();
        let source_base = [base[0] + 4., base[1], base[2] - 60.];
        let source = scene
            .spawn_at_world("speaker", source_base)
            .with(AudioSource::new(handle))
            .id();
        let mut audio = AudioScene::new(control);
        (audio.doppler_dt, audio.doppler_smoothing) = (dt, 1.);
        let mut anchor = [0.; 3];
        anchor[axis] = FAR + 256.;
        for i in 0..4 {
            let time = f64::from(i) * f64::from(dt);
            let listener_pos = std::array::from_fn(|k| base[k] + f64::from(listener_vel[k]) * time);
            let source_pos =
                std::array::from_fn(|k| source_base[k] + f64::from(source_vel[k]) * time);
            scene.set_world_pos(listener, listener_pos)?;
            scene.set_world_pos(source, source_pos)?;
            if i == 2 {
                anyhow::ensure!(scene.rebase_origin(anchor, 256.));
            }
            scene.update_world();
            audio.sync(&scene)?;
            if i != 2 {
                continue;
            }
            let want_listener = Vec3::from_array(listener_vel);
            let want_source = Vec3::from_array(source_vel);
            anyhow::ensure!(
                audio.smoothed_listener_vel.distance(want_listener) < 1e-3,
                "axis {axis} listener vel {:?} != {:?}",
                audio.smoothed_listener_vel,
                want_listener
            );
            anyhow::ensure!(
                audio.bindings[0].smoothed_velocity.distance(want_source) < 1e-3,
                "axis {axis} source vel {:?} != {:?}",
                audio.bindings[0].smoothed_velocity,
                want_source
            );
            let sent = audio.bindings[0].sent.map(|(emitter, _)| emitter.velocity);
            anyhow::ensure!(
                sent.is_some_and(|v| v.distance(want_source) < 1e-3),
                "axis {axis} sent source vel {sent:?} != {want_source:?}"
            );
            anyhow::ensure!(
                audio.listener.velocity.distance(want_listener) < 1e-3,
                "axis {axis} sent listener vel {:?} != {want_listener:?}",
                audio.listener.velocity
            );
        }
    }
    Ok(())
}
