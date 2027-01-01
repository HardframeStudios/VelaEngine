//! Regression tests for streaming per-page fault isolation (C150) and
//! audio scene floating-origin rebase / queue pressure coherence (C096/C097).

#[cfg(all(feature = "range-streaming", not(target_arch = "wasm32")))]
#[test]
fn page_cache_failed_page_releases_budget_and_never_starves_healthy_pages() -> anyhow::Result<()> {
    use std::{fs, io, sync::Arc, time::Duration};
    use vela::asset::ranges::{PageCache, Source};

    if vela::workers::global_pool().helper_count == 0 {
        return Ok(());
    }
    let path = std::env::temp_dir().join(format!("vela-c150-pagecache-{}.bin", std::process::id()));
    let mut file_bytes = vec![0x11u8; 64];
    file_bytes.extend_from_slice(&[0x22u8; 64]);
    fs::write(&path, &file_bytes)?;
    // Claim 192 B (3 x 64 B pages) on a 128 B file so page 2 fails with UnexpectedEof.
    let source = Arc::new(Source {
        file: fs::File::open(&path)?,
        path: path.clone(),
        len: 192,
    });

    let mut pages = PageCache::new(64);
    assert!(pages.window(&source, 128..192, 0)?.is_none());
    assert_eq!(pages.stats.pending, 1);
    assert_eq!(pages.stats.bytes, 64);

    let done = pages.rx.recv_timeout(Duration::from_secs(5))?;
    pages.tx.send(done)?;
    pages.poll();

    assert_eq!(pages.stats.pending, 0);
    assert_eq!(
        pages.stats.bytes, 0,
        "failed page must release its byte charge immediately"
    );
    assert!(pages.pages.is_empty());
    assert!(pages.lru.is_empty());

    // Repeated hits on the failed page must neither charge bytes nor re-enqueue I/O.
    for _ in 0..11 {
        let err = pages.window(&source, 128..192, 0);
        assert!(matches!(err, Err(ref e) if e.kind() == io::ErrorKind::UnexpectedEof));
        assert_eq!(pages.stats.bytes, 0);
        assert_eq!(pages.stats.hits, 0);
        assert_eq!(pages.stats.pending, 0);
    }

    // Both healthy 64 B pages must load cleanly inside the 64 B budget.
    for (range, byte) in [(0..64, 0x11u8), (64..128, 0x22u8)] {
        assert!(pages.window(&source, range.clone(), 0)?.is_none());
        let done = pages.rx.recv_timeout(Duration::from_secs(5))?;
        pages.tx.send(done)?;
        pages.poll();
        let expected = [byte; 64];
        assert_eq!(pages.window(&source, range, 0)?, Some(expected.as_slice()));
        assert_eq!(pages.stats.bytes, 64);
    }

    let _ = fs::remove_file(&path);
    Ok(())
}

#[cfg(all(feature = "range-streaming", not(target_arch = "wasm32")))]
#[test]
fn instance_stream_isolates_corrupt_page_and_retains_healthy_slots_over_eleven_ticks()
-> anyhow::Result<()> {
    use std::{fs, io, sync::Arc, time::Duration};
    use vela::{
        asset::{
            instances::InstanceStream,
            ranges::Source,
            residency::{ResidencyManager, ResourceBudget},
        },
        gpu,
    };

    if vela::workers::global_pool().helper_count == 0 {
        return Ok(());
    }
    let Ok(adapter) =
        pollster::block_on(gpu::wgpu::Instance::default().request_adapter(&Default::default()))
    else {
        return Ok(());
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;

    let path = std::env::temp_dir().join(format!("vela-c150-instances-{}.bin", std::process::id()));
    let mut payload = vec![0xAAu8; 64];
    payload.extend_from_slice(&[0xBBu8; 64]);
    fs::write(&path, &payload)?;
    let source = Arc::new(Source {
        file: fs::File::open(&path)?,
        path: path.clone(),
        len: 192,
    });

    let mut stream = InstanceStream::new(&device, source, 64, 3)?;
    let mut manager = ResidencyManager::new(
        &device,
        &queue,
        ResourceBudget {
            upload_bytes_per_frame: 256,
            ..Default::default()
        },
    );
    // Exact 1-page CPU budget: any pinned failed page would starve both healthy pages.
    manager.pages.budget = 64;
    let mut pool = gpu::GeometryPool::new(&device);

    for tick in 0..11 {
        manager.begin_frame(&mut pool);
        // Corrupt page 128 has the highest priority to ensure it is visited first.
        stream.request(128, 100)?;
        stream.request(0, 50)?;
        stream.request(64, 10)?;
        manager.stream_instances(&mut stream, 256)?;
        let _ = manager.update(&mut pool)?;

        let pending = manager.pages.stats.pending;
        for _ in 0..pending {
            let done = manager.pages.rx.recv_timeout(Duration::from_secs(5))?;
            manager.pages.tx.send(done)?;
        }
        queue.submit([]);

        assert!(
            manager.pages.stats.bytes <= 64,
            "tick {tick}: cache exceeded budget ({})",
            manager.pages.stats.bytes
        );
        if tick >= 3 {
            assert_eq!(
                stream.active.len(),
                2,
                "tick {tick}: both healthy slots must remain active alongside corrupt page"
            );
            assert_eq!(stream.failed.get(&128), Some(&io::ErrorKind::UnexpectedEof));
            assert_eq!(manager.stats.failed, 1);
        }
    }

    // Zeroing the CPU page budget must drain stats.bytes to 0 (nothing pinned by failed page),
    // while both GPU-resident healthy slots remain active.
    manager.pages.budget = 0;
    manager.begin_frame(&mut pool);
    assert_eq!(manager.pages.stats.bytes, 0);
    stream.request(128, 100)?;
    stream.request(0, 50)?;
    stream.request(64, 10)?;
    manager.stream_instances(&mut stream, 256)?;
    assert_eq!(stream.active.len(), 2);
    assert_eq!(manager.pages.stats.bytes, 0);
    queue.submit([]);

    let _ = fs::remove_file(&path);
    Ok(())
}

#[cfg(feature = "audio-scene")]
#[test]
fn audio_scene_rebase_origin_resets_doppler_velocity_without_spike() -> anyhow::Result<()> {
    use vela::prelude::*;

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

#[cfg(feature = "audio-scene")]
#[test]
fn audio_scene_rebase_and_queue_pressure_keep_all_spatial_voices_coherent() -> anyhow::Result<()> {
    use vela::prelude::*;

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
