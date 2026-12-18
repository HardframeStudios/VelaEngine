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
