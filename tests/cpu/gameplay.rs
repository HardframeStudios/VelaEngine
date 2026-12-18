#![cfg(feature = "gameplay")]
use vela::{
    events::{Markers, Sensor},
    navigation::{Steering, target},
    prefab::{Error, MeshKey, Props},
    prelude::*,
};

#[test]
fn motion_stays_finite_after_accumulation_scaling_and_normalization() {
    let mut actions = Actions::default();
    actions
        .axis(0, Control::MotionX, f32::MAX, 0.)
        .bind(1, Control::WheelY);
    actions.feed(Control::MotionX, 2.);
    assert_eq!(actions.state(0).value, f32::MAX);
    assert_eq!(actions.direction(0, 1), Vec2::X);
    for _ in 0..2 {
        actions.feed(Control::WheelY, f32::MIN);
    }
    assert_eq!(actions.actions[1].bindings[0].raw, f32::MIN);
    assert!(
        actions
            .direction(0, 1)
            .abs_diff_eq(Vec2::new(1., -1.).normalize(), 1e-6)
    );
    actions.end_frame();
    assert_eq!(actions.direction(0, 1), Vec2::ZERO);
}

#[cfg(all(
    feature = "gamepad",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))
))]
#[test]
fn gamepad_threshold_edges_do_not_override_samples() -> anyhow::Result<()> {
    use vela::input::gamepad::{Button, EventType::*};
    for button in [Button::LeftTrigger2, Button::South] {
        let code = button.to_nec().ok_or(Error::Invalid)?;
        let mut actions = Actions::default();
        actions.bind(1, (0, button));
        actions.gamepad_input(0, ButtonPressed(button, code));
        actions.gamepad_input(0, ButtonChanged(button, 1., code));
        assert!(actions.state(1).pressed);
        actions.end_frame();
        actions.gamepad_input(0, ButtonReleased(button, code));
        if button == Button::LeftTrigger2 {
            actions.gamepad_input(0, ButtonChanged(button, 0.6, code));
            let state = actions.state(1);
            assert_eq!(state.value, 0.6);
            assert!(!state.pressed && !state.released);
            assert!(actions.ui_input(1, 2, 3, 4).transitions.is_empty());
        }
        actions.gamepad_input(0, ButtonChanged(button, 0., code));
        assert!(actions.state(1).released && !actions.state(1).pressed);
    }
    Ok(())
}

#[test]
fn sources_compose_and_cancel_without_sticking() {
    use Control::*;
    #[cfg(all(
        feature = "desktop",
        not(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))
    ))]
    {
        use vela::winit::event::MouseButton::Other;
        assert_ne!(
            Control::from(Other(u16::MAX)),
            Control::from(Other(u16::MAX - 1))
        );
    }
    let mut actions = Actions::default();
    actions
        .bind(0, Key(1))
        .bind(0, Mouse(0))
        .axis(0, PadAxis(2, 3), 1., 0.25)
        .axis(0, Key(2), -1., 0.)
        .bind(1, MotionX)
        .bind(2, PadButton(2, 1));
    actions.feed(PadAxis(2, 3), 0.24);
    assert!(!actions.state(0).down());
    actions.feed(PadAxis(2, 3), 0.625);
    assert_eq!(actions.state(0).value, 0.5);
    actions.feed(Mouse(0), 1.);
    actions.feed(Key(1), 1.);
    actions.feed(PadButton(2, 1), 1.);
    actions.end_frame();
    actions.disconnect(2);
    actions.feed(Key(1), 0.);
    assert!(actions.state(2).released && !actions.state(0).released);
    actions.feed(Key(2), 1.);
    assert_eq!(actions.state(0).value, 0.);
    actions.remap(0, Key(5));
    actions.feed(Key(1), 1.);
    assert!(!actions.state(0).down());
    actions.end_frame();
    actions.feed(Key(5), 1.);
    actions.feed(Key(5), 0.);
    assert!(actions.state(0).released && actions.state(0).pressed);
    actions.bind(3, Key(3)).bind(3, MotionX);
    actions.feed(Key(3), 2.);
    assert_eq!(actions.state(3).value, 1.);
    actions.feed(MotionX, 15.);
    actions.feed(MotionX, -3.);
    assert_eq!(actions.state(1).value, 12.);
    assert_eq!(actions.state(3).value, 12.);
    actions.end_frame();
    assert!(!actions.state(1).down());
    assert_eq!(actions.state(3).value, 1.);
    assert!(!actions.state(3).pressed && !actions.state(3).released);
    assert!(actions.ui_input(1, 2, 3, 4).transitions.is_empty());
    actions.feed(Key(5), 1.);
    actions.cancel();
    assert!(!actions.state(0).down() && !actions.state(0).released);
}

#[test]
fn prefab_is_portable_and_rejects_invalid_data_before_spawning() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    scene.origin = [1e12, 0., 0.];
    let root = scene.spawn_at_world("world", [1e12 + 0.125, 0., 0.]).id();
    scene.insert(root, Camera::default())?;
    let geometry = Geometry::box_geometry(1., 1., 1.)?;
    let mesh = Mesh::new(geometry.clone(), 0xff00ff_u32);
    let item = scene
        .child(root, "lamp")?
        .at(1., 2., 3.)
        .with(mesh.clone())
        .with(Trigger {
            half: Vec3::ONE,
            interactive: true,
        })
        .with(Camera::orthographic(10., 0., 100.))
        .with(Props(vec![3, 1, 4]))
        .id();
    scene.set_visible(item, false)?;
    assert_eq!(
        Prefab::capture(&scene, None)?.encode(),
        Err(Error::MissingKey)
    );
    scene.insert(item, MeshKey(75))?;
    let bytes = Prefab::capture(&scene, None)?.encode()?;
    assert!(matches!(
        Prefab::decode(&bytes),
        Err(Error::MissingMesh(MeshKey(75)))
    ));
    for end in 0..bytes.len() {
        assert!(Prefab::decode_with(&bytes[..end], |_| Some(mesh.clone())).is_err());
    }
    let level = Prefab::decode_with(&bytes, |key| (key == MeshKey(75)).then(|| mesh.clone()))?;
    let mut restored = level.level()?;
    assert_eq!(Prefab::capture(&restored, None)?.encode()?, bytes);
    let lamp = restored.get_object_by_name("lamp").ok_or(Error::Invalid)?;
    assert_eq!(restored.world_pos(lamp), Some([1e12 + 1.125, 2., 3.]));
    assert!(!restored.is_visible(lamp));
    assert!(restored.get::<Trigger>(lamp).is_some_and(|t| t.interactive));
    assert_eq!(restored.iter::<Camera>().count(), 2);
    let mut prefab = Prefab::capture(&scene, Some(item))?;
    let a = prefab.instantiate(&mut restored, Some(lamp))?[0];
    let b = prefab.instantiate(&mut restored, None)?[0];
    assert_ne!(a, b);
    assert_eq!(restored.parent(a)?, Some(lamp));
    assert_eq!(
        restored.get::<Mesh>(a).map(|m| m.geometry.key()),
        Some(geometry.key())
    );
    assert_eq!(restored.get::<Props>(b), Some(&Props(vec![3, 1, 4])));
    let count = restored.len();
    assert!(level.instantiate(&mut restored, Some(a)).is_err());
    assert!(prefab.instantiate(&mut restored, Some(root)).is_err());
    prefab.nodes[0].parent = Some(0);
    assert!(prefab.instantiate(&mut restored, None).is_err());
    assert_eq!(restored.len(), count);
    Ok(())
}

#[test]
fn edited_anchor_survives_serialization_and_rebasing() -> anyhow::Result<()> {
    let mut source = Scene::new();
    source.origin = [100., 0., 0.];
    let exact = 101. + 1e-9;
    let root = source.spawn_at_world("anchor", [exact, 0., 0.]).id();
    let mut doc = Prefab::capture(&source, Some(root))?;
    assert_eq!(doc.nodes[0].local.position.x, 1.);
    doc.nodes[0].local.position.x = 2.;
    let mut destination = Scene::new();
    destination.origin = [99., 0., 0.];
    let instance = doc.instantiate(&mut destination, None)?[0];
    assert_eq!(destination.node(instance)?.local.position.x, 3.);
    assert_eq!(destination.world_pos(instance), Some([exact + 1., 0., 0.]));
    let restored = Prefab::decode(&doc.encode()?)?.level()?;
    let id = restored
        .get_object_by_name("anchor")
        .ok_or(Error::Invalid)?;
    assert_eq!(restored.node(id)?.local.position.x, 2.);
    assert_eq!(restored.world_pos(id), destination.world_pos(instance));
    Ok(())
}

#[test]
fn capturing_an_edited_world_anchor_applies_its_remainder_once() -> anyhow::Result<()> {
    let mut source = Scene::new();
    let root = source.spawn_at_world("far", [16_777_216.25, 0., 0.]).id();
    source.transform_mut(root)?.position.x = 0.;
    let expected = Some([0.25, 0., 0.]);
    assert_eq!(source.world_pos(root), expected);
    let doc = Prefab::capture(&source, Some(root))?;
    assert_eq!(doc.nodes[0].local.position.x, 0.25);
    assert_eq!(source.node(root)?.local.position.x, 0.);
    let mut scene = Scene::new();
    scene.origin = [100., 0., 0.];
    let id = doc.instantiate(&mut scene, None)?[0];
    assert_eq!(scene.world_pos(id), expected);
    let bytes = doc.encode()?;
    let restored = Prefab::decode(&bytes)?.level()?;
    let id = restored.get_object_by_name("far").ok_or(Error::Invalid)?;
    assert_eq!(restored.world_pos(id), expected);
    assert_eq!(Prefab::capture(&restored, None)?.encode()?, bytes);
    Ok(())
}

#[test]
fn prefab_edits_can_expose_anchor_remainders() -> anyhow::Result<()> {
    let mut source = Scene::new();
    let root = source
        .spawn_at_world("far", [16_777_216.25, -16_777_216.5, 2_f64.powi(60)])
        .id();
    let mut doc = Prefab::capture(&source, Some(root))?;
    doc.nodes[0].local.position = Vec3::new(0., 2., 1.);
    let expected = [0.25, 1.5, 1.];
    let mut destination = Scene::new();
    destination.origin = [100., 200., 300.];
    let id = doc.instantiate(&mut destination, None)?[0];
    assert_eq!(destination.world_pos(id), Some(expected));
    let bytes = doc.encode()?;
    let decoded = Prefab::decode(&bytes)?;
    assert_eq!(decoded.nodes[0].local.position, Vec3::new(0.25, 1.5, 1.));
    assert_eq!(decoded.encode()?, bytes);
    let restored = decoded.level()?;
    let id = restored.get_object_by_name("far").ok_or(Error::Invalid)?;
    assert_eq!(restored.world_pos(id), Some(expected));

    source.origin = [1e30, 0., 0.];
    let id = source.spawn_at_world("distant", source.origin).id();
    let mut doc = Prefab::capture(&source, Some(id))?;
    doc.nodes[0].local.position.x = 1.;
    assert_eq!(doc.encode(), Err(Error::Invalid));
    Ok(())
}

#[test]
fn capture_rejects_a_lost_edit_before_canonicalizing_the_anchor() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    scene.origin = [1e30, 0., 0.];
    let root = scene.spawn_at_world("root", scene.origin).id();
    scene.transform_mut(root)?.position = Vec3::new(1., 2., 0.);
    for selection in [Some(root), None] {
        assert!(matches!(
            Prefab::capture(&scene, selection),
            Err(Error::Invalid)
        ));
    }
    assert_eq!(scene.node(root)?.local.position, Vec3::new(1., 2., 0.));
    scene.transform_mut(root)?.position.x = 0.;
    let doc = Prefab::capture(&scene, None)?;
    assert_eq!(doc.nodes[0].anchor.map(|p| p.0), Some([1e30, 2., 0.]));
    Ok(())
}

#[test]
fn anchor_change_alone_does_not_prove_the_edit_survived() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    scene.origin = [2_f64.powi(60), 0., 0.];
    let id = scene.spawn_at_world("root", [0.; 3]).id();
    let mut doc = Prefab::capture(&scene, None)?;
    for edit in [1., 255., 257.] {
        scene.transform_mut(id)?.position.x = edit;
        assert!(matches!(Prefab::capture(&scene, None), Err(Error::Invalid)));
        doc.nodes[0].local.position.x = edit;
        assert_eq!(doc.encode(), Err(Error::Invalid));
        assert!(matches!(
            doc.instantiate(&mut scene, None),
            Err(Error::Invalid)
        ));
        assert_eq!(scene.len(), 1);
    }
    scene.transform_mut(id)?.position.x = 256.;
    assert_eq!(
        Prefab::capture(&scene, None)?.nodes[0].local.position.x,
        256.
    );
    Ok(())
}

#[test]
fn unrelated_anchors_do_not_change_hierarchy_intersections() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let root = scene.add("rig").at(2_f32.powi(60), 0., 0.).id();
    let actor = scene.child(root, "actor")?.at(1., 0., 0.).id();
    let volume = Trigger {
        half: Vec3::splat(0.5),
        interactive: true,
    };
    scene.child(root, "outside")?.at(2., 0., 0.).with(volume);
    let target = scene
        .child(root, "near")?
        .at(1.25, 0., 0.)
        .with(volume)
        .id();
    let mut sensor = Sensor::new(actor);
    let mut events = Events::default();
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    assert_eq!(events.pending, [GameplayEvent::Enter { actor, target }]);
    events.pending.clear();
    scene.spawn_at_world("unrelated", [0.; 3]);
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    assert!(events.pending.is_empty());
    assert_eq!(sensor.inside, [target]);
    assert_eq!(sensor.focus, Some(target));
    Ok(())
}

#[test]
fn rebasing_changes_neither_trigger_membership_nor_focus() -> anyhow::Result<()> {
    use GameplayEvent::*;
    let mut scene = Scene::new();
    let far = 1e12;
    let actor = scene.spawn_at_world("actor", [far, 0., 0.]).id();
    let trigger = Trigger {
        half: Vec3::splat(0.5),
        interactive: true,
    };
    let target = scene
        .spawn_at_world("target", [far + 1., 0., 0.])
        .with(trigger)
        .id();
    let mut sensor = Sensor::new(actor);
    let mut events = Events::default();
    for origin in [0., far, 0.] {
        scene.rebase_origin([origin, 0., 0.], 1.);
        scene.update_world();
        sensor.update(&scene, true, &mut events);
        assert!(events.pending.is_empty());
        assert!(sensor.inside.is_empty());
        assert_eq!(sensor.focus, None);
    }

    scene.set_world_pos(target, [far + 0.5, 0., 0.])?;
    let root = scene.spawn_at_world("rig", [far, 0., 0.]).id();
    scene.transform_mut(root)?.scale = Vec3::splat(2.);
    let child = scene
        .child(root, "near")?
        .at(0.125, 0., 0.)
        .with(trigger)
        .id();
    scene.child(root, "outside")?.at(0.5, 0., 0.).with(trigger);
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    assert_eq!(
        events.pending,
        [
            Enter { actor, target },
            Enter {
                actor,
                target: child
            }
        ]
    );
    for origin in [far, 0., far] {
        events.pending.clear();
        assert!(scene.rebase_origin([origin, 0., 0.], 1.));
        scene.update_world();
        sensor.update(&scene, true, &mut events);
        assert_eq!(sensor.focus, Some(child));
        assert_eq!(
            events.pending,
            [Interact {
                actor,
                target: child
            }]
        );
    }
    events.pending.clear();
    scene.transform_mut(actor)?.position.x = -0.125;
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    assert_eq!(events.pending, [Exit { actor, target }]);
    Ok(())
}

#[test]
fn interaction_ranks_distances_beyond_f32_square_range() {
    let mut scene = Scene::new();
    let actor = scene.spawn("actor");
    let volume = Trigger {
        half: Vec3::splat(4e19),
        interactive: true,
    };
    scene.add("far").at(3e19, 0., 0.).with(volume);
    let target = scene.add("near").at(2e19, 0., 0.).with(volume).id();
    scene.update_world();
    let mut sensor = Sensor::new(actor);
    let mut events = Events::default();
    sensor.update(&scene, true, &mut events);
    assert_eq!(sensor.focus, Some(target));
    assert_eq!(
        events.pending.last(),
        Some(&GameplayEvent::Interact { actor, target })
    );
}

#[test]
fn looping_markers_include_exact_arrivals_only_once() {
    let actor = Scene::new().spawn("actor");
    let track = Markers(&[(0.2, 7)]);
    let mut events = Events::default();
    for (range, hit) in [
        ([0.9, 0.2], true),
        ([0.2, 0.], false),
        ([0., 0.2], true),
        ([0.2, 0.9], false),
        ([0.9, 0.2_f64.next_up()], false),
    ] {
        assert!(track.emit(actor, range, 1., true, &mut events));
        let expected = hit.then_some(GameplayEvent::Animation { actor, marker: 7 });
        assert_eq!(events.pending, expected.as_slice(), "{range:?}");
        events.pending.clear();
    }
    let track = Markers(&[(0., 0), (0.2, 7)]);
    assert!(track.emit(actor, [1.2, -0.8], 1., true, &mut events));
    assert_eq!(
        events.pending,
        [0, 7, 0, 7].map(|marker| GameplayEvent::Animation { actor, marker })
    );
    events.pending.clear();
    let seam = 3. * 0.7;
    let track = Markers(&[(0., 0)]);
    for range in [[2., seam], [seam, 2.1], [2.1, seam], [seam, 2.]] {
        assert!(track.emit(actor, range, 0.7, true, &mut events));
    }
    assert_eq!(
        events.pending,
        [GameplayEvent::Animation { actor, marker: 0 }; 2]
    );
}

#[test]
fn reverse_playback_keeps_interior_markers_on_their_side_of_the_seam() {
    let actor = Scene::new().spawn("actor");
    let mut events = Events::default();
    let track = Markers(&[(0., 0), (f64::EPSILON / 4., 1), (1_f64.next_down(), 2)]);
    let event = |marker| GameplayEvent::Animation { actor, marker };
    for (range, expected) in [
        ([2., 1.], [2, 1, 0]),
        ([1., 2.], [1, 2, 0]),
        ([0., -1.], [2, 1, 0]),
    ] {
        assert!(track.emit(actor, range, 1., true, &mut events));
        assert_eq!(events.pending, expected.map(event), "{range:?}");
        events.pending.clear();
    }
    let track = Markers(&[(0.7, 3)]);
    assert!(track.emit(actor, [0., -0.3], 1., true, &mut events));
    assert_eq!(events.pending, [event(3)]);
    events.pending.clear();
    assert!(track.emit(actor, [-0.3, -0.4], 1., true, &mut events));
    assert!(events.pending.is_empty());
}

#[test]
fn trigger_reuse_and_bidirectional_animation_edges() -> anyhow::Result<()> {
    let mut scene = Scene::new();
    let actor = scene.spawn("actor");
    let door = Trigger {
        half: Vec3::ONE,
        interactive: true,
    };
    let first = scene.add("door").with(door).id();
    let mut sensor = Sensor::new(actor);
    let mut events = Events::default();
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    sensor.update(&scene, true, &mut events);
    scene.remove(first)?;
    let second = scene.add("door").with(door).id();
    scene.update_world();
    sensor.update(&scene, false, &mut events);
    use GameplayEvent::*;
    assert_eq!(
        events.pending,
        [
            Enter {
                actor,
                target: first
            },
            Interact {
                actor,
                target: first
            },
            Exit {
                actor,
                target: first
            },
            Enter {
                actor,
                target: second
            }
        ]
    );
    events.pending.clear();
    let markers = Markers(&[(0., 0), (0.5, 1)]);
    for range in [[0.5, 2.], [2., 0.5]] {
        assert!(markers.emit(actor, range, 1., true, &mut events));
    }
    assert_eq!(
        events.pending,
        [0, 1, 0, 1, 0, 1].map(|marker| Animation { actor, marker })
    );
    assert!(!markers.emit(actor, [0., f64::INFINITY], 1., true, &mut events));
    Ok(())
}

#[cfg(feature = "animation-blending")]
#[test]
fn marker_edges_follow_a_culled_reverse_mixer() -> anyhow::Result<()> {
    use vela::animation::{AnimationLod, Joint};
    let mut scene = Scene::new();
    let actor = scene.spawn("runner");
    let skeleton = Skeleton::new(vec![Joint::default()])?;
    let clip = AnimationClip {
        duration: 1.,
        ..Default::default()
    };
    let mut mixer = AnimationMixer::new(skeleton.into(), clip.into())?;
    mixer.speed = -1.;
    mixer.looping = false;
    let mut events = Events::default();
    for _ in 0..3 {
        assert!(Markers(&[(0., 0), (0.5, 1)]).advance(actor, &mixer, 0.5, &mut events));
        assert!(!mixer.update(
            0.5,
            AnimationLod {
                visible: false,
                ..Default::default()
            }
        )?);
    }
    assert_eq!(
        events.pending,
        [1, 0].map(|marker| GameplayEvent::Animation { actor, marker })
    );
    Ok(())
}

#[test]
fn nearest_targets_survive_distance_overflow_and_underflow() {
    let invalid = [f32::NAN, 0.];
    let far = [-f32::MAX, 0.];
    let near = [-f32::MAX * 0.5, 0.];
    let origin = Vec2::new(f32::MAX, 0.);
    for search in [target::scalar, target::nearest] {
        assert_eq!(search(origin, &[invalid, far, near, near, far]), Some(2));
        assert_eq!(search(origin, &[invalid, far, invalid, far, near]), Some(4));
        assert_eq!(search(Vec2::ZERO, &[[3e19, 0.], [2e19, 0.]]), Some(1));
        assert_eq!(search(Vec2::ZERO, &[[2e-30, 0.], [1e-30, 0.]]), Some(1));
        assert_eq!(search(Vec2::ZERO, &[[1e-30, 0.], [0., 0.]]), Some(1));
        assert_eq!(search(origin, &[invalid; 5]), None);
        assert_eq!(search(Vec2::NAN, &[far; 4]), None);
        let mut points = [invalid; 35];
        points[2] = [3., 4.];
        points[4] = [5., 0.];
        points[27] = [-3., -4.];
        assert_eq!(search(Vec2::ZERO, &points), Some(2));
        points[34] = [-1., 0.];
        assert_eq!(search(Vec2::ZERO, &points), Some(34));
    }
}

#[test]
fn route_avoids_expensive_cells_and_closed_corners() -> anyhow::Result<()> {
    let mut grid = NavGrid::new([3, 3], 1.).ok_or(Error::Invalid)?;
    let mut pathfinder = Pathfinder::new(&grid);
    let mut route = Route::default();
    grid.set([1, 1], 50);
    assert_eq!(pathfinder.find(&grid, [0, 1], [2, 1], &mut route), Some(28));
    let start = grid.center([0, 1]);
    assert!(
        matches!(route.steer(&grid,start,0.2),Steering::Move(d) if (d.length()-0.2).abs()<1e-6)
    );
    grid.set([1, 1], 0);
    assert_eq!(route.steer(&grid, start, 1.), Steering::Blocked);
    assert_eq!(pathfinder.find(&grid, [0, 1], [2, 1], &mut route), Some(40));
    for y in [0, 2] {
        grid.set([1, y], 0);
    }
    assert_eq!(pathfinder.find(&grid, [0, 1], [2, 1], &mut route), None);
    assert!(route.cells.is_empty());
    assert_eq!(grid.cell(Vec2::new(-0.001, 0.)), None);
    let points: Vec<_> = (0..65)
        .map(|i| {
            [
                if i % 5 == 0 { f32::NAN } else { (i % 8) as f32 },
                (i % 7) as f32,
            ]
        })
        .collect();
    for n in 0..=points.len() {
        let o = Vec2::new(1., 2.);
        assert_eq!(
            target::nearest(o, &points[..n]),
            target::scalar(o, &points[..n])
        );
    }
    Ok(())
}

#[test]
fn steering_checks_post_collision_position() -> anyhow::Result<()> {
    let mut grid = NavGrid::new([3, 2], 1.).ok_or(Error::Invalid)?;
    grid.set([1, 1], 0);
    let mut route = Route::default();
    let mut search = Pathfinder::new(&grid);
    assert_eq!(search.find(&grid, [2, 0], [2, 1], &mut route), Some(10));
    for cell in [[0, 1], [1, 1], [1, 0]] {
        assert_eq!(route.steer(&grid, grid.center(cell), 2.), Steering::Blocked);
    }
    assert_eq!(route.steer(&grid, Vec2::NEG_X, 2.), Steering::Blocked);
    assert_eq!(route.next, 1);
    assert_eq!(
        route.steer(&grid, grid.center([2, 0]), 2.),
        Steering::Move(Vec2::Y)
    );
    grid.set([1, 1], 1);
    assert_eq!(
        route.steer(&grid, grid.center([1, 0]), 2.),
        Steering::Move(Vec2::ONE)
    );
    Ok(())
}

#[test]
fn steering_rejects_waypoints_that_round_into_other_cells() -> anyhow::Result<()> {
    for base in [8_388_608., 16_777_216., 33_554_432.] {
        let mut grid = NavGrid::new([3, 2], 1.).ok_or(Error::Invalid)?;
        grid.origin.x = base;
        grid.set([2, 0], 0);
        grid.set([2, 1], 0);
        let start = grid.center([0, 0]);
        for goal in [[1, 0], [1, 1]] {
            let mut route = Route {
                cells: vec![[0, 0], goal],
                next: 1,
            };
            assert_ne!(grid.cell(grid.center(goal)), Some(goal));
            for budget in [0.25, 1.5, 4.] {
                assert_eq!(route.steer(&grid, start, budget), Steering::Blocked);
                assert_eq!(route.next, 1);
            }
        }
    }
    let mut grid = NavGrid::new([3, 1], 1.).ok_or(Error::Invalid)?;
    grid.origin.x = -1.;
    // Subtraction in f32 rounds this position up to the next cell.
    let start = Vec2::new(-f32::EPSILON / 4., 0.5);
    assert_eq!(grid.cell(start), Some([0, 0]));
    grid.set([0, 0], 0);
    let mut route = Route {
        cells: vec![[1, 0], [2, 0]],
        next: 1,
    };
    assert_eq!(route.steer(&grid, start, 2.), Steering::Blocked);
    for x in [-1e-20, -f32::from_bits(1)] {
        let point = Vec2::new(x, 0.5);
        assert_eq!(grid.cell(point), Some([0, 0]));
        assert_eq!(grid.offset_cell_scalar(point), [0, 0]);
        assert_eq!(route.steer(&grid, point, 2.), Steering::Blocked);
    }
    assert_eq!(grid.cell(Vec2::ZERO), Some([1, 0]));
    grid.origin = Vec2::new(1e-20, -1.);
    assert_eq!(grid.cell(Vec2::new(1., -1e-20)), Some([0, 0]));
    assert_eq!(grid.cell(Vec2::new(1., 0.)), None);
    Ok(())
}

#[test]
fn steering_on_offset_grid_rejects_invalid_samples_and_stops_at_goal() -> anyhow::Result<()> {
    let mut grid = NavGrid::new([3, 2], 0.75).ok_or(Error::Invalid)?;
    grid.origin = Vec2::new(5., -8.);
    let mut route = Route {
        cells: vec![[0, 0], [1, 1]],
        next: 1,
    };
    let start = grid.center([0, 0]);
    let goal = grid.center([1, 1]);
    assert_eq!(grid.cell(grid.origin), Some([0, 0]));
    assert_eq!(grid.cell(grid.origin + Vec2::new(0.75, 1.5)), None);
    for n in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.] {
        assert_eq!(grid.cell(Vec2::new(n, start.y)), None);
        assert_eq!(grid.cell(Vec2::new(start.x, n - 8.)), None);
        assert_eq!(route.steer(&grid, start, n), Steering::Blocked);
    }
    let mut pos = start + Vec2::new(0.2, -0.1);
    for _ in 0..12 {
        let Steering::Move(step) = route.steer(&grid, pos, 0.1) else {
            break;
        };
        assert!(step.length() <= 0.100001);
        pos += step;
    }
    assert_eq!(pos, goal);
    assert_eq!(route.steer(&grid, pos, 0.1), Steering::Arrived);
    Ok(())
}

#[test]
fn steering_respects_budgets_outside_the_f32_square_range() -> anyhow::Result<()> {
    for spacing in [4., 4e19, 4e25, 4e-25] {
        let grid = NavGrid::new([2, 2], spacing).ok_or(Error::Invalid)?;
        let start = grid.center([0, 0]);
        for goal in [[1, 0], [1, 1]] {
            let mut route = Route {
                cells: vec![[0, 0], goal],
                next: 1,
            };
            let budget = spacing * 0.5;
            let Steering::Move(step) = route.steer(&grid, start, budget) else {
                return Err(Error::Invalid.into());
            };
            let ratio = f64::from(step.x).hypot(f64::from(step.y)) / f64::from(budget);
            assert!((ratio - 1.).abs() < 1e-6, "{spacing} {step}");
            assert_eq!(route.steer(&grid, start, 0.), Steering::Move(Vec2::ZERO));
            assert_eq!(
                route.steer(&grid, start, spacing * 2.),
                Steering::Move(grid.center(goal) - start)
            );
            assert_eq!(
                route.steer(&grid, grid.center(goal), budget),
                Steering::Arrived
            );
        }
    }
    Ok(())
}

#[test]
fn removing_a_held_control_cancels_instead_of_clicking() {
    let pad = Control::PadButton(3, 1);
    let mouse = Control::Mouse(0);
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), button("Delete", 7))
    };
    let mut ui = Ui::default();
    let mut actions = Actions {
        cursor: Some(Vec2::ONE),
        ..Actions::default()
    };
    for change in 0..4 {
        actions.remap(1, pad);
        actions.feed(pad, 1.);
        assert_eq!(update(&mut ui, &actions), None);
        assert_eq!(ui.capture, Some(7));
        actions.end_frame();
        match change {
            0 => actions.disconnect(3),
            1 => {
                actions.remap(1, mouse);
            }
            2 => {
                actions.unbind(1, pad);
            }
            _ => {
                actions.axis(1, pad, 0., 0.);
            }
        }
        assert!(actions.state(1).released);
        assert!(!actions.ui_input(1, 2, 3, 4).released);
        assert_eq!(update(&mut ui, &actions), None);
        assert_eq!(ui.capture, None);
        actions.end_frame();
    }
    // Cancellation and a new gesture can occur between the same two updates.
    actions.remap(1, pad);
    actions.feed(pad, 1.);
    actions.disconnect(3);
    actions.remap(1, mouse);
    actions.feed(mouse, 1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(7));
    actions.end_frame();
    actions.disconnect(3);
    actions.feed(mouse, 0.);
    assert_eq!(update(&mut ui, &actions), Some(7));
}

#[test]
fn relative_controls_never_capture_or_release_a_pointer() {
    let mut ui = Ui::default();
    let mut actions = Actions {
        cursor: Some(Vec2::ONE),
        ..Actions::default()
    };
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), button("Use", 7))
    };
    actions.bind(1, Control::WheelY).bind(4, Control::Key(1));
    actions.feed(Control::WheelY, 1.);
    assert!(actions.state(1).pressed);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, None);
    actions.end_frame();
    actions.feed(Control::Key(1), 1.);
    assert_eq!(update(&mut ui, &actions), Some(7));
    actions.end_frame();

    actions.bind(1, Control::Mouse(0));
    actions.feed(Control::Mouse(0), 1.);
    actions.feed(Control::WheelY, -1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(7));
    actions.end_frame();
    actions.feed(Control::WheelY, 1.);
    actions.feed(Control::Mouse(0), 0.);
    assert_eq!(update(&mut ui, &actions), Some(7));
    assert_eq!(ui.capture, None);
}

#[cfg(all(
    feature = "desktop",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))
))]
#[test]
fn focus_replay_is_not_a_keyboard_gesture() {
    use vela::winit::{
        event::{
            ElementState::{Pressed, Released},
            WindowEvent,
        },
        keyboard::{
            KeyCode::{Enter, Escape},
            PhysicalKey::Code,
        },
    };
    let mut actions = Actions::default();
    actions.bind(4, Enter).bind(5, Escape);
    let mut ui = Ui::default();
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), button("Confirm", 7))
    };
    actions.keyboard_input(Code(Enter), Pressed, false, false);
    actions.window_event(&WindowEvent::Focused(false));
    actions.end_frame();
    actions.window_event(&WindowEvent::Focused(true));
    for key in [Enter, Escape] {
        actions.keyboard_input(Code(key), Pressed, false, true);
        actions.keyboard_input(Code(key), Pressed, true, false);
    }
    assert_eq!(update(&mut ui, &actions), None);
    for id in [4, 5] {
        assert!(!actions.state(id).pressed && !actions.state(id).down());
    }
    actions.keyboard_input(Code(Enter), Released, false, false);
    assert!(!actions.state(4).released);
    actions.keyboard_input(Code(Enter), Pressed, false, false);
    assert_eq!(update(&mut ui, &actions), Some(7));
    actions.keyboard_input(Code(Enter), Released, false, false);
    assert!(actions.state(4).released);
}

#[test]
fn fresh_keyboard_accept_survives_reset_and_uncaptured_releases() {
    let mut ui = Ui::default();
    let mut actions = Actions::default();
    actions.bind(1, Control::Mouse(0)).bind(4, Control::Key(1));
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), button("A", 7))
    };
    actions.cursor = Some(Vec2::ONE);
    actions.feed(Control::Mouse(0), 1.);
    assert_eq!(update(&mut ui, &actions), None);
    actions.cancel();
    actions.feed(Control::Key(1), 1.);
    assert_eq!(update(&mut ui, &actions), Some(7));
    assert_eq!(ui.capture, None);
    actions.feed(Control::Key(1), 0.);
    actions.feed(Control::Mouse(0), 1.);
    actions.end_frame();
    actions.feed(Control::Mouse(0), 0.);
    actions.feed(Control::Key(1), 1.);
    assert_eq!(update(&mut ui, &actions), Some(7));
    let input = UiInput {
        released: true,
        accept: true,
        ..Default::default()
    };
    assert_eq!(ui.update([0., 0.], input, button("A", 7)), Some(7));
}

#[test]
fn focus_reset_discards_old_capture_but_not_a_new_click() {
    let mut ui = Ui::default();
    let mut actions = Actions::default();
    let mouse = Control::Mouse(0);
    actions.bind(1, mouse);
    let buttons = [button("A", 1), button("B", 2)];
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), row(&buttons))
    };
    actions.cursor = Some(Vec2::ONE);
    actions.feed(mouse, 1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(1));
    actions.end_frame();
    actions.feed(mouse, 0.);
    actions.cancel();
    actions.cursor = Some(Vec2::new(60., 10.));
    actions.feed(mouse, 1.);
    actions.feed(mouse, 0.);
    assert_eq!(update(&mut ui, &actions), Some(2));
    assert_eq!(ui.capture, None);
    actions.end_frame();
    actions.cancel();
    actions.cursor = Some(Vec2::ONE);
    actions.feed(mouse, 1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(1));
    actions.end_frame();
    actions.feed(mouse, 0.);
    assert_eq!(update(&mut ui, &actions), Some(1));
}

#[test]
fn pointer_release_before_repress_preserves_capture() {
    let mut ui = Ui::default();
    let mut actions = Actions::default();
    let click = Control::Mouse(0);
    actions.bind(1, click);
    let buttons = [button("A", 1), button("B", 2)];
    let update = |ui: &mut Ui<i32>, actions: &Actions<i32>| {
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), row(&buttons))
    };
    actions.cursor = Some(Vec2::new(10., 10.));
    actions.feed(click, 1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(1));
    actions.end_frame();
    actions.cursor = Some(Vec2::new(60., 10.));
    actions.feed(click, 0.);
    actions.feed(click, 1.);
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, Some(2));
    actions.end_frame();
    actions.feed(click, 0.);
    assert_eq!(update(&mut ui, &actions), Some(2));
    assert_eq!(ui.capture, None);
    actions.end_frame();
    // A complete click, then another press, all before one UI update.
    actions.feed(click, 1.);
    actions.feed(click, 0.);
    actions.cursor = Some(Vec2::new(10., 10.));
    actions.feed(click, 1.);
    assert_eq!(update(&mut ui, &actions), Some(2));
    assert_eq!(ui.capture, Some(1));
    actions.cancel();
    assert_eq!(update(&mut ui, &actions), None);
    assert_eq!(ui.capture, None);
    actions.end_frame();
    assert!(actions.ui_input(1, 2, 3, 4).transitions.is_empty());
}

#[test]
fn menu_focus_capture_and_reordering() {
    let mut ui = Ui::default();
    let mut show = |input| {
        ui.update(
            [0., 0.],
            input,
            menu(&[
                text("Title"),
                row(&[
                    button("A", 1),
                    button("B", 2).disabled(true),
                    button("C", 3),
                ]),
            ]),
        )
    };
    assert_eq!(
        show(UiInput {
            navigate: -1,
            accept: true,
            ..Default::default()
        }),
        Some(3)
    );
    let press = UiInput {
        pointer: Some([20., 44.]),
        pressed: true,
        ..Default::default()
    };
    assert_eq!(show(press), None);
    assert_eq!(
        show(UiInput {
            pointer: Some([110., 44.]),
            released: true,
            ..Default::default()
        }),
        None
    );
    assert_eq!(
        show(UiInput {
            released: true,
            ..press
        }),
        Some(1)
    );
    assert_eq!(show(press), None);
    ui.update(
        [0., 0.],
        UiInput::default(),
        row(&[button("C", 3), button("A", 1)]),
    );
    assert_eq!(ui.focus, Some(1));
    ui.update([0., 0.], UiInput::default(), button("C", 3));
    assert_eq!(ui.capture, None);
    let mut actions = Actions::default();
    actions.bind(1, Control::Mouse(0));
    actions.cursor = Some(Vec2::new(10., 10.));
    actions.feed(Control::Mouse(0), 1.);
    actions.cursor = Some(Vec2::new(60., 10.));
    actions.feed(Control::Mouse(0), 0.);
    let controls = [button("A", 1).width(48.).padding(4.), button("B", 2)];
    assert_eq!(
        ui.update([0., 0.], actions.ui_input(1, 2, 3, 4), row(&controls)),
        None
    );
    assert_eq!(ui.hover, Some(2));
    assert_eq!(ui.focus, Some(1));
}
