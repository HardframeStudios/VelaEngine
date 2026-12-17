#![cfg(feature = "gameplay")]
use vela::{
    events::{Markers, Sensor},
    navigation::{Steering, target},
    prefab::{Error, MeshKey, Props},
    prelude::*,
};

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
    actions.feed(MotionX, 15.);
    actions.feed(MotionX, -3.);
    assert_eq!(actions.state(1).value, 12.);
    actions.end_frame();
    assert!(!actions.state(1).down());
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
