#![cfg(all(feature = "root-motion", feature = "state-machine"))]
use glam::{Mat4, Quat, Vec3, Vec4};
use std::sync::Arc;
use vela_animation::*;
fn graph() -> Result<Locomotion> {
    let skeleton = Arc::new(Skeleton::new(vec![
        Joint {
            name: "mover".into(),
            parent: None,
            rest: Local::default(),
        },
        Joint {
            name: "hips".into(),
            parent: Some(0),
            rest: Local::default(),
        },
    ])?);
    let clip = |distance: f32| -> Result<_> {
        Ok(Arc::new(AnimationClip::new(
            "stride",
            vec![AnimationTrack::compress(
                Channel::Translation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[Vec4::ZERO, Vec4::X * distance],
            )?],
        )))
    };
    let mut graph = Locomotion::new(skeleton, [clip(0.)?, clip(1.)?, clip(4.)?, clip(2.)?])?;
    graph.mixer.extract_root(0)?;
    Ok(graph)
}
#[test]
fn loops_reverse_hidden_seek_and_solver() -> Result<()> {
    let mut graph = graph()?;
    let mixer = &mut graph.mixer;
    mixer.play(graph.clips[2].clone(), 0.);
    let hidden = AnimationLod::for_screen_height(0., 0);
    assert!(!mixer.update(2.25, hidden)?);
    let distance = |m: &AnimationMixer| m.root.as_ref().map_or(0., |r| r.delta.translation.x);
    assert!((distance(mixer) - 9.).abs() < 0.001);
    mixer.speed = -1.;
    mixer.update(1.5, Default::default())?;
    assert!((distance(mixer) + 6.).abs() < 0.001);
    assert_eq!(mixer.pose.local[0].translation, Vec3::ZERO);
    mixer.seek(0.45)?;
    assert_eq!(distance(mixer), 0.);
    struct Override;
    impl PoseSolver for Override {
        fn solve(&mut self, pose: &mut Pose, _: Mat4, _: f32) -> Result<()> {
            pose.local[1].translation = Vec3::Y;
            Ok(())
        }
    }
    mixer.pose.solve(&mut Override, Mat4::IDENTITY, 0.01)?;
    assert_eq!(mixer.pose.world[1].w_axis.truncate(), Vec3::Y);
    Ok(())
}
#[test]
fn interrupted_locomotion_and_landing() -> Result<()> {
    use LocomotionState::*;
    let mut g = graph()?;
    for (speed, grounded, state) in [
        (0., true, Idle),
        (1., true, Walk),
        (4., true, Run),
        (2.98, true, Run),
        (1., false, Jump),
        (0., false, Jump),
        (1., true, Walk),
        (0., true, Idle),
    ] {
        g.update(0.05, speed, grounded, Default::default())?;
        assert_eq!(g.state, state);
        assert_eq!(g.mixer.looping, grounded);
        assert_eq!(g.mixer.pose.local[0].translation, Vec3::ZERO);
    }
    Ok(())
}

#[test]
fn turning_cycles_compose_and_reverse_in_actor_space() -> Result<()> {
    let mut g = graph()?;
    let turn = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let clip = AnimationClip::new(
        "turn",
        vec![
            AnimationTrack::compress(
                Channel::Translation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[Vec4::X * 3., Vec4::X * 4.],
            )?,
            AnimationTrack::compress(
                Channel::Rotation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[Vec4::W, Vec4::from_array(turn.to_array())],
            )?,
        ],
    );
    let m = &mut g.mixer;
    m.play(Arc::new(clip), 0.);
    m.update(2., Default::default())?;
    let forward = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
    assert!(forward.translation.distance(Vec3::X - Vec3::Z) < 0.001);
    assert!((forward.rotation * Vec3::X).distance(-Vec3::X) < 0.001);
    m.speed = -1.;
    m.update(2., Default::default())?;
    let round_trip = forward.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
    assert!(round_trip.translation.length() < 0.001);
    assert!((round_trip.rotation * Vec3::X).distance(Vec3::X) < 0.001);
    Ok(())
}

#[test]
fn billion_cycle_fades_batch_forward_reverse_and_unweighted_tail() -> Result<()> {
    let period = 2_f32.powi(-30);
    let stride = Arc::new(AnimationClip::new(
        "tiny",
        vec![AnimationTrack::compress(
            Channel::Translation,
            0,
            Interpolation::Linear,
            &[0., period],
            &[Vec4::ZERO, Vec4::X * period],
        )?],
    ));
    for speed in [-1., 1.] {
        for fade in [0.5, 1.] {
            let mut g = graph()?;
            let m = &mut g.mixer;
            m.speed = speed;
            m.play(stride.clone(), fade);
            m.update(1., AnimationLod::for_screen_height(0., 0))?;
            let root = m.root.as_ref().ok_or(AnimationError::Target)?;
            assert!((root.delta.translation.x - speed * (1. - fade * 0.5)).abs() < 1e-5);
            assert!((root.velocity.linear.x - speed).abs() < 1e-5);
        }
    }
    let mut g = graph()?;
    let m = &mut g.mixer;
    let back = AnimationTrack::compress(
        Channel::Translation,
        0,
        Interpolation::Linear,
        &[0., period * 0.5, period],
        &[Vec4::ZERO, Vec4::X, Vec4::ZERO],
    )?;
    m.play(Arc::new(AnimationClip::new("return", vec![back])), 1.);
    m.update(1., Default::default())?;
    let root = m.root.as_ref().ok_or(AnimationError::Target)?;
    assert!((root.delta.translation.x + 0.5).abs() < 1e-5);

    let q = Quat::from_rotation_y(period);
    let tiny_turn = AnimationTrack::compress(
        Channel::Rotation,
        0,
        Interpolation::Linear,
        &[0., period],
        &[Vec4::W, Vec4::from_array(q.to_array())],
    )?;
    m.seek(0.)?;
    m.play(Arc::new(AnimationClip::new("turn", vec![tiny_turn])), 1.);
    m.update(1., Default::default())?;
    let root = m.root.as_ref().ok_or(AnimationError::Target)?;
    assert!((root.delta.rotation.to_scaled_axis().y - 0.5).abs() < 1e-4);
    Ok(())
}

#[test]
fn fixed_rotation_preserves_the_weighted_return_of_tiny_loops() -> Result<()> {
    let period = 2_f32.powi(-30);
    let z = Vec4::ZERO;
    let w = Vec4::W;
    let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    for (mode, keys, axis) in [
        (Interpolation::Linear, &[w, w][..], Vec3::X),
        (
            Interpolation::Step,
            &[Vec4::from_array(turn.to_array()); 2],
            Vec3::Z,
        ),
        (Interpolation::Cubic, &[z, w, z, z, w, z], Vec3::X),
    ] {
        let clip = Arc::new(AnimationClip::new(
            "return",
            vec![
                AnimationTrack::compress(
                    Channel::Translation,
                    0,
                    Interpolation::Linear,
                    &[0., period * 0.5, period],
                    &[z, Vec4::X, z],
                )?,
                AnimationTrack::compress(Channel::Rotation, 0, mode, &[0., period], keys)?,
            ],
        ));
        for speed in [-1., 1.] {
            let mut g = graph()?;
            let m = &mut g.mixer;
            m.speed = speed;
            m.play(clip.clone(), 1.);
            m.update(1., Default::default())?;
            let d = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
            assert!(
                d.translation.abs_diff_eq(-0.5 * axis, 1e-5),
                "{mode:?} {speed} {d:?}"
            );
            assert_eq!(d.rotation, Quat::IDENTITY);
        }
    }
    let spin = AnimationTrack::compress(
        Channel::Rotation,
        0,
        Interpolation::Cubic,
        &[0., period],
        &[z, w, Vec4::Y, Vec4::Y, w, z],
    )?;
    assert!(!spin.is_constant());
    Ok(())
}

#[test]
fn interrupting_mixed_axis_turns_preserves_spin_and_offset_pivot() -> Result<()> {
    let pivot = Vec3::new(2., 3., -1.);
    let skeleton = Skeleton::new(vec![Joint {
        rest: Local {
            translation: pivot,
            ..Default::default()
        },
        ..Default::default()
    }])?;
    let turn = |axis| -> Result<_> {
        let q = Quat::from_axis_angle(axis, 2.);
        Ok(Arc::new(AnimationClip::new(
            "turn",
            vec![AnimationTrack::compress(
                Channel::Rotation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[Vec4::W, Vec4::from_array(q.to_array())],
            )?],
        )))
    };
    let mut m = AnimationMixer::new(skeleton.into(), turn(Vec3::Y)?)?;
    m.extract_root(0)?;
    m.update(0.25, Default::default())?;
    m.play(turn(Vec3::X)?, 1.);
    m.update(0.6, Default::default())?;
    let spin = m
        .root
        .as_ref()
        .ok_or(AnimationError::Target)?
        .velocity
        .angular;
    m.update(0.0005, Default::default())?;
    let step = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
    assert!((step.rotation.to_scaled_axis() / 0.0005).distance(spin) < 0.003);

    // A stopped non-looping clip coasts during the fade. Interrupt it again.
    m.looping = false;
    m.play(Arc::new(AnimationClip::default()), 1.);
    m.update(0.25, Default::default())?;
    let coast = m.root.as_ref().ok_or(AnimationError::Target)?;
    assert!(coast.velocity.at(pivot).length() < 1e-5);
    m.play(turn(Vec3::Z)?, 0.5);
    m.update(0.25, Default::default())?;
    let d = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
    assert!((d.translation + d.rotation * pivot).distance(pivot) < 1e-5);
    Ok(())
}

#[test]
fn fade_integrates_authored_motion_independently_of_tick_rate() -> Result<()> {
    let track = |mode, times: &[f32], values: &[Vec4]| {
        AnimationTrack::compress(Channel::Translation, 0, mode, times, values)
    };
    let z = Vec4::ZERO;
    let x = Vec4::X;
    let late = || track(Interpolation::Linear, &[0., 0.5, 1.], &[z, z, x]);
    let motion = |rates: usize,
                  t: AnimationTrack,
                  speed: f32,
                  looping: bool,
                  fade: f32|
     -> Result<RootDelta> {
        let mut g = graph()?;
        let m = &mut g.mixer;
        m.play(Arc::new(AnimationClip::new("varying", vec![t])), fade);
        m.speed = speed;
        m.looping = looping;
        let mut out = RootDelta::default();
        for _ in 0..rates {
            m.update(1. / rates as f32, AnimationLod::for_screen_height(0., 0))?;
            out = out.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
        }
        Ok(out)
    };
    for n in [1, 2, 7, 60, 120] {
        for (t, speed, looping, fade, expected) in [
            (late()?, 1., true, 1., 0.75),
            (late()?, -1., true, 1., -0.25),
            (late()?, 2., true, 1., 1.25),
            (late()?, 1., true, 0.5, 1.),
            (
                track(Interpolation::Linear, &[0., 0.5], &[z, x])?,
                1.,
                false,
                1.,
                0.25,
            ),
            (
                track(Interpolation::Step, &[0., 0.75, 1.], &[z, x, x])?,
                1.,
                true,
                1.,
                0.75,
            ),
            (
                track(Interpolation::Step, &[0., 0.75, 1.], &[z, x, x])?,
                -1.,
                true,
                1.,
                -0.25,
            ),
            (
                track(Interpolation::Cubic, &[0., 1.], &[z, z, z, 2. * x, x, z])?,
                1.,
                true,
                1.,
                2. / 3.,
            ),
        ] {
            let d = motion(n, t, speed, looping, fade)?.translation.x;
            assert!(
                (d - expected).abs() < 0.00005,
                "{n} steps: {d} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn turning_and_interrupted_fades_use_consistent_prefixes() -> Result<()> {
    let mut g = graph()?;
    let m = &mut g.mixer;
    let turn = AnimationTrack::compress(
        Channel::Rotation,
        0,
        Interpolation::Linear,
        &[0., 1.],
        &[
            Vec4::W,
            -Vec4::from_array(glam::Quat::from_rotation_y(1.2).to_array()),
        ],
    )?;
    let clip = Arc::new(AnimationClip::new(
        "turn",
        vec![
            AnimationTrack::compress(
                Channel::Translation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[Vec4::ZERO, 4. * Vec4::X],
            )?,
            turn,
        ],
    ));
    let mut play = |steps| -> Result<RootDelta> {
        m.seek(0.)?;
        m.play(clip.clone(), 1.);
        let mut out = RootDelta::default();
        for _ in 0..steps {
            m.update(0.5 / steps as f32, Default::default())?;
            out = out.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
        }
        m.play(g.clips[0].clone(), 0.5);
        let snapshot = m.root.as_ref().ok_or(AnimationError::Target)?.from_velocity;
        assert!((out.rotation * snapshot.linear).distance(2. * Vec3::X) < 0.0001);
        assert!((snapshot.angular.y - 0.6).abs() < 0.001);
        for _ in 0..steps {
            m.update(0.5 / steps as f32, Default::default())?;
            out = out.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
            assert!(out.translation.z.abs() < 0.0001);
        }
        assert!(out.translation.distance(Vec3::X) < 0.0001);
        assert!((out.rotation * Vec3::X).distance(Quat::from_rotation_y(0.3) * Vec3::X) < 0.0001);
        Ok(out)
    };
    let a = play(1)?;
    let b = play(60)?;
    assert!(a.translation.distance(b.translation) < 0.0001);
    assert!((a.rotation * Vec3::X).distance(b.rotation * Vec3::X) < 0.0001);

    // Interrupt a second time while the old turn is still rotating an actor
    // whose incoming walk clip has no rotation channel of its own.
    m.seek(0.)?;
    m.play(clip, 1.);
    m.update(0.5, Default::default())?;
    let first = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
    m.play(g.clips[1].clone(), 0.5);
    m.update(0.25, Default::default())?;
    let actor = first.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
    m.play(g.clips[0].clone(), 0.5);
    let snapshot = m.root.as_ref().ok_or(AnimationError::Target)?.from_velocity;
    let expected = Vec3::X + first.rotation * (0.5 * Vec3::X);
    assert!((actor.rotation * snapshot.linear).distance(expected) < 0.0001);
    Ok(())
}

#[test]
fn cubic_fade_follows_the_signed_long_arc_in_both_directions() -> Result<()> {
    use std::f32::consts::PI;
    let end = Quat::from_rotation_y(1.5 * PI);
    let z = Vec4::ZERO;
    let clip = Arc::new(AnimationClip::new(
        "long turn",
        vec![AnimationTrack::compress(
            Channel::Rotation,
            0,
            Interpolation::Cubic,
            &[0., 1.],
            &[z, Vec4::W, z, z, Vec4::from_array(end.to_array()), z],
        )?],
    ));
    // With zero endpoint tangents the angular speed is symmetric, so the
    // linearly weighted turn is exactly half of the authored 270 degrees.
    for speed in [1., -1.] {
        for steps in [1, 7, 60, 120] {
            let mut g = graph()?;
            let m = &mut g.mixer;
            m.speed = speed;
            m.play(clip.clone(), 1.);
            let mut turn = Quat::IDENTITY;
            for _ in 0..steps {
                m.update(1. / steps as f32, Default::default())?;
                let delta = m.root.as_ref().ok_or(AnimationError::Target)?.delta;
                assert!(delta.rotation.to_scaled_axis().y * speed >= -0.00001);
                turn = (turn * delta.rotation).normalize();
            }
            let expected = Quat::from_rotation_y(speed * 0.75 * PI);
            assert!(
                (turn * Vec3::X).distance(expected * Vec3::X) < 0.0002,
                "{turn:?} at {steps}"
            );
        }
    }
    Ok(())
}

#[test]
fn actor_times_stripped_rest_recovers_the_authored_pose() -> Result<()> {
    let rest = Local {
        translation: Vec3::new(0.5, 1., -0.25),
        rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        ..Default::default()
    };
    let end = Local {
        translation: rest.translation + Vec3::X,
        rotation: Quat::from_rotation_z(0.8) * rest.rotation,
        ..rest
    };
    let skeleton = Arc::new(Skeleton::new(vec![Joint {
        name: "offset".into(),
        parent: None,
        rest,
    }])?);
    let clip = Arc::new(AnimationClip::new(
        "turn",
        vec![
            AnimationTrack::compress(
                Channel::Translation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[rest.translation.extend(0.), end.translation.extend(0.)],
            )?,
            AnimationTrack::compress(
                Channel::Rotation,
                0,
                Interpolation::Linear,
                &[0., 1.],
                &[
                    Vec4::from_array(rest.rotation.to_array()),
                    Vec4::from_array(end.rotation.to_array()),
                ],
            )?,
        ],
    ));
    let mut m = AnimationMixer::new(skeleton, clip.clone())?;
    m.extract_root(0)?;
    for (fade, weight) in [(0., 1.), (1., 0.5)] {
        m.seek(0.)?;
        m.play(clip.clone(), fade);
        let mut actor = RootDelta::default();
        for _ in 0..8 {
            m.update(0.125, Default::default())?;
            actor = actor.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta);
        }
        let expected = Local {
            translation: rest.translation + weight * Vec3::X,
            rotation: Quat::from_rotation_z(weight * 0.8) * rest.rotation,
            ..rest
        };
        let actual = Mat4::from_rotation_translation(actor.rotation, actor.translation)
            * m.pose.local[0].matrix();
        assert!(actual.abs_diff_eq(expected.matrix(), 0.0001), "{actual:?}");
        let v = m.root.as_ref().ok_or(AnimationError::Target)?.velocity;
        let world = actor.rotation * (v.linear + v.angular.cross(rest.translation));
        assert!(world.distance(Vec3::X) < 0.0001, "{world:?}");
    }
    Ok(())
}

#[test]
fn sudden_deceleration_keeps_walk_phase_until_the_exit_threshold() -> Result<()> {
    use LocomotionState::*;
    let mut g = graph()?;
    g.clips[Walk as usize] = Arc::new(AnimationClip::new(
        "long stride",
        vec![AnimationTrack::compress(
            Channel::Translation,
            0,
            Interpolation::Linear,
            &[0., 2.],
            &[Vec4::ZERO, Vec4::X],
        )?],
    ));
    let hidden = AnimationLod::for_screen_height(0., 0);
    g.update(0.25, 4., true, hidden)?;
    assert_eq!(g.state, Run);
    g.update(0., 0.12, true, hidden)?;
    assert_eq!(g.state, Walk);
    assert_eq!(g.mixer.time, 0.5);
    for (speed, state) in [
        (0.08, Idle),
        (0.12, Idle),
        (0.22, Walk),
        (3.04, Walk),
        (3.07, Run),
        (2.96, Run),
        (2.93, Walk),
        (4., Run),
        (0., Idle),
    ] {
        g.update(0.01, speed, true, hidden)?;
        assert_eq!(g.state, state);
    }
    Ok(())
}
