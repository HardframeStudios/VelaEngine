#![cfg(all(feature = "root-motion", feature = "state-machine"))]
use glam::{Mat4, Vec3, Vec4};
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
        assert!((snapshot.linear.length() - 2.).abs() < 0.001);
        assert!((snapshot.angular.y - 0.6).abs() < 0.001);
        m.update(0.5, Default::default())?;
        Ok(out.then(m.root.as_ref().ok_or(AnimationError::Target)?.delta))
    };
    let a = play(1)?;
    let b = play(60)?;
    assert!(a.translation.distance(b.translation) < 0.0001);
    assert!((a.rotation * Vec3::X).distance(b.rotation * Vec3::X) < 0.0001);
    Ok(())
}
