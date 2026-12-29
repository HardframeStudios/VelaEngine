use anyhow::Result;
use vela::glam::{Mat4, Quat, Vec3};
use vela_animation::{
    Channel, Influence, Joint, Local, MorphTargets, Pose, Skeleton, Skin, SurfacePoint,
    archive::{Primitive, v5::*},
};
use vela_bake::vanim::{BakeCache, Dense, Fallback, Options, bake, static_asset};

pub fn surface() -> Result<Prepared> {
    let mut skeleton = Skeleton::new(vec![
        Joint {
            name: "root".into(),
            ..Joint::default()
        },
        Joint {
            name: "arm".into(),
            parent: Some(0),
            ..Joint::default()
        },
        Joint {
            name: "mount".into(),
            parent: Some(1),
            ..Joint::default()
        },
        Joint {
            name: "face".into(),
            parent: Some(0),
            ..Joint::default()
        },
    ])?;
    skeleton.weights = vec![0.];
    let skin = Skin {
        joints: vec![3, 0],
        inverse_bind: vec![Mat4::IDENTITY; 2],
    };
    let mesh = Primitive {
        node: 0,
        skin: Some(0),
        envelope: None,
        weight_offset: 0,
        vertices: [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|position| SurfacePoint {
                position,
                normal: Vec3::Y,
            })
            .to_vec(),
        influences: vec![
            Influence {
                joints: [0, 1, 0, 1],
                weights: [0.75, 0.25, 0., 0.]
            };
            3
        ],
        indices: vec![0, 1, 2],
        uvs: vec![],
        material: None,
        morphs: MorphTargets {
            vertices: 3,
            deltas: vec![
                SurfacePoint {
                    position: Vec3::Y * 0.1,
                    normal: Vec3::ZERO
                };
                3
            ],
        },
    };
    Ok(Prepared::bundle(
        &skeleton,
        &["blink".into()],
        &[skin],
        &[mesh],
        Limits::default(),
    )?)
}
pub fn input(locals: &[Local]) -> Dense<'_> {
    Dense {
        name: "edge",
        locals,
        weights: &[0., 0.825, 0.5],
        rate: [2, 1],
        seamless: false,
        cuts: &[1],
    }
}
#[test]
pub fn half_turn_morph_and_protected_chain() -> Result<()> {
    let surface = surface()?;
    let asset = static_asset(&surface)?;
    for angle in [179.999f32, 180.001] {
        let mut keys = [Local::default(); 12];
        keys[4].rotation = Quat::from_rotation_z(angle.to_radians());
        keys[5].translation = Vec3::X * 0.12531;
        keys[6].rotation = Quat::from_rotation_y(0.82);
        keys[7].scale = Vec3::new(1.02, 0.97, 1.);
        for max in [0.1, 0.5] {
            let o = Options {
                max_surface_mm: max,
                ..Options::default()
            };
            let b = bake(&surface, input(&keys), &o)?;
            assert!(b.coverage.omitted.is_empty());
            assert!(b.coverage.protected.contains(&2));
            assert!(b.measured.protected_peak <= o.protected_tolerance);
            assert!(b.measured.all.max_mm <= max && b.measured.all.rms_mm <= f64::from(max / 4.));
            assert_eq!(b.measured.all.samples, 241 * 3);
            assert_eq!(b.measured.without_cuts.samples, 122 * 3);
            let d = Asset::read(
                &b.bytes,
                Some(&asset.rig),
                Limits::default(),
                Access::default(),
            )?;
            let mut pose = Pose::new(asset.rig.skeleton.clone());
            d.clips[0].sample_local(0.25, false, &mut pose, &mut [vela::glam::Vec4::ZERO; 12])?;
            assert_eq!(pose.local[0].rotation.z.is_sign_positive(), angle < 180.);
            assert!((pose.local[1].translation.x - 0.062655).abs() <= o.protected_tolerance);
            assert!((pose.weights[0] - 0.4125).abs() < 0.005);
            println!(
                "turn {angle} budget {max} raw {} bytes {} max {} rms {} local {}",
                b.raw,
                b.bytes.len(),
                b.measured.all.max_mm,
                b.measured.all.rms_mm,
                b.measured.protected_peak
            );
        }
    }
    Ok(())
}

#[test]
pub fn pruning_is_auditable_and_never_implicit() -> Result<()> {
    let surface = surface()?;
    let asset = static_asset(&surface)?;
    let mut keys = [Local::default(); 12];
    keys[5].translation = Vec3::X * 1.25;
    keys[6].translation = Vec3::Y;
    let mut o = Options {
        allow_omissions: true,
        ..Options::default()
    };
    let a = bake(&surface, input(&keys), &o)?;
    assert_eq!(
        a.coverage.omitted,
        [
            Target::new(Channel::Translation, 1),
            Target::new(Channel::Translation, 2)
        ]
    );
    let read = |access| Asset::read(&a.bytes, Some(&asset.rig), Limits::default(), access);
    assert!(read(Access::default()).is_err());
    let permit = Access {
        protected: &[],
        permit: &a.coverage.omitted,
    };
    read(permit)?;
    assert!(
        read(Access {
            protected: &[2],
            ..permit
        })
        .is_err()
    );
    o.protected = vec![2];
    let b = bake(&surface, input(&keys), &o)?;
    assert!(b.coverage.omitted.is_empty());
    assert_eq!(b.coverage.protected, [2]);
    Ok(())
}

#[test]
pub fn range_fallback_and_invalid_input() -> Result<()> {
    let surface = surface()?;
    let mut keys = [Local::default(); 12];
    keys[5].translation.x = 300.;
    let mut o = Options::default();
    let b = bake(&surface, input(&keys), &o)?;
    assert!(b.raw);
    let asset = static_asset(&surface)?;
    let a = Asset::read(
        &b.bytes,
        Some(&asset.rig),
        Limits::default(),
        Access::default(),
    )?;
    let mut pose = Pose::new(asset.rig.skeleton.clone());
    a.clips[0].sample_local(0.5, false, &mut pose, &mut [vela::glam::Vec4::ZERO; 12])?;
    assert_eq!(pose.local[1].translation.x, 300.);
    o.fallback = Fallback::Reject;
    assert!(bake(&surface, input(&keys), &o).is_err());
    assert!(bake(&surface, input(&keys[..11]), &o).is_err());
    keys[5] = Local::default();
    assert!(
        bake(
            &surface,
            Dense {
                rate: [0, 1],
                ..input(&keys)
            },
            &o
        )
        .is_err()
    );
    assert!(
        bake(
            &surface,
            Dense {
                seamless: true,
                ..input(&keys)
            },
            &o
        )
        .is_err()
    );
    assert!(
        bake(
            &surface,
            input(&keys),
            &Options {
                max_surface_mm: f32::NAN,
                ..o.clone()
            }
        )
        .is_err()
    );
    keys[0].scale.x = f32::NAN;
    assert!(bake(&surface, input(&keys), &o).is_err());
    Ok(())
}
#[test]
pub fn cache_covers_source_and_policy() -> Result<()> {
    let surface = surface()?;
    let mut keys = [Local::default(); 12];
    let mut cache = BakeCache::default();
    let mut o = Options::default();
    let a = cache.bake(&surface, input(&keys), &o)?;
    let id = a.key;
    let ptr = a.bytes.as_ptr();
    assert_eq!(cache.bake(&surface, input(&keys), &o)?.bytes.as_ptr(), ptr);
    keys[6].translation.z = 1.;
    let b = cache.bake(&surface, input(&keys), &o)?.key;
    assert_ne!(id, b);
    o.protected = vec![2];
    let c = cache.bake(&surface, input(&keys), &o)?.key;
    assert_ne!(b, c);
    o.rms_surface_mm = Some(0.03125);
    assert_ne!(c, cache.bake(&surface, input(&keys), &o)?.key);
    Ok(())
}
