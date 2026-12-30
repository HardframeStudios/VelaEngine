use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use vela_animation::{
    AnimationClip, AnimationTrack,
    Channel::{Rotation, Scale, Translation, Weight},
    Influence, Interpolation, Joint, MorphTargets, Pose, Skeleton, Skin, SurfacePoint,
    archive::{AnimationAsset, Primitive, PrimitiveMaterial, v5::*},
};

pub type Test<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn skeleton() -> Test<Skeleton> {
    Ok(Skeleton::new(vec![
        Joint {
            name: "root".into(),
            ..Joint::default()
        },
        Joint {
            name: "socket".into(),
            parent: Some(0),
            ..Joint::default()
        },
    ])?)
}

pub fn encode(p: &Prepared, rig: Option<&Rig>, access: Access<'_>) -> Result<Vec<u8>> {
    let mut b = Vec::with_capacity(4096);
    p.write_v5(&mut b, rig, Limits::default(), access)?;
    Ok(b)
}

pub fn ramp(count: u32) -> Test<(Prepared, Clip)> {
    let l = Limits::default();
    let mut p = Prepared::bundle(&skeleton()?, &[], &[], &[], l)?;
    let c = Clip {
        id: 1,
        name: "ramp".into(),
        layout: Layout::Grid(Grid {
            frames: count * 24 + 1,
            numerator: 24,
            denominator: 1,
            intervals: 24,
            tracks: vec![Descriptor {
                target: Target::new(Translation, 0),
                drop: 4,
                shift: 6,
                exponent: 22,
            }],
        }),
        coverage: Coverage::default(),
        seamless: false,
        metrics: None,
    };
    p.sections.reserve(count as usize + 1);
    p.sections.push(c.section(l)?);
    for id in 0..count {
        let codes: [[i32; 4]; 25] = std::array::from_fn(|k| {
            [
                (((id * 24 + k as u32) as f64 / 12.) * 65536.).round() as i32,
                0,
                0,
                0,
            ]
        });
        let track = EncodedTrack {
            codes: &codes,
            coding: [Coding {
                predictor: Predictor::Linear,
                width: 2,
            }; 4],
        };
        p.sections.push(write_block(&c, id, &[track], l)?);
    }
    Ok((p, c))
}

#[test]
pub fn seek_in_reverse_without_previous_page() -> Test {
    let (mut p, _) = ramp(60)?;
    let l = Limits::default();
    let access = Access::default();
    let bytes = encode(&p, None, access)?;
    let a = Asset::read(&bytes, None, l, access)?;
    p.sections.remove(0);
    let b = encode(&p, Some(&a.rig), access)?;
    let h = Header::read(&b[..HEADER], b.len() as u64, l)?;
    let end = h.toc_range().end as usize;
    let ix = Index::from_toc(h, &b[HEADER..end], l)?;
    let meta = ix.entry(Key::clip(1))?.bytes(&b)?;
    let mut foreign = a.rig.clone();
    foreign.id[0] ^= 1;
    assert!(ix.clip(1, meta, &foreign, access).is_err());
    let bound = ix.clip(1, meta, &a.rig, access)?;
    let mut pose = Pose::new(a.rig.skeleton.clone());
    let mut next = None;
    for id in (0..60).rev() {
        let e = bound.request(&ix, f64::from(id), false)?;
        assert_eq!(e.key.id, id);
        let page = bound.page(&ix, id, e.bytes(&b)?)?;
        if let Some(ref n) = next {
            page.check_next(n)?;
        }
        for k in 0..=24 {
            let time = f64::from(id) + f64::from(k) / 24.;
            assert!((f64::from(page.keys[k as usize].x) - time * 2.).abs() <= 0.00001);
            if k < 24 || id == 59 {
                page.sample_local(time, false, &mut pose)?;
                assert!((f64::from(pose.local[0].translation.x) - time * 2.).abs() <= 0.00001);
            }
        }
        next = Some(page);
    }
    assert_eq!(bound.request(&ix, 60., true)?.key.id, 0);
    Ok(())
}

#[test]
pub fn omissions_require_opt_in_and_cannot_override_attachment_ancestors() -> Test {
    let (mut p, mut c) = ramp(1)?;
    let l = Limits::default();
    let missing = [Target::new(Rotation, 0), Target::new(Rotation, 1)];
    c.coverage.omitted = missing.to_vec();
    p.sections[1] = c.section(l)?;
    let permit = Access {
        protected: &[],
        permit: &missing,
    };
    let b = encode(&p, None, permit)?;
    let ix = Index::read(&b, l)?;
    let rig = ix.rig(ix.entries[0].bytes(&b)?)?;
    let e = ix.entry(Key::clip(1))?;
    let meta = e.bytes(&b)?;
    let info = Clip::inspect(e.input(meta)?, &rig, &mut ix.budget()?)?;
    assert_eq!(info.coverage.omitted, missing);
    assert!(ix.clip(1, meta, &rig, Access::default()).is_err());
    assert!(ix.clip(1, meta, &rig, permit).is_ok());
    c.coverage.omitted.truncate(1);
    c.coverage.rest = vec![
        Target::new(Translation, 1),
        Target::new(Rotation, 1),
        Target::new(Scale, 0),
        Target::new(Scale, 1),
    ];
    p.sections[1] = c.section(l)?;
    assert!(
        encode(
            &p,
            None,
            Access {
                protected: &[1],
                ..permit
            }
        )
        .is_err()
    );
    c.coverage.protected.push(1);
    p.sections[1] = c.section(l)?;
    assert!(encode(&p, None, permit).is_err());
    c.coverage.omitted.clear();
    c.coverage.rest.insert(1, missing[0]);
    p.sections[1] = c.section(l)?;
    encode(&p, None, Access::default())?;
    Ok(())
}

pub fn raw_bundle() -> Test<Prepared> {
    let mut s = skeleton()?;
    s.weights = vec![0.];
    let skin = Skin {
        joints: vec![0],
        inverse_bind: vec![Mat4::IDENTITY],
    };
    let mesh = Primitive {
        envelope: Some([Vec3::ZERO, Vec3::ONE]),
        node: 0,
        skin: Some(0),
        weight_offset: 0,
        vertices: vec![SurfacePoint::default(); 3],
        indices: vec![0, 1, 2],
        influences: vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.]
            };
            3
        ],
        morphs: MorphTargets {
            vertices: 3,
            deltas: vec![SurfacePoint::default(); 3],
        },
        uvs: vec![[0., 0.], [1., 0.], [0., 1.]],
        material: Some(PrimitiveMaterial::default()),
    };
    let l = Limits::default();
    let mut p = Prepared::bundle(&s, &["blink".into()], &[skin], &[mesh], l)?;
    let c = Clip {
        id: 1,
        name: "raw".into(),
        layout: Layout::Raw {
            duration: 1.,
            channels: 3,
        },
        metrics: Some(Metrics {
            budget_mm: 1.,
            measured_mm: 0.,
            hz: 240.,
            observed: 2.,
            bound: Some(3.),
        }),
        seamless: false,
        coverage: Coverage::default(),
    };
    let raw = Raw {
        times: vec![vec![0., 0.75]],
        curves: vec![
            Curve {
                target: Target::new(Rotation, 0),
                interpolation: Interpolation::Linear,
                timeline: 0,
                values: vec![Vec4::W, Vec4::X],
            },
            Curve {
                target: Target::new(Translation, 0),
                interpolation: Interpolation::Cubic,
                timeline: 0,
                values: vec![
                    Vec4::ZERO,
                    Vec4::ZERO,
                    Vec4::X,
                    Vec4::ZERO,
                    Vec4::X,
                    Vec4::ZERO,
                ],
            },
            Curve {
                target: Target::new(Weight, 0),
                interpolation: Interpolation::Step,
                timeline: 0,
                values: vec![Vec4::ZERO, Vec4::X],
            },
        ],
    };
    p.sections.extend([c.section(l)?, raw.section(1, l)?]);
    Ok(p)
}

#[test]
pub fn raw_and_static_ranges() -> Test {
    let l = Limits::default();
    let access = Access::default();
    let b = encode(&raw_bundle()?, None, access)?;
    let a = Asset::read(&b, None, l, access)?;
    assert_eq!(a.rig.weight_names[0], "blink");
    assert_eq!(a.meshes[0].uvs[1], [1., 0.]);
    assert_eq!(a.meshes[0].material, Some(PrimitiveMaterial::default()));
    assert_eq!(a.skins[0].inverse_bind[0], Mat4::IDENTITY);
    let mut pose = Pose::new(a.rig.skeleton.clone());
    let mut scratch = [Vec4::ZERO; 3];
    let c = &a.clips[0];
    c.sample_local(0.375, false, &mut pose, &mut scratch)?;
    assert_eq!(pose.local[0].translation.x, 0.59375);
    assert!((pose.local[0].rotation.x - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.00001);
    assert_eq!(pose.weights[0], 0.);
    c.sample_local(0.75, false, &mut pose, &mut scratch)?;
    assert_eq!(pose.weights[0], 1.);
    assert!(c.sample_local(0., false, &mut pose, &mut []).is_err());
    assert_eq!(pose.weights[0], 1.);
    let ix = Index::read(&b, l)?;
    let meta = ix.entry(Key::clip(1))?.bytes(&b)?;
    let mut different = a.rig.clone();
    different.surface[0] ^= 1;
    assert!(ix.clip(1, meta, &different, access).is_err());
    let bind = ix.clip(
        1,
        meta,
        &a.rig,
        Access {
            protected: &[1],
            ..access
        },
    )?;
    let bytes = bind.request(&ix, 0., false)?.bytes(&b)?;
    assert!(bind.raw(&ix, bytes, access).is_err());
    Ok(())
}

#[test]
pub fn truncation_and_corruption_are_located() -> Test {
    let l = Limits::default();
    let access = Access::default();
    for p in [raw_bundle()?, ramp(2)?.0] {
        let mut b = encode(&p, None, access)?;
        let ix = Index::read(&b, l)?;
        let reject = |data: &[u8]| -> Test {
            let err = Asset::read(data, None, l, access)
                .err()
                .ok_or("accepted damaged file")?;
            assert!(!err.field.is_empty() && err.at.offset <= data.len() as u64);
            Ok(())
        };
        for i in 0..b.len() {
            reject(&b[..i])?;
            b[i] ^= 1;
            reject(&b)?;
            b[i] ^= 1;
        }
        for e in &ix.entries {
            let slice = e.bytes(&b)?;
            for k in 0..slice.len() {
                assert!(e.input(&slice[..k]).is_err());
            }
        }
        let toc = ix.header.toc_range().end as usize;
        for i in (0..toc).step_by(4).filter(|i| !matches!(i, 20 | 92)) {
            let mut bad = b.clone();
            bad[i..i + 4].fill(255);
            if i >= HEADER {
                let crc = crc32fast::hash(&bad[HEADER..toc]);
                bad[20..24].copy_from_slice(&crc.to_le_bytes());
            }
            let crc = crc32fast::hash(&bad[..92]);
            bad[92..96].copy_from_slice(&crc.to_le_bytes());
            reject(&bad)?;
        }
        assert!(Asset::read(&b, None, Limits { memory: 128, ..l }, access).is_err());
    }
    Ok(())
}

#[test]
pub fn invalid_contents_even_with_fresh_checksums() -> Test {
    let a = Access::default();
    let mut p = raw_bundle()?;
    // Parent cycle, zero quaternion, palette overflow, bad index, NaN, duplicate time, bad mode.
    for (i, k, v) in [
        (0, 12, 1),
        (0, 40, 0),
        (1, 8, 2),
        (2, 120, 3),
        (3, 28, f32::NAN.to_bits()),
        (4, 12, 0),
        (4, 20, 255),
    ] {
        let old = p.sections[i].bytes.clone();
        p.sections[i].bytes[k..k + 4].copy_from_slice(&v.to_le_bytes());
        assert!(encode(&p, None, a).is_err(), "{i} {k}");
        p.sections[i].bytes = old;
    }
    let (mut p, c) = ramp(2)?;
    p.sections[3] = write_block(
        &c,
        1,
        &[EncodedTrack {
            codes: &[[0; 4]; 25],
            coding: [Coding::default(); 4],
        }],
        Limits::default(),
    )?;
    assert_eq!(encode(&p, None, a).err().ok_or("seam")?.field, "block seam");
    let mut bits = Bits {
        bytes: &[],
        size: 0,
        pos: 0,
        start: HEAD.at(0),
    };
    assert_eq!(bits.read(0)?, 0);
    assert!(bits.read(1).is_err());
    Ok(())
}

#[test]
pub fn legacy_dispatch_preserves_packed_bytes() -> Test {
    let track = AnimationTrack::compress(
        Translation,
        0,
        Interpolation::Linear,
        &[0., 1.],
        &[Vec4::ZERO, Vec4::X],
    )?;
    let old = AnimationAsset {
        skeleton: Arc::new(skeleton()?),
        clips: vec![Arc::new(AnimationClip::new("x", vec![track]))],
        skins: vec![],
        meshes: vec![],
    };
    let mut fixture = Vec::with_capacity(512);
    old.write(&mut fixture)?;
    let canonical = fixture.clone();
    // With no meshes all four legacy versions share this exact payload.
    for version in 1..=4 {
        fixture[6] = version;
        let Archive::Legacy(asset) =
            Archive::read(&fixture, None, Limits::default(), Access::default())?
        else {
            return Err("legacy dispatch".into());
        };
        let mut bytes = Vec::with_capacity(512);
        asset.write(&mut bytes)?;
        assert_eq!(bytes, canonical);
    }
    Ok(())
}
