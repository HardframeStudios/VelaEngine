#![cfg(all(
    feature = "skinning",
    feature = "blending",
    feature = "morph-targets",
    feature = "collision"
))]
use glam::{Mat4, Vec3, Vec4};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
};
use vela_animation::*;

struct Counter;
thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
// SAFETY: forwards each request unchanged to the same system allocator.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get().wrapping_add(1));
        // SAFETY: layout meets the GlobalAlloc caller contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: all pointers come from System with this layout.
        unsafe { System.dealloc(p, layout) }
    }
}
#[global_allocator]
static COUNTER: Counter = Counter;

#[test]
fn shared_pose_fade_lod_and_palette_history() -> Result<()> {
    let mut skeleton = Skeleton::new(vec![
        Joint::default(),
        Joint {
            parent: Some(0),
            rest: Local {
                translation: Vec3::Y,
                ..Default::default()
            },
            ..Default::default()
        },
    ])?;
    skeleton.weights = vec![0.];
    let skeleton = Arc::new(skeleton);
    let bind = Pose::new(skeleton.clone());
    let skin = Skin::bind(&bind, vec![1, 0], Mat4::from_translation(Vec3::Y))?;
    let clip = Arc::new(AnimationClip::new(
        "reach",
        vec![
            AnimationTrack::compress(
                Channel::Translation,
                0,
                Interpolation::Linear,
                &[0., 2.],
                &[Vec4::ZERO, 2. * Vec4::X],
            )?,
            AnimationTrack::compress(
                Channel::Weight,
                0,
                Interpolation::Linear,
                &[0., 2.],
                &[Vec4::ZERO, Vec4::X],
            )?,
        ],
    ));
    assert_eq!(clip.time(-0.25, true), 1.75);
    assert_eq!(clip.time(2.5, false), 2.);
    let rest = Arc::new(AnimationClip::default());
    let mut mixer = AnimationMixer::new(skeleton.clone(), clip.clone())?;
    assert!(Arc::ptr_eq(&skeleton, &mixer.pose.skeleton));
    let mut palette = BonePalette::new(2);
    let mesh = Mat4::from_translation(Vec3::Y);
    palette.update(&skin, Some(&mixer.pose), mesh)?;
    assert_eq!(palette.current, [Mat4::IDENTITY; 2]);
    let lod = AnimationLod {
        stride: 4,
        ..Default::default()
    };
    assert!(mixer.update(0.25, lod)?);
    assert!(!mixer.update(0.25, lod)?);
    assert!(!mixer.update(
        0.25,
        AnimationLod {
            visible: false,
            ..lod
        }
    )?);
    assert!(mixer.update(0.25, lod)?);
    palette.update(&skin, Some(&mixer.pose), mesh)?;
    assert_eq!(palette.previous[0], Mat4::IDENTITY);
    assert_eq!(palette.current[0].w_axis.x, 1.);
    palette.update(&skin, None, mesh)?;
    assert_eq!(palette.previous, palette.current);
    mixer
        .play(rest.clone(), 1.)
        .update(0.5, Default::default())?;
    assert_eq!(mixer.pose.weights, [0.25]);
    assert_eq!(mixer.pose.world[1].w_axis.x, 0.5);
    mixer
        .play(clip.clone(), 1.)
        .update(0., Default::default())?;
    assert_eq!(mixer.pose.weights, [0.25]);
    let morph = MorphTargets {
        vertices: 1,
        deltas: vec![SurfacePoint {
            position: Vec3::Y,
            normal: Vec3::ZERO,
        }],
    };
    let mut out = [SurfacePoint::default()];
    let hitbox = collision::Aabb {
        center: Vec3::ZERO,
        half: Vec3::ONE,
    };
    let before = ALLOCATIONS.get();
    for frame in 0..128 {
        if frame == 50 {
            mixer.play(rest.clone(), 0.4);
        }
        let updated = mixer.update(1. / 60., lod)?;
        palette.update(&skin, updated.then_some(&mixer.pose), mesh)?;
        morph.apply(&mixer.pose.weights, &[SurfacePoint::default()], &mut out)?;
        let mut moving = collision::Aabb {
            center: Vec3::X * 4.,
            ..hitbox
        };
        std::hint::black_box(moving.move_and_slide(&[hitbox], -Vec3::X * 10. + Vec3::Y));
        std::hint::black_box(
            hitbox
                .attached(&mixer.pose, 1, Mat4::IDENTITY)
                .and_then(|b| b.contact(hitbox)),
        );
    }
    assert_eq!(before, ALLOCATIONS.get());
    Ok(())
}
