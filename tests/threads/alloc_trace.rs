//! Steady-state heap allocation tracer across every core Vela subsystem.
use crate::exclusive_pool;
use anyhow::Result;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use vela::{
    animation::{
        AnimationClip, AnimationLayer, AnimationLod, AnimationMixer, AnimationTrack, BonePalette,
        Channel, Interpolation, Joint, LayerBlend, Local, Pose, Skeleton, Skin,
    },
    audio::{AudioRenderer, Clip, Playback},
    audio_scene::AudioScene,
    glam::{Mat4, Quat, Vec2, Vec3, Vec3A, Vec4},
    navigation::{NavGrid, Pathfinder, Route},
    physics::{
        Aabb, Capsule, Character, Collider, Shape, SpatialWorld, Sphere,
        crawlers::{Block, Colony, Settings as CrawlerSettings},
        dynamics::{Body, Dynamics},
        solver::Distance,
    },
    prelude::*,
    ui::{Ui, UiInput, column, text},
};

thread_local! {
    static TRACE_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TRACE_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACE_BYTES: Cell<usize> = const { Cell::new(0) };
}

pub struct TracingAlloc;

// SAFETY: delegates all memory management directly to `std::alloc::System` and
// only increments thread-local `Cell<usize>` counters without allocating.
unsafe impl GlobalAlloc for TracingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwarded to `System::alloc` with caller's layout invariants.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwarded to `System::alloc_zeroed` with caller's layout invariants.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        // SAFETY: forwarded to `System::realloc` with caller's invariants.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc` with caller's invariants.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: TracingAlloc = TracingAlloc;

/// Measure exact heap `(alloc_count, alloc_bytes)` performed on the current thread inside `f`.
pub fn trace_allocations<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACE_ALLOCS.with(|c| c.set(0));
    TRACE_BYTES.with(|b| b.set(0));
    TRACE_DEPTH.with(|d| d.set(d.get() + 1));
    let out = f();
    TRACE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    let count = TRACE_ALLOCS.with(Cell::get);
    let bytes = TRACE_BYTES.with(Cell::get);
    (out, count, bytes)
}

#[test]
fn trace_steady_state_allocations_across_subsystems() -> Result<()> {
    let _guard = exclusive_pool();

    // 1. Scene::update_world + RenderList::capture + SceneLightingExtractor
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    for i in 0..128 {
        scene
            .add("box")
            .at((i % 16) as f32 * 2.5, 0., (i / 16) as f32 * 2.5)
            .with(Mesh::new(cube.clone(), Material::default()));
    }
    let cam = scene
        .add("cam")
        .at(10., 12., 28.)
        .look_at(Vec3::new(10., 0., 10.))
        .with(Camera::perspective(50., 0.1, 200.))
        .id();
    scene.add("sun").with(DirectionalLight::new(Vec3::ONE, 2.0));
    scene
        .add("pt")
        .at(8., 3., 8.)
        .with(PointLight::new(Vec3::new(1., 0.8, 0.5), 10., 25.));

    let mut list = RenderList::new();
    let mut extractor = vela::lighting::SceneLightingExtractor::default();
    let settings = vela::lighting::LightingSettings::default();
    let sun = vela::lighting::SunLight::default();

    // Warmup 2 frames
    for _ in 0..2 {
        scene.update_world();
        list.capture(&mut scene, cam, 1280, 720)?;
        extractor.extract(&scene, &list, sun, &settings, 1280, 720);
    }

    let (_, a_def, b_def) = trace_allocations(|| {
        let e = vela::lighting::SceneLightingExtractor::default();
        std::hint::black_box(e);
    });
    let (res, a_view, b_view) = trace_allocations(|| -> Result<()> {
        scene.update_world();
        list.capture(&mut scene, cam, 1280, 720)?;
        Ok(())
    });
    res?;
    let (_, a_ext, b_ext) = trace_allocations(|| {
        extractor.extract(&scene, &list, sun, &settings, 1280, 720);
    });

    // 2. Crawlers (worms physics)
    let mut colony = Colony::new(
        CrawlerSettings {
            count: 64,
            ..Default::default()
        },
        &[Block::new([0., 0.], [1., 1.], 1.)],
    )
    .ok_or_else(|| anyhow::anyhow!("colony"))?;
    colony.step(Vec3A::ZERO);
    let (_, a_worms, b_worms) = trace_allocations(|| {
        colony.step(Vec3A::new(1., 0., 0.));
    });

    // 3. Liquid (vela-fluid)
    let mut liquid = vela::fluid::Liquid::new(256, 0.1).ok_or_else(|| anyhow::anyhow!("liquid"))?;
    liquid.ball(Vec3::new(0., 1., 0.), 0.3, Vec3::ZERO, 1);
    liquid.step(1. / 60., |_| Vec3::new(0., -9.8, 0.));
    let (_, a_liq, b_liq) = trace_allocations(|| {
        liquid.step(1. / 60., |_| Vec3::new(0., -9.8, 0.));
    });

    // 4. Water Ripples + Droplet
    let mut ripples =
        vela::water::Ripples::new(64, 64, 0.1, 1.0).ok_or_else(|| anyhow::anyhow!("ripples"))?;
    ripples.splash(Vec2::splat(3.2), 0.4, 1.0);
    ripples.step(1. / 60.);
    let (_, a_rip, b_rip) = trace_allocations(|| {
        ripples.step(1. / 60.);
    });

    let mut drop =
        vela::water::Droplet::new(128, |_| 0.5).ok_or_else(|| anyhow::anyhow!("drop"))?;
    drop.step(1. / 60.);
    let (_, a_drop, b_drop) = trace_allocations(|| {
        drop.step(1. / 60.);
    });

    // 5. Particles Pool
    let mut pool = vela::particles::cpu::Pool::new(512, 7);
    pool.burst(vela::particles::cpu::Source::default(), 256);
    pool.step(1. / 60., Vec3::new(0., -9.8, 0.), 0.1);
    let (_, a_part, b_part) = trace_allocations(|| {
        pool.step(1. / 60., Vec3::new(0., -9.8, 0.), 0.1);
    });

    // 6. Physics SpatialWorld + Character + Dynamics
    let mut world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.5, 0.),
            half: Vec3::new(20., 0.5, 20.),
        }),
    )]);
    world.rebuild();
    let mut ch = Character::new(Capsule {
        center: Vec3::new(0., 1.2, 0.),
        radius: 0.35,
        half_segment: 0.55,
    });
    ch.step(&world, Vec3::new(0.05, 0., 0.), false, 1. / 60.);
    let (_, a_phys, b_phys) = trace_allocations(|| {
        ch.step(&world, Vec3::new(0.05, 0., 0.), false, 1. / 60.);
    });

    let mut dyn_sim = Dynamics::default();
    for i in 0..16 {
        dyn_sim.bodies.push(Body {
            sphere: Sphere {
                center: Vec3::new(0., 5. - i as f32 * 0.25, 0.),
                radius: 0.08,
            },
            velocity: Vec3::ZERO,
            inverse_mass: if i == 0 { 0. } else { 1. },
            restitution: 0.1,
            friction: 0.4,
        });
        if i > 0 {
            dyn_sim.constraints.push(Distance {
                a: i - 1,
                b: i,
                length: 0.25,
            });
        }
    }
    dyn_sim.step(&world, Vec3::new(0., -9.8, 0.), 1. / 60., 4);
    let (_, a_dyn, b_dyn) = trace_allocations(|| {
        dyn_sim.step(&world, Vec3::new(0., -9.8, 0.), 1. / 60., 4);
    });

    // 7. Navigation Pathfinder
    let nav = NavGrid::new([32, 32], 1.0).ok_or_else(|| anyhow::anyhow!("nav"))?;
    let mut pf = Pathfinder::new(&nav);
    let mut route = Route::default();
    let _ = pf.find(&nav, [1, 1], [28, 28], &mut route);
    let (_, a_nav, b_nav) = trace_allocations(|| {
        let _ = pf.find(&nav, [1, 1], [28, 28], &mut route);
    });

    // 8. Audio Mixer + AudioScene
    let clip = Clip::new(48000, vec![[0.25, 0.25]; 1024]);
    let (mut control, mut renderer) = AudioRenderer::channel(48000, [clip], 8, 8, 32);
    let h = control.play(
        0,
        Playback {
            looping: true,
            ..Default::default()
        },
    )?;
    let mut ascene = AudioScene::new(control);
    let mut asrc = Scene::new();
    asrc.add("l").with(AudioListener::default());
    asrc.add("s").at(3., 0., 0.).with(AudioSource::new(h));
    asrc.update_world();
    let mut block = [[0.; 2]; 256];
    ascene.sync(&asrc)?;
    renderer.render(&mut block);
    let (_, a_aud_render, b_aud_render) = trace_allocations(|| {
        renderer.render(&mut block);
    });
    let (ares, a_aud_sync, b_aud_sync) = trace_allocations(|| ascene.sync(&asrc));
    ares?;

    // 9. AnimationMixer + BonePalette (with a layer active!)
    let skeleton = Arc::new(Skeleton::new(vec![
        Joint {
            name: "root".into(),
            parent: None,
            rest: Local::default(),
        },
        Joint {
            name: "child".into(),
            parent: Some(0),
            rest: Local {
                translation: Vec3::Y,
                ..Default::default()
            },
        },
    ])?);
    let track = AnimationTrack::compress(
        Channel::Rotation,
        1,
        Interpolation::Linear,
        &[0., 1.],
        &[
            Vec4::from(Quat::IDENTITY),
            Vec4::from(Quat::from_rotation_y(0.5)),
        ],
    )?;
    let clip = Arc::new(AnimationClip::new("walk", vec![track]));
    let mut mixer = AnimationMixer::new(skeleton.clone(), clip.clone())?;
    mixer
        .layers
        .push(AnimationLayer::new(clip, LayerBlend::Override));
    let rest = Pose::new(skeleton.clone());
    let skin = Skin::bind(&rest, vec![0, 1], Mat4::IDENTITY)?;
    let mut palette = BonePalette::new(2);
    mixer.update(1. / 60., AnimationLod::default())?;
    palette.update(&skin, Some(&mixer.pose), Mat4::IDENTITY)?;
    let (anim_res, a_anim, b_anim) = trace_allocations(|| -> Result<()> {
        mixer.update(1. / 60., AnimationLod::default())?;
        palette.update(&skin, Some(&mixer.pose), Mat4::IDENTITY)?;
        Ok(())
    });
    anim_res?;

    // 10. UI + SoftwareHud
    let mut ui = Ui::<usize>::default();
    let mut hud_rows = vec![[0u32; 320]; 240];
    let mut sw_hud = vela::hud::software::SoftwareHud(&mut hud_rows);
    let items = [text("FPS 120"), text("MS 8.3")];
    let panel = column(&items).padding(6.);
    ui.show(&mut sw_hud, [10., 10.], UiInput::default(), panel);
    let (_, a_ui, b_ui) = trace_allocations(|| {
        let items = [text("FPS 120"), text("MS 8.3")];
        let panel = column(&items).padding(6.);
        ui.show(&mut sw_hud, [10., 10.], UiInput::default(), panel);
    });

    // 11. Simd culling
    let mut box_cx = vec![0.0f32; 256];
    let box_cy = vec![0.0f32; 256];
    let box_cz = vec![-10.0f32; 256];
    let box_hx = vec![1.0f32; 256];
    let box_hy = vec![1.0f32; 256];
    let box_hz = vec![1.0f32; 256];
    for (i, x) in box_cx.iter_mut().enumerate() {
        *x = (i as f32) * 0.1;
    }
    let planes = [
        Vec4::new(1., 0., 0., 100.),
        Vec4::new(-1., 0., 0., 100.),
        Vec4::new(0., 1., 0., 100.),
        Vec4::new(0., -1., 0., 100.),
        Vec4::new(0., 0., 1., 100.),
        Vec4::new(0., 0., -1., 100.),
    ];
    let mut out_vis = Vec::with_capacity(4);
    let boxes = vela::simd::Boxes {
        cx: &box_cx,
        cy: &box_cy,
        cz: &box_cz,
        hx: &box_hx,
        hy: &box_hy,
        hz: &box_hz,
    };
    vela::simd::cull_boxes(&planes, boxes, &mut out_vis);
    let (_, a_cull, b_cull) = trace_allocations(|| {
        vela::simd::cull_boxes(&planes, boxes, &mut out_vis);
    });

    println!(
        "ALLOC TRACE:\n\
         - SceneLightingExtractor::default : {a_def:4} allocs, {b_def:7} B\n\
         - Scene::update + RenderList      : {a_view:4} allocs, {b_view:7} B\n\
         - SceneLightingExtractor::extract : {a_ext:4} allocs, {b_ext:7} B\n\
         - Colony::step (worms)            : {a_worms:4} allocs, {b_worms:7} B\n\
         - Liquid::step (fluid)            : {a_liq:4} allocs, {b_liq:7} B\n\
         - Ripples::step (water)           : {a_rip:4} allocs, {b_rip:7} B\n\
         - Droplet::step (water)           : {a_drop:4} allocs, {b_drop:7} B\n\
         - Pool::step (particles)          : {a_part:4} allocs, {b_part:7} B\n\
         - Character::step (physics)       : {a_phys:4} allocs, {b_phys:7} B\n\
         - Dynamics::step (physics)        : {a_dyn:4} allocs, {b_dyn:7} B\n\
         - Pathfinder::find (navigation)   : {a_nav:4} allocs, {b_nav:7} B\n\
         - AudioRenderer::render           : {a_aud_render:4} allocs, {b_aud_render:7} B\n\
         - AudioScene::sync                : {a_aud_sync:4} allocs, {b_aud_sync:7} B\n\
         - AnimationMixer + BonePalette    : {a_anim:4} allocs, {b_anim:7} B\n\
         - Ui::show + SoftwareHud          : {a_ui:4} allocs, {b_ui:7} B\n\
         - simd::cull_boxes                : {a_cull:4} allocs, {b_cull:7} B"
    );

    assert_eq!(
        a_def, 0,
        "SceneLightingExtractor::default must not allocate"
    );
    assert_eq!(
        a_view, 0,
        "steady-state Scene::update_world + RenderList::capture allocated"
    );
    assert_eq!(
        a_ext, 0,
        "steady-state SceneLightingExtractor::extract allocated"
    );
    assert_eq!(a_worms, 0, "steady-state Colony::step allocated");
    assert_eq!(a_liq, 0, "steady-state Liquid::step allocated");
    assert_eq!(a_rip, 0, "steady-state Ripples::step allocated");
    assert_eq!(a_drop, 0, "steady-state Droplet::step allocated");
    assert_eq!(a_part, 0, "steady-state Pool::step allocated");
    assert_eq!(a_phys, 0, "steady-state Character::step allocated");
    assert_eq!(a_dyn, 0, "steady-state Dynamics::step allocated");
    assert_eq!(a_nav, 0, "steady-state Pathfinder::find allocated");
    assert_eq!(
        a_aud_render, 0,
        "steady-state AudioRenderer::render allocated"
    );
    assert_eq!(a_aud_sync, 0, "steady-state AudioScene::sync allocated");
    assert_eq!(
        a_anim, 0,
        "steady-state AnimationMixer + BonePalette allocated"
    );
    assert_eq!(a_ui, 0, "steady-state Ui::show allocated");
    assert_eq!(a_cull, 0, "steady-state simd::cull_boxes allocated");

    // 12. PlanePatchCache SIMD dynamic OBB culling + SpatialWorld::query_batch
    let mut world_dyn = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.5, 0.),
            half: Vec3::new(20., 0.5, 20.),
        }),
    )]);
    world_dyn.rebuild();
    for d in 0..30u32 {
        world_dyn.dynamic.push(Collider::new(
            100 + d,
            Shape::OrientedBox(vela::physics::OrientedBox::new(
                Vec3::new(d as f32 * 2.0, 1.0, 4.0),
                Vec3::new(0.4, 1.0, 0.08),
                Quat::from_rotation_y(0.3),
            )),
        ));
    }
    let mut cache = vela::physics::voxel_cache::PlanePatchCache::new(
        vela::physics::voxel_cache::PlanePatchConfig::default(),
    );
    let centers = [Vec3A::new(1.0, 0.2, 0.0); 16];
    let mut prevs = [Vec3A::new(1.0, 0.25, 0.0); 16];
    let radii = [0.15f32; 16];
    let mut hit_normals = [None; 16];
    let mut supports: [Option<(Vec3A, f32)>; 16] = [None; 16];
    let flt = vela::physics::Filter::default();
    cache.sync_dynamic(&world_dyn, flt);
    cache.resolve_spheres_a(
        &world_dyn,
        flt,
        &centers,
        &mut prevs,
        &radii,
        Some(&mut hit_normals),
    );
    cache.support_for_spheres_a(&world_dyn, flt, &centers, 0.15, 0.25, &mut supports);
    let (_, a_vcache, b_vcache) = trace_allocations(|| {
        cache.sync_dynamic(&world_dyn, flt);
        cache.resolve_spheres_a(
            &world_dyn,
            flt,
            &centers,
            &mut prevs,
            &radii,
            Some(&mut hit_normals),
        );
        cache.support_for_spheres_a(&world_dyn, flt, &centers, 0.15, 0.25, &mut supports);
    });

    let qboxes: [Aabb; 21] = core::array::from_fn(|i| Aabb {
        center: Vec3::new((i as f32) * 0.2, 0.2, 0.0),
        half: Vec3::splat(0.15),
    });
    let mut qhits = 0usize;
    world_dyn.query_batch(&qboxes, flt, |_, _, _| qhits += 1);
    let (_, a_qbatch, b_qbatch) = trace_allocations(|| {
        world_dyn.query_batch(&qboxes, flt, |_, _, _| qhits += 1);
    });

    // 13. ArticulatedBody Featherstone ABA 21-link ragdoll steady-state step
    #[cfg(feature = "articulated")]
    let (a_aba, b_aba) = {
        use vela::physics::articulated::{
            ArticulatedBody, JointKind, JointLimits, JointMotor, Link, LinkShape, SpatialInertia,
        };
        let mut links = Vec::with_capacity(21);
        links.push(Link::new(
            None,
            Vec3::ZERO,
            JointKind::Fixed,
            SpatialInertia::capsule_y(12.0, 0.15, 0.14),
            LinkShape::Capsule {
                a: Vec3::new(0.0, -0.15, 0.0),
                b: Vec3::new(0.0, 0.15, 0.0),
                radius: 0.14,
            },
        ));
        for i in 1..21usize {
            let parent = if i <= 4 { i - 1 } else { (i - 1) / 2 };
            let joint = if i % 2 == 0 {
                JointKind::Revolute { axis: Vec3::X }
            } else {
                JointKind::Spherical
            };
            let limits = if i % 2 == 0 {
                JointLimits::Revolute {
                    min: -1.0,
                    max: 1.0,
                }
            } else {
                JointLimits::Spherical {
                    swing_x: 0.7,
                    swing_z: 0.7,
                    twist_min: -0.5,
                    twist_max: 0.5,
                }
            };
            links.push(
                Link::new(
                    Some(parent),
                    Vec3::new(0.0, 0.18, 0.0),
                    joint,
                    SpatialInertia::capsule_y(3.0, 0.1, 0.06),
                    LinkShape::Capsule {
                        a: Vec3::new(0.0, -0.1, 0.0),
                        b: Vec3::new(0.0, 0.1, 0.0),
                        radius: 0.06,
                    },
                )
                .with_limits(limits)
                .with_motor(JointMotor {
                    stiffness: 30.0,
                    damping: 3.0,
                    max_torque: 50.0,
                    ..JointMotor::default()
                }),
            );
        }
        let mut body = ArticulatedBody::new(links, Vec3::new(0.0, 0.8, 0.0), Quat::IDENTITY);
        body.self_pairs = vec![(8, 12), (16, 20)];
        body.step_world(&world_dyn, flt, 1. / 120.);
        let (_, a, b) = trace_allocations(|| {
            body.step_world(&world_dyn, flt, 1. / 120.);
        });
        (a, b)
    };

    // 14. Audio EFX (render_with_sends + BiquadFilter + SoftLimiter)
    #[cfg(feature = "audio-efx")]
    let (a_efx, b_efx) = {
        let mut wet = [[0.0f32; 2]; 256];
        let mut lpf = vela::audio::efx::BiquadFilter::new(
            vela::audio::efx::BiquadKind::LowPass,
            48000,
            4000.0,
            0.707,
        );
        let lim = vela::audio::efx::SoftLimiter::default();
        renderer.render_with_sends(&mut block, &mut wet);
        lpf.process(&mut block);
        lim.process(&mut block);
        let (_, a, b) = trace_allocations(|| {
            renderer.render_with_sends(&mut block, &mut wet);
            lpf.process(&mut block);
            lim.process(&mut block);
        });
        (a, b)
    };

    println!(
        "NEW HOT-PATH ALLOC TRACE:\n\
         - PlanePatchCache SIMD dyn        : {a_vcache:4} allocs, {b_vcache:7} B\n\
         - SpatialWorld::query_batch (21)  : {a_qbatch:4} allocs, {b_qbatch:7} B"
    );
    assert_eq!(
        a_vcache, 0,
        "steady-state PlanePatchCache SIMD dynamic allocated"
    );
    assert_eq!(
        a_qbatch, 0,
        "steady-state SpatialWorld::query_batch allocated"
    );
    #[cfg(feature = "articulated")]
    {
        println!("         - ArticulatedBody::step (21-link) : {a_aba:4} allocs, {b_aba:7} B");
        assert_eq!(a_aba, 0, "steady-state ArticulatedBody::step allocated");
    }
    #[cfg(feature = "audio-efx")]
    {
        println!("         - Audio sends+Biquad+Limiter      : {a_efx:4} allocs, {b_efx:7} B");
        assert_eq!(a_efx, 0, "steady-state Audio EFX allocated");
    }
    Ok(())
}

#[test]
fn trace_full_featured_steady_state_allocations() -> Result<()> {
    let _guard = exclusive_pool();

    // Rich scene: static + dynamic meshes, local shadow-casting lights, fog volumes, weather zones
    let mut scene = Scene::new();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mut dynamic_ids = Vec::with_capacity(16);
    for i in 0..64 {
        let mut mesh = Mesh::new(cube.clone(), Material::default());
        mesh.cast_shadows = true;
        mesh.static_caster = i < 48;
        let id = scene
            .add("box")
            .at((i % 8) as f32 * 2.5, 0., (i / 8) as f32 * 2.5)
            .with(mesh)
            .id();
        if i >= 48 {
            dynamic_ids.push(id);
        }
    }
    let cam = scene
        .add("cam")
        .at(10., 12., 28.)
        .look_at(Vec3::new(10., 0., 10.))
        .with(Camera::perspective(50., 0.1, 200.))
        .id();
    scene.add("sun").with(DirectionalLight::new(Vec3::ONE, 2.0));
    for i in 0..4 {
        let mut l = vela::lighting::LocalLight::point(Vec3::new(1., 0.85, 0.7), 20.);
        l.cast_shadow = true;
        scene.add("ll").at(4. + i as f32 * 4., 4., 8.).with(l);
    }
    scene
        .add("spot")
        .at(12., 6., 4.)
        .look_at(Vec3::new(10., 0., 10.))
        .with(SpotLight::new(Vec3::ONE, 15., 30., 0.3, 0.6));
    scene
        .add("area")
        .at(6., 5., 12.)
        .with(RectAreaLight::new(Vec3::ONE, 8., 2., 1.));
    scene
        .add("fogvol")
        .at(10., 2., 10.)
        .with(vela::lighting::LocalFogVolume::default());
    scene
        .add("weather")
        .at(10., 0., 10.)
        .with(vela::lighting::WeatherZone::default());

    let mut list = RenderList::new();
    let mut extractor = vela::lighting::SceneLightingExtractor::new();
    let mut settings = vela::lighting::LightingSettings::default();
    settings.local_shadows.budget = 4;
    settings.fog_density = 0.02;
    let sun = vela::lighting::SunLight::default();

    // Warmup 3 frames while moving dynamic meshes & camera slightly
    for frame in 0..8 {
        for (idx, &id) in dynamic_ids.iter().enumerate() {
            let x = (idx % 4) as f32 * 2.5 + frame as f32 * 0.05;
            scene.transform_mut(id)?.position = Vec3::new(x, 0.5, 14.);
        }
        scene.transform_mut(cam)?.position = Vec3::new(10. + frame as f32 * 0.05, 12., 28.);
        scene.update_world();
        list.capture(&mut scene, cam, 1280, 720)?;
        extractor.extract(&scene, &list, sun, &settings, 1280, 720);
    }

    // Trace frame 4 with moving objects + moving camera + local shadows + fog volumes
    let (res, a_rich_view, b_rich_view) = trace_allocations(|| -> Result<()> {
        for (idx, &id) in dynamic_ids.iter().enumerate() {
            let x = (idx % 4) as f32 * 2.5 + 0.2;
            scene.transform_mut(id)?.position = Vec3::new(x, 0.5, 14.);
        }
        scene.transform_mut(cam)?.position = Vec3::new(10.2, 12., 28.);
        scene.update_world();
        list.capture(&mut scene, cam, 1280, 720)?;
        Ok(())
    });
    res?;

    let (_, a_rich_ext, b_rich_ext) = trace_allocations(|| {
        extractor.extract(&scene, &list, sun, &settings, 1280, 720);
    });

    // Software Canvas
    let mut canvas = vela::software::Canvas::new(160, 120)?;
    canvas.render(&mut scene, cam)?;
    let (sw_res, a_sw, b_sw) = trace_allocations(|| canvas.render(&mut scene, cam));
    sw_res?;

    // SoftwareFroxelGrid::integrate_simd
    let mut froxel = vela::lighting::simd_fog_cull::SoftwareFroxelGrid::new();
    froxel.resize(32, 18, 16, Vec4::new(0.1, 100., 16., 0.));
    froxel.integrate_simd();
    let (_, a_froxel, b_froxel) = trace_allocations(|| {
        froxel.integrate_simd();
    });

    // AudioScene::sync_occluded
    let clip = Clip::new(48000, vec![[0.25, 0.25]; 1024]);
    let (mut control, _renderer) = AudioRenderer::channel(48000, [clip], 8, 8, 32);
    let h = control.play(
        0,
        Playback {
            looping: true,
            ..Default::default()
        },
    )?;
    let mut ascene = AudioScene::new(control);
    let mut asrc = Scene::new();
    asrc.add("l").with(AudioListener::default());
    asrc.add("s").at(5., 0., 0.).with(AudioSource::new(h));
    asrc.update_world();
    let world = SpatialWorld::new(vec![Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(2.5, 0., 0.),
            half: Vec3::new(0.2, 2., 2.),
        }),
    )]);
    ascene.sync_occluded(&asrc, &world)?;
    let (occ_res, a_aocc, b_aocc) = trace_allocations(|| ascene.sync_occluded(&asrc, &world));
    occ_res?;

    // Events + Sensor::update
    let mut events = vela::events::Events::default();
    let mut ev_scene = Scene::new();
    let actor = ev_scene.add("actor").at(0., 0., 0.).id();
    ev_scene
        .add("trigger")
        .at(0., 0., 0.)
        .with(vela::events::Trigger {
            half: Vec3::splat(2.0),
            interactive: false,
        });
    ev_scene.update_world();
    let mut sensor = vela::events::Sensor::new(actor);
    sensor.update(&ev_scene, false, &mut events);
    events.pending.clear();
    let (_, a_ev, b_ev) = trace_allocations(|| {
        sensor.update(&ev_scene, false, &mut events);
        events.pending.clear();
    });

    println!(
        "FULL-FEATURED ALLOC TRACE:\n\
         - Rich Scene::update + RenderList : {a_rich_view:4} allocs, {b_rich_view:7} B\n\
         - Rich Extractor (CSM+LS+FogVol)  : {a_rich_ext:4} allocs, {b_rich_ext:7} B\n\
         - Software Canvas::render         : {a_sw:4} allocs, {b_sw:7} B\n\
         - SoftwareFroxelGrid::integrate   : {a_froxel:4} allocs, {b_froxel:7} B\n\
         - AudioScene::sync_occluded       : {a_aocc:4} allocs, {b_aocc:7} B\n\
         - Sensor::update (events)         : {a_ev:4} allocs, {b_ev:7} B"
    );

    assert_eq!(a_rich_view, 0, "rich steady-state view allocated");
    assert_eq!(
        a_rich_ext, 0,
        "rich steady-state lighting extract allocated"
    );
    assert_eq!(a_sw, 0, "Software Canvas::render allocated");
    assert_eq!(a_froxel, 0, "SoftwareFroxelGrid::integrate allocated");
    assert_eq!(a_aocc, 0, "AudioScene::sync_occluded allocated");
    assert_eq!(a_ev, 0, "Sensor::update allocated");

    // Warm PlanePatchCache (voxel-cache) + masked Ripples steady-state zero-alloc checks
    #[cfg(feature = "voxel-cache")]
    {
        use vela::physics::{Collider, Filter, PlanePatchCache, Shape, SpatialWorld};
        let world = SpatialWorld::new(vec![Collider::new(
            1,
            Shape::Triangle([
                Vec3::new(-1., 0., -1.),
                Vec3::new(-1., 0., 1.),
                Vec3::new(1., 0., -1.),
            ]),
        )]);
        let mut cache = PlanePatchCache::default();
        // Warm up visited voxel
        let _ = cache.resolve_sphere(
            &world,
            Filter::default(),
            Vec3::new(0.1, 0.08, 0.1),
            Vec3::new(0.1, 0.02, 0.1),
            0.05,
        );
        let (_, a_vc, _) = trace_allocations(|| {
            for _ in 0..64 {
                let _ = cache.resolve_sphere(
                    &world,
                    Filter::default(),
                    Vec3::new(0.1, 0.08, 0.1),
                    Vec3::new(0.1, 0.02, 0.1),
                    0.05,
                );
            }
        });
        assert_eq!(a_vc, 0, "warm PlanePatchCache::resolve_sphere allocated");
    }
    #[cfg(feature = "ripples")]
    {
        if let Some(mut rip) = vela::water::Ripples::new(32, 32, 0.1, 0.4) {
            let mut solid = vec![0u8; 32 * 32];
            solid[16 * 32 + 16] = 1;
            rip.set_solid_mask(&solid);
            rip.splash(glam::Vec2::new(0.5, 0.5), 0.2, 1.0);
            rip.step(0.016);
            let mut flat = vec![0.0f32; 32 * 32];
            let (_, a_rip, _) = trace_allocations(|| {
                rip.step(0.016);
                rip.pack_interior(&mut flat);
            });
            assert_eq!(a_rip, 0, "masked Ripples::step + pack_interior allocated");
        }
    }
    Ok(())
}

#[test]
fn a_spawn_and_a_despawn_allocate_nothing_per_frame() -> Result<()> {
    let _guard = exclusive_pool();
    let cube = Geometry::box_geometry(1., 1., 1.)?;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 60.)
        .with(Camera::perspective(50., 0.1, 200.))
        .id();
    let spawn = |scene: &mut Scene, i: usize| {
        let i = i % 5000;
        scene
            .add("box")
            .at((i % 71) as f32, (i / 71) as f32, 0.)
            .with(Mesh::new(cube.clone(), Material::default()))
            .id()
    };
    let mut ids: Vec<Object> = (0..5000).map(|i| spawn(&mut scene, i)).collect();
    let mut list = RenderList::new();
    for frame in 0..64 {
        // The dead one is far from the end, so the last row moves.
        let at = frame * 37;
        scene.remove(ids[at])?;
        ids[at] = spawn(&mut scene, at);
        let (extracted, count, bytes) = trace_allocations(|| -> Result<()> {
            scene.update_world();
            list.capture(&mut scene, camera, 640, 360)?;
            Ok(())
        });
        extracted?;
        assert!(
            frame < 8 || count == 0,
            "frame {frame}: {count} allocations, {bytes} bytes"
        );
    }
    Ok(())
}
