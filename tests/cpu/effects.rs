#[cfg(any(feature = "fluid", feature = "droplet", feature = "ripples"))]
use anyhow::Context;
#[cfg(any(feature = "particles", feature = "fluid", feature = "water"))]
use vela::prelude::*;

#[cfg(feature = "particles")]
#[test]
fn deterministic_bursts_and_ballistics() {
    use vela::particles::{Pool, Shape, Source};
    let mut pool = Pool::new(4, 71);
    let source = Source {
        shape: Shape::Sphere { radius: 2. },
        ..Default::default()
    };
    assert_eq!(pool.burst(source, 7), 4);
    assert_eq!((pool.dropped, pool.next_id), (3, 7));
    let start = pool.live.clone();
    pool.step(0.5, -Vec3::Y * 4., 0.);
    for (a, b) in start.iter().zip(&pool.live) {
        assert!(a.position.distance(b.position) < 1e-6);
        assert_eq!(b.velocity, Vec3::NEG_Y);
    }
    pool.reset();
    pool.burst(source, 4);
    assert_eq!(pool.live, start);
}

#[cfg(feature = "aetherloom")]
#[test]
fn cyclic_route_defers_new_particles_and_caps_events() {
    use vela::{aetherloom::*, particles::Source};
    struct Floor;
    impl Fields for Floor {
        fn surface(&self, _: Vec2) -> Option<Contact> {
            Some(Contact {
                height: 0.,
                normal: Vec3::Y,
                velocity: Vec3::ZERO,
            })
        }
    }
    let mut fx = Aetherloom::new(1, 2);
    let source = Source {
        velocity: Vec3::NEG_Y,
        ..Default::default()
    };
    let mut e = Emitter::new(3, 1, source);
    e.collision = Collision::Kill;
    e.burst(source, 2, &Floor);
    let id = fx.add(e);
    assert!(fx.connect(Route {
        from: id,
        to: id,
        trigger: Trigger::Impact,
        count: 1,
        inherit_velocity: 0.
    }));
    fx.step(0.1, &Floor);
    assert_eq!(fx.events[0].trigger, Trigger::Impact);
    assert_eq!(fx.events[1].trigger, Trigger::Death);
    assert_eq!(fx.lost_events, 2);
    assert_eq!(fx.emitters[id].pool.live.len(), 1);
    assert_eq!(fx.emitters[id].pool.live[0].age, 0.);
    fx.reset();
    assert!(fx.emitters[id].pool.live.is_empty() && fx.events.is_empty());
}

#[cfg(feature = "water")]
#[test]
fn displaced_surface_probes_and_steepness_budget() {
    use vela::water::Water;
    for water in [
        Water::still(2.),
        Water::ocean(),
        Water::lake(),
        Water::river(Vec2::X),
    ] {
        let v = water.vertex(Vec2::new(-1.2, 0.6), 2.4);
        let s = water.sample(Vec2::new(v.position.x, v.position.z), 2.4);
        assert!(s.position.distance(v.position) < 1e-5);
        assert!(s.normal.dot(v.normal) > 0.9999 && s.jacobian > 0.);
    }
    let mut water = Water::still(1.);
    assert!(water.add_wave(Vec2::X, 2., 0.1, 0.8, 0.));
    assert!(!water.add_wave(Vec2::Y, 2., 0.1, 0.2, 0.));
}

#[cfg(feature = "ripples")]
#[test]
fn stencil_tails_and_reflecting_corner_conserve_volume() -> anyhow::Result<()> {
    use vela::water::{
        Ripples,
        ripples::{scalar, stencil},
    };
    for len in 0..=19 {
        let stride = 9;
        let h: Vec<_> = (0..len + 2 * stride + 1)
            .map(|i| (i as f32).sin())
            .collect();
        let mut v = vec![0.25; len];
        let mut out = vec![0.; len];
        let (mut old, mut expected) = (v.clone(), out.clone());
        stencil(&h, &mut v, &mut out, stride, 0.6, 0.97, 0.12);
        scalar(&h, &mut old, &mut expected, stride, 0.6, 0.97, 0.12);
        assert_eq!((v, out), (old, expected));
    }
    let mut field = Ripples::new(17, 9, 0.1, 1.).context("grid")?;
    assert!(field.splash(Vec2::ZERO, 0.48, 3.));
    assert!(!field.splash(Vec2::NEG_Y, 0.2, 1.));
    assert!(field.step(0.18) > 1);
    assert!(field.rows().flatten().sum::<f32>().abs() < 1e-5);
    Ok(())
}

#[cfg(feature = "fluid")]
#[test]
fn staggered_projection_reduces_divergence() -> anyhow::Result<()> {
    let mut f = vela::fluid::Fluid::new(25, 17, 0.1).context("flow")?;
    f.inject(Vec2::ONE, 0.35, Vec2::X, 1.);
    let before = f.divergence_rms();
    f.project();
    assert!(f.divergence_rms() < before * 0.2);
    f.step(0.016);
    assert!(f.density(Vec2::ONE) > 0.);
    Ok(())
}

#[cfg(feature = "liquid")]
#[test]
fn liquid_pressure_separates_parcels_without_net_impulse() -> anyhow::Result<()> {
    let mut f = vela::fluid::Liquid::new(32, 0.1).context("liquid")?;
    let count = f.ball(Vec3::ZERO, 0.18, Vec3::X, 12);
    assert_eq!(count, 27);
    assert_eq!(f.ball(Vec3::Y, 0.18, Vec3::ZERO, 13), 0);
    assert_eq!(f.parcels.len(), count);
    for p in &mut f.parcels {
        p.position *= 0.75;
    }
    f.step(0.01, |_| Vec3::ZERO);
    assert!(f.parcels[0].position.x < -0.075);
    let momentum = f.parcels.iter().map(|p| p.velocity).sum::<Vec3>();
    assert!(momentum.distance(Vec3::X * count as f32) < 1e-4);
    assert_eq!(f.dropped_pairs, 0);
    Ok(())
}

#[cfg(feature = "liquid-surface")]
#[test]
fn sparse_liquid_mesh_is_closed_and_budgeted() -> anyhow::Result<()> {
    use vela::fluid::{Liquid, LiquidSurface};
    let mut liquid = Liquid::new(128, 0.1).context("liquid")?;
    liquid.ball(Vec3::ZERO, 0.28, Vec3::ZERO, 0);
    liquid.ball(Vec3::X * 50., 0., Vec3::ZERO, 1);
    let mut mesh = LiquidSurface::new(2048, 1024, 1024);
    assert!(mesh.rebuild(&liquid));
    assert!(!mesh.triangles.is_empty());
    let mut edges = std::collections::HashMap::with_capacity(mesh.triangles.len() * 3);
    for &[a, b, c] in &mesh.triangles {
        for edge in [(a, b), (b, c), (c, a)] {
            assert!(edges.insert(edge, ()).is_none());
        }
    }
    assert!(edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))));
    let mut small = LiquidSurface::new(2048, 10, 16);
    assert!(!small.rebuild(&liquid));
    assert!(small.triangles.is_empty() && small.vertices.is_empty());
    Ok(())
}

#[cfg(feature = "droplet")]
#[test]
fn welded_surface_absorbs_volume_and_momentum_across_seams() -> anyhow::Result<()> {
    let mut d = vela::water::Droplet::new(8, |_| 1.).context("drop")?;
    assert_eq!(d.nodes.len(), 6 * 8 * 8 + 2);
    for (i, &p) in d.points.iter().enumerate() {
        assert_eq!(d.nearest(p), i);
        assert!(p.dot(d.normals[i]) > 0.9);
    }
    let hit = d.nearest(Vec3::ONE);
    d.absorb(hit, 0.01, Vec3::NEG_Y * 2.);
    assert!(d.step(0.05) > 1);
    assert!((d.mesh_volume() - d.rest_volume - 0.01).abs() < 1e-5);
    assert!((d.velocity.y * d.volume + 0.02).abs() < 1e-6);
    assert!(d.nodes[hit].height < 0.);
    for (id, tri) in d.triangles.iter().enumerate() {
        let [a, b, c] = tri.map(|i| d.points[i as usize]);
        let p = a * 0.4 + b * 0.23 + c * 0.37;
        let h = d.contact(d.center + p * 1.1);
        assert_eq!(h.triangle, id);
        assert!(h.position.distance(d.center + p) < 1e-5);
        assert!((h.distance - p.length() * 0.1).abs() < 1e-5);
        assert!(h.normal.dot(p) > 0.8);
    }
    let momentum = d.velocity * d.volume;
    let out = Vec3::new(-3., 4., 7.);
    assert!(!d.eject(d.volume, out));
    assert!(!d.eject(0.01, Vec3::NAN));
    assert!(d.eject(0.01, out));
    assert!((d.velocity * d.volume + out * 0.01).distance(momentum) < 1e-6);
    d.step(0.01);
    assert!((d.mesh_volume() - d.rest_volume).abs() < 1e-5);
    Ok(())
}

#[cfg(feature = "liquid")]
#[test]
fn tension_repels_close_pairs_and_binds_a_free_sheet() -> anyhow::Result<()> {
    let mut f = vela::fluid::Liquid::new(3, 0.1).context("liquid")?;
    for (gap, sign) in [(0.05, -1.), (0.13, 1.)] {
        f.parcels.clear();
        for x in [0., gap, 1.] {
            f.ball(Vec3::X * x, 0., Vec3::ZERO, 0);
        }
        f.step(1. / 180., |_| Vec3::ZERO);
        assert!(f.parcels[0].velocity.x * sign > 0.);
        assert_eq!(f.parcels[0].velocity, -f.parcels[1].velocity);
        f.parcels.swap_remove(0);
        f.refresh_neighbors();
        assert!(f.pairs.is_empty());
    }
    Ok(())
}

#[cfg(feature = "liquid")]
#[test]
fn step_with_parcel_steers_coincident_tags_independent_of_order() -> anyhow::Result<()> {
    use vela::fluid::{Liquid, liquid::Parcel};
    let mut results = Vec::with_capacity(2);
    for order in [[1u64, 2u64], [2u64, 1u64]] {
        let mut f = Liquid::new(2, 0.17).context("liquid")?;
        for tag in order {
            f.parcels.push(Parcel {
                position: Vec3::new(0.5, 1.0, -0.25),
                velocity: Vec3::new(0.0, 0.2, 0.0),
                tag,
            });
        }
        f.step_with_parcel(1. / 60., |p| {
            let steer = if p.tag == 1 { Vec3::X } else { Vec3::NEG_X } * 12.;
            steer - p.velocity * 0.5
        });
        let a = f
            .parcels
            .iter()
            .find(|p| p.tag == 1)
            .context("tag 1")?
            .velocity;
        let b = f
            .parcels
            .iter()
            .find(|p| p.tag == 2)
            .context("tag 2")?
            .velocity;
        assert!(a.x > 0. && b.x < 0., "opposite steering: a={a:?}, b={b:?}");
        assert!((a.x + b.x).abs() < 1e-6, "symmetric X: a={a:?}, b={b:?}");
        assert!((a.y - b.y).abs() < 1e-6, "equal Y: a={a:?}, b={b:?}");
        results.push((a, b));
    }
    assert!(results[0].0.abs_diff_eq(results[1].0, 1e-6));
    assert!(results[0].1.abs_diff_eq(results[1].1, 1e-6));
    Ok(())
}

#[cfg(feature = "fracture")]
#[test]
fn fracture_pairs_cut_faces_and_preserves_volume() {
    use vela::{
        glam::{Vec3, Vec4},
        physics::{Aabb, fracture::Voronoi},
    };
    let mut cutter = Voronoi::new(5, 1);
    let bounds = Aabb {
        center: Vec3::ZERO,
        half: Vec3::ONE,
    };
    let mut volumes = [0.; 5];
    let mut area = [Vec3::ZERO; 5];
    let sites = [
        Vec3::ZERO,
        Vec3::X * 0.35,
        Vec3::Y * 0.6,
        -Vec3::Z * 0.2,
        Vec3::splat(-0.52),
    ];
    let mut shared = 0;
    assert!(
        cutter.fracture(bounds, &[Vec4::new(1., 1., 1., 2.)], &sites, |face| {
            let a = face.polygon[0];
            for edge in face.polygon[1..].windows(2) {
                let normal = (edge[0] - a).cross(edge[1] - a);
                assert!(normal.dot(face.plane.truncate()) >= -1e-6);
                let volume = a.dot(normal) / 6.;
                volumes[face.cell] += volume;
                area[face.cell] += normal;
                if let Some(i) = face.neighbor {
                    assert!(i > face.cell);
                    shared += 1;
                    volumes[i] -= volume;
                    area[i] -= normal;
                }
            }
        })
    );
    assert!(shared > 0 && volumes.iter().all(|v| *v > 0.));
    assert!(area.iter().all(|n| n.length() < 1e-5));
    assert!((volumes.iter().sum::<f32>() - (8. - 1. / 6.)).abs() < 1e-5);
    for invalid in [[Vec3::X, Vec3::X], [Vec3::ZERO, Vec3::NAN]] {
        assert!(!cutter.fracture(bounds, &[], &invalid, |_| panic!(
            "invalid input emitted geometry"
        )));
    }
}

#[cfg(feature = "ripples")]
#[test]
fn ripples_simd_obstacle_mask_flat_pack_and_bounds() {
    use vela::water::Ripples;
    let Some(mut rip) = Ripples::new(24, 24, 0.1, 0.4) else {
        panic!("valid Ripples parameters returned None");
    };
    // Place a solid square pillar in the middle (cells 10..15 x 10..15)
    let mut solid = vec![0u8; 24 * 24];
    for y in 10..15 {
        for x in 10..15 {
            solid[y * 24 + x] = 1;
        }
    }
    assert!(rip.set_solid_mask(&solid));
    assert!(rip.is_solid(12, 12));
    assert!(!rip.is_solid(4, 4));
    // Splash directly inside solid pillar is a no-op returning false
    assert!(!rip.splash(glam::Vec2::new(1.2, 1.2), 0.15, 2.0));
    // Splash in fluid next to pillar succeeds and skips solid cells
    assert!(rip.splash(glam::Vec2::new(0.6, 1.2), 0.25, 2.0));
    assert!(rip.step(0.016) > 0);
    for _ in 0..30 {
        assert!(rip.step(0.016) > 0);
    }
    // Every solid cell must remain strictly 0.0 (no wave leakage through pillar)
    for y in 10..15 {
        for x in 10..15 {
            let idx = rip.index(x, y);
            assert_eq!(
                rip.elevation[idx], 0.0,
                "wave leaked into solid pillar at ({x},{y})"
            );
            assert_eq!(
                rip.velocity[idx], 0.0,
                "velocity leaked into solid pillar at ({x},{y})"
            );
        }
    }
    // Waves remain active in fluid around the pillar
    assert!(rip.max_elevation().abs() > 1e-5);
    // pack_interior matches rows() bit-for-bit
    let mut flat = vec![0.0f32; 24 * 24];
    assert!(rip.pack_interior(&mut flat));
    let from_rows: Vec<f32> = rip.rows().flatten().copied().collect();
    assert_eq!(flat, from_rows);
    // write_water_cells writes [h, v] and preserves dye/foam (.z, .w)
    let mut cells = vec![[0., 0., 0.75, 0.25]; 24 * 24];
    assert!(rip.write_water_cells(&mut cells));
    for (i, c) in cells.iter().enumerate() {
        assert_eq!(c[0], flat[i]);
        assert_eq!(c[2], 0.75);
        assert_eq!(c[3], 0.25);
    }
    // Substeps exceeding 256 silently return 0
    assert_eq!(rip.step(100.0), 0);
    // Out-of-bounds splash returns false
    assert!(!rip.splash(glam::Vec2::new(-1.0, 0.5), 0.2, 1.0));
}

#[cfg(all(feature = "aetherloom", feature = "particles"))]
#[test]
fn pool_burst_ring_cone_spread_aetherloom_3d_sweep_and_simd_bench() {
    use std::time::Instant;
    use vela::particles::{
        Pool, Source,
        aetherloom::{Aetherloom, Collision, Emitter, Fields, SweepContact, Trigger},
    };

    // 1. Pool::burst_ring overwrites oldest particles in-place without growing capacity.
    let mut pool = Pool::new(8, 17);
    assert_eq!(pool.burst_ring(Source::default(), 6), 6);
    assert_eq!(pool.live.len(), 6);
    assert_eq!(pool.live[0].id, 0);
    assert_eq!(pool.burst_ring(Source::default(), 5), 5);
    assert_eq!(pool.live.len(), 8);
    assert_eq!(pool.live.capacity(), 8);
    assert_eq!(pool.live[0].id, 3, "oldest 3 particles should be evicted");
    assert_eq!(pool.live[7].id, 10);

    // 2. Speed-preserving Duff ONB cone spread + per-particle size & length ranges.
    let mut cone_pool = Pool::new(256, 42);
    let src = Source {
        velocity: Vec3::new(0., 0., 10.),
        cone_angle: 0.35,
        size: [0.5, 2.0],
        length: [0.8, 1.6],
        ..Default::default()
    };
    cone_pool.burst(src, 256);
    let cos_min = 0.35f32.cos() - 1e-4;
    for p in &cone_pool.live {
        assert!(
            (p.velocity.length() - 10.0).abs() < 1e-4,
            "cone spread must preserve speed"
        );
        assert!(
            p.velocity.normalize().z >= cos_min,
            "particle outside cone half-angle"
        );
        assert!((0.5..=2.0).contains(&p.size));
        assert!((0.8..=1.6).contains(&p.length));
    }

    // 3. Aetherloom 3D swept-segment wall collision (vertical wall at x = 1.0, normal = -X).
    struct VerticalWall;
    impl Fields for VerticalWall {
        fn sweep(&self, from: Vec3, to: Vec3) -> Option<SweepContact> {
            if from.x <= 1.0 && to.x >= 1.0 && (to.x - from.x).abs() > 1e-6 {
                let t = (1.0 - from.x) / (to.x - from.x);
                Some(SweepContact {
                    position: from.lerp(to, t),
                    normal: Vec3::NEG_X,
                    velocity: Vec3::ZERO,
                    collider_id: 77,
                })
            } else {
                None
            }
        }
    }
    let mut loom = Aetherloom::new(1, 16);
    let mut em = Emitter::new(
        8,
        9,
        Source {
            origin: Vec3::new(0.5, 1.5, 0.0),
            velocity: Vec3::new(20.0, 0.0, 0.0),
            lifetime: [2.0, 2.0],
            ..Default::default()
        },
    );
    em.collision = Collision::Kill;
    em.ring_overwrite = true;
    loom.add(em);
    let src0 = loom.emitters[0].source;
    loom.emitters[0].burst(src0, 1, &VerticalWall);
    loom.step(0.05, &VerticalWall);
    let hit = loom
        .events
        .iter()
        .find(|e| e.trigger == Trigger::Impact)
        .copied();
    assert!(hit.is_some(), "expected 3D wall Trigger::Impact event");
    if let Some(ev) = hit {
        assert_eq!(ev.normal, Vec3::NEG_X);
        assert_eq!(ev.collider_id, 77);
        assert!((ev.particle.position.x - 1.0).abs() < 1e-4);
    }

    // 4. Direct 16B-aligned NEON/SSE2 SIMD vs scalar parity & benchmark on Pool::integrate.
    let mut p_simd = Pool::new(4096, 101);
    p_simd.burst(
        Source {
            velocity: Vec3::new(3.0, 5.0, -2.0),
            spread: Vec3::splat(2.0),
            lifetime: [10.0, 10.0],
            ..Default::default()
        },
        4096,
    );
    let mut p_scal = Pool::new(4096, 101);
    p_scal.burst(
        Source {
            velocity: Vec3::new(3.0, 5.0, -2.0),
            spread: Vec3::splat(2.0),
            lifetime: [10.0, 10.0],
            ..Default::default()
        },
        4096,
    );
    p_simd.integrate(1.0 / 60.0, Vec3::new(0., -9.81, 0.), 0.35);
    p_scal.integrate_scalar(1.0 / 60.0, Vec3::new(0., -9.81, 0.), 0.35);
    for (a, b) in p_simd.live.iter().zip(&p_scal.live) {
        assert!((a.position - b.position).length() < 1e-5);
        assert!((a.velocity - b.velocity).length() < 1e-5);
        assert!((a.age - b.age).abs() < 1e-6);
        assert_eq!(a.lifetime, b.lifetime);
    }
    let iters = 500usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        p_scal.integrate_scalar(1.0 / 60.0, Vec3::new(0., -9.81, 0.), 0.35);
        std::hint::black_box(&p_scal.live);
    }
    let dt_scal = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters {
        p_simd.integrate(1.0 / 60.0, Vec3::new(0., -9.81, 0.), 0.35);
        std::hint::black_box(&p_simd.live);
    }
    let dt_simd = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!(
        "Pool::integrate (4096 particles): scalar={dt_scal:.2} us | SIMD={dt_simd:.2} us ({:.2}x)",
        dt_scal / dt_simd.max(1e-9),
    );
}

#[cfg(feature = "ripples")]
#[test]
fn ripples_shift_cells_shifts_solid_obstacle_mask_and_recomputes_degrees() {
    use vela::water::Ripples;
    let Some(mut r) = Ripples::new(16, 16, 0.25, 0.5) else {
        panic!("expected ripples");
    };
    let mut mask = vec![0u8; 16 * 16];
    // Solid wall column at x = 8
    for y in 0..16 {
        mask[y * 16 + 8] = 1;
    }
    assert!(r.set_solid_mask(&mask));
    assert!(r.is_solid(8, 5));
    assert!(!r.is_solid(5, 5));
    r.shift_cells(3, 0);
    // Wall moved from x=8 to x=5!
    assert!(r.is_solid(5, 5), "solid wall must shift from x=8 to x=5");
    assert!(!r.is_solid(8, 5), "old wall column x=8 must now be fluid");
    // Step simulation and verify zero NaN/Inf and solid cell stays strictly 0
    r.splash(Vec2::new(r.origin.x + 1.0, r.origin.y + 2.0), 0.5, 0.4);
    for _ in 0..8 {
        r.step(1.0 / 60.0);
    }
    assert!(r.max_elevation().is_finite());
    assert_eq!(r.elevation[(5 + 1) * (16 + 2) + 5 + 1], 0.0);
}
