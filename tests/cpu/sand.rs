use vela::{
    glam::{Vec2, Vec3},
    sand::{
        Chart, DynamicSand, Grid, Kind, MAX_HEIGHT, MIN_HEIGHT, Mixture, Patch, Pour, Rain, Slopes,
        StaticSand, Step, Topology,
    },
};

pub fn patch(size: [u32; 2]) -> Grid {
    Grid {
        size,
        spacing: 1.,
        origin: Vec2::ZERO,
        ..Grid::default()
    }
}

#[test]
fn signed_heights_match_the_drawn_triangles_and_range() -> Result<(), &'static str> {
    for grid in [
        patch([1, 2]),
        patch([u32::MAX, 2]),
        Grid {
            spacing: 0.,
            ..Grid::default()
        },
    ] {
        assert!(StaticSand::new(grid, |_| (0., 0)).is_none());
    }
    assert!(StaticSand::new(patch([2, 2]), |_| (f32::NAN, 0)).is_none());
    let grid = patch([2, 2]);
    let bed =
        StaticSand::new(grid, |p| (-1. + p.x + 2. * p.y + 4. * p.x * p.y, 91)).ok_or("bad bed")?;
    assert_eq!(bed.sample(Vec2::splat(-1.)), -1.);
    assert_eq!(bed.sample(Vec2::splat(0.25)), -0.25);
    assert_eq!(bed.sample(Vec2::splat(0.75)), 3.25);
    assert_eq!(bed.sample(Vec2::splat(2.)), 6.);
    assert!(!Slopes::degrees(24., 32.).valid());
    let mut mix = Mixture::default();
    mix[Kind::Clay].diameter = [0.01, 0.];
    assert!(DynamicSand::new(bed, mix).is_none());
    let bed =
        StaticSand::new(grid, |_| (MIN_HEIGHT as f32 * grid.quantum(), 0)).ok_or("bad minimum")?;
    let mut f = DynamicSand::new(bed, Mixture::default()).ok_or("invalid field")?;
    assert_eq!(
        f.deposit(Vec2::ZERO, u32::MAX, 255),
        (MAX_HEIGHT - MIN_HEIGHT) as u32
    );
    assert_eq!(f.add(0, 1, 2), 0);
    assert_eq!(f.surface.cells[0], i32::MAX);
    Ok(())
}

#[test]
fn one_heap_is_sparse_conservative_and_eventually_sleeps() -> Result<(), &'static str> {
    let grid = patch([33, 29]);
    let bed = StaticSand::new(grid, |_| (-0.5, 34)).ok_or("bad bed")?;
    let mut f = DynamicSand::new(bed, Mixture::default()).ok_or("invalid field")?;
    let start = Vec2::new(16., 14.);
    let cap = f.frontier.capacity();
    assert_eq!(f.deposit(start, 0, 22), 0);
    assert!(f.frontier.is_empty());
    for _ in 0..32 {
        assert_eq!(f.deposit(start, 8192, 243), 8192);
    }
    assert_eq!(f.frontier.len(), 1);
    assert_eq!(
        f.take_dirty(),
        Patch {
            x: 16..17,
            z: 14..15
        }
    );
    assert_eq!(f.step(0, |_| {}), Step::default());
    for _ in 0..4096 {
        let stats = f.step(19, |_| {});
        assert!(stats.visited <= 19);
        if stats.visited == 0 {
            break;
        }
    }
    assert!(f.frontier.is_empty());
    assert_eq!(f.frontier.capacity(), cap);
    assert_eq!(f.units, 262144);
    let mut sum = 0;
    let changed = f.take_dirty();
    for (i, (&top, &rock)) in f.surface.cells.iter().zip(&f.bed.cells).enumerate() {
        let diff = (top >> 8) - (rock >> 8);
        assert!(diff >= 0);
        if diff > 0 {
            assert!(changed.x.contains(&(i as u32 % grid.size[0])));
            assert!(changed.z.contains(&(i as u32 / grid.size[0])));
            assert!(f.downhill(i as u32, f.slopes_for(top as u8).rest).is_none());
            sum += diff as u64;
        }
    }
    assert_eq!(sum, f.units);
    assert!(changed.len() < f.surface.cells.len());
    assert_eq!(f.step(usize::MAX, |_| {}), Step::default());
    assert!(f.take_dirty().is_empty());
    let allocation = f.surface.cells.as_ptr();
    let static_bed = f.freeze();
    assert_eq!(allocation, static_bed.cells.as_ptr());
    assert!(static_bed.sample(start) > static_bed.sample(start + Vec2::X * 4.));
    Ok(())
}

#[test]
fn runout_follows_relief_and_does_not_cross_a_barrier_or_wrap() -> Result<(), &'static str> {
    let grid = patch([16, 8]);
    let bed = StaticSand::new(grid, |p| {
        let wall = if p.x == 10. { 20. } else { 0. };
        (wall + (3. - p.y).abs() * 1.25 - p.x, 16)
    })
    .ok_or("bad bed")?;
    let mut f = DynamicSand::new(bed, Mixture::default()).ok_or("invalid field")?;
    let i = grid.index(Vec2::new(1., 3.));
    let mut hops = 0;
    assert_eq!(
        f.land(i, 256, 200, 20, |event| {
            hops += 1;
            assert_eq!(event.to, event.from + 1);
        }),
        256
    );
    assert_eq!(hops, 8);
    assert_eq!(f.step(usize::MAX, |_| {}).transfers, 0);
    assert_eq!(f.surface.cells[(i + 8) as usize] as u8, 200);
    for corner in [0, 15, 112, 127] {
        for j in f.neighbours(corner) {
            assert!(grid.position(corner).distance(grid.position(j)) < 1.42);
        }
    }
    Ok(())
}

#[test]
fn radial_geometry_pick_and_transport_agree_at_the_date_line() -> Result<(), &'static str> {
    assert!(Grid::globe(17, 0.24).len_checked().is_none());
    assert!(Grid::globe(32, 0.).len_checked().is_none());
    let grid = Grid::globe(32, 0.24);
    let perimeter = grid.spacing * grid.size[0] as f32;
    let seam = grid.position(256);
    let west = grid.position(287);
    let step = Vec2::X * grid.spacing;
    for i in [0, 15, 127, 256, 287, 479, 511] {
        let p = grid.position(i);
        let local = grid.local(grid.world(p, 0.02));
        assert!((local.y - 0.02).abs() < 1e-6);
        assert_eq!(i, grid.index(Vec2::new(local.x, local.z)));
        assert_eq!(i, grid.index(p + Vec2::X * perimeter));
    }
    let bed = StaticSand::new(grid, |p| {
        let h = if grid.index(p) == 287 {
            0.
        } else {
            grid.spacing * 2.
        };
        (h, 0)
    })
    .ok_or("bad globe")?;
    for halfway in [seam - step * 0.5, west + step * 0.5] {
        assert!((bed.sample(halfway) - grid.spacing).abs() < 1e-6);
    }
    let mut field = DynamicSand::new(bed, Mixture::default()).ok_or("bad field")?;
    assert_eq!(field.neighbours(0)[0], 31);
    assert_eq!(field.neighbours(511)[1], 480);
    assert!(field.neighbours(0).into_iter().all(|i| i < 64));
    let mut visited = 0;
    assert_eq!(
        field.land(256, 640, Kind::Fine.grain(240), 8, |s| {
            visited += 1;
            assert_eq!((s.from, s.to), (256, 287));
        }),
        640
    );
    assert_eq!(visited, 1);
    assert_eq!(field.surface.cells[287] >> 8, 640);
    assert_eq!(field.units, 640);
    assert!(field.frontier.is_empty());
    Ok(())
}

#[test]
fn fine_survey_uses_a_local_datum_and_crosses_the_seam_but_has_closed_banks()
-> Result<(), &'static str> {
    let grid = Grid {
        size: [17, 9],
        origin: Vec2::new(504., -4.),
        spacing: 1.,
        topology: Topology::Sector {
            meridians: 1024,
            datum: 12000.,
            chart: Chart::Geographic,
        },
    };
    let bed = StaticSand::new(grid, |p| (grid.datum() + p.x - 512., 77)).ok_or("sector")?;
    let local = grid.local(grid.world(Vec2::new(516., 0.), 12004.));
    assert!((local.x - 516.).abs() < 0.001 && (local.y - 12004.).abs() < 0.01);
    assert_eq!(bed.sample(Vec2::new(-508., 0.)), 12004.);
    let sand = DynamicSand::new(bed, Mixture::default()).ok_or("sector flow")?;
    assert_eq!(sand.neighbours(0)[0], 0);
    assert_eq!(sand.neighbours(16)[1], 16);
    Ok(())
}

#[test]
fn polar_chart_has_two_full_width_axes_at_both_geographic_poles() {
    let root = Grid::globe(1024, 1.);
    for sign in [-1., 1.] {
        let pole = Vec2::Y * sign * std::f32::consts::FRAC_PI_2;
        let p = root.reproject(pole, Chart::Polar);
        let grid = Grid {
            size: [13; 2],
            origin: p - 6. * root.spacing,
            spacing: root.spacing,
            topology: Topology::Sector {
                meridians: 1024,
                datum: 0.,
                chart: Chart::Polar,
            },
        };
        let here = root.world(pole, 0.);
        assert!(here.distance(grid.world(p, 0.)) < 1e-6);
        assert!(grid.local(here).distance(Vec3::new(p.x, 0., p.y)) < 1e-6);
        for dir in [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y] {
            let q = p + dir * grid.spacing;
            let adjacent = grid.world(q, 0.);
            assert!((adjacent.distance(here) / grid.spacing - 1.).abs() < 0.0001);
            let projected = grid.reproject(q, Chart::Geographic);
            assert!(root.world(projected, 0.).distance(adjacent) < 1e-6);
        }
    }
}

#[test]
fn weakening_a_settled_material_wakes_only_its_mobile_columns() -> Result<(), &'static str> {
    let grid = Grid {
        size: [12, 12],
        spacing: 0.002,
        ..Grid::default()
    };
    let mix = Mixture::default();
    let bed = StaticSand::new(grid, |_| (0., Kind::Clay.grain(64))).ok_or("bad bed")?;
    let mut field = DynamicSand::new(bed, mix).ok_or("bad field")?;
    let k = Kind::Clay;
    let pigment = k.grain(200);
    let height = field.slopes_for(pigment).rest[0] as u32;
    assert_eq!(field.add(42, height, pigment), height);
    assert_eq!(field.add(99, 240, Kind::Sand.grain(100)), 240);
    assert_eq!(field.step(10, |_| {}).transfers, 0);
    assert!(field.frontier.is_empty());
    let mut soft = mix[k];
    soft.diameter = [0.; 2];
    assert!(!field.set_material(k, soft));
    assert_eq!(field.slopes_for(pigment).rest[0] as u32, height);
    assert!(field.set_material(k, mix[Kind::Fine]));
    assert_eq!(field.frontier.len(), 1);
    assert_eq!(field.frontier.front(), Some(&42));
    assert_eq!(field.step(1, |_| {}).transfers, 1);
    for _ in 0..32 {
        field.step(64, |_| {});
    }
    assert!(field.frontier.is_empty());
    assert_eq!(field.units, u64::from(height + 240));
    assert_eq!(
        field
            .surface
            .cells
            .iter()
            .map(|c| (c >> 8) as u64)
            .sum::<u64>(),
        field.units
    );
    assert_eq!(Kind::of(field.surface.cells[99] as u8), Kind::Sand);
    Ok(())
}

#[test]
fn ballistic_pool_backpressure_and_mass_are_exact() -> Result<(), &'static str> {
    let grid = Grid {
        size: [32; 2],
        ..Default::default()
    };
    let bed = StaticSand::new(grid, |_| (0., 0)).ok_or("bad bed")?;
    let mut field = DynamicSand::new(bed, Mixture::default()).ok_or("invalid field")?;
    let mut rain = Rain::with_capacity(4);
    let mut pour = Pour {
        nozzle: Vec3::new(0.1, 0.25, 0.1),
        rate: grid.unit_volume() * 1000.,
        ..Default::default()
    };
    let issued = rain.emit(grid, &mut pour, 0.125);
    assert_eq!(rain.parcels.len(), 4);
    assert_eq!(rain.advance(&mut field, 0.125, |_| {}), 0);
    assert_eq!(rain.emit(grid, &mut pour, 0.125), 0);
    assert_eq!(field.units, 0);
    for _ in 0..2 {
        assert_eq!(rain.advance(&mut field, 0.125, |_| {}), 0);
    }
    assert_eq!(field.units, issued);
    assert!(rain.parcels.is_empty());
    let next = rain.emit(grid, &mut pour, 0.125);
    assert!((375. - (issued + next) as f64 - pour.pending).abs() < 1e-6);
    assert_eq!(rain.parcels.capacity(), 4);
    Ok(())
}

#[test]
fn same_volume_spreads_further_in_fine_sand_than_in_cohesive_soil() -> Result<(), &'static str> {
    let grid = Grid {
        size: [85; 2],
        origin: Vec2::splat(-0.084),
        spacing: 0.002,
        ..Grid::default()
    };
    let center = grid.index(Vec2::ZERO);
    let mix = Mixture::default();
    let mut heights = [0.; 3];
    for (h, kind) in heights.iter_mut().zip([Kind::Fine, Kind::Sand, Kind::Clay]) {
        let bed = StaticSand::new(grid, |_| (0., Kind::Basalt.grain(128))).ok_or("invalid bed")?;
        let mut f = DynamicSand::new(bed, mix).ok_or("invalid field")?;
        let material = kind.grain(211);
        assert_eq!(Kind::of(material), kind);
        for _ in 0..1024 {
            assert_eq!(f.land(center, 4096, material, 64, |_| {}), 4096);
        }
        let mut sum = 0;
        for (i, &cell) in f.surface.cells.iter().enumerate() {
            if cell >> 8 > 0 {
                assert_eq!(cell as u8, material);
                assert!(f.downhill(i as u32, f.slopes_for(material).rest).is_none());
                sum += (cell >> 8) as u64;
            }
        }
        assert_eq!(sum, 1024 * 4096);
        assert_eq!(f.units, sum);
        assert!(f.frontier.is_empty());
        *h = f.surface.height(center);
    }
    assert!(
        heights[0] < heights[1] && heights[1] < heights[2],
        "{heights:?}"
    );
    let mut soil = mix[Kind::Loam];
    let loose = Slopes::for_material(soil, grid.spacing);
    soil.diameter = [0.004, 0.005];
    let clumpy = Slopes::for_material(soil, grid.spacing);
    assert!(clumpy.rest[0] > loose.rest[0]);
    Ok(())
}
