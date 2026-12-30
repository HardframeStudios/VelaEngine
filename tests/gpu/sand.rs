use crate::support;
use anyhow::{Context, Result};
use vela::{
    gpu::{
        self,
        sand::{ReliefLod, SandFrame, SandPass, SectorSkirt},
        wgpu as w,
    },
    prelude::*,
    sand::{Chart, Grid, Kind, Patch, StaticSand, Topology},
};

#[test]
fn geomorph_stops_at_irregular_rows_and_never_straddles_the_seam() {
    assert_eq!(ReliefLod::select(512, 0.5, 0.), ReliefLod::default());
    assert_eq!(ReliefLod::select(501, 0.1, 2.), ReliefLod::default());
    assert_eq!(ReliefLod::select(512, 0., 2.), ReliefLod::default());
    assert_eq!(
        ReliefLod::select(1 << 31, f32::MIN_POSITIVE, 2.).stride,
        1 << 29
    );
    assert_eq!(ReliefLod::select(500, 0.1, 2.).stride, 4);
    assert_eq!(ReliefLod::select(512, 0.5, 2.).stride, 4);
    let mid = ReliefLod::select(512, 1., 1.8);
    assert_eq!(mid.stride, 1);
    assert!((mid.morph - 0.5).abs() < 1e-5);
}

#[test]
fn cached_sand_and_a_one_column_edit_match_full_relighting_without_culling() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let viewport = [128, 128];
    let [width, height] = viewport;
    let target = support::target(&device, format, viewport);
    let color = target.create_view(&Default::default());
    let depth = gpu::depth_texture(&device, width, height);
    let grid = Grid::globe(128, 1.);
    let mut renderer = SandPass::new(&device, format, grid, 0).context("sand pass")?;
    assert!(renderer.grains.is_none());
    renderer.style.shadow_radius = 7;
    // Compare the actual baked lighting, without subpixel mineral noise.
    renderer.style.mip_bias = 8.;
    let spacing = std::f32::consts::TAU / 1024.;
    let sector = |chart| Grid {
        size: [128, 64],
        origin: Vec2::new(-64., -32.) * spacing,
        spacing,
        topology: Topology::Sector {
            meridians: 1024,
            datum: 0.2,
            chart,
        },
    };
    for (grid, x, eye) in [
        (grid, 64, 3.25),
        (grid, 0, -3.25),
        (sector(Chart::Geographic), 64, 1.34),
        (sector(Chart::Polar), 64, 1.34),
    ] {
        renderer.grid = grid;
        if matches!(grid.topology, Topology::Sector { .. }) {
            let skirt = SectorSkirt {
                center: Vec2::ZERO,
                inner: 0.06,
                outer: 0.14,
                depth: 0.05,
                sink: 0.02,
            };
            assert_eq!(skirt.displacement(Vec2::ZERO), skirt.sink);
            assert_eq!(skirt.displacement(Vec2::X), skirt.sink + skirt.depth);
            renderer.style.skirt = skirt;
        }
        let mut scene = Scene::new();
        let pos = if grid.chart() == Chart::Polar {
            Vec3::X
        } else {
            Vec3::Z
        } * eye;
        let cam = scene
            .add("camera")
            .at(pos.x, pos.y, pos.z)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(42., 0.01, 12.))
            .id();
        let mut view = RenderList::new();
        view.capture(&mut scene, cam, width, height)?;
        let draw = |pass: &mut SandPass, field: &StaticSand, dirty| -> Result<Vec<u8>> {
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.prepare(
                &queue,
                &mut encoder,
                field,
                SandFrame {
                    view: &view,
                    viewport,
                    dirty,
                    packets: &[],
                    flying: 0,
                },
            )
            .context("prepare")?;
            pass.draw(&mut gpu::begin_pass_fast(
                &mut encoder,
                &color,
                &depth,
                Vec3::ZERO,
                None,
            ));
            queue.submit([encoder.finish()]);
            support::read_pixels(&device, &queue, &target)
        };
        let mut field =
            StaticSand::new(grid, |_| (grid.datum(), Kind::Sand.grain(150))).context("field")?;
        renderer.style.sun = Vec3::new(-1., 0.3, eye.signum() * 0.25);
        renderer.cached_light = None;
        let clean = draw(&mut renderer, &field, Patch::default())?;
        assert_eq!(renderer.work.surface_bytes, field.cells.len() * 4);
        let full = if grid.topology != Topology::Globe {
            2 * grid.size[0] * (grid.size[1] - 1)
        } else {
            2 * (grid.size[0] + 1) * (grid.size[1] + 1)
        };
        assert!((1..full).contains(&renderer.work.surface_vertices));
        assert!(draw(&mut renderer, &field, Patch::default())? == clean);
        assert_eq!(renderer.work.surface_bytes + renderer.work.bake_cells, 0);
        if grid.topology == Topology::Globe {
            // Compare the final collapsed mesh and the first actual coarse
            // mesh at one pose, looking at both sides of the longitude seam.
            let pitch = view.projection_matrix().y_axis.y * 0.5 * height as f32 * grid.spacing
                / (eye.abs() - 1.);
            let original = renderer.style.cell_pixels;
            renderer.style.cell_pixels = pitch * 1.99999;
            let collapsed = draw(&mut renderer, &field, Patch::default())?;
            assert_eq!(renderer.globe.as_ref().context("globe")?.lod.stride, 1);
            let previous = renderer.work.surface_vertices;
            renderer.style.cell_pixels = pitch * 2.00001;
            let coarse = draw(&mut renderer, &field, Patch::default())?;
            assert_eq!(renderer.globe.as_ref().context("globe")?.lod.stride, 2);
            assert!(renderer.work.surface_vertices < previous / 2);
            assert!(coarse == collapsed);
            assert_eq!(renderer.work.surface_bytes + renderer.work.bake_cells, 0);
            renderer.style.cell_pixels = original;
        }
        field.cells[(32 * grid.size[0] + x) as usize] =
            (1800 << 8) | i32::from(Kind::Clay.grain(170));
        let edited = draw(
            &mut renderer,
            &field,
            Patch {
                x: x..x + 1,
                z: 32..33,
            },
        )?;
        assert!(edited != clean);
        assert_eq!(renderer.work.surface_bytes, 4);
        assert!((1..field.cells.len()).contains(&renderer.work.bake_cells));
        let culling = renderer.globe.take();
        let uncropped = draw(&mut renderer, &field, Patch::default())?;
        let differences = |other: &[u8]| other.iter().zip(&edited).filter(|(a, b)| a != b).count();
        assert_eq!(differences(&uncropped), 0, "culling: {grid:?}");
        renderer.cached_light = None;
        let rebuilt = draw(&mut renderer, &field, Patch::default())?;
        assert_eq!(differences(&rebuilt), 0, "relighting: {grid:?}");
        renderer.globe = culling;
        renderer.style.sun = Vec3::Y;
        assert!(draw(&mut renderer, &field, Patch::default())? != edited);
        assert_eq!(renderer.work.surface_bytes, 0);
        assert_eq!(renderer.work.bake_cells, field.cells.len());
        if grid.topology != Topology::Globe {
            renderer.style.ripple_pitch = 0.025;
            renderer.style.mip_bias = 0.;
            let resolved = draw(&mut renderer, &field, Patch::default())?;
            renderer.style.mip_bias = 8.;
            let filtered = draw(&mut renderer, &field, Patch::default())?;
            assert!(filtered != resolved);
            renderer.style.mip_bias += 1.;
            assert!(draw(&mut renderer, &field, Patch::default())? == filtered);
            assert_eq!(renderer.work.surface_bytes + renderer.work.bake_cells, 0);
        }
    }
    Ok(())
}

#[cfg(all(feature = "preview", feature = "glsl", feature = "devtools"))]
pub mod survey {
    use super::*;
    use crate::arakis::{
        Lab, Setup,
        experiment::{Detail, Experiment, Layer, Samples, Specimen},
        instruments::{Action, Layout},
        orbit::{Motion, Orbit},
    };
    use vela::{
        glam::Vec3Swizzles,
        preview::{Options, Preview},
    };

    #[test]
    fn approach_refines_the_probe_and_zoom_changes_actual_volume_not_just_sprites() -> Result<()> {
        let detail = Detail {
            meridians: 192,
            window_cells: 80,
            ..Detail::default()
        };
        let planet = detail.planet;
        let [near, far] = planet.range.map(|d| d * planet.radius);
        let copies = detail.spray.copies;
        let pixels = 450. / (0.5 * crate::arakis::orbit::FOV_DEGREES.to_radians()).tan();
        assert_eq!(planet.spray_samples(near, pixels, copies), copies);
        assert!((1..copies).contains(&planet.spray_samples(far, pixels, copies)));
        let mut sim = Experiment::new(Specimen::Planet, detail, Some(0.), Samples::default(), far)?;
        let mut orbit = Orbit::new(Setup::default());
        orbit.descend();
        let size = [1600, 900];
        let mut previous = orbit.distance;
        for _ in 0..48 {
            orbit.survey(planet.approach_seconds / 48., &sim);
            assert!(orbit.distance < previous);
            previous = orbit.distance;
            sim.range = orbit.distance;
            sim.advance();
            let eye = sim.surface().grid.local(
                orbit
                    .pose(size, &sim, planet.approach_seconds / 48.)
                    .position,
            );
            assert!(eye.y > sim.height(eye.xz()));
        }
        assert!((orbit.distance - near).abs() < 0.1 && matches!(orbit.motion, Motion::Track));
        orbit.cursor = Some(Vec2::new(800., 560.));
        assert!(orbit.pick(&sim, size).is_some());
        orbit.zoom(-100., &sim, size);
        assert_eq!(orbit.distance, far);
        orbit.zoom(100., &sim, size);
        assert_eq!(orbit.distance, near);
        assert!(matches!(orbit.motion, Motion::Probe));
        let mut volumes = [0.; 3];
        for (v, distance) in volumes.iter_mut().zip([near, far, near]) {
            sim.range = distance;
            let start = sim.volume();
            sim.manual = Some(Vec2::new(std::f32::consts::PI * planet.radius, 0.));
            for _ in 0..30 {
                sim.advance();
            }
            let Layer::Live(f) = &sim.layer else {
                anyhow::bail!("not dynamic")
            };
            assert_eq!(
                f.parents.len(),
                if distance == near {
                    detail.levels as usize
                } else {
                    0
                }
            );
            let air: u64 = f.rain.parcels.iter().map(|p| u64::from(p.units)).sum();
            assert_eq!(f.deposited(detail) + f.multiplier(detail) * air, f.issued);
            sim.manual = None;
            for _ in 0..40 {
                sim.advance();
            }
            *v = sim.volume() - start;
            let expected = sim.rate() * 0.5;
            assert!((*v / expected - 1.).abs() < 0.01, "{v} vs {expected}");
        }
        assert!(volumes[1] > volumes[0] && volumes[1] > volumes[2]);
        Ok(())
    }

    #[test]
    fn changing_the_polar_chart_preserves_the_impact_site_and_mass() -> Result<()> {
        let detail = Detail {
            meridians: 256,
            window_cells: 80,
            ..Detail::default()
        };
        let r = detail.planet.radius;
        let near = detail.planet.range[0] * r;
        let mut sim =
            Experiment::new(Specimen::Planet, detail, Some(0.), Samples::default(), near)?;
        let root = sim.surface().grid;
        for degrees in [89.95_f32, -89.95, 48., 10.] {
            let site = Vec2::new(-1., degrees.to_radians()) * r;
            sim.manual = Some(site);
            for _ in 0..25 {
                sim.advance();
            }
            let Layer::Live(f) = &mut sim.layer else {
                anyhow::bail!("not dynamic")
            };
            let grid = f.sand.surface.grid;
            let chart = if degrees == 10. {
                Chart::Geographic
            } else {
                Chart::Polar
            };
            assert_eq!(grid.chart(), chart);
            assert!(f.sand.units > 0);
            let p = f.feeders[0].nozzle.xz();
            assert!(grid.world(p, 0.).distance(root.world(site, 0.)) < grid.spacing);
            let air: u64 = f.rain.parcels.iter().map(|p| u64::from(p.units)).sum();
            assert_eq!(f.deposited(detail) + air * f.multiplier(detail), f.issued);
            assert_eq!(f.rejected, 0);
            assert!((f.sand.surface.sample(p) - sim.height(site)).abs() < grid.quantum());
        }
        Ok(())
    }

    #[test]
    fn scrolling_across_the_date_line_keeps_the_pile_and_flight_in_place() -> Result<()> {
        let detail = Detail {
            meridians: 256,
            window_cells: 80,
            ..Detail::default()
        };
        let r = detail.planet.radius;
        let near = detail.planet.range[0] * r;
        let mut sim =
            Experiment::new(Specimen::Planet, detail, Some(1.), Samples::default(), near)?;
        let seam = std::f32::consts::PI * r;
        sim.viewer = Vec2::new(seam, 0.);
        sim.probe = true;
        for _ in 0..26 {
            sim.advance();
        }
        assert_eq!(sim.path_seconds, 0.);
        let Layer::Live(f) = &mut sim.layer else {
            anyhow::bail!("not dynamic")
        };
        let old = f.sand.surface.grid;
        assert_eq!(f.parents.len(), detail.levels as usize);
        assert!(f.sand.units > 0 && !f.rain.parcels.is_empty());
        let sample = old.index(sim.viewer);
        let tag = Kind::Clay.grain(123);
        let added = f.sand.add(sample, 32, tag) + f.sand.add(0, 1031, tag);
        f.issued += u64::from(added);
        let peak = f.sand.surface.cells[sample as usize];
        let air = f.rain.parcels.clone();
        let mass = f.deposited(detail);
        for offset in [Vec2::new(12., 10.), Vec2::new(-8., -11.), Vec2::ZERO] {
            let focus = Vec2::new(-seam, 0.) + offset * old.spacing;
            f.focus(detail, sim.samples, focus, near);
            let grid = f.sand.surface.grid;
            let i = grid.index(sim.viewer);
            assert!(f.sand.scheduled[i as usize] && f.sand.frontier.contains(&i));
            assert_eq!(f.sand.surface.cells[i as usize], peak);
            assert_eq!(f.sand.surface.grid, f.sand.bed.grid);
            assert_eq!(f.deposited(detail), mass);
            let sum = f
                .sand
                .surface
                .cells
                .iter()
                .zip(&f.sand.bed.cells)
                .map(|(&top, &base)| ((top >> 8) - (base >> 8)) as u64)
                .sum::<u64>();
            assert_eq!(sum, f.sand.units);
            assert_eq!(f.rain.parcels.len(), air.len());
            for (a, b) in air.iter().zip(&f.rain.parcels) {
                assert_eq!((a.position, a.units, a.id), (b.position, b.units, b.id));
            }
        }
        assert!(f.parents.last().is_some_and(|parent| parent.units > 0));
        f.focus(detail, sim.samples, sim.viewer, detail.planet.radius);
        assert!(f.parents.is_empty() && f.rain.parcels.is_empty());
        assert_eq!(f.deposited(detail), f.issued);
        assert_eq!(f.rejected, 0);
        Ok(())
    }

    #[test]
    fn hud_selects_the_primary_feed_and_sizes_without_resetting_the_other_samples() -> Result<()> {
        let Some(lease) = support::lease() else {
            return Ok(());
        };
        let setup = Setup {
            scene: Specimen::Compare,
            stop: Some(0.),
            ..Setup::default()
        };
        let mut lab = Lab::new(
            &lease.adapter,
            w::TextureFormat::Rgba8UnormSrgb,
            [1600, 900],
            setup,
            Options {
                headless: true,
                ..Options::default()
            },
        )?;
        for size in [[1600, 900], [2560, 1440], [1024, 600]] {
            lab.size = size;
            let layout = Layout::new(size);
            for action in Kind::ALL.map(Action::Feed).into_iter().chain([
                Action::Finer,
                Action::Coarser,
                Action::Natural,
            ]) {
                let [x, y, w, h] = layout.rect(action).context("hidden control")?;
                lab.orbit.cursor = Some(Vec2::new(x + w * 0.5, y + h * 0.5));
                assert_eq!(lab.hover(), Some(action));
                let before = lab.renderer.style.mixture[Kind::Basalt].mean_diameter();
                lab.command(action)?;
                let sim = lab.simulation()?;
                let Layer::Live(f) = &sim.layer else {
                    anyhow::bail!("not dynamic")
                };
                let after = lab.renderer.style.mixture[Kind::Basalt].mean_diameter();
                match action {
                    Action::Feed(k) => assert_eq!(
                        f.feeders.map(|p| Kind::of(p.pigment)),
                        [k, Kind::Sand, Kind::Clay]
                    ),
                    Action::Finer => assert!(after < before),
                    Action::Coarser => assert!(after > before),
                    Action::Natural => assert_eq!(lab.renderer.style.mixture, Default::default()),
                    _ => anyhow::bail!("unexpected control"),
                }
            }
        }
        lab.command(Action::Scene(Specimen::Static))?;
        lab.command(Action::Feed(Kind::Silt))?;
        let sim = lab.simulation()?;
        assert!(matches!(sim.layer, Layer::Fixed(_)) && lab.renderer.grains.is_none());
        assert!(
            sim.surface()
                .cells
                .iter()
                .all(|&c| Kind::of(c as u8) == Kind::Silt)
        );
        Ok(())
    }
}
