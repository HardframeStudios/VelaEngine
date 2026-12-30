//! Several environments in one scene: every object reflects the one it names.
#![cfg(all(
    feature = "ibl",
    feature = "baked-light",
    feature = "clustered-lights",
    feature = "hdr-transparency",
    feature = "ssr",
    feature = "texture-rgba8",
    feature = "texture-rgba16f",
    feature = "virtual-geometry",
    not(target_arch = "wasm32")
))]
use crate::baked_light::{Bench, SIZE};
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{
        STAGE_SSR,
        gpu_ibl::{Environment, EnvironmentError, with_probe},
        ibl::Probe,
    },
    prelude::*,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

const SKY: [f32; 3] = [1., 2., 4.];
const ROOM: [f32; 3] = [3., 1., 0.5];
/// Rows of [`table`].
const SOLID: u32 = 0;
const PANE: u32 = 1;

fn even(color: [f32; 3]) -> Result<Probe> {
    Probe::bake(&[color], [1, 1], 8, 16).context("probe")
}

/// Half of it bright: the side of +X.
fn sided() -> Result<Probe> {
    let row: Vec<_> = (0..16).map(|x| [if x < 8 { 0. } else { 2. }; 3]).collect();
    Probe::bake(&row.repeat(8), [16, 8], 8, 64).context("probe")
}

fn install(b: &mut Bench, probes: &[&Probe]) -> Result<()> {
    let mut environment = {
        let layout = with_probe(probes[0], |data| data.layout).context("levels")?;
        Environment::new(&b.device, layout, probes.len() as u32)?
    };
    for (place, probe) in (0..).zip(probes) {
        with_probe(probe, |data| environment.write(&b.queue, place, data)).context("levels")??;
    }
    b.pipe.renderer.install_environment(environment);
    Ok(())
}

fn table(b: &mut Bench) -> Result<()> {
    let layout = TextureLayout {
        size: w::Extent3d::default(),
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let white = Texture::upload(&b.device, &b.queue, layout, &[&[255; 4]])?;
    let pane = PbrMaterial {
        alpha: AlphaMode::Glass,
        opacity: 0.,
        ..Default::default()
    };
    b.pipe
        .set_materials(MaterialTable::new(white, [PbrMaterial::default(), pane]))?;
    Ok(())
}

fn named(b: &mut Bench, panel: Object, environment: u8) -> Result<()> {
    b.scene.get_mut::<Mesh>(panel).context("panel")?.environment = environment;
    Ok(())
}

fn near(a: Vec3, b: Vec3) -> bool {
    a.abs_diff_eq(b, 0.004 * b.max_element().max(1e-3))
}

/// Two panels side by side in two environments: opaque, matte and glass, whole and drawn from
/// cluster pages, with reflections of the screen and without.
#[test]
fn every_object_reflects_its_own_environment() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    table(&mut b)?;
    let probes = [even(SKY)?, even(ROOM)?, even(SKY)?];
    let [sky, room, again] = &probes;
    let tint = Vec3::from_array(ROOM) / Vec3::from_array(SKY);
    let sheet = Geometry::surface(24, 24, |u, v| {
        Vertex::new(Vec3::new(3. * u - 1.5, 3. * v - 1.5, 0.), Vec3::Z)
    })?;
    let sheets = [("whole", sheet.clone()), ("paged", sheet.virtualized(32)?)];
    // White surfaces return all light of an even sky, however rough. A dark one tells.
    let surface = |color: f32, metalness: f32, roughness: f32| Material {
        color: Vec3::splat(color),
        metalness,
        roughness,
        ..Default::default()
    };
    let kinds = [
        ("mirror", surface(1., 1., 0.1), SOLID),
        ("matte", surface(1., 0., 1.), SOLID),
        ("polish", surface(0.05, 0., 0.1), SOLID),
        ("glass", surface(0.05, 0., 0.1), PANE),
    ];
    for (shape, sheet) in &sheets {
        for (kind, material, id) in kinds {
            install(&mut b, &[sky, room, again])?;
            let [left, right] = [-2., 2.].map(|x| b.panel(x, sheet, material));
            for panel in [left, right] {
                let mesh = b.scene.get_mut::<Mesh>(panel).context("panel")?;
                mesh.material_id = Some(id);
            }
            // The flag for contact shadows shares a number with the environment.
            let mesh = b.scene.get_mut::<Mesh>(right).context("panel")?;
            mesh.cast_contact_shadows = false;
            for mirrors in [false, true] {
                let what = format!("{shape} {kind}, reflections {mirrors}");
                b.pipe.settings.set_stage(STAGE_SSR, mirrors);
                named(&mut b, right, 0)?;
                let [own, same] = b.shot()?;
                ensure!(own.min_element() > 0.01, "{what}: black {own}");
                ensure!(near(same, own), "{what}: one environment, {same} for {own}");
                named(&mut b, right, 1)?;
                let [still, other] = b.shot()?;
                ensure!(still == own, "{what}: the left one changed, {still}");
                ensure!(near(other, own * tint), "{what}: {other} for {own}");
                // The number does not disturb the roughness it is stored with.
                named(&mut b, right, 2)?;
                let [_, copy] = b.shot()?;
                ensure!(copy == same, "{what}: a copy shows {copy}, not {same}");
                // Nothing there: the hemisphere, which is dark.
                named(&mut b, right, 9)?;
                let [still, dark] = b.shot()?;
                ensure!(
                    still == own && dark == Vec3::ZERO,
                    "{what}: {still}, {dark}"
                );
            }
            b.pipe.settings.set_stage(STAGE_SSR, false);
            named(&mut b, right, 1)?;
            let [_, before] = b.shot()?;
            // Another picture in the second place reaches its objects and no others.
            let env = &mut b.pipe.renderer.environment;
            let [first, _] = [SKY, ROOM].map(Vec3::from_array);
            with_probe(sky, |data| env.write(&b.queue, 1, data)).context("levels")??;
            let [own, after] = b.shot()?;
            ensure!(
                near(after * tint, before),
                "{shape} {kind}: {after}, {first}"
            );
            b.pipe.renderer.environment.remove(&b.queue, 1);
            let [still, dark] = b.shot()?;
            ensure!(still == own && dark == Vec3::ZERO, "{shape} {kind}: {dark}");
            b.scene.remove(left)?;
            b.scene.remove(right)?;
        }
    }
    Ok(())
}

/// Yaw and intensity belong to one environment.
#[test]
fn an_environment_turns_alone() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let probe = sided()?;
    install(&mut b, &[&probe, &probe])?;
    let quad = Geometry::plane_geometry(3., 3.)?;
    let matte = Material {
        color: Vec3::ONE,
        roughness: 1.,
        ..Default::default()
    };
    // Both look to +X, so the bright half is before them.
    let turned = Quat::from_rotation_y(std::f32::consts::FRAC_PI_3);
    let [left, right] = [-2., 2.].map(|x| b.panel(x, &quad, matte));
    for panel in [left, right] {
        b.scene.transform_mut(panel)?.rotation = turned;
    }
    named(&mut b, right, 1)?;
    let [one, two] = b.shot()?;
    ensure!(near(one, two) && one.x > 0.5, "{one}, {two}");
    let env = &b.pipe.renderer.environment;
    env.set_orientation_of(&b.queue, 1, std::f32::consts::PI, 1.);
    let [still, away] = b.shot()?;
    ensure!(still == one && away.x < 0.7 * one.x, "{still}, {away}");
    let env = &b.pipe.renderer.environment;
    env.set_orientation_of(&b.queue, 1, 0., 0.5);
    let [still, half] = b.shot()?;
    ensure!(still == one && near(half, one * 0.5), "{still}, {half}");
    Ok(())
}

#[test]
fn wrong_environments_are_refused() -> Result<()> {
    let Some(b) = Bench::new()? else {
        return Ok(());
    };
    let probe = even(SKY)?;
    let check = with_probe(&probe, |data| -> Result<()> {
        let mut env = Environment::new(&b.device, data.layout, 2)?;
        let fails = |result, error| result == Err(error);
        ensure!(fails(
            env.write(&b.queue, 2, data),
            EnvironmentError::Place(2)
        ));
        let mut short = *data;
        short.levels = &data.levels[1..];
        ensure!(fails(
            env.write(&b.queue, 0, &short),
            EnvironmentError::Level(0)
        ));
        let mut small = *data;
        small.layout.size = 4;
        let error = EnvironmentError::Layout {
            array: data.layout,
            data: small.layout,
        };
        ensure!(fails(env.write(&b.queue, 0, &small), error));
        ensure!(env.installed == 0, "a refused one is not installed");
        for places in [0, 17] {
            let made = Environment::new(&b.device, data.layout, places);
            ensure!(made.err() == Some(EnvironmentError::Count(places)));
        }
        Ok(())
    });
    check.context("levels")?
}

/// The environments of two files side by side.
#[cfg(feature = "asset")]
#[test]
fn files_bring_their_environments() -> Result<()> {
    use vela::asset::{Asset, Image, ImageHeader, Profile, Slot};
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let probes = [even(SKY)?, even(ROOM)?];
    let mut assets = Vec::with_capacity(probes.len());
    for probe in &probes {
        let texels: &[u8] = bytemuck::cast_slice(&probe.texels);
        let mut levels = Vec::with_capacity(4);
        let mut rest = texels;
        for side in [8, 4, 2, 1] {
            let (level, next) = rest.split_at(6 * side * side * 8);
            levels.push(level);
            rest = next;
        }
        let mut images = [const { None }; vela::asset::IMAGE_SLOTS];
        images[Slot::Environment as usize] = Some(Image {
            header: ImageHeader {
                slot: Slot::Environment as u32 | ((Profile::Plain as u32) << 8),
                width: 8,
                height: 8,
                layers: 6,
            },
            levels,
        });
        assets.push(Asset {
            materials: Vec::new(),
            geometries: Vec::new(),
            nodes: Vec::new(),
            #[cfg(feature = "asset-volume")]
            volumes: Vec::new(),
            #[cfg(feature = "asset-scene")]
            components: Vec::new(),
            #[cfg(feature = "asset-light")]
            light: Default::default(),
            images,
            diffuse: Some(probe.diffuse),
        });
    }
    let mut all = Vec::with_capacity(assets.len());
    for asset in &assets {
        all.push(asset.environment()?.context("no environment")?);
    }
    b.pipe.renderer.set_environments(&b.queue, &all)?;
    let quad = Geometry::plane_geometry(3., 3.)?;
    let white = Material {
        color: Vec3::ONE,
        roughness: 1.,
        ..Default::default()
    };
    b.panel(-2., &quad, white);
    let right = b.panel(2., &quad, white);
    named(&mut b, right, 1)?;
    let [sky, room] = b.shot()?;
    let [want_sky, want_room] = [SKY, ROOM].map(Vec3::from_array);
    ensure!(sky.abs_diff_eq(want_sky, 0.05), "{sky}");
    ensure!(room.abs_diff_eq(want_room, 0.05), "{room}");
    // One file for the whole scene, as before.
    ensure!(assets[1].upload_environment(&mut b.pipe.renderer, &b.queue)?);
    let [left, right] = b.shot()?;
    ensure!(left == room && right == Vec3::ZERO, "{left}, {right}");
    Ok(())
}

/// A white decal on a white wall takes the light of the wall, whichever way the wall looks.
#[cfg(feature = "decals")]
#[test]
fn a_decal_is_lit_like_its_wall() -> Result<()> {
    use vela::lighting::{DecalInstance, HdrDecalsConfig, HdrDecalsPass};
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    // A bright cap around +Y and a bright patch around +X.
    let sky: Vec<_> = (0..64 * 32)
        .map(|i| match (i % 64, i / 64) {
            (_, 0..8) => [3.; 3],
            (44..52, 12..20) => [6.; 3],
            _ => [0.05; 3],
        })
        .collect();
    let probe = Probe::bake(&sky, [64, 32], 16, 32).context("probe")?;
    ensure!(b.pipe.renderer.set_environment(&b.queue, Some(&probe)));
    let matte = Material {
        color: Vec3::ONE,
        roughness: 1.,
        ..Default::default()
    };
    let cube = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, matte);
    b.scene.add("cube").with(cube);
    let quarter = std::f32::consts::FRAC_PI_2;
    let faces = [
        (Vec3::Y, Vec3::X, Quat::from_rotation_x(-quarter)),
        (Vec3::X, Vec3::Y, Quat::from_rotation_y(quarter)),
        (Vec3::Z, Vec3::X, Quat::IDENTITY),
    ];
    let mut decals = HdrDecalsPass::new(&b.device, &b.pipe.renderer.lit_bgl, 4);
    let instances = faces.map(|(n, t, _)| {
        DecalInstance::from_surface(n, n, t, Vec3::new(0.8, 0.8, 0.5), [1.; 4])
            .with_material(1., 0., 0.25, 0.15)
    });
    decals.prepare(&b.device, &b.queue, &instances, HdrDecalsConfig::default());
    for (n, _, turn) in faces {
        let camera = b
            .scene
            .add("camera")
            .at(5. * n.x, 5. * n.y, 5. * n.z)
            .rotate(turn)
            .with(Camera::orthographic(2., 0.1, 20.))
            .id();
        b.pipe.capture_extent(&mut b.scene, camera, SIZE)?;
        b.pipe.render_captured_hdr_with_effects(
            &b.queue,
            &mut b.scene,
            camera,
            SIZE,
            (
                |_, _| Ok(()),
                |pass, _, encoder| pass.draw_decals_hdr(&mut decals, encoder, 3),
            ),
            |_| {},
        )?;
        // The wall fills the middle square of the picture, the decal the centre of the wall.
        let [wall, decal] = [b.at([18, 2])?, b.at([32, 16])?];
        ensure!(wall.x > 0.05, "{n}: dark, {wall}");
        ensure!(
            (decal.x / wall.x - 1.).abs() < 0.06,
            "{n}: {decal} on {wall}"
        );
        b.scene.remove(camera)?;
    }
    Ok(())
}

/// Crawlers and liquid are brightest with the light in front of them.
///
/// The camera and the object stay, the light moves. Turning all three together hides swapped
/// axes, which turn as well.
#[cfg(all(feature = "gpu-crawlers", feature = "hdr-liquid"))]
#[test]
fn crawlers_and_liquid_are_lit_from_the_right_side() -> Result<()> {
    use vela::{
        fluid::Liquid,
        glam::Vec3A,
        gpu::liquid::LiquidPass,
        lighting::{CrawlerHdrConfig, CrawlerHdrPass, HdrLiquidConfig, HdrLiquidResolve},
        physics::crawlers::{POINTS, SpinePackParams, pack_chain_spines},
    };
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    // A bright disc around one direction of a black sky.
    let light = |from: Vec3| {
        let sky: Vec<_> = (0..64 * 32)
            .map(|i| {
                let turn = ((i % 64) as f32 + 0.5) / 64. * std::f32::consts::TAU;
                let (up, y) = (((i / 64) as f32 + 0.5) / 32. * std::f32::consts::PI).sin_cos();
                let ray = Vec3::new(-turn.sin() * up, y, turn.cos() * up);
                [if ray.dot(from) > 0.8 { 8. } else { 0. }; 3]
            })
            .collect();
        Probe::bake(&sky, [64, 32], 16, 32).context("probe")
    };
    let camera = b
        .scene
        .add("camera")
        .at(0., 0., 2.)
        .with(Camera::perspective(55., 0.1, 40.))
        .id();

    let line: Vec<_> = (0..POINTS)
        .map(|i| Vec3A::new(-0.9 + i as f32 * 0.14, 0., 0.))
        .collect();
    let mut spines = vec![[[0.; 4]; 3]; POINTS];
    let params = SpinePackParams {
        alpha: 1.,
        tint: 0.5,
        frequency: 6.,
        fallback_axis: Vec3A::Z,
    };
    pack_chain_spines(&line, &line, params, &mut None, &mut spines);
    let mut crawlers = CrawlerHdrPass::new(&b.device, &b.pipe.renderer.lit_bgl, POINTS);
    let skin = CrawlerHdrConfig {
        link: 0.14,
        radius: 0.25,
        roughness: 0.95,
        annuli_strength: 0.,
        ..Default::default()
    };
    crawlers.prepare(&b.device, &b.queue, &spines, skin);

    let mut drop = Liquid::new(16, 0.35).context("liquid")?;
    drop.ball(Vec3::ZERO, 0.25, Vec3::ZERO, 0);
    drop.refresh_neighbors();
    let extent = w::Extent3d {
        width: SIZE[0],
        height: SIZE[1],
        depth_or_array_layers: 1,
    };
    let mut liquid = LiquidPass::new(&b.device, w::TextureFormat::Rgba16Float, extent, 32)
        .context("liquid pass")?;
    let mut resolve = HdrLiquidResolve::new(&b.device, &b.pipe.renderer.lit_bgl);
    // Only the light inside of it: no mirror on top.
    let milk = HdrLiquidConfig {
        scatter: [0.8; 3],
        roughness: 1.,
        env_reflect_scale: 0.,
        ..Default::default()
    };

    for kind in ["crawler", "liquid"] {
        let mut seen = [0.; 3];
        for (from, seen) in [Vec3::Z, Vec3::X, Vec3::Y].into_iter().zip(&mut seen) {
            let probe = light(from)?;
            ensure!(b.pipe.renderer.set_environment(&b.queue, Some(&probe)));
            b.pipe.capture_extent(&mut b.scene, camera, SIZE)?;
            ensure!(liquid.upload(&b.queue, &b.pipe.list, &drop));
            let queue = &b.queue;
            b.pipe.render_captured_hdr_with_effects(
                queue,
                &mut b.scene,
                camera,
                SIZE,
                (
                    |_, _| Ok(()),
                    |pass, list, encoder| {
                        if kind == "crawler" {
                            pass.draw_crawlers_hdr(&crawlers, encoder, 1);
                        } else {
                            pass.draw_liquid_hdr(
                                &mut liquid,
                                &mut resolve,
                                queue,
                                encoder,
                                list,
                                milk,
                            );
                        }
                    },
                ),
                |_| {},
            )?;
            *seen = b.at([SIZE[0] / 2, SIZE[1] / 2])?.x;
        }
        let [front, right, above] = seen;
        ensure!(front > 0.02, "{kind}: dark, {seen:?}");
        ensure!(front > 2. * right.max(above), "{kind}: {seen:?}");
    }
    Ok(())
}
