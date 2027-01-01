//! Baked light on cluster hierarchies and on transparent surfaces beside them.
#![cfg(all(
    feature = "baked-light",
    feature = "clustered-lights",
    feature = "hdr-transparency",
    feature = "ssr",
    feature = "texture-rgba16f",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
use crate::{baked_light::*, support};
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, LazyLock};
use vela::{
    asset::light::{
        AssetLight, BakedSurface, LightContent, LightEncoding, LightStream, pack_rgb9e5,
    },
    dag::DagBuildConfig,
    gpu::{RenderError, lock_scene, wgpu as w},
    lighting::{
        STAGE_HDR, STAGE_SSR,
        baked::{BakedLight, BakedLightError},
        gpu_baked::NO_LIGHT,
    },
    prelude::*,
    simd::f16_to_f32,
    streaming::StreamingPolicy,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

/// Side of the sheets in metres, and quads along it.
const METRES: f32 = 3.6;
const QUADS: u32 = 40;
const PIXELS_PER_METRE: f32 = 8.;
const MAP: u32 = 64;
/// The bound of a cut holds at the vertices and edge middles of the source. Between them a
/// little more may show.
const SLACK: f32 = 1.1;
/// Of RGB9E5, of quantized positions and of the half floats read back.
const ROUNDING: f32 = 0.01;

/// Light at a place of the sheet, both from 0 to 1: a soft shadow edge over a slow change.
fn day(p: Vec2) -> Vec3 {
    let edge = ((p.x + 0.3 * p.y - 0.5) * 6.).clamp(0., 1.);
    Vec3::new(
        0.3 + 0.9 * edge,
        0.4 + 0.3 * (p.y * 5.).sin(),
        0.2 + 0.5 * p.x,
    )
}

fn lamp(p: Vec2) -> Vec3 {
    Vec3::new(1., 0.7, 0.2) * (1. - p.distance(Vec2::new(0.3, 0.6))).max(0.)
}

fn place(vertex: &Vertex) -> Vec2 {
    Vec2::new(vertex.position[0], vertex.position[1]) / METRES + 0.5
}

/// A wavy sheet with light UVs over all of the map, a little bent so that a careless
/// collapse slides it, and its planes of light.
fn sheet() -> Result<(Geometry, Vec<Vec<u32>>)> {
    let sheet = Geometry::surface(QUADS, QUADS, |u, v| {
        let p = Vec2::new(u, v);
        let at = (p - 0.5) * METRES;
        Vertex::new(
            at.extend(0.02 * (p.x * 7.).sin() * (p.y * 5.).cos()),
            Vec3::Z,
        )
    })?;
    let vertices = sheet.vertices();
    let mut uvs = Vec::with_capacity(vertices.len());
    uvs.extend(vertices.iter().map(|v| {
        let p = place(v);
        let bent = p + Vec2::new((p.y * 9.).sin(), (p.x * 7.).sin()) * 0.02;
        let uv = (bent.clamp(Vec2::ZERO, Vec2::ONE) * 65535.).round();
        [uv.x as u16, uv.y as u16]
    }));
    let plane = |light: fn(Vec2) -> Vec3| {
        let mut plane = Vec::with_capacity(vertices.len());
        plane.extend(
            vertices
                .iter()
                .map(|v| pack_rgb9e5(light(place(v)).to_array())),
        );
        plane
    };
    let planes = vec![plane(day), plane(lamp)];
    let sheet = sheet.with_light_uvs(uvs)?;
    Ok((sheet, planes))
}

#[derive(Clone)]
struct Sheets {
    whole: Geometry,
    paged: Geometry,
    /// Streams 1 and 2 belong to `whole`, 3 and 4 to `paged`. The second of each has the two
    /// layers swapped.
    light: Arc<AssetLight>,
}

fn sheets(quantize_vertices: bool) -> Result<Sheets> {
    static QUANTIZED: LazyLock<Result<Sheets>> = LazyLock::new(|| build_sheets(true));
    if !quantize_vertices {
        return build_sheets(false);
    }
    QUANTIZED
        .as_ref()
        .cloned()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn build_sheets(quantize_vertices: bool) -> Result<Sheets> {
    let (whole, planes) = sheet()?;
    let cfg = DagBuildConfig {
        max_triangles: 32,
        quantize_vertices,
        ..Default::default()
    };
    let slices: Vec<_> = planes.iter().map(Vec::as_slice).collect();
    let (paged, clusters) = whole.virtualized_lit(cfg, &slices)?;
    let mut light = Arc::try_unwrap(by_vertex(&[DAY, DAY], 0, &[]))
        .ok()
        .context("shared")?;
    let mut long = planes.clone();
    for (plane, clusters) in long.iter_mut().zip(&clusters) {
        plane.extend(clusters);
    }
    for planes in [planes, long] {
        let [a, b]: [Arc<[u32]>; 2] = [planes[0].clone().into(), planes[1].clone().into()];
        for planes in [[a.clone(), b.clone()], [b, a]] {
            light.streams.push(LightStream {
                geometry: 1,
                planes: planes.map(Some).into(),
            });
        }
    }
    Ok(Sheets {
        whole,
        paged,
        light: Arc::new(light),
    })
}

/// Opaque, cut out and half transparent. The others are for what keeps its reflection.
fn materials(b: &mut Bench) -> Result<()> {
    // The left half of the base map is a hole.
    let texels: Vec<u8> = (0..16)
        .flat_map(|i| [255, 255, 255, if i % 4 < 2 { 0 } else { 255 }])
        .collect();
    let base = Texture::upload(
        &b.device,
        &b.queue,
        TextureLayout {
            size: w::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            format: w::TextureFormat::Rgba8UnormSrgb,
            mip_count: 1,
        },
        &[&texels],
    )?;
    let clear = |alpha, opacity| PbrMaterial {
        alpha,
        opacity,
        ..Default::default()
    };
    let table = [
        PbrMaterial::default(),
        PbrMaterial {
            base_map: Some(0),
            alpha: AlphaMode::Mask(0.5),
            ..Default::default()
        },
        PbrMaterial {
            alpha: AlphaMode::Blend,
            opacity: 0.5,
            ..Default::default()
        },
        clear(AlphaMode::Glass, 0.),
        clear(AlphaMode::Glass, 0.5),
        clear(AlphaMode::Blend, 0.),
    ];
    b.pipe.set_materials(MaterialTable::new(base, table))?;
    Ok(())
}

const OPAQUE: u32 = 0;
const CUTOUT: u32 = 1;
const GLASS: u32 = 2;
/// Mirrors keep their reflection: `AlphaMode::Glass` of opacity 0 and 0.5.
const PANE: u32 = 3;
const TINTED: u32 = 4;
/// `AlphaMode::Blend` of opacity 0.
const GONE: u32 = 5;

fn put(b: &mut Bench, x: f32, geometry: &Geometry, material: u32) -> Object {
    let mesh = Mesh::new(geometry.clone(), matte(1.)).with_material_id(material);
    b.scene.add("sheet").at(x, 0., 0.).with(mesh).id()
}

fn picture(b: &mut Bench) -> Result<Vec<Vec3>> {
    b.draw()?;
    let bytes = support::read_pixels(&b.device, &b.queue, &b.pipe.renderer.screen.hdr_texture)?;
    let (texels, _) = bytes.as_chunks::<8>();
    Ok(texels
        .iter()
        .map(|t| {
            Vec3::from_array(std::array::from_fn(|i| {
                f16_to_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]))
            }))
        })
        .collect())
}

/// Pixels well inside the sheet at `x`, leaving out the edge of the cutout in its middle.
fn inside(x: f32) -> impl Iterator<Item = usize> {
    let [width, height] = SIZE;
    (0..height)
        .flat_map(move |j| (0..width).map(move |i| (i, j)))
        .filter_map(move |(i, j)| {
            let centre = Vec2::new(i as f32 + 0.5, j as f32 + 0.5);
            let at = (centre - Vec2::new(width as f32, height as f32) / 2.) / PIXELS_PER_METRE;
            let from = (at - Vec2::new(x, 0.)).abs();
            let within = from.max_element() < METRES / 2. - 0.15;
            (within && from.x > 0.6).then_some((j * width + i) as usize)
        })
}

/// The largest difference inside the sheet at `x`, and the brightest pixel there.
fn apart(a: &[Vec3], b: &[Vec3], x: f32) -> (f32, f32) {
    inside(x).fold((0., 0.), |(far, bright), i| {
        let far = (a[i] - b[i]).abs().max_element().max(far);
        (far, a[i].max_element().max(bright))
    })
}

fn detail(b: &mut Bench, pixels: f32) -> Result<()> {
    let camera = b.scene.get_mut::<Camera>(b.camera).context("camera")?;
    camera.lod_pixels = pixels;
    Ok(())
}

/// Clusters of the last frame, if the device draws from pages at all.
fn clusters_drawn(b: &Bench) -> Result<bool> {
    let active = b.pipe.renderer.culler.main_clusters.active_dag_tiles;
    let paged = b.pipe.supports_gpu_cull();
    ensure!(!paged || active > 0, "drawn as a whole");
    Ok(paged)
}

/// Load a map of two layers that shows [`day`] and [`lamp`]. Returns the largest step from
/// one texel to the next.
fn maps(b: &mut Bench) -> Result<(Arc<AssetLight>, f32)> {
    let light = by_map(&[DAY, DAY], MAP, &[LightEncoding::Linear; 2]);
    let mut step = 0f32;
    for (layer, shown) in [(1, day as fn(Vec2) -> Vec3), (2, lamp)] {
        let texel =
            |i: u32| shown((Vec2::new((i % MAP) as f32, (i / MAP) as f32) + 0.5) / MAP as f32);
        for i in 0..MAP * (MAP - 1) {
            let mut near = (texel(i + MAP) - texel(i)).abs();
            if i % MAP != MAP - 1 {
                near = near.max((texel(i + 1) - texel(i)).abs());
            }
            step = step.max(near.max_element());
        }
        let level = texels(MAP * MAP, texel);
        let (device, queue) = (&b.device, &b.queue);
        let layout = layout(MAP, 1);
        b.pipe
            .baked
            .load_map(device, queue, (&light, layer), layout, &[level])?;
    }
    Ok((light, step))
}

/// Opaque and cut out, by vertex and by map: pages show the light of the source mesh, as
/// near as their cut allows.
#[test]
fn a_hierarchy_shows_the_light_of_its_source() -> Result<()> {
    hierarchy_against_source(true)
}

/// Such clusters have words of another layout before their light UVs.
#[test]
fn clusters_with_full_vertices_show_it_too() -> Result<()> {
    hierarchy_against_source(false)
}

fn hierarchy_against_source(quantize_vertices: bool) -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(quantize_vertices)?;
    materials(&mut b)?;
    let texels_per_metre = MAP as f32 / METRES;
    let by_place = BakedSurface::Maps {
        rect: [0., 0., 1., 1.],
        texels_per_metre,
    };
    let (mapped, step) = maps(&mut b)?;
    let layers = [(1, 0.5), (2, 1.5)];
    let by_vertex = b.group(&sheets.light, &layers)?;
    let by_map = b.group(&mapped, &layers)?;
    // One thing at a time: nothing but baked light reaches the surface.
    let weights = 2.;
    let units = DagBuildConfig::default().light_metres_per_unit;
    let mut coarsest = 0f32;
    // Pages have texture coordinates to cut by only with this feature.
    let cutout = cfg!(feature = "textured-geometry").then_some(CUTOUT);
    for material in std::iter::once(OPAQUE).chain(cutout) {
        for map in [false, true] {
            let [group, streams] = if map { [by_map; 2] } else { [by_vertex; 2] };
            ensure!(group == streams);
            let light = |paged: bool| {
                let stream = if paged { 3 } else { 1 };
                let vertices = BakedSurface::Vertices { stream };
                BakedLight::new(group, if map { by_place } else { vertices })
            };
            let object = put(&mut b, 2., &sheets.whole, material);
            b.scene.insert(object, light(false))?;
            detail(&mut b, 1.)?;
            let source = picture(&mut b)?;
            b.scene.remove(object)?;
            let object = put(&mut b, 2., &sheets.paged, material);
            b.scene.insert(object, light(true))?;
            for pixels in [0.05, 0.4, 1.6] {
                detail(&mut b, pixels)?;
                let shown = picture(&mut b)?;
                clusters_drawn(&b)?;
                let error = pixels / PIXELS_PER_METRE;
                let bound = if map {
                    // A slide in both directions of the map.
                    2. * weights * step * error * texels_per_metre
                } else {
                    weights * error / units
                };
                let (far, bright) = apart(&source, &shown, 2.);
                let what = format!("material {material}, map {map}, {pixels} pixels");
                println!("{what}: {far} apart, at most {bound}");
                ensure!(bright > 1., "{what}: dark");
                ensure!(far <= bound * SLACK + ROUNDING, "{what}: {far} for {bound}");
                coarsest = coarsest.max(far);
                // The hole stays one.
                let hole = shown[(16 * SIZE[0] + 40) as usize];
                ensure!(
                    (hole == Vec3::ZERO) == (material == CUTOUT),
                    "{what}: {hole}"
                );
            }
            b.scene.remove(object)?;
        }
    }
    ensure!(
        coarsest > 2. * ROUNDING || !b.pipe.supports_gpu_cull(),
        "every cut was the source mesh"
    );
    Ok(())
}

/// A transparent surface comes from the source mesh, whatever else draws that mesh, and
/// takes its light without a prepass.
#[test]
fn transparent_surfaces_take_baked_light() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(true)?;
    materials(&mut b)?;
    let (mapped, _) = maps(&mut b)?;
    let layers = [(1, 1.), (2, 0.5)];
    let by_vertex = b.group(&sheets.light, &layers)?;
    let by_map = b.group(&mapped, &layers)?;
    detail(&mut b, 0.05)?;
    for (geometry, streams) in [(&sheets.whole, [1, 2]), (&sheets.paged, [3, 4])] {
        for map in [false, true] {
            let light = |stream: u32| match map {
                true => BakedLight::new(by_map, WHOLE_MAP),
                false => BakedLight::new(by_vertex, BakedSurface::Vertices { stream }),
            };
            // The light of the glass alone, seen on an opaque surface.
            let glass = put(&mut b, -2., geometry, OPAQUE);
            let solid = put(&mut b, 2., geometry, OPAQUE);
            b.scene.insert(glass, light(streams[0]))?;
            b.scene.insert(solid, light(streams[1]))?;
            let opaque = picture(&mut b)?;
            let [left, right] = [-2., 2.].map(|x| apart(&opaque, &opaque, x).1);
            ensure!(left > 0.8 && right > 0.8, "dark: {left} {right}");
            let half: Vec<_> = opaque.iter().map(|c| *c * 0.5).collect();

            // One mesh, once transparent and once opaque.
            let mesh = b.scene.get_mut::<Mesh>(glass).context("mesh")?;
            *mesh = mesh.clone().with_material_id(GLASS);
            for mirrors in [false, true] {
                b.pipe.settings.set_stage(STAGE_SSR, mirrors);
                let shown = picture(&mut b)?;
                let what = format!("streams {streams:?}, map {map}, reflections {mirrors}");
                ensure!(!b.pipe.materials.blended.is_empty(), "{what}: not blended");
                let (far, _) = apart(&half, &shown, -2.);
                ensure!(far < ROUNDING, "{what}: glass {far} off");
                let (far, _) = apart(&opaque, &shown, 2.);
                ensure!(far == 0., "{what}: the opaque one {far} off");
            }
            b.pipe.settings.set_stage(STAGE_SSR, false);
            // A weight reaches both.
            let group = if map { by_map } else { by_vertex };
            b.weigh(group, 1, 0.)?;
            b.weigh(group, 2, 0.)?;
            let shown = picture(&mut b)?;
            ensure!(
                shown.iter().all(|c| *c == Vec3::ZERO),
                "light without weight"
            );
            b.weigh(group, 1, 1.)?;
            b.weigh(group, 2, 0.5)?;
            b.scene.remove(glass)?;
            b.scene.remove(solid)?;
        }
    }
    Ok(())
}

/// The pass with baked light keeps the reflection of glass like the one without it: opacity
/// takes the baked light and leaves the mirrored sky.
#[test]
fn glass_with_baked_light_keeps_its_reflection() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(true)?;
    materials(&mut b)?;
    b.environment(Vec3::splat(4.));
    let mut light = (*sheets.light).clone();
    for layer in &mut light.layers {
        layer.contains = LightContent::LOCAL;
    }
    let group = b.group(&Arc::new(light), &[(1, 1.)])?;
    let sheet = put(&mut b, -2., &sheets.whole, PANE);
    let mesh = b.scene.get_mut::<Mesh>(sheet).context("mesh")?;
    mesh.material.roughness = 0.1;
    for mirrors in [false, true] {
        b.pipe.settings.set_stage(STAGE_SSR, mirrors);
        let mut show = |material: u32, baked: bool| -> Result<Vec<Vec3>> {
            let mesh = b.scene.get_mut::<Mesh>(sheet).context("mesh")?;
            mesh.material_id = Some(material);
            if baked {
                let surface = BakedSurface::Vertices { stream: 1 };
                b.scene.insert(sheet, BakedLight::new(group, surface))?;
            } else {
                drop(b.scene.take::<BakedLight>(sheet));
            }
            let shown = picture(&mut b)?;
            ensure!(b.pipe.baked.visible == baked, "drawn by the other pass");
            Ok(shown)
        };
        let live = show(PANE, false)?;
        let [clear, tinted, solid, gone] = [PANE, TINTED, OPAQUE, GONE].map(|m| show(m, true));
        let (clear, tinted, solid, gone) = (clear?, tinted?, solid?, gone?);
        let (far, bright) = apart(&clear, &live, -2.);
        ensure!(bright > 0.1, "no reflection: {bright}");
        ensure!(far < ROUNDING, "reflections {mirrors}: {far} off");
        let half: Vec<_> = clear
            .iter()
            .zip(&solid)
            .map(|(a, b)| (*a + *b) / 2.)
            .collect();
        let (far, bright) = apart(&half, &tinted, -2.);
        ensure!(
            bright > 0.5 && far < ROUNDING,
            "tinted: {far} off, {bright}"
        );
        let (_, left) = apart(&gone, &gone, -2.);
        ensure!(left == 0., "a trace of what is gone: {left}");
    }
    Ok(())
}

/// Glass before a lit wall lets the wall through, and one without baked light keeps the
/// live light although others in the frame have it.
#[test]
fn glass_with_live_light_stays_as_it_is() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(true)?;
    materials(&mut b)?;
    b.environment(Vec3::new(0.2, 0.6, 1.));
    put(&mut b, -2., &sheets.whole, GLASS);
    let wall = put(&mut b, 2., &sheets.paged, OPAQUE);
    let live = picture(&mut b)?;
    let group = b.group(&sheets.light, &[(1, 1.)])?;
    b.scene.insert(
        wall,
        BakedLight::new(group, BakedSurface::Vertices { stream: 3 }),
    )?;
    for mirrors in [false, true] {
        b.pipe.settings.set_stage(STAGE_SSR, mirrors);
        let shown = picture(&mut b)?;
        ensure!(b.pipe.baked.visible);
        let (far, bright) = apart(&live, &shown, -2.);
        ensure!(bright > 0.2 && far < 0.002, "{far} off, {bright} bright");
        ensure!(apart(&live, &shown, 2.).0 > 0.1, "the wall kept its light");
    }
    Ok(())
}

/// The forward pass knows no baked light. A frame without HDR says so for every kind of
/// surface, instead of drawing some of them with other light.
#[test]
fn a_frame_without_hdr_is_refused() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(true)?;
    materials(&mut b)?;
    let group = b.group(&sheets.light, &[(1, 1.)])?;
    for (geometry, stream) in [(&sheets.whole, 1), (&sheets.paged, 3)] {
        for material in [OPAQUE, CUTOUT, GLASS] {
            let object = put(&mut b, 2., geometry, material);
            let light = BakedLight::new(group, BakedSurface::Vertices { stream });
            b.scene.insert(object, light)?;
            b.pipe.settings.set_stage(STAGE_HDR, false);
            ensure!(
                matches!(
                    b.draw(),
                    Err(RenderError::BakedLight(BakedLightError::NeedsHdr))
                ),
                "material {material}, stream {stream}"
            );
            b.pipe.settings.set_stage(STAGE_HDR, true);
            let shown = picture(&mut b)?;
            ensure!(apart(&shown, &shown, 2.).1 > 0.3, "dark with HDR");
            b.scene.remove(object)?;
        }
    }
    Ok(())
}

/// What the pipeline holds is the light of the resident groups, no less and no more, and the
/// budget of the pool counts it.
fn check_pages(b: &Bench, sheets: &[&Sheets], places: usize) -> Result<u64> {
    let gpu = lock_scene(&b.pipe.scene_gpu);
    let streamer = &gpu.pool.streamer;
    let baked = &b.pipe.baked;
    let (mut bytes, mut light, mut resident) = (0, 0, 0);
    for asset in &streamer.assets {
        let sheet = sheets.iter().find(|s| s.paged.key() == asset.key);
        let paged = sheet.context("unknown pages")?.paged.key();
        let level = baked.paged.iter().find(|level| level.geometry == paged);
        let table = level.and_then(|level| level.table).context("no table")?;
        for (gid, page) in asset.groups.iter().enumerate() {
            let words = &baked.words[table + 4 * gid..][..4];
            let held = words.iter().filter(|&&word| word != NO_LIGHT).count();
            let wanted = if page.resident { places } else { 0 };
            ensure!(held == wanted, "group {gid}: {held} places for {wanted}");
            if page.resident {
                let group = &asset.dag.groups[gid];
                let values = asset.light_range(gid).len() as u64;
                let headers = 3 * u64::from(group.cluster_count);
                light += 4 * places as u64 * values;
                bytes += asset.dag.group_payload_bytes(gid) + 4 * headers;
                resident += places;
            }
        }
    }
    ensure!(streamer.resident_bytes == bytes + light);
    let used = baked.planes.held.values().filter(|held| held.uses != 0);
    ensure!(used.count() == resident, "light of groups that are gone");
    Ok(light)
}

#[test]
fn light_comes_and_goes_with_its_pages() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    if !b.pipe.supports_gpu_cull() {
        return Ok(());
    }
    // The streamer must see two distinct geometry keys, not two handles to one sheet.
    let (first, second) = (sheets(true)?, build_sheets(true)?);
    // What one sheet shows here with its two planes fits beside the roots of the other, but
    // not what both show.
    let dag = first.paged.dag().context("hierarchy")?;
    let geometry: u64 = (0..dag.groups.len())
        .map(|g| dag.group_payload_bytes(g))
        .sum();
    let full = geometry + 12 * dag.clusters.len() as u64 + 8 * dag.light_vertices() as u64;
    let limit = full * 3 / 4;
    let policy = StreamingPolicy::Budgeted {
        upload_bytes_per_frame: full / 6,
        max_resident_bytes: limit,
    };
    lock_scene(&b.pipe.scene_gpu).pool.policy = policy;
    detail(&mut b, 0.05)?;
    let mut sources = Vec::with_capacity(2);
    for (sheet, x) in [(&first, 0.), (&second, 100.)] {
        let group = b.group(&sheet.light, &[(1, 1.), (2, 1.)])?;
        let object = put(&mut b, x, &sheet.whole, OPAQUE);
        b.scene.insert(
            object,
            BakedLight::new(group, BakedSurface::Vertices { stream: 1 }),
        )?;
        b.scene.transform_mut(b.camera)?.position.x = x;
        sources.push(picture(&mut b)?);
        b.scene.remove(object)?;
        let object = put(&mut b, x, &sheet.paged, OPAQUE);
        b.scene.insert(
            object,
            BakedLight::new(group, BakedSurface::Vertices { stream: 3 }),
        )?;
    }
    let sheets = [&first, &second];
    let (mut evicted, mut most) = (0, 0);
    let rebuilds = b.pipe.baked.rebuilds;
    for (turn, x) in [0., 100., 0., 100.].into_iter().enumerate() {
        b.scene.transform_mut(b.camera)?.position.x = x;
        let mut far = f32::MAX;
        for _ in 0..64 {
            let shown = picture(&mut b)?;
            let light = check_pages(&b, &sheets, 2)?;
            most = most.max(light);
            let stats = lock_scene(&b.pipe.scene_gpu).pool.streamer.latest_stats;
            ensure!(stats.resident_bytes <= limit, "{stats:?} over {limit}");
            evicted += stats.evicted_groups_frame;
            (far, _) = apart(&sources[turn % 2], &shown, 0.);
            if far <= 2. * 0.05 / PIXELS_PER_METRE / 0.5 * SLACK + ROUNDING {
                break;
            }
        }
        ensure!(far < 0.05, "turn {turn}: {far} off");
    }
    let stats = lock_scene(&b.pipe.scene_gpu).pool.streamer.latest_stats;
    ensure!(evicted > 0, "everything fitted into {limit}: {stats:?}");
    let baked = &b.pipe.baked;
    println!(
        "{evicted} groups evicted, {} rebuilds and {} pages written, {most} of {} bytes used",
        baked.rebuilds - rebuilds,
        baked.page_writes,
        baked.planes.capacity * 4,
    );
    ensure!(baked.page_writes > 0, "every change rebuilt the records");
    // Room for the light at its peak, for a spare layer, and for what growing by half adds.
    ensure!(baked.planes.capacity * 4 <= (most + most / 2) * 3 / 2);
    Ok(())
}

/// Baked light can come to pages that are there already, and leave them.
#[test]
fn resident_pages_can_become_lit() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let sheets = sheets(true)?;
    detail(&mut b, 0.05)?;
    b.environment(Vec3::ONE);
    let object = put(&mut b, 2., &sheets.paged, OPAQUE);
    let live = picture(&mut b)?;
    let group = b.group(&sheets.light, &[(1, 1.)])?;
    let light = BakedLight::new(group, BakedSurface::Vertices { stream: 3 });
    b.scene.insert(object, light)?;
    let lit = picture(&mut b)?;
    ensure!(apart(&live, &lit, 2.).0 > 0.3, "still live light");
    if clusters_drawn(&b)? {
        check_pages(&b, &[&sheets], 1)?;
    }
    // Other layers in the same pages.
    let active = vela::asset::light::LightGroup::new(&[(2, 1.), (1, 0.)]);
    b.scene
        .get_mut::<vela::lighting::baked::BakedGroup>(group)
        .context("group")?
        .active = active.context("too many")?;
    let lamp = picture(&mut b)?;
    ensure!(apart(&lit, &lamp, 2.).0 > 0.3, "still the other layer");
    if clusters_drawn(&b)? {
        check_pages(&b, &[&sheets], 2)?;
    }
    b.scene.take::<BakedLight>(object);
    let after = picture(&mut b)?;
    ensure!(apart(&live, &after, 2.).0 == 0., "not as before");
    let gpu = lock_scene(&b.pipe.scene_gpu);
    ensure!(gpu.pool.streamer.light.planes.is_empty(), "still counted");
    Ok(())
}
