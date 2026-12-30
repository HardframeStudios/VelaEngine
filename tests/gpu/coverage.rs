//! What covers all of its pixels draws with a shader that cannot discard, the rest with the one
//! that can. The picture is that of one shader for all.
#![cfg(all(
    feature = "hdr-transparency",
    feature = "csm",
    feature = "virtual-geometry",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
use crate::support;
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{
        LightingPipeline, STAGE_CSM, STAGE_HDR, STAGE_SHADOW_CACHE, gpu_coverage::Coverage,
    },
    prelude::*,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

const SIZE: [u32; 2] = [160, 120];
const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
const SOLID: u32 = 0;
const FENCE: u32 = 1;
const GLASS: u32 = 2;

/// Opaque, masked and transparent, all with one map whose every other square is a hole. Up to
/// the last one in `kinds`: a table that is opaque all through has a way of its own.
fn materials(device: &w::Device, queue: &w::Queue, kinds: &[u32]) -> Result<MaterialTable> {
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let squares: Vec<u8> = (0..64)
        .flat_map(|i| {
            [
                255,
                230,
                200,
                if (i % 8 / 2 + i / 16) % 2 == 0 {
                    0
                } else {
                    255
                },
            ]
        })
        .collect();
    let map = Texture::upload(device, queue, layout, &[&squares])?;
    let entry = |alpha, opacity| PbrMaterial {
        base_map: Some(0),
        alpha,
        opacity,
        ..Default::default()
    };
    let last = kinds.iter().max().context("no kinds")?;
    let entries = [
        entry(AlphaMode::Opaque, 1.),
        entry(AlphaMode::Mask(0.5), 1.),
        entry(AlphaMode::Blend, 0.5),
    ];
    Ok(MaterialTable::new(map, &entries[..=*last as usize]))
}

/// Panels one behind the other in four columns: whole, by clusters, a cluster tree and one
/// between two levels of detail. `kinds` are the materials from front to back.
fn scene(kinds: &[u32]) -> Result<(Scene, Object)> {
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.1, 0.2, 0.4);
    let camera = scene
        .add("camera")
        .at(0., 0., 6.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let panel = |cells, width| {
        let panel = Geometry::surface(cells, cells, |u, v| {
            Vertex::new(Vec3::new((u - 0.5) * width, (v - 0.5) * 3., 0.), Vec3::Z)
        })?;
        let uvs = (panel.vertices().iter())
            .map(|v| [v.position[0] * 3., v.position[1] * 3.])
            .collect();
        panel.with_uvs(uvs)
    };
    // The coarse level is narrower, so that a picture tells whether one fades into the other.
    let (fine, coarse) = (panel(24, 1.)?, panel(12, 0.6)?);
    // Without the feature a tree has no texture coordinates, and a mesh that has them is drawn
    // whole under a material with maps.
    let trunk = if cfg!(feature = "textured-geometry") {
        fine.clone()
    } else {
        Geometry::new(fine.vertices().to_vec(), fine.indices().to_vec())?
    };
    let tree = trunk.virtualized(64)?;
    let colors = [Vec3::X, Vec3::Y, Vec3::new(0.9, 0.7, 0.2), Vec3::Z];
    for (depth, &kind) in kinds.iter().enumerate() {
        let paint = |geometry: &Geometry| {
            Mesh::new(geometry.clone(), colors[depth % colors.len()]).with_material_id(kind)
        };
        let columns = [
            paint(&fine),
            paint(&fine).with_clusters(32)?,
            paint(&tree),
            paint(&fine).with_lod(coarse.clone(), 0.05)?,
        ];
        for (column, mesh) in columns.into_iter().enumerate() {
            let shift = depth as f32 * 0.13;
            scene
                .add("panel")
                .at(
                    column as f32 * 1.1 - 1.7 + shift,
                    shift,
                    depth as f32 * -0.4,
                )
                .with(mesh);
        }
    }
    scene
        .add("sun")
        .at(2., 3., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 3.).with_shadows(true));
    scene
        .add("sky")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.3), 0.5));
    Ok((scene, camera))
}

/// The scene of `kinds` with solid surfaces drawn apart and together: the same to the bit. That
/// holds on Metal too, where a prepass without `discard` makes other face normals along the edges
/// of triangles, because the triangles of a panel all face one way.
fn check(kinds: &[u32], expected: Coverage) -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    for fade in [0., 0.4] {
        let mut exact = Vec::with_capacity(2);
        for (prepass, shadows) in [(false, false), (false, true), (true, true)] {
            let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, SIZE[0], SIZE[1], 256);
            pipe.settings.stages = STAGE_HDR | STAGE_CSM;
            // Once with the layers of standing casters kept apart.
            pipe.settings.set_stage(STAGE_SHADOW_CACHE, fade > 0.);
            pipe.settings.split_cutouts = prepass;
            pipe.settings.split_shadow_cutouts = shadows;
            pipe.list.lod_fade = fade;
            pipe.set_materials(materials(&device, &queue, kinds)?)?;
            let (mut scene, camera) = scene(kinds)?;
            let target = support::target(&device, FORMAT, SIZE);
            let view = target.create_view(&Default::default());
            let mut pictures = Vec::with_capacity(2);
            let mut fading = false;
            for lod_pixels in [1., 2.5] {
                scene
                    .get_mut::<Camera>(camera)
                    .context("camera")?
                    .lod_pixels = lod_pixels;
                // The second frame culls by the depth of the first.
                for _ in 0..3 {
                    pipe.render(&queue, &mut scene, camera, &view)?;
                }
                fading |= pipe.list.stats().fading > 0;
                pictures.push(support::read_pixels(&device, &queue, &target)?);
            }
            ensure!(
                fading == (fade > 0.),
                "fade {fade}: no whole mesh between two levels"
            );
            if pipe.supports_gpu_cull() {
                let split = if fade > 0. && expected == Coverage::Solid {
                    Coverage::Split
                } else {
                    expected
                };
                let seen = pipe.renderer.culler.main_clusters.coverage;
                let wanted = if prepass { split } else { Coverage::Cutout };
                ensure!(seen == wanted, "fade {fade}: {seen:?}");
                let coverages = pipe.shadow_coverages;
                let drawn = if fade > 0. {
                    [coverages.fixed, coverages.movable].concat()
                } else {
                    coverages.combined.to_vec()
                };
                // An empty cascade is solid.
                let wanted = if shadows { split } else { Coverage::Cutout };
                ensure!(drawn.contains(&wanted), "fade {fade}: shadows {drawn:?}");
            }
            if exact.is_empty() {
                exact = pictures;
                continue;
            }
            for (i, (a, b)) in pictures.iter().zip(&exact).enumerate() {
                let off = differ(a, b);
                println!("prepass {prepass}, fade {fade}, {i}: {off:?}");
                ensure!(
                    off == [0; 2],
                    "prepass {prepass}, fade {fade}, {i}: {off:?} pixels and levels differ"
                );
            }
        }
    }
    Ok(())
}

/// How many pixels differ, and by how many levels at most.
fn differ(a: &[u8], b: &[u8]) -> [usize; 2] {
    let pixels = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0);
    pixels.fold([0; 2], |[count, most], (a, b)| {
        let levels = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max();
        let levels = usize::from(levels.unwrap_or(0));
        [count + usize::from(levels > 0), most.max(levels)]
    })
}

#[test]
fn solid_surfaces_look_as_with_the_shader_for_cutouts() -> Result<()> {
    check(&[SOLID, SOLID, SOLID], Coverage::Solid)
}

#[test]
fn cutouts_look_as_with_one_shader() -> Result<()> {
    check(&[FENCE, FENCE], Coverage::Cutout)
}

#[test]
fn cutouts_between_solid_surfaces_look_as_with_one_shader() -> Result<()> {
    check(&[FENCE, GLASS, SOLID, FENCE, SOLID], Coverage::Split)
}

#[test]
fn whole_batches_respect_split_flag_and_material_coverages_over_stale_all_solid() -> Result<()> {
    use vela::{
        gpu::{GeometryPool, Stream, StreamInput},
        lighting::{coverage::RowCoverages, material_runs::WholeBatches},
    };

    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let table = materials(&device, &queue, &[SOLID, FENCE])?;
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 6.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let box_geom = Geometry::box_geometry(1., 1., 1.)?;
    scene
        .add("solid")
        .at(-1., 0., 0.)
        .with(Mesh::new(box_geom.clone(), Vec3::X).with_material_id(SOLID));
    scene
        .add("fence")
        .at(1., 0., 0.)
        .with(Mesh::new(box_geom, Vec3::Y).with_material_id(FENCE));
    scene.update_world();

    let mut view = RenderList::new();
    view.extract(&scene, camera, SIZE[0], SIZE[1])?;
    let mut pool = GeometryPool::new(&device);
    let mut color = Stream::default();
    color.upload(&device, &queue, StreamInput::from(&view), &mut pool)?;

    // Stale `all_solid = true` must still emit cutouts when `split` is false.
    let mut whole = WholeBatches::with_capacity(4);
    whole.all_solid = true;
    whole.build(
        &color,
        &pool,
        &view,
        RowCoverages {
            table: &view.table,
            split: false,
            materials: None,
        },
    );
    assert_eq!(whole.solid, 0);
    assert!(!whole.batches.is_empty());
    assert!(whole.batches.iter().all(|b| b.count_prefix[3] == 1));

    // Stale `all_solid = true` must still split solid and masked materials when a table is bound.
    whole.all_solid = true;
    whole.build(
        &color,
        &pool,
        &view,
        RowCoverages {
            table: &view.table,
            split: true,
            materials: Some(&table),
        },
    );
    assert_eq!(whole.solid, 1);
    assert_eq!(whole.batches.len(), 2);
    assert_eq!(whole.batches[0].count_prefix[3], 0);
    assert_eq!(whole.batches[1].count_prefix[3], 2);
    Ok(())
}
