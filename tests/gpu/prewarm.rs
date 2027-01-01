//! A frame after `frame_pipelines` must not build a pipeline: in a browser each one it
//! meets stops the picture.
#![cfg(all(feature = "lighting", feature = "pbr", not(target_arch = "wasm32")))]
use crate::support;
use anyhow::{Result, ensure};
use std::sync::LazyLock;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{self, LightingPipeline, STAGE_HDR, gpu::LitRenderer},
    prelude::*,
    shader::gpu_bridge,
};

pub const SIZE: u32 = 64;
pub const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8Unorm;

/// Only the immutable CPU geometry is shared. Each shot has a fresh scene and renderer.
pub static HILLS: LazyLock<Result<(Geometry, Geometry)>> = LazyLock::new(|| hills(48, 40.));

pub fn hills(segments: u32, size: f32) -> Result<(Geometry, Geometry)> {
    let hills = Geometry::surface(segments, segments, |u, v| {
        let (x, z) = ((u - 0.5) * size, (v - 0.5) * size);
        Vertex::new(Vec3::new(x, x.sin() * 0.3, z), Vec3::Y)
    })?;
    Ok((hills.virtualized(64)?, hills.clustered(32)?))
}

/// Clusters reaching out of view, whole instances, movable and static casters, a lamp: every kind of draw.
fn scene(lit: bool) -> Result<(Scene, Object)> {
    let mut scene = Scene::new();
    let camera = scene
        .add("camera")
        .at(0., 0., 8.)
        .with(Camera::perspective(50., 0.1, 100.))
        .id();
    let (tree, flat) = HILLS.as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
    let block = Geometry::box_geometry(0.4, 0.4, 0.4)?;
    scene
        .add("cluster tree")
        .at(0., -1.5, 0.)
        .with(Mesh::new(tree.clone(), Vec3::ONE));
    scene
        .add("flat clusters")
        .at(0., 1.5, -4.)
        .with(Mesh::new(flat.clone(), Vec3::ONE));
    for i in 0..24 {
        scene
            .add("block")
            .at((i % 6) as f32 - 2.5, (i / 6) as f32 - 1.5, -1.)
            .with(Mesh::new(block.clone(), Vec3::new(0.8, 0.4, 0.2)).with_material_id(0));
    }
    scene
        .add("sun")
        .at(3., 5., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene
        .add("lamp")
        .at(1., 1., 2.)
        .with(PointLight::new(Vec3::ONE, 20., 10.));
    #[cfg(feature = "baked-light")]
    if lit {
        bake(&mut scene)?;
    }
    ensure!(!lit || cfg!(feature = "baked-light"), "no baked light");
    Ok((scene, camera))
}

/// Give a block and the flat clusters light by vertex.
#[cfg(feature = "baked-light")]
pub fn bake(scene: &mut Scene) -> Result<()> {
    use std::sync::Arc;
    use vela::{
        asset::light::{
            AssetLight, BakedSurface, LightContent, LightGroup, LightLayer, LightStream,
            pack_rgb9e5,
        },
        lighting::baked::{BakedGroup, BakedLight},
    };
    let mut lit = Vec::with_capacity(24);
    lit.extend(
        scene
            .iter::<Mesh>()
            .filter(|(_, mesh)| mesh.geometry().dag().is_none())
            .map(|(id, mesh)| (id, mesh.geometry().vertices().len())),
    );
    let mut light = AssetLight::default();
    light.layers.push(LightLayer {
        contains: LightContent::SKY,
        ..Default::default()
    });
    light.streams.extend(lit.iter().map(|&(_, vertices)| {
        let plane = vec![pack_rgb9e5([1., 0.5, 0.25]); vertices];
        LightStream {
            geometry: 1,
            planes: vec![Some(plane.into())],
        }
    }));
    let active = LightGroup::new(&[(1, 1.)]).ok_or_else(|| anyhow::anyhow!("group"))?;
    let light = Arc::new(light);
    let group = scene.add("light").with(BakedGroup { light, active }).id();
    for (i, &(id, _)) in lit.iter().enumerate() {
        let stream = i as u32 + 1;
        scene.insert(
            id,
            BakedLight::new(group, BakedSurface::Vertices { stream }),
        )?;
    }
    Ok(())
}

fn check(name: &str, setup: impl Fn(&mut LightingPipeline, &w::Queue) -> Result<()>) -> Result<()> {
    check_scene(name, false, setup)
}

/// Draw with nothing but `frame_pipelines` built, compare with an ordinary renderer.
/// `lit` scenes have baked light.
fn check_scene(
    name: &str,
    lit: bool,
    setup: impl Fn(&mut LightingPipeline, &w::Queue) -> Result<()>,
) -> Result<()> {
    check_with(name, lit, &setup, &|_| Ok(()))
}

/// [`check_scene`] of a scene that `fill` adds to.
fn check_with(
    name: &str,
    lit: bool,
    setup: &dyn Fn(&mut LightingPipeline, &w::Queue) -> Result<()>,
    fill: &dyn Fn(&mut Scene) -> Result<()>,
) -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = |pipe: &mut LightingPipeline, ahead: bool| -> Result<_> {
        setup(pipe, &queue)?;
        let (mut scene, camera) = scene(lit)?;
        fill(&mut scene)?;
        let clusters = scene.iter::<Mesh>().any(|(_, mesh)| mesh.use_clusters);
        let target = support::target(&device, FORMAT, [SIZE; 2]);
        let view = target.create_view(&Default::default());
        if ahead {
            pollster::block_on(pipe.frame_pipelines(&scene).compile());
        }
        let (left, stalls) = (pipe.pipelines().pending(), gpu_bridge::stalls());
        for _ in 0..3 {
            pipe.render(&queue, &mut scene, camera, &view)?;
            // Motion blur has a pass of its own once something moves.
            scene.transform_mut(camera)?.position.x += 0.05;
        }
        let built = gpu_bridge::stalls() - stalls;
        let culler = &pipe.renderer.culler;
        if pipe.supports_gpu_cull() {
            let (flat, whole) = (&culler.main_clusters, &culler.whole_insts);
            let flat_drawn = !clusters || flat.active_clusters > 0;
            ensure!(flat_drawn, "{name}: no flat clusters drawn");
            let tree_drawn = !clusters || flat.active_dag_tiles > 0;
            ensure!(tree_drawn, "{name}: no cluster tree drawn");
            let hdr = pipe.renderer.active_stages & STAGE_HDR != 0;
            // The prepass draws nothing of what blends.
            let blends = (pipe.materials.table.as_ref())
                .is_some_and(|table| table.entries.iter().all(|m| m.alpha.blends()));
            ensure!(
                whole.active_batches > 0 || !hdr || blends,
                "{name}: no whole instances drawn"
            );
        }
        let pixels = support::read_pixels(&device, &queue, &target)?;
        Ok((built, left, pixels))
    };
    let mut pipe = Box::new(LightingPipeline::with_renderer(
        LitRenderer::deferred(&device, &queue, FORMAT, SIZE, SIZE, 256),
        gpu::GpuScene::shared(&device),
    ));
    let (built, left, ahead) = shot(&mut pipe, true)?;
    ensure!(
        built == 0,
        "{name}: the frame built {built} pipelines itself"
    );
    ensure!(left > 0, "{name}: nothing was left for later");
    ensure!(
        !pipe.renderer.lit_ldr_pipeline.is_built()
            || !pipe.settings.stage_enabled(STAGE_HDR)
            || !pipe.settings.hdr.enabled,
        "{name}: compiled the forward path for an HDR frame"
    );
    let mut ordinary = Box::new(LightingPipeline::new(
        &device, &queue, FORMAT, SIZE, SIZE, 256,
    ));
    let (.., expected) = shot(&mut ordinary, false)?;
    // There the prepass without `discard` is not the same twice.
    let varies = pipe.settings.split_cutouts && device.adapter_info().backend == w::Backend::Metal;
    ensure!(ahead == expected || varies, "{name}: another picture");
    ensure!(
        expected.iter().any(|&byte| byte != expected[0]),
        "{name}: an empty picture"
    );
    Ok(())
}

#[test]
fn default_frame_is_ready() -> Result<()> {
    check("default", |_, _| Ok(()))
}

#[test]
fn frame_with_solid_surfaces_apart_is_ready() -> Result<()> {
    for (prepass, shadows) in [(true, true), (true, false), (false, false)] {
        check(
            &format!("prepass {prepass}, shadows {shadows}"),
            |pipe, _| {
                pipe.settings.split_cutouts = prepass;
                pipe.settings.split_shadow_cutouts = shadows;
                Ok(())
            },
        )?;
    }
    Ok(())
}

#[cfg(feature = "baked-light")]
#[test]
fn frame_with_baked_light_is_ready() -> Result<()> {
    check_scene("baked light", true, |_, _| Ok(()))?;
    check_scene("baked light, edge AA", true, |pipe, _| {
        pipe.settings.hdr.edge_aa = true;
        Ok(())
    })
}

#[cfg(all(
    feature = "surface-shader",
    feature = "glsl",
    feature = "baked-light",
    feature = "clustered-lights",
    feature = "ssr",
    feature = "texture-rgba8",
    feature = "texture-rgba16f"
))]
#[test]
fn frame_with_a_surface_shader_is_ready() -> Result<()> {
    use crate::surface_shader::{PAINT, inputs};
    use vela::lighting::surface_shader::SurfaceShader;
    let shader = SurfaceShader::compile(PAINT)?;
    let check = |name: &str, lit: bool, edge_aa: bool| {
        check_scene(name, lit, |pipe, queue| {
            pipe.settings.hdr.edge_aa = edge_aa;
            let inputs = inputs(&pipe.renderer.device, queue)?;
            pipe.renderer.set_surface_shader(Some((&shader, inputs)));
            Ok(())
        })
    };
    check("surface shader", false, false)?;
    check("surface shader, edge AA", false, true)?;
    check("surface shader, baked light", true, false)
}

#[test]
fn frame_of_every_stage_is_ready() -> Result<()> {
    check("every stage", |pipe, _| {
        pipe.settings.stages = lighting::LightingSettings::compiled_stage_mask();
        Ok(())
    })
}

#[test]
fn frame_without_hdr_is_ready() -> Result<()> {
    check("no HDR", |pipe, _| {
        pipe.settings.set_stage(STAGE_HDR, false);
        Ok(())
    })
}

#[test]
fn filtered_frame_is_ready() -> Result<()> {
    check("edge AA", |pipe, _| {
        pipe.settings.hdr.edge_aa = true;
        Ok(())
    })
}

#[cfg(feature = "post")]
#[test]
fn debug_view_past_the_filters_is_ready() -> Result<()> {
    check("debug view", |pipe, _| {
        pipe.settings.hdr.edge_aa = true;
        pipe.settings.debug_view = lighting::DebugView::DirectOnly;
        pipe.enable_post(vela::post::PostSettings::linear());
        Ok(())
    })
}

#[cfg(feature = "post")]
#[test]
fn post_processed_frame_is_ready() -> Result<()> {
    check("post", |pipe, _| {
        pipe.enable_post(vela::post::PostSettings::linear());
        Ok(())
    })
}

/// A table of one material.
#[cfg(all(feature = "hdr-transparency", feature = "texture-rgba8"))]
fn dress(
    pipe: &mut LightingPipeline,
    queue: &w::Queue,
    material: vela::texture::PbrMaterial,
) -> Result<()> {
    use vela::texture::{MaterialTable, Texture, TextureLayout};
    let layout = TextureLayout {
        size: w::Extent3d::default(),
        format: w::TextureFormat::Rgba8UnormSrgb,
        mip_count: 1,
    };
    let white = Texture::upload(&pipe.renderer.device, queue, layout, &[&[255; 4]])?;
    pipe.set_materials(MaterialTable::new(white, [material]))?;
    Ok(())
}

#[cfg(all(feature = "hdr-transparency", feature = "texture-rgba8"))]
#[test]
fn blended_frame_is_ready() -> Result<()> {
    use anyhow::Context;
    use vela::texture::{AlphaMode, PbrMaterial};
    let glass = PbrMaterial {
        alpha: AlphaMode::Blend,
        opacity: 0.5,
        ..Default::default()
    };
    check("blending", |pipe, queue| dress(pipe, queue, glass))?;
    // Whole meshes that blend are cast with the shader that leaves them out.
    let setup = |pipe: &mut LightingPipeline, queue: &w::Queue| dress(pipe, queue, glass);
    check_with("blending, whole", false, &setup, &|scene| {
        let meshes: Vec<_> = scene.iter::<Mesh>().map(|(id, _)| id).collect();
        for id in meshes {
            scene.get_mut::<Mesh>(id).context("mesh")?.use_clusters = false;
        }
        Ok(())
    })
}

/// Maps that mirror have pipelines of their own, also those of baked light.
#[cfg(all(feature = "hdr-transparency", feature = "texture-rgba8"))]
#[test]
fn frame_with_mirrored_maps_is_ready() -> Result<()> {
    use vela::texture::{PbrMaterial, Wrap};
    let tile = PbrMaterial::default().with_wrap(Wrap::Mirror, Wrap::Mirror);
    check("mirrored", |pipe, queue| dress(pipe, queue, tile))?;
    #[cfg(feature = "baked-light")]
    check_scene("mirrored, baked", true, |pipe, queue| {
        dress(pipe, queue, tile)
    })?;
    Ok(())
}

/// A post chain that builds nothing itself.
#[cfg(feature = "post")]
fn post(pipe: &mut LightingPipeline, settings: vela::post::PostSettings) {
    use vela::post::{PostProcessor, graph::Pipelines};
    let pipelines = Pipelines::deferred(&pipe.renderer.device, FORMAT);
    pipe.post = Some(PostProcessor::with_pipelines(pipelines, settings));
}

#[cfg(feature = "post")]
#[test]
fn photographic_post_is_ready() -> Result<()> {
    check("photographic post", |pipe, _| {
        post(pipe, vela::post::PostSettings::default());
        Ok(())
    })
}

#[cfg(feature = "post")]
#[test]
fn single_level_of_bloom_is_ready() -> Result<()> {
    check("one level of bloom", |pipe, _| {
        let mut settings = vela::post::PostSettings::linear();
        settings.bloom.strength = 0.1;
        settings.bloom.levels = 1;
        post(pipe, settings);
        Ok(())
    })
}

#[cfg(feature = "post")]
#[test]
fn motion_blur_is_ready() -> Result<()> {
    check("motion blur", |pipe, _| {
        post(pipe, vela::post::PostSettings::bodycam());
        Ok(())
    })
}

#[cfg(feature = "motion-vectors")]
fn exported_motion(feedback: f32) -> Result<()> {
    check("exported motion", |pipe, _| {
        let mut settings = vela::post::PostSettings::linear();
        settings.temporal.motion_vectors = true;
        settings.temporal.feedback = feedback;
        post(pipe, settings);
        Ok(())
    })
}

#[cfg(feature = "motion-vectors")]
#[test]
fn exported_motion_is_ready() -> Result<()> {
    exported_motion(0.)
}

#[cfg(feature = "motion-vectors")]
#[test]
fn exported_motion_with_taa_is_ready() -> Result<()> {
    exported_motion(0.9)
}

#[cfg(feature = "transmission")]
fn glass(name: &str, roughness: f32, setup: impl Fn(&mut LightingPipeline)) -> Result<()> {
    let setup = |pipe: &mut LightingPipeline, _: &w::Queue| {
        setup(pipe);
        Ok(())
    };
    check_with(name, false, &setup, &|scene| {
        let glass = vela::optics::Dielectric {
            roughness,
            #[cfg(feature = "caustics")]
            focus: 1.,
            ..Default::default()
        };
        scene.add("lens").at(0., 0., 2.).with(glass);
        Ok(())
    })
}

#[cfg(feature = "transmission")]
#[test]
fn glass_is_ready() -> Result<()> {
    glass("glass", 0., |_| {})
}

#[cfg(feature = "transmission")]
#[test]
fn rough_glass_is_ready() -> Result<()> {
    glass("rough glass", 0.5, |_| {})
}

#[cfg(feature = "transmission")]
#[test]
fn glass_under_a_panorama_is_ready() -> Result<()> {
    glass("panorama", 0., |pipe| {
        let device = &pipe.renderer.device;
        let sky = device.create_texture(&w::TextureDescriptor {
            label: Some("panorama"),
            size: w::Extent3d {
                width: 4,
                height: 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba16Float,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        pipe.optics.panorama = Some(sky.create_view(&Default::default()));
    })
}

#[cfg(feature = "caustics")]
#[test]
fn caustics_are_ready() -> Result<()> {
    glass("caustics", 0., |pipe| {
        pipe.optics.receiver = Some(vela::optics::photons::Receiver {
            y: -1.5,
            ..Default::default()
        });
    })
}

#[cfg(all(feature = "transmission", feature = "post"))]
#[test]
fn glass_behind_a_post_chain_is_ready() -> Result<()> {
    glass("glass and post", 0.5, |pipe| {
        post(pipe, vela::post::PostSettings::default());
    })
}

#[cfg(feature = "clouds")]
#[test]
fn clouds_are_ready() -> Result<()> {
    use vela::cloud::{CloudSphere, SphereCloud};
    let fill = |scene: &mut Scene| {
        let ball = CloudSphere::new(Vec3::ZERO, 0.9, Material::default());
        let cloud = SphereCloud::from_spheres(vec![ball]);
        scene.add("cloud").at(0., 0., 2.).with(cloud);
        Ok(())
    };
    // Half of the passes differ in the linear target of a post chain, and this is the one.
    let setup = |pipe: &mut LightingPipeline, _: &w::Queue| {
        #[cfg(feature = "post")]
        post(pipe, vela::post::PostSettings::linear());
        let _ = pipe;
        Ok(())
    };
    check_with("clouds", false, &setup, &fill)
}

#[cfg(feature = "render-hybrid")]
#[test]
fn hybrid_compute_frame_is_ready() -> Result<()> {
    check("hybrid compute", |pipe, _| {
        pipe.settings.render_method = lighting::RenderMethod::Hybrid;
        pipe.settings.render_config.hybrid.resolve = lighting::HybridResolve::Compute;
        Ok(())
    })
}
