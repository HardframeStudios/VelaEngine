//! `frame_pipelines` asks for what the scene has: no more, or the first frame of a page waits
//! for nothing, and no less, or a frame stops to build.
#![cfg(all(
    feature = "baked-light",
    feature = "hdr-transparency",
    feature = "lighting",
    feature = "post",
    feature = "texture-rgba8",
    feature = "virtual-geometry",
    not(target_arch = "wasm32")
))]
use crate::{
    prewarm::{FORMAT, SIZE, bake, hills},
    support,
};
use anyhow::{Result, ensure};
use std::sync::LazyLock;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, gpu::LitRenderer},
    post::PostSettings,
    prelude::*,
    shader::gpu_bridge::{PipelineSet, stalls},
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

/// What a scene has besides plain blocks.
#[derive(Clone, Copy, Default)]
struct Has {
    baked: bool,
    glass: bool,
    post: bool,
    clusters: bool,
    trees: bool,
    /// The blocks are drawn by clusters too: nothing is drawn whole.
    no_whole: bool,
    /// Clusters are in a level of detail and not in the mesh itself.
    level: bool,
    sun: bool,
    lamp: bool,
}

struct Shot {
    pipe: Box<LightingPipeline>,
    scene: Scene,
    camera: Object,
    target: w::Texture,
}

impl Shot {
    fn new(device: &w::Device, queue: &w::Queue, has: Has, ahead: bool) -> Result<Self> {
        let mut pipe = Box::new(if ahead {
            LightingPipeline::with_renderer(
                LitRenderer::deferred(device, queue, FORMAT, SIZE, SIZE, 256),
                gpu::GpuScene::shared(device),
            )
        } else {
            LightingPipeline::new(device, queue, FORMAT, SIZE, SIZE, 256)
        });
        if has.post {
            pipe.enable_post(PostSettings::linear());
        }
        if has.glass {
            let layout = TextureLayout {
                size: w::Extent3d::default(),
                format: w::TextureFormat::Rgba8UnormSrgb,
                mip_count: 1,
            };
            let white = Texture::upload(device, queue, layout, &[&[255; 4]])?;
            let pane = PbrMaterial {
                alpha: AlphaMode::Blend,
                opacity: 0.5,
                ..Default::default()
            };
            pipe.set_materials(MaterialTable::new(white, [pane, PbrMaterial::default()]))?;
        }
        let mut scene = Scene::new();
        scene.background = Vec3::new(0.02, 0.03, 0.05);
        let camera = scene
            .add("camera")
            .at(0., 0., 8.)
            .with(Camera::perspective(50., 0.1, 100.))
            .id();
        let mut block = Geometry::box_geometry(1.2, 1.2, 1.2)?;
        if has.no_whole {
            block = block.clustered(4)?;
        }
        for (i, x) in [-2., 0., 2.].into_iter().enumerate() {
            let mesh = Mesh::new(block.clone(), Vec3::new(0.8, 0.4, 0.2));
            let material = u32::from(i != 0);
            scene
                .add("block")
                .at(x, 0., 0.)
                .with(mesh.with_material_id(material));
        }
        if has.baked {
            bake(&mut scene)?;
        }
        if has.clusters || has.trees || has.level {
            static HILLS: LazyLock<Result<(Geometry, Geometry)>> = LazyLock::new(|| hills(24, 20.));
            let (tree, flat) = HILLS.as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
            if has.clusters {
                let mesh = Mesh::new(flat.clone(), Vec3::ONE);
                scene.add("clusters").at(0., 1.5, -4.).with(mesh);
            }
            if has.trees {
                let mesh = Mesh::new(tree.clone(), Vec3::ONE);
                scene.add("tree").at(0., -1.5, 0.).with(mesh);
            }
            if has.level {
                let ball = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE);
                let ball = ball.with_lod(flat.clone(), 1e-4)?;
                scene.add("level").at(0., 1.5, -4.).with(ball);
            }
        }
        if has.sun {
            let sun = DirectionalLight::new(Vec3::ONE, 3.);
            scene.add("sun").at(3., 5., 4.).with(sun);
        }
        if has.lamp {
            let lamp = PointLight::new(Vec3::ONE, 20., 10.);
            scene.add("lamp").at(1., 1., 2.).with(lamp);
        }
        scene
            .add("sky")
            .with(HemisphereLight::new(Vec3::splat(0.4), Vec3::splat(0.1), 1.));
        let target = support::target(device, FORMAT, [SIZE; 2]);
        Ok(Self {
            pipe,
            scene,
            camera,
            target,
        })
    }

    /// Draw three frames. Returns the pipelines they stopped for and the last picture.
    fn draw(&mut self, device: &w::Device, queue: &w::Queue) -> Result<(u64, Vec<u8>)> {
        let view = self.target.create_view(&Default::default());
        let before = stalls();
        for _ in 0..3 {
            self.pipe
                .render(queue, &mut self.scene, self.camera, &view)?;
        }
        let stopped = stalls() - before;
        Ok((stopped, support::read_pixels(device, queue, &self.target)?))
    }

    fn compile(&self) -> PipelineSet {
        let set = self.pipe.frame_pipelines(&self.scene);
        pollster::block_on(set.compile());
        set
    }
}

#[test]
fn every_kind_of_scene_is_ready() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let baked = Has {
        baked: true,
        ..Default::default()
    };
    let cases = [
        ("blocks", Has::default()),
        ("baked", baked),
        (
            "baked, glass",
            Has {
                glass: true,
                ..baked
            },
        ),
        (
            "baked, post",
            Has {
                post: true,
                ..baked
            },
        ),
        (
            "baked, glass, post",
            Has {
                glass: true,
                post: true,
                ..baked
            },
        ),
        (
            "glass",
            Has {
                glass: true,
                ..Default::default()
            },
        ),
        (
            "clusters",
            Has {
                clusters: true,
                ..Default::default()
            },
        ),
        (
            "trees",
            Has {
                trees: true,
                ..Default::default()
            },
        ),
        (
            "trees, baked, sun",
            Has {
                trees: true,
                sun: true,
                ..baked
            },
        ),
        (
            "clusters, sun",
            Has {
                clusters: true,
                sun: true,
                ..Default::default()
            },
        ),
        (
            "only clusters",
            Has {
                no_whole: true,
                ..Default::default()
            },
        ),
        (
            "a level",
            Has {
                level: true,
                ..Default::default()
            },
        ),
        (
            "lamp",
            Has {
                lamp: true,
                ..Default::default()
            },
        ),
    ];
    let mut counts = Vec::with_capacity(cases.len());
    for (name, has) in cases {
        let mut ahead = Shot::new(&device, &queue, has, true)?;
        counts.push(ahead.compile().items.len());
        let (stopped, picture) = ahead.draw(&device, &queue)?;
        ensure!(stopped == 0, "{name}: stopped for {stopped} pipelines");
        let (_, expected) = Shot::new(&device, &queue, has, false)?.draw(&device, &queue)?;
        ensure!(picture == expected, "{name}: another picture");
        let first = &expected[..4];
        ensure!(expected.chunks(4).any(|p| p != first), "{name}: empty");
        // What the scene has not may come later.
        ensure!(ahead.pipe.pipelines().pending() > 0, "{name}: nothing left");
    }
    // Baked light replaces the pipelines of other surfaces and comes on top of nothing.
    ensure!(counts[1] == counts[0], "baked light adds some: {counts:?}");
    ensure!(counts[5] == counts[2], "baked glass adds some: {counts:?}");
    ensure!(counts[6..].iter().all(|c| *c > counts[0]), "{counts:?}");
    Ok(())
}

/// The first frames look at surfaces with baked light, then away from them.
#[test]
fn looking_away_from_baked_light_builds_nothing() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    for (glass, post) in [(false, false), (true, false), (true, true)] {
        let has = Has {
            baked: true,
            glass,
            post,
            ..Default::default()
        };
        let mut shots = Vec::with_capacity(2);
        for ahead in [true, false] {
            let mut shot = Shot::new(&device, &queue, has, ahead)?;
            if ahead {
                shot.compile();
            }
            shot.draw(&device, &queue)?;
            // In view: a block without baked light.
            let block = Geometry::box_geometry(1.2, 1.2, 1.2)?;
            let plain = Mesh::new(block, Vec3::new(0.2, 0.4, 0.8)).with_material_id(1);
            shot.scene.add("plain").at(100., 0., 0.).with(plain);
            shot.scene.transform_mut(shot.camera)?.position.x = 100.;
            shots.push(shot);
        }
        let (stopped, early) = shots[0].draw(&device, &queue)?;
        ensure!(stopped == 0, "stopped for {stopped} pipelines");
        ensure!(
            shots[0].pipe.baked.visible,
            "left before the others are there"
        );
        let (_, expected) = shots[1].draw(&device, &queue)?;
        ensure!(
            early == expected,
            "glass {glass}, post {post}: another picture"
        );
        pollster::block_on(shots[0].pipe.pipelines().compile_each());
        ensure!(
            shots[0].pipe.pipelines().pending() == 0,
            "unfinished pipelines"
        );
        let (stopped, late) = shots[0].draw(&device, &queue)?;
        ensure!(stopped == 0, "stopped for {stopped} pipelines after all");
        ensure!(!shots[0].pipe.baked.visible, "stays without a reason");
        ensure!(late == expected, "another picture after all");
    }
    Ok(())
}
