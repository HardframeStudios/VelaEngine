//! cargo run --release --example large_world --features streaming-demo -- --frames 600
//! Two moving cameras alternate over 4,096 individually addressable BC7 tiles.
//! Default runs until interrupted. Open the printed DevTools URL for live frames.
#[path = "shader_lab/readback.rs"]
pub mod readback;
use anyhow::{Context, Result, ensure};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
use vela::{
    asset::{
        BUCKET, ImageHeader,
        cache::SharedImage,
        ranges::Source,
        residency::{ResidencyManager, ResourceBudget},
        visibility::projected,
    },
    devtools::{self, Action, Command, Inspector, json, web},
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, gpu::Occlusion},
    prelude::*,
    texture::{Texture, TextureLayout},
};

pub const SIDE: usize = 64;
pub const COUNT: usize = SIDE * SIDE;
pub const WIDTH: u32 = 960;
pub const HEIGHT: u32 = 540;
pub const LAYERS: u32 = 256;

pub struct Pack(pub PathBuf);
impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
impl Pack {
    pub fn create() -> Result<(Self, Vec<Arc<SharedImage>>)> {
        let path = std::env::temp_dir().join(format!("vela-world-{}.bin", std::process::id()));
        let mut file = BufWriter::with_capacity(256 << 10, File::create_new(&path)?);
        let pack = Self(path);
        let header = ImageHeader {
            width: 128,
            height: 128,
            layers: 1,
            slot: 0,
        };
        let mut stride = 0;
        let levels: Vec<_> = (0..header.mip_count())
            .map(|i| {
                let start = stride;
                stride += header.level_bytes(i).unwrap_or_default();
                start..stride
            })
            .collect();
        let source = Arc::new(Source {
            file: File::open(&pack.0)?,
            path: pack.0.clone(),
            len: (stride * COUNT) as u64,
        });
        let empty = Arc::new(Vec::default());
        let mut images = Vec::with_capacity(COUNT);
        for id in 0..COUNT {
            // BC7 mode 6, equal endpoints, shared odd p-bits and zero indices.
            let seed = (id as u32).wrapping_mul(0x9e3779b9);
            let rgb = [
                40 + (seed & 63),
                50 + ((seed >> 8) & 63),
                64 + ((seed >> 16) & 63),
            ];
            for (mip, level) in levels.iter().enumerate() {
                let mut blocks = [[0; 16]; 2];
                for (shade, out) in blocks.iter_mut().enumerate() {
                    let mut bits = 0x40u128 | (3 << 63);
                    for (c, v) in rgb
                        .into_iter()
                        .map(|v| v >> (shade as u32))
                        .chain([127])
                        .enumerate()
                    {
                        bits |= u128::from(v * 129) << (7 + c * 14);
                    }
                    *out = bits.to_le_bytes();
                }
                for block in 0..level.len() / 16 {
                    file.write_all(&blocks[(block ^ (block / (32 >> mip).max(1))) & 1])?;
                }
            }
            images.push(Arc::new(SharedImage {
                header,
                file: empty.clone(),
                disk: Some(source.clone()),
                levels: levels
                    .iter()
                    .map(|r| id * stride + r.start..id * stride + r.end)
                    .collect(),
            }));
        }
        file.flush()?;
        Ok((pack, images))
    }
}

/// Two fixed display arrays outside the streaming budget. Copy an actual
/// resident level for each visible layer, never a CPU stand-in or readback.
pub struct DisplayArrays {
    pub maps: [Texture; 2],
    pub layers: [u32; 2],
    pub packed: Vec<[u32; 8]>,
}
impl DisplayArrays {
    pub fn new(device: &w::Device, pipe: &mut LightingPipeline) -> Result<Self> {
        let allocate = |side| {
            Texture::allocate(
                device,
                TextureLayout {
                    size: w::Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: LAYERS,
                    },
                    mip_count: 1,
                    format: w::TextureFormat::Bc7RgbaUnormSrgb,
                },
            )
        };
        let maps = [allocate(4)?, allocate(32)?];
        let mut table = MaterialTable::new(maps[0].clone(), vec![PbrMaterial::default(); COUNT]);
        table.buckets[0] = Some(maps[1].clone());
        pipe.set_materials(table)?;
        Ok(Self {
            maps,
            layers: [0; 2],
            packed: vec![[0; 8]; COUNT],
        })
    }
    pub fn bind(
        &mut self,
        pipe: &mut LightingPipeline,
        manager: &ResidencyManager,
        images: &[Arc<SharedImage>],
    ) -> Result<()> {
        self.layers.fill(0);
        let table = pipe
            .materials
            .table
            .as_mut()
            .context("missing display arrays")?;
        table.entries.fill(PbrMaterial::default());
        self.packed.fill(table.pack(PbrMaterial::default()));
        let mut encoder = manager.device.create_command_encoder(&Default::default());
        for &(_, row) in &pipe.list.visible {
            let Some(id) = pipe.list.table.kind_of(row).key.material_id else {
                continue;
            };
            let entry = &mut table.entries[id as usize];
            let Some(src) = manager.texture(&images[id as usize]) else {
                continue;
            };
            let bucket = usize::from(src.texture.width() >= 32);
            let layer = self.layers[bucket];
            if layer == LAYERS || entry.base_map.is_some() {
                continue;
            }
            let dst = &self.maps[bucket].texture;
            let side = dst.width();
            encoder.copy_texture_to_texture(
                w::TexelCopyTextureInfo {
                    mip_level: (src.texture.width() / side).ilog2(),
                    ..src.texture.as_image_copy()
                },
                w::TexelCopyTextureInfo {
                    origin: w::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    ..dst.as_image_copy()
                },
                w::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
            );
            entry.base_map = Some(layer | if bucket == 1 { BUCKET } else { 0 });
            self.packed[id as usize] = table.pack(table.entries[id as usize]);
            self.layers[bucket] += 1;
        }
        // Slot zero is reserved. The opaque entries and array handles are
        // stable, so neither a new bind group nor an ID upload is needed.
        manager.queue.write_buffer(
            &pipe.materials.records,
            32,
            bytemuck::cast_slice(&self.packed),
        );
        manager.queue.submit([encoder.finish()]);
        Ok(())
    }
}

pub fn world() -> Result<(Scene, [Object; 2])> {
    let mut scene = Scene::new();
    let mesh = Mesh::new(Geometry::sphere_geometry(1., 16, 10)?, Vec3::ONE)
        .with_lod(Geometry::sphere_geometry(1., 6, 4)?, 0.08)?
        .with_shadows(false);
    for id in 0..COUNT {
        let x = ((id % SIDE) as f32 - 32.) * 4.;
        let z = ((id / SIDE) as f32 - 32.) * 4.;
        let h = 1. + (id * 17 % 13) as f32 * 0.25;
        scene
            .add(format!("tile-{id}"))
            .at(x, h, z)
            .scale(Vec3::new(1.5, h, 1.5))
            .with(mesh.clone().with_material_id(id as u32));
    }
    scene
        .add("sun")
        .at(10., 20., 8.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    let cameras = ["survey", "flyover"].map(|name| {
        scene
            .add(name)
            .with(Camera::perspective(60., 0.1, 74.))
            .id()
    });
    Ok((scene, cameras))
}

pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut frames = u64::MAX;
    let mut port = None;
    let mut cpu = 256 << 10;
    let mut budget = ResourceBudget {
        geometry_bytes: 256 << 10,
        texture_bytes: 512 << 10,
        upload_bytes_per_frame: 64 << 10,
    };
    while let Some(flag) = args.next() {
        let value = args.next().context("missing argument")?;
        match flag.as_str() {
            "--frames" => frames = value.parse()?,
            "--port" => port = Some(value.parse()?),
            "--cpu" => cpu = value.parse()?,
            "--gpu" => budget.texture_bytes = value.parse()?,
            "--upload" => budget.upload_bytes_per_frame = value.parse()?,
            _ => anyhow::bail!("unknown option {flag}"),
        }
    }
    ensure!(
        cpu >= 16 && budget.upload_bytes_per_frame >= 16,
        "need at least one block"
    );
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    ensure!(
        device
            .features()
            .contains(w::Features::TEXTURE_COMPRESSION_BC),
        "the generated pack needs BC7"
    );
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("world"),
        size: w::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let library = gpu::PipelineLibrary::new(&device);
    let mut pipe = library.scope(|| {
        let mut pipe = LightingPipeline::new(&device, &queue, format, WIDTH, HEIGHT, 512);
        pipe.renderer.occlusion = Some(Occlusion::new(&device));
        pipe.prewarm(false);
        pipe
    });
    let mut manager = ResidencyManager::new(&device, &queue, budget);
    manager.entries.reserve(COUNT);
    manager.order.reserve(COUNT);
    manager.pages.budget = cpu;
    let mut display = DisplayArrays::new(&device, &mut pipe)?;
    let (_pack, images) = Pack::create()?;
    let (mut scene, cameras) = world()?;
    let mut next = RenderList::new();
    let mut inspector = Inspector::new(8);
    let server = web::listen_with_fallback(inspector.hub(), port)?;
    eprintln!("Live DevTools http://{}/ · {COUNT} tiles", server.addr);
    let mut rgba = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    let mut time = Time::default();
    let mut paused = false;
    let mut step = 0u64;
    let mut evicted = 0;
    let mut last = Instant::now();
    for frame in 1..=frames {
        let mut advance = !paused;
        if let Some(request) = inspector.recorder.pending() {
            let result = match request.command {
                Command::Control(action) => {
                    paused = !matches!(action, Action::Resume);
                    advance = !matches!(action, Action::Pause);
                    Ok(json!({"paused":paused}))
                }
                Command::Edit(patch) => devtools::edit(&mut scene, &patch)
                    .map(|_| json!({"edited":true}))
                    .map_err(devtools::Error::msg),
            };
            let _ = request.reply.send(result);
        }
        let start = Instant::now();
        time.delta = start - last;
        time.elapsed += time.delta;
        time.frame = frame;
        last = start;
        step += u64::from(advance);
        for (i, &id) in cameras.iter().enumerate() {
            let angle = step as f32 * 0.012 + i as f32 * 3.;
            let (s, c) = angle.sin_cos();
            let transform = scene.transform_mut(id)?;
            transform.position = Vec3::new(c * 84., 12. + i as f32 * 23., s * 84.);
            transform.look_at(Vec3::new(c * 75. - s * 20., 0., s * 75. + c * 20.), Vec3::Y);
        }
        let active = (step / 90 % 2) as usize;
        let camera = cameras[active];
        let prefetch = step % 90 >= 75;
        if prefetch {
            next.capture(&mut scene, cameras[1 - active], WIDTH, HEIGHT)?;
        }
        pipe.capture_view(&mut scene, camera, &view)?;
        let stats = {
            let mut gpu = gpu::lock_scene(&pipe.scene_gpu);
            manager.begin_frame(&mut gpu.pool);
            let ready = manager.prepare_meshes(
                &mut gpu.pool,
                pipe.list.batches().iter().map(|b| &b.geometry),
            )?;
            projected(&pipe.list, HEIGHT, |row, pixels| {
                if let Some(id) = pipe.list.table.kind_of(row).key.material_id {
                    manager.request_projected(&images[id as usize], pixels);
                }
            });
            // Keep approaching cuts low priority, preferring the visible view.
            if prefetch {
                for &(_, row) in &next.visible {
                    if let Some(id) = next.table.kind_of(row).key.material_id {
                        manager.request(&images[id as usize], 1, 0);
                    }
                }
            }
            let stats = manager.update(&mut gpu.pool)?;
            if !ready {
                queue.submit([]);
                continue;
            }
            stats
        };
        let pages = manager.pages.stats;
        evicted += stats.evicted;
        ensure!(
            pages.bytes <= cpu
                && stats.texture_bytes <= budget.texture_bytes
                && stats.geometry_bytes <= budget.geometry_bytes
                && stats.texture_uploaded + stats.geometry_uploaded
                    <= budget.upload_bytes_per_frame,
            "budget exceeded"
        );
        display.bind(&mut pipe, &manager, &images)?;
        let extract = start.elapsed();
        pipe.render_captured(&queue, &mut scene, camera, &view, |_| {})?;
        let occ = pipe.renderer.poll_occlusion_stats();
        if frame == 1 || frame % 30 == 0 || frame == frames {
            let live = pipe.renderer.culler.live_draws;
            let mut snap = inspector
                .probe
                .capture_scene(&scene, time, camera, &pipe.list)?;
            snap.sample.wall_ms = devtools::ms(time.delta);
            snap.sample.extract_ms = devtools::ms(extract);
            snap.sample.render_ms = devtools::ms(start.elapsed() - extract);
            snap.metric("Assets", COUNT)
                .metric("Visible rows", pipe.list.visible.len())
                .metric("LOD simplified", pipe.list.stats.simplified)
                .metric("Resident", stats.resident)
                .metric("Pending", stats.pending)
                .metric("GPU evictions", evicted)
                .metric("CPU bytes", pages.bytes)
                .metric("CPU cap", cpu)
                .metric("File bytes read", pages.read)
                .metric("CPU evictions", pages.evicted)
                .metric("GPU texture bytes", stats.texture_bytes)
                .metric("GPU texture cap", budget.texture_bytes)
                .metric("Geometry bytes", stats.geometry_bytes)
                .metric(
                    "Upload bytes",
                    stats.geometry_uploaded + stats.texture_uploaded,
                )
                .metric("Bound layers", display.layers.iter().sum::<u32>())
                .metric("GPU culled", occ.skipped)
                .metric("Compacted early", live[0])
                .metric("Compacted late", live[1])
                .metric("Indirect candidates", pipe.whole_batches.len());
            readback::read_texture_rgba(&device, &queue, &target, &mut rgba)?;
            let rgb = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            snap.pixels(devtools::Image::new(WIDTH, HEIGHT, rgb)?);
            inspector.recorder.publish(snap, paused);
            println!(
                "frame {frame}: visible {} LOD {} bound {:?} indirect {} compacted {live:?} GPU evictions {evicted} {stats:?} {pages:?}",
                pipe.list.visible.len(),
                pipe.list.stats.simplified,
                display.layers,
                pipe.whole_batches.len()
            );
        }
    }
    Ok(())
}
