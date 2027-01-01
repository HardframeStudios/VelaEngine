//! Batched blend shapes. One static 1x1 convolution: target weights are input
//! channels, actors are spatial samples, the six deltas per vertex are output
//! channels. A worker overlaps the current pose with capture + prepare. The
//! renderer never reuses a stale pose, even if inference misses its deadline.
use super::Mode;
use crate::Model;
use anyhow::{Context, Result, ensure};
use half::f16;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::Path,
    sync::{Arc, mpsc},
    thread,
    time::Instant,
};
use vela::{
    animation::{BonePalette, MorphTargets, SurfacePoint},
    geometry::{Bounds, ColorHex, Vertex},
    gpu::{
        self,
        skinning::{GpuSkin, SkinMesh, SkinSource, SkinningPipeline},
        wgpu as w,
    },
    lighting::{
        LightingPipeline,
        gpu_layouts::{create_compute_pipeline, storage_buffer, uniform_buffer},
    },
    prelude::{Color, Geometry, Material, Mesh, Scene, Vec3},
    vela_shader::{ShaderContract, StageMask, compile_glsl_str},
};

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub actors: usize,
    pub targets: usize,
    pub active: usize,
    pub rings: u32,
    pub batched_only: bool,
}

pub struct Rig {
    pub geometry: Geometry,
    pub base: Vec<SurfacePoint>,
    pub targets: MorphTargets,
}

impl Config {
    pub fn rig(self) -> Result<Rig> {
        ensure!(
            (1..=512).contains(&self.actors)
                && (1..=1024).contains(&self.targets)
                && (1..=self.targets).contains(&self.active)
                && (4..=64).contains(&self.rings),
            "expected 1..512 actors, 1..1024 targets, 1..targets active and 4..64 rings"
        );
        // A procedural deformable shell, not an animation clip or a pretrained
        // network. Local radial bumps have matching first-order normal deltas.
        let geometry = Geometry::sphere_geometry(0.48, 31, self.rings - 1)?;
        let base: Vec<_> = geometry
            .vertices()
            .iter()
            .map(|v| SurfacePoint {
                position: v.position.into(),
                normal: v.normal.into(),
            })
            .collect();
        let vertices = base.len();
        let mut deltas = Vec::with_capacity(vertices * self.targets);
        for k in 0..self.targets {
            let y = 1.0 - 2.0 * (k as f32 + 0.5) / self.targets as f32;
            let r = (1.0 - y * y).sqrt();
            let (s, c) = (k as f32 * 2.3999631).sin_cos();
            let dir = Vec3::new(c * r, y, s * r);
            deltas.extend(base.iter().map(|point| {
                let n = point.normal;
                let t = n.dot(dir);
                let bump = 0.12 * (12.0 * (t - 1.0)).exp();
                SurfacePoint {
                    position: point.position * bump,
                    normal: (n * t - dir) * (12.0 * bump),
                }
            }));
        }
        Ok(Rig {
            geometry,
            base,
            targets: MorphTargets { vertices, deltas },
        })
    }

    pub fn projection(self, directory: &Path) -> Result<Value> {
        let rig = self.rig()?;
        let data: Vec<_> = rig
            .targets
            .deltas
            .iter()
            .map(|v| Vertex::new(v.position, v.normal))
            .collect();
        fs::write(directory.join("deltas.f32"), bytemuck::cast_slice(&data))?;
        Ok(
            json!({"shape":[1,self.targets,1,self.actors.next_multiple_of(16)],"vertices":rig.targets.vertices}),
        )
    }
}

pub struct Worker {
    pub input: mpsc::SyncSender<Option<Vec<f16>>>,
    pub output: mpsc::Receiver<(Vec<f16>, Result<f64>)>,
    pub handle: Option<thread::JoinHandle<()>>,
}

impl Worker {
    pub fn new(mut model: Model, queue: w::Queue, payload: w::Buffer) -> Result<Self> {
        let (input, pending) = mpsc::sync_channel::<Option<Vec<f16>>>(1);
        let (send, output) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("morph-ort".into())
            .spawn(move || {
                while let Ok(Some(weights)) = pending.recv() {
                    let result = (|| -> Result<f64> {
                        let start = Instant::now();
                        let output = model.predict(&weights)?;
                        let infer_ms = start.elapsed().as_secs_f64() * 1e3;
                        let (_, values) = output[0].try_extract_tensor::<f16>()?;
                        queue.write_buffer(&payload, 0, bytemuck::cast_slice(values));
                        Ok(infer_ms)
                    })();
                    if send.send((weights, result)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            input,
            output,
            handle: Some(handle),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.input.send(None);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub struct Crowd {
    pub params: Config,
    pub rig: Rig,
    pub skins: Vec<GpuSkin>,
    pub palette: BonePalette,
    pub current: Vec<f32>,
    pub previous: Vec<f32>,
    pub input: Vec<f16>,
    pub deformed: Vec<SurfacePoint>,
    pub packed: Vec<Vertex>,
    pub worker: Worker,
    pub batch: w::ComputePipeline,
    pub compressed: w::ComputePipeline,
    pub basis: w::Buffer,
    pub sparse: w::ComputePipeline,
    pub nonzero: Vec<[u32; 2]>,
    pub generation: u64,
    pub unpack: w::ComputePipeline,
    pub layout: w::BindGroupLayout,
    pub shape: w::Buffer,
    pub payload: w::Buffer,
    pub binding: Option<(w::Buffer, w::BindGroup)>,
}

impl Crowd {
    pub fn new(
        params: Config,
        pipe: &LightingPipeline,
        queue: &w::Queue,
        scene: &mut Scene,
        model: Model,
    ) -> Result<Self> {
        let rig = params.rig()?;
        let vertices = rig.targets.vertices;
        let Config {
            actors, targets, ..
        } = params;
        let stride = actors.next_multiple_of(16);
        let (out, _) = crate::tensor(model.session.outputs())?;
        ensure!(
            *model.shape == [1, targets as i64, 1, stride as i64]
                && *out == [1, (vertices * 6) as i64, 1, stride as i64],
            "morph model shape mismatch"
        );
        let device = &pipe.renderer.device;
        let mesh = Arc::new(SkinMesh::new(
            device,
            Arc::new(SkinningPipeline::new(device)),
            SkinSource {
                geometry: &rig.geometry,
                bounds: Bounds {
                    center: Vec3::ZERO,
                    half_size: Vec3::splat(0.85),
                },
                influences: &[],
                bones: 0,
                morphs: Some(&rig.targets),
            },
        )?);
        let mut skins = Vec::with_capacity(actors);
        let mut gpu = gpu::lock_scene(&pipe.scene_gpu);
        // A pool repack changes slot order, including slots allocated *before*
        // the growth. Reserve the complete plaza and all actors first.
        let mut reserve = gpu::PoolReserve {
            vertices: (actors * vertices) as u64,
            indices: (actors * rig.geometry.indices().len()) as u64,
            ..Default::default()
        };
        let mut seen = HashSet::with_capacity(scene.iter::<Mesh>().count());
        for (_, m) in scene.iter::<Mesh>() {
            let g = m.geometry();
            if seen.insert(g.key()) {
                reserve.vertices += g.vertices().len() as u64;
                reserve.indices += g.indices().len() as u64;
            }
        }
        gpu.pool.reserve(device, queue, reserve)?;
        let generation = gpu.pool.generation;
        let columns = ((actors as f32 * 1.5).sqrt().ceil() as usize).min(24);
        for actor in 0..actors {
            let skin = GpuSkin::from_mesh(device, mesh.clone());
            // All methods update these very same slots in the real pool.
            gpu.pool.ensure_base(device, queue, &skin.geometry)?;
            let slot = gpu
                .pool
                .slot(skin.geometry.key())
                .context("missing morph slot")?;
            ensure!(
                slot.base_vertex as usize == actor * vertices,
                "noncontiguous morph slots"
            );
            let x = (actor % columns) as f32 - (columns - 1) as f32 * 0.5;
            let z = (actor / columns) as f32 - (actors.div_ceil(columns) - 1) as f32 * 0.5;
            let material = Material::metal(Color::hex(0x53ced6), 0.32);
            scene
                .add("animated shell")
                .at(x * 1.15, 2.1, z * 1.15)
                .with(Mesh::new(skin.geometry.clone(), material));
            skins.push(skin);
        }
        drop(gpu);
        let contract = ShaderContract::new("morph")
            .uniform(0, 0, "shape", StageMask::COMPUTE, Some(16))
            .storage_ro(0, 1, "source", StageMask::COMPUTE, Some(16))
            .storage_ro(0, 2, "payload", StageMask::COMPUTE, Some(4))
            .storage_rw(0, 3, "vertices", StageMask::COMPUTE, Some(4))
            .storage_ro(0, 4, "basis", StageMask::COMPUTE, Some(4))
            .compute_entry("morph_batch_cs", [64, 1, 1])
            .compute_entry("morph_packed_cs", [64, 1, 1])
            .compute_entry("morph_sparse_cs", [64, 1, 1])
            .compute_entry("morph_unpack_cs", [64, 1, 1]);
        let compiled = compile_glsl_str(include_str!("morph.glsl"), &[], contract)?;
        let module = compiled.create_shader_module(device, None);
        let layout = compiled.contract.create_bind_group_layout(device, 0, None);
        let batch = create_compute_pipeline(device, "batch", &layout, &module, "morph_batch_cs");
        let compressed =
            create_compute_pipeline(device, "packed", &layout, &module, "morph_packed_cs");
        // A fair half-precision control: upload the same basis once, keep all
        // deltas GPU-resident and accumulate in FP32 without vendor extensions.
        let mut halves = Vec::with_capacity(vertices * targets * 6);
        for delta in &rig.targets.deltas {
            halves.extend(delta.position.to_array().map(f16::from_f32));
            halves.extend(delta.normal.to_array().map(f16::from_f32));
        }
        let basis = storage_buffer(device, "FP16 morph basis", (halves.len() * 2) as u64);
        queue.write_buffer(&basis, 0, bytemuck::cast_slice(&halves));
        let sparse = create_compute_pipeline(device, "sparse", &layout, &module, "morph_sparse_cs");
        let unpack = create_compute_pipeline(device, "unpack", &layout, &module, "morph_unpack_cs");
        let shape = uniform_buffer(device, "morph shape", 16);
        let info = [
            vertices as u32,
            actors as u32,
            targets as u32,
            stride as u32,
        ];
        queue.write_buffer(&shape, 0, bytemuck::cast_slice(&info));
        let capacity = (vertices * 6 * 2)
            .max(targets * 4)
            .max((params.active + 1) * 8)
            * stride;
        let payload = storage_buffer(device, "weights or deltas", capacity as u64);
        let worker = Worker::new(model, queue.clone(), payload.clone())?;
        Ok(Self {
            params,
            rig,
            skins,
            palette: BonePalette::new(0),
            current: vec![0.0; targets * stride],
            previous: vec![0.0; targets * stride],
            input: vec![f16::ZERO; targets * stride],
            deformed: vec![SurfacePoint::default(); vertices],
            packed: Vec::with_capacity(actors * vertices),
            worker,
            batch,
            compressed,
            basis,
            sparse,
            nonzero: Vec::with_capacity(actors * (params.active + 1)),
            generation,
            unpack,
            layout,
            shape,
            payload,
            binding: None,
        })
    }

    // Pose authoring is shared setup included in wall_ms. Conversion and
    // transpose of the actor-major FP32 weights also count towards frame_ms.
    pub fn animate(&mut self, step: usize) {
        let Config {
            actors,
            targets,
            active,
            ..
        } = self.params;
        std::mem::swap(&mut self.current, &mut self.previous);
        let scale = (24.0 / active as f32).sqrt().min(1.0);
        for (a, pose) in self
            .current
            .chunks_exact_mut(targets)
            .take(actors)
            .enumerate()
        {
            for (k, value) in pose.iter_mut().enumerate() {
                *value = if (k + 17 * a) % targets < active {
                    let phase = a as f32 * 2.31 + k as f32 * 1.72;
                    scale * (phase + step as f32 * (0.025 + (k % 9) as f32 * 0.013)).sin()
                } else {
                    0.0
                };
            }
        }
        if step == 0 {
            self.previous.copy_from_slice(&self.current);
        }
    }

    pub fn start(&mut self) -> Result<()> {
        let stride = self.params.actors.next_multiple_of(16);
        for (k, row) in self.input.chunks_exact_mut(stride).enumerate() {
            for (v, pose) in row
                .iter_mut()
                .zip(self.current.chunks_exact(self.params.targets))
            {
                *v = f16::from_f32(pose[k]);
            }
        }
        self.worker
            .input
            .send(Some(std::mem::take(&mut self.input)))?;
        Ok(())
    }

    pub fn blend_cpu(&mut self) -> Result<()> {
        self.packed.clear();
        for pose in self
            .current
            .chunks_exact(self.params.targets)
            .take(self.params.actors)
        {
            self.rig
                .targets
                .apply(pose, &self.rig.base, &mut self.deformed)?;
            self.packed.extend(
                self.deformed
                    .iter()
                    .map(|p| Vertex::new(p.position, p.normal)),
            );
        }
        Ok(())
    }

    /// Check every output, including occluded vertices, outside the frame timer.
    pub fn error(&mut self, pipe: &LightingPipeline, queue: &w::Queue) -> Result<[f32; 2]> {
        self.blend_cpu()?;
        let device = &pipe.renderer.device;
        let size = std::mem::size_of_val(self.packed.as_slice()) as u64;
        let read = device.create_buffer(&w::BufferDescriptor {
            label: Some("morph validation"),
            size,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &gpu::lock_scene(&pipe.scene_gpu).pool.vertices,
            0,
            &read,
            0,
            size,
        );
        queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::sync_channel(1);
        read.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        let data = read.get_mapped_range(..)?;
        let result = bytemuck::try_cast_slice::<u8, Vertex>(&data)
            .map_err(|e| anyhow::anyhow!("invalid vertex buffer: {e}"))?;
        let mut dp = 0.0_f32;
        let mut dn = 0.0_f32;
        for (expected, got) in self.packed.iter().zip(result) {
            let p = Vec3::from(got.position);
            let n = Vec3::from(got.normal);
            ensure!(p.is_finite() && n.is_finite(), "non-finite morph output");
            dp = dp.max(p.distance(expected.position.into()));
            dn = dn.max(n.distance(expected.normal.into()));
        }
        Ok([dp, dn])
    }

    pub fn encode(
        &mut self,
        mode: Mode,
        pipe: &LightingPipeline,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
    ) -> Result<f64> {
        let gpu = gpu::lock_scene(&pipe.scene_gpu);
        let pool = &gpu.pool;
        ensure!(
            pool.generation == self.generation,
            "fixture pool moved after reservation"
        );
        let device = &pipe.renderer.device;
        let Config {
            actors, targets, ..
        } = self.params;
        let mut infer_ms = 0.0;
        match mode {
            Mode::Simd => {
                self.blend_cpu()?;
                queue.write_buffer(&pool.vertices, 0, bytemuck::cast_slice(&self.packed));
            }
            Mode::GpuSkin => {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let pairs = self
                    .current
                    .chunks_exact(targets)
                    .zip(self.previous.chunks_exact(targets));
                for (skin, (now, old)) in self.skins.iter_mut().zip(pairs) {
                    skin.encode_pass(device, queue, &mut pass, pool, &self.palette, [now, old])?;
                }
            }
            Mode::GpuBatch | Mode::GpuPacked | Mode::GpuSparse | Mode::Ort => {
                let (pipeline, lanes) = if matches!(mode, Mode::GpuSparse) {
                    // Real FP32 weights in, compact (target, weight) pairs out.
                    // No hint about which indices are active reaches the shader.
                    self.nonzero.clear();
                    let slots = self.params.active + 1;
                    for pose in self.current.chunks_exact(targets).take(actors) {
                        let start = self.nonzero.len();
                        self.nonzero.push([slots as u32, 0]);
                        self.nonzero.extend(
                            pose.iter()
                                .enumerate()
                                .filter(|&(_, w)| *w != 0.0)
                                .map(|(k, w)| [k as u32, w.to_bits()]),
                        );
                        let used = self.nonzero.len() - start;
                        ensure!(used <= slots, "active weight budget exceeded");
                        self.nonzero[start][1] = used as u32;
                        self.nonzero.resize(start + slots, [0; 2]);
                    }
                    queue.write_buffer(&self.payload, 0, bytemuck::cast_slice(&self.nonzero));
                    (&self.sparse, 1)
                } else if matches!(mode, Mode::Ort) {
                    let (input, result) = self.worker.output.recv()?;
                    self.input = input;
                    infer_ms = result?;
                    (&self.unpack, 2)
                } else {
                    queue.write_buffer(&self.payload, 0, bytemuck::cast_slice(&self.current));
                    let pipeline = if matches!(mode, Mode::GpuPacked) {
                        &self.compressed
                    } else {
                        &self.batch
                    };
                    (pipeline, 4)
                };
                if self
                    .binding
                    .as_ref()
                    .is_some_and(|(buf, _)| buf != &pool.vertices)
                {
                    self.binding = None;
                }
                let (_, group) = self.binding.get_or_insert_with(|| {
                    let buffers = [
                        &self.shape,
                        &self.skins[0].source,
                        &self.payload,
                        &pool.vertices,
                        &self.basis,
                    ];
                    let entries: [_; 5] = std::array::from_fn(|i| w::BindGroupEntry {
                        binding: i as u32,
                        resource: buffers[i].as_entire_binding(),
                    });
                    let group = device.create_bind_group(&w::BindGroupDescriptor {
                        label: Some("morph"),
                        layout: &self.layout,
                        entries: &entries,
                    });
                    (pool.vertices.clone(), group)
                });
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &*group, &[]);
                pass.dispatch_workgroups(
                    self.rig.targets.vertices.div_ceil(64) as u32,
                    actors.div_ceil(lanes) as u32,
                    1,
                );
            }
            _ => anyhow::bail!("wrong mode for morph experiment"),
        }
        Ok(infer_ms)
    }
}
