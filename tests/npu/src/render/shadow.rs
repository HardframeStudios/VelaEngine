//! Current-frame contact shadow reconstruction, between ray marching and lighting.
//! Compare the same fitted 3x3 convolution on-device and through ORT. Loopback
//! removes only inference, not packing, the mid-frame fence or the return upload.
use super::{Bench, Config, Mode, Model, ScenarioId, Work};
use anyhow::{Context, Result, ensure};
use half::f16;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{Arc, Mutex, MutexGuard, mpsc},
    time::Instant,
};
use vela::{
    gpu::wgpu::{self as w, BufferUsages as Usage},
    lighting::{
        gpu::LitRenderer,
        gpu_layouts::{create_compute_pipeline, storage_buffer},
    },
    vela_shader::{
        ShaderContract, StageMask, StorageFormat, StorageTextureAccess, compile_glsl_str,
    },
};

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub steps: u32,
    pub reference: u32,
    pub scene: Scene,
    pub kernel: Option<[f32; 2]>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Scene {
    Pbr,
    Terrain,
    Plaza,
    Foliage,
}

impl From<Scene> for ScenarioId {
    fn from(value: Scene) -> Self {
        match value {
            Scene::Pbr => Self::PbrMaterials,
            Scene::Plaza => Self::ManyLights,
            Scene::Terrain => Self::VirtualTerrain,
            Scene::Foliage => Self::OverdrawFoliage,
        }
    }
}

impl Settings {
    pub fn validate(self, width: u32) -> Result<()> {
        ensure!(width.is_multiple_of(2), "FP16 mask needs an even width");
        ensure!(
            self.steps > 0 && self.steps < self.reference && self.reference <= 24,
            "expected 0 < steps < reference steps <= 24"
        );
        if let Some([center, adjacent]) = self.kernel {
            ensure!(
                center >= 0.0 && adjacent >= 0.0 && (center + 8.0 * adjacent - 1.0).abs() < 0.002,
                "expected a non-negative normalized filter"
            );
        }
        Ok(())
    }

    /// Fit a convex combination of the center and its eight neighbors on
    /// separate camera angles. No bias: preserve fully lit and fully dark regions.
    pub fn fit(self, config: &Config) -> Result<Value> {
        let mut bench = config.setup(None)?.bench;
        let [width, height] = config.extent;
        let w = width as usize;
        let mut xy = 0.0;
        let mut xx = 0.0;
        let train = [540, 840, 1260];
        for frame in train {
            let mut mask = |steps| -> Result<Vec<u8>> {
                bench.frame(config, Mode::Shadow(steps), frame, false)?;
                bench.shadow_mask(Mode::Shadow(steps), None)
            };
            let raw = mask(self.steps)?;
            let target = mask(self.reference)?;
            for (strip, truth) in raw
                .windows(3 * w)
                .step_by(w)
                .zip(target[w..].chunks_exact(w))
            {
                for (col, &value) in truth.iter().enumerate().skip(1).take(w - 2) {
                    let center = f64::from(strip[w + col]);
                    let sum = [0, w, w * 2]
                        .into_iter()
                        .map(|row| {
                            strip[row + col - 1..=row + col + 1]
                                .iter()
                                .map(|&p| f64::from(p))
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                    let x = (sum - 9.0 * center) / 8.0;
                    xx += x * x;
                    xy += x * (f64::from(value) - center);
                }
            }
        }
        ensure!(xx > 0.0, "calibration did not see contact shadow edges");
        let alpha = (xy / xx).clamp(0.0, 1.0);
        Ok(
            json!({"shape":[1,1,height,width],"kernel":[1.0-alpha, alpha/8.0],"training_frames":train}),
        )
    }
}

pub struct Shadow(pub Arc<Mutex<Stage>>);

impl Shadow {
    pub fn new(
        renderer: &mut LitRenderer,
        queue: &w::Queue,
        config: &Config,
        model: Option<Model>,
    ) -> Result<Self> {
        let stage = Arc::new(Mutex::new(Stage::new(
            &renderer.device,
            queue,
            config,
            model,
        )?));
        let shared = stage.clone();
        renderer.contact_filter = Some(Box::new(move |encoder, screen| {
            if let Ok(mut stage) = shared.lock()
                && !matches!(stage.mode, Mode::Shadow(_))
            {
                stage.timing = Some(stage.encode(encoder, &screen.contact_view));
            }
        }));
        Ok(Self(stage))
    }

    pub fn lock(&self) -> Result<MutexGuard<'_, Stage>> {
        self.0
            .lock()
            .map_err(|_| anyhow::anyhow!("contact stage poisoned"))
    }
}

pub struct Groups {
    pub view: w::TextureView,
    pub raw: w::BindGroup,
    pub filtered: w::BindGroup,
    pub output: w::BindGroup,
}

pub struct Stage {
    pub mode: Mode,
    pub device: w::Device,
    pub queue: w::Queue,
    pub model: Option<Model>,
    pub pack: w::ComputePipeline,
    pub unpack: w::ComputePipeline,
    pub groups: Option<Groups>,
    pub weights: [w::Buffer; 2],
    pub payload: w::Buffer,
    pub read: w::Buffer,
    pub dispatch: [u32; 2],
    pub send: mpsc::SyncSender<Result<(), w::BufferAsyncError>>,
    pub ready: mpsc::Receiver<Result<(), w::BufferAsyncError>>,
    pub timing: Option<Result<[f64; 2]>>,
}

impl Stage {
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        config: &Config,
        model: Option<Model>,
    ) -> Result<Self> {
        let [w, h] = config.extent;
        let settings = config.shadow.context("missing shadow config")?;
        if let Some(m) = &model {
            let (out, _) = crate::tensor(m.session.outputs())?;
            ensure!(
                m.shape == out && *out == [1, 1, i64::from(h), i64::from(w)],
                "shadow shape mismatch"
            );
            ensure!(settings.kernel.is_some(), "missing calibrated kernel");
        }
        let compile =
            |source, contract: ShaderContract, entry: &str| -> Result<w::ComputePipeline> {
                let shader = compile_glsl_str(source, &[], contract)?;
                let layout = shader.contract.create_bind_group_layout(device, 0, None);
                let module = shader.create_shader_module(device, None);
                Ok(create_compute_pipeline(
                    device, entry, &layout, &module, entry,
                ))
            };
        let cs = StageMask::COMPUTE;
        let pack = compile(
            include_str!("shadow_pack.glsl"),
            ShaderContract::new("shadow_pack")
                .texture_2d(0, 0, "contact_tex", cs, false)
                .storage_rw(0, 1, "data", cs, Some(4))
                .storage_ro(0, 2, "weights", cs, Some(8))
                .compute_entry("pack_cs", [8, 8, 1]),
            "pack_cs",
        )?;
        let unpack = compile(
            include_str!("shadow_unpack.glsl"),
            ShaderContract::new("shadow_unpack")
                .storage_ro(0, 0, "data", cs, Some(4))
                .storage_texture_2d(
                    0,
                    1,
                    "contact_out",
                    cs,
                    StorageFormat::Rgba8Unorm,
                    StorageTextureAccess::WriteOnly,
                )
                .compute_entry("unpack_cs", [8, 8, 1]),
            "unpack_cs",
        )?;
        let weights = [[1.0, 0.0], settings.kernel.unwrap_or([1.0, 0.0])].map(|v| {
            let buffer = storage_buffer(device, "contact weights", 8);
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&v));
            buffer
        });
        let buffer = |label, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: u64::from(w) * u64::from(h) * 2,
                usage,
                mapped_at_creation: false,
            })
        };
        let payload = buffer(
            "contact tensor",
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        let read = buffer("contact readback", Usage::MAP_READ | Usage::COPY_DST);
        let (send, ready) = mpsc::sync_channel(1);
        Ok(Self {
            mode: Mode::Shadow(0),
            device: device.clone(),
            queue: queue.clone(),
            model,
            pack,
            unpack,
            weights,
            payload,
            read,
            groups: None,
            dispatch: [w.div_ceil(16), h.div_ceil(8)],
            send,
            ready,
            timing: None,
        })
    }

    pub fn bind(&mut self, view: &w::TextureView) -> &Groups {
        if self.groups.as_ref().is_some_and(|g| g.view != *view) {
            self.groups = None;
        }
        self.groups.get_or_insert_with(|| {
            let pack = |kernel: &w::Buffer| {
                self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("contact pack"),
                    layout: &self.pack.get_bind_group_layout(0),
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: w::BindingResource::TextureView(view),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: self.payload.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 2,
                            resource: kernel.as_entire_binding(),
                        },
                    ],
                })
            };
            let output = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("contact unpack"),
                layout: &self.unpack.get_bind_group_layout(0),
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: self.payload.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: w::BindingResource::TextureView(view),
                    },
                ],
            });
            Groups {
                view: view.clone(),
                raw: pack(&self.weights[0]),
                filtered: pack(&self.weights[1]),
                output,
            }
        })
    }

    pub fn pack_mask(
        &mut self,
        encoder: &mut w::CommandEncoder,
        view: &w::TextureView,
        filter: bool,
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pack);
        let g = self.bind(view);
        pass.set_bind_group(0, if filter { &g.filtered } else { &g.raw }, &[]);
        pass.dispatch_workgroups(self.dispatch[0], self.dispatch[1], 1);
    }

    pub fn submit_read(&self, mut encoder: w::CommandEncoder) -> Result<()> {
        encoder.copy_buffer_to_buffer(&self.payload, 0, &self.read, 0, self.read.size());
        self.queue.submit([encoder.finish()]);
        let send = self.send.clone();
        self.read.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = send.send(r);
        });
        self.device.poll(w::PollType::wait_indefinitely())?;
        self.ready.recv()??;
        Ok(())
    }

    /// The producer has to finish first. This fence is deliberately part of frame time.
    pub fn encode(
        &mut self,
        encoder: &mut w::CommandEncoder,
        view: &w::TextureView,
    ) -> Result<[f64; 2]> {
        let filter = matches!(self.mode, Mode::GpuFilter);
        self.pack_mask(encoder, view, filter);
        let mut transfer = 0.0;
        let mut infer = 0.0;
        if !filter {
            let start = Instant::now();
            let next = self.device.create_command_encoder(&Default::default());
            self.submit_read(std::mem::replace(encoder, next))?;
            let data = self.read.get_mapped_range(..)?;
            if matches!(self.mode, Mode::Ort) {
                let input = bytemuck::try_cast_slice::<u8, f16>(&data)
                    .map_err(|e| anyhow::anyhow!("mask: {e}"))?;
                let model = self.model.as_mut().context("missing contact model")?;
                let begin = Instant::now();
                let outputs = model.predict(input)?;
                infer = begin.elapsed().as_secs_f64() * 1e3;
                let (_, values) = outputs[0].try_extract_tensor::<f16>()?;
                self.queue
                    .write_buffer(&self.payload, 0, bytemuck::cast_slice(values));
            } else {
                self.queue.write_buffer(&self.payload, 0, &data);
            }
            drop(data);
            self.read.unmap();
            transfer = start.elapsed().as_secs_f64() * 1e3;
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.unpack);
        pass.set_bind_group(
            0,
            &self.groups.as_ref().context("unbound contact mask")?.output,
            &[],
        );
        pass.dispatch_workgroups(self.dispatch[0], self.dispatch[1], 1);
        Ok([transfer, infer])
    }
}

impl Bench {
    /// Inspect the exact texture sampled by lighting, including shadows hidden by ambient light.
    pub fn shadow_mask(&self, mode: Mode, snapshot: Option<&Path>) -> Result<Vec<u8>> {
        let Work::Shadow(filter) = &self.work else {
            return Ok(Vec::new());
        };
        let mut stage = filter.lock()?;
        if matches!(mode, Mode::Shadow(0)) {
            return Ok(vec![0; stage.read.size() as usize / 2]);
        }
        let mut encoder = stage.device.create_command_encoder(&Default::default());
        stage.pack_mask(&mut encoder, &self.pipe.renderer.screen.contact_view, false);
        stage.submit_read(encoder)?;
        let data = stage.read.get_mapped_range(..)?;
        if let Some(path) = snapshot {
            std::fs::write(path, &data)?;
        }
        let mask =
            bytemuck::try_cast_slice::<u8, f16>(&data).map_err(|e| anyhow::anyhow!("mask: {e}"))?;
        let pixels = mask
            .iter()
            .map(|p| (p.to_f32() * 255.0).round() as u8)
            .collect();
        drop(data);
        stage.read.unmap();
        Ok(pixels)
    }
}

pub fn compare(reference: &[Vec<u8>], actual: &[Vec<u8>]) -> Result<Value> {
    let mut iou = 1.0_f64;
    let mut mae = 0.0_f64;
    let mut shadowed = usize::MAX;
    for (a, b) in reference.iter().zip(actual) {
        let (mut low, mut high, mut sum, mut count) = (0_u64, 0_u64, 0_u64, 0_usize);
        for (&x, &y) in a.iter().zip(b) {
            low += u64::from(x.min(y));
            high += u64::from(x.max(y));
            if x >= 128 {
                sum += u64::from(x.abs_diff(y));
                count += 1;
            }
        }
        ensure!(count > 0, "reference has no shadowed pixels");
        iou = iou.min(low as f64 / high as f64);
        mae = mae.max(sum as f64 / (255.0 * count as f64));
        shadowed = shadowed.min(count);
    }
    Ok(json!({"min_soft_iou":iou, "max_shadow_mae":mae, "min_shadowed_pixels":shadowed}))
}
