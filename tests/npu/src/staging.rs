//! Synchronous GPU → host inference → GPU. The same GPU copies produce the
//! source and consume the result on both paths, so even a mapped buffer has
//! to synchronize with real GPU work. This is not zero-copy inside the EP.
use crate::{Case, Model};
use anyhow::{Result, ensure};
use bytemuck::{Pod, cast_slice, try_cast_slice};
use ort::value::PrimitiveTensorElementType;
use serde_json::{Value, json};
use std::{fs, sync::mpsc};
use vela::gpu::{self, wgpu as w};
use w::{BufferUsages as Usage, util::DeviceExt};

pub struct Bridge {
    pub device: w::Device,
    pub queue: w::Queue,
    pub seed: w::Buffer,
    pub readback: w::Buffer,
    pub send: mpsc::SyncSender<Result<(), w::BufferAsyncError>>,
    pub done: mpsc::Receiver<Result<(), w::BufferAsyncError>>,
}

impl Bridge {
    pub fn map(&self, buffer: &w::Buffer, size: u64, mode: w::MapMode) -> Result<()> {
        let send = self.send.clone();
        buffer.slice(..size).map_async(mode, move |result| {
            let _ = send.send(result);
        });
        self.device.poll(w::PollType::wait_indefinitely())?;
        self.done.recv()??;
        Ok(())
    }

    pub fn bench<T: PrimitiveTensorElementType + Pod + std::fmt::Debug>(
        &self,
        case: &Case,
        model: &mut Model,
        expected: &[u8],
        mapped: bool,
    ) -> Result<Value> {
        let primary = |label, size, map| {
            self.device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size,
                usage: Usage::STORAGE
                    | Usage::COPY_DST
                    | Usage::COPY_SRC
                    | if mapped { map } else { Usage::empty() },
                mapped_at_creation: false,
            })
        };
        let source = primary("vela-npu source", self.seed.size(), Usage::MAP_READ);
        let target = primary("vela-npu target", expected.len() as u64, Usage::MAP_WRITE);
        let read = if mapped { &source } else { &self.readback };
        let mut run = |predict: bool| {
            let mut producer = self.device.create_command_encoder(&Default::default());
            producer.copy_buffer_to_buffer(&self.seed, 0, &source, 0, source.size());
            if !mapped {
                producer.copy_buffer_to_buffer(&source, 0, read, 0, source.size());
            }
            self.queue.submit([producer.finish()]);
            self.map(read, source.size(), w::MapMode::Read)?;
            let view = read.slice(..source.size()).get_mapped_range()?;
            // The control uses the saved result, not a second model or a CPU memcpy of the input.
            let results;
            let bytes = if predict {
                let input = try_cast_slice::<u8, T>(&view)
                    .map_err(|e| anyhow::anyhow!("unaligned readback: {e}"))?;
                results = model.predict(input)?;
                cast_slice(results[0].try_extract_tensor::<T>()?.1)
            } else {
                expected
            };
            drop(view);
            read.unmap();
            if mapped {
                self.map(&target, target.size(), w::MapMode::Write)?;
                target.get_mapped_range_mut(..)?.copy_from_slice(bytes);
                target.unmap();
            } else {
                self.queue.write_buffer(&target, 0, bytes);
            }
            let mut consumer = self.device.create_command_encoder(&Default::default());
            consumer.copy_buffer_to_buffer(&target, 0, &self.readback, 0, target.size());
            self.queue.submit([consumer.finish()]);
            self.device.poll(w::PollType::wait_indefinitely())?;
            Ok(())
        };
        let round_trip = case.time(|| run(true))?;
        // Check actual consumed bytes outside the timed region, before the control.
        self.map(&self.readback, target.size(), w::MapMode::Read)?;
        ensure!(
            *self.readback.slice(..target.size()).get_mapped_range()? == *expected,
            "GPU round trip changed output"
        );
        self.readback.unmap();
        let copy_only = case.time(|| run(false))?;
        Ok(json!({"round_trip": round_trip, "copy_only": copy_only}))
    }
}

pub fn measure<T: PrimitiveTensorElementType + Pod + std::fmt::Debug>(
    case: &Case,
    input: &[T],
    model: &mut Model,
) -> Result<Value> {
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let mut descriptor = gpu::device_descriptor(&adapter);
    let optional = adapter.features() & w::Features::MAPPABLE_PRIMARY_BUFFERS;
    descriptor.required_features |= optional;
    let (device, queue) = gpu::block_on(adapter.request_device(&descriptor))?;
    let expected = fs::read(&case.output)?;
    let input = cast_slice(input);
    let size = input.len().max(expected.len()) as u64;
    ensure!(
        size <= device.limits().max_buffer_size,
        "tensor exceeds GPU buffer limit"
    );
    for len in [input.len(), expected.len()] {
        ensure!(
            (len as u64).is_multiple_of(w::COPY_BUFFER_ALIGNMENT),
            "unaligned copy size"
        );
    }
    let seed = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("vela-npu seed"),
        contents: input,
        usage: Usage::COPY_SRC,
    });
    let readback = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela-npu readback"),
        size,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let (send, done) = mpsc::sync_channel(1);
    let bridge = Bridge {
        device,
        queue,
        seed,
        readback,
        send,
        done,
    };
    let staged = bridge.bench::<T>(case, model, &expected, false)?;
    let mapped = if optional.is_empty() {
        Value::Null
    } else {
        bridge.bench::<T>(case, model, &expected, true)?
    };
    Ok(
        json!({"adapter": info.name, "backend": format!("{:?}", info.backend),
        "read_bytes": input.len(), "write_bytes": expected.len(), "staged": staged, "mapped": mapped}),
    )
}
