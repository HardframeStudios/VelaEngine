//! Bound latency: a single readback, no queued or duplicated predictions.
//! Only this helper thread touches the pipes; no frame waits in async mode.
use super::{HEIGHT, WIDTH};
use crate::outdoor_fields::Worker;
use anyhow::{Context, Result, ensure};
use std::{
    io::{Read, Write},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
    time::Duration,
};
use vela::gpu::wgpu as w;

pub const ROW: u32 = WIDTH * 4;
pub const BYTES: usize = (ROW * HEIGHT) as usize;

pub struct Job {
    pub mapped: Result<(), w::BufferAsyncError>,
    pub image: Vec<u8>,
}

pub struct Link {
    pub child: Worker,
    pub readback: w::Buffer,
    pub jobs: SyncSender<Job>,
    pub results: Receiver<Result<Vec<u8>>>,
    pub idle: Option<Vec<u8>>,
    pub submitted: u64,
}

impl Link {
    /// As with `vela-npu` itself, only supply requests from a trusted lab run:
    /// the request specifies native runtime and provider library paths.
    pub fn new(device: &w::Device, request: &str) -> Result<Self> {
        let child = Worker::launch(request, "--sci-stream")?;
        let readback = device.create_buffer(&w::BufferDescriptor {
            label: Some("SCI RGB readback"),
            size: BYTES as u64,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (jobs, incoming) = mpsc::sync_channel::<Job>(1);
        let (replies, results) = mpsc::sync_channel(1);
        let mut link = Self {
            child,
            readback,
            jobs,
            results,
            idle: None,
            submitted: 0,
        };
        let mut input = link.child.0.stdin.take().context("missing SCI input")?;
        let mut output = link.child.0.stdout.take().context("missing SCI output")?;
        let read = link.readback.clone();
        std::thread::Builder::new()
            .name("SCI bridge".into())
            .spawn(move || {
                let mut serve = || -> Result<()> {
                    let mut hello = [0; 4];
                    output
                        .read_exact(&mut hello)
                        .context("SCI startup failed")?;
                    ensure!(&hello == b"SCI1", "unexpected SCI protocol");
                    replies.send(Ok(vec![0; BYTES * 2])).context("SCI closed")?;
                    while let Ok(Job { mapped, mut image }) = incoming.recv() {
                        mapped?;
                        let written = input.write_all(&read.get_mapped_range(..)?);
                        read.unmap();
                        written?;
                        output.read_exact(&mut image)?;
                        replies.send(Ok(image)).context("SCI closed")?;
                    }
                    Ok(())
                };
                if let Err(error) = serve() {
                    let _ = replies.send(Err(error));
                }
            })?;
        link.idle = Some(link.results.recv_timeout(Duration::from_secs(60))??);
        Ok(link)
    }

    pub fn submit(&mut self, encoder: &mut w::CommandEncoder, input: &w::Texture, frame: u64) {
        let Some(image) = self.idle.take() else {
            return;
        };
        self.submitted = frame;
        encoder.copy_texture_to_buffer(
            input.as_image_copy(),
            w::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: w::TexelCopyBufferLayout {
                    bytes_per_row: Some(ROW),
                    ..Default::default()
                },
            },
            input.size(),
        );
        let jobs = self.jobs.clone();
        encoder.map_buffer_on_submit(&self.readback, w::MapMode::Read, .., move |mapped| {
            let _ = jobs.try_send(Job { mapped, image });
        });
    }

    pub fn receive(&mut self, queue: &w::Queue, light: &w::Texture, wait: bool) -> Result<bool> {
        if self.idle.is_some() {
            return Ok(false);
        }
        let image = if wait {
            self.results.recv_timeout(Duration::from_secs(10))??
        } else {
            match self.results.try_recv() {
                Ok(image) => image?,
                Err(TryRecvError::Empty) => return Ok(false),
                Err(error) => return Err(error.into()),
            }
        };
        queue.write_texture(
            light.as_image_copy(),
            &image,
            w::TexelCopyBufferLayout {
                bytes_per_row: Some(ROW * 2),
                ..Default::default()
            },
            light.size(),
        );
        self.idle = Some(image);
        Ok(true)
    }
}
