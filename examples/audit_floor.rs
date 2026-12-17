//! Floor of a submitted frame: submit + wait with no work, with one tiny pass and
//! with many, as the garden submits them. Run:
//! `cargo run --release --example audit_floor`
use anyhow::Result;
use std::time::Instant;
use vela::gpu::wgpu as w;

struct Row {
    label: &'static str,
    passes: usize,
    writes: usize,
    submits: usize,
}

fn main() -> Result<()> {
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("floor"),
        size: 256,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    });
    let target = device
        .create_texture(&w::TextureDescriptor {
            label: Some("floor"),
            size: w::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8Unorm,
            usage: w::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let rows = [
        Row {
            label: "submit([]) + wait",
            passes: 0,
            writes: 0,
            submits: 1,
        },
        Row {
            label: "1 clear pass",
            passes: 1,
            writes: 0,
            submits: 1,
        },
        Row {
            label: "16 clear passes",
            passes: 16,
            writes: 0,
            submits: 1,
        },
        Row {
            label: "16 passes + 20 write_buffer",
            passes: 16,
            writes: 20,
            submits: 1,
        },
        Row {
            label: "16 passes in 2 submits",
            passes: 8,
            writes: 0,
            submits: 2,
        },
    ];
    let mut samples: Vec<[Vec<f64>; 4]> = (0..rows.len())
        .map(|_| std::array::from_fn(|_| Vec::with_capacity(400)))
        .collect();
    for _ in 0..400 {
        for (row, out) in rows.iter().zip(&mut samples) {
            let (mut record, mut finish, mut submit) = (0., 0., 0.);
            let start = Instant::now();
            for _ in 0..row.submits {
                let t = Instant::now();
                for _ in 0..row.writes {
                    queue.write_buffer(&buffer, 0, &[7; 256]);
                }
                let mut encoder = device.create_command_encoder(&Default::default());
                for _ in 0..row.passes {
                    let _ = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(w::RenderPassColorAttachment {
                            view: &target,
                            depth_slice: None,
                            resolve_target: None,
                            ops: w::Operations {
                                load: w::LoadOp::Clear(w::Color::BLACK),
                                store: w::StoreOp::Store,
                            },
                        })],
                        ..Default::default()
                    });
                }
                record += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let commands = (row.passes > 0).then(|| encoder.finish());
                finish += t.elapsed().as_secs_f64();
                let t = Instant::now();
                queue.submit(commands);
                submit += t.elapsed().as_secs_f64();
            }
            device.poll(w::PollType::wait_indefinitely())?;
            let total = start.elapsed().as_secs_f64();
            for (list, v) in out.iter_mut().zip([record, finish, submit, total]) {
                list.push(v * 1e6);
            }
        }
    }
    println!(
        "{:<30} {:>18} {:>18} {:>18} {:>26}",
        "us: min / p50", "record", "finish", "submit", "wall incl. wait"
    );
    for (row, out) in rows.iter().zip(&mut samples) {
        let cell = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            format!("{:.1} / {:.1}", v[0], v[v.len() / 2])
        };
        let [record, finish, submit, total] = out;
        println!(
            "{:<30} {:>18} {:>18} {:>18} {:>26}",
            row.label,
            cell(record),
            cell(finish),
            cell(submit),
            cell(total)
        );
    }
    Ok(())
}
