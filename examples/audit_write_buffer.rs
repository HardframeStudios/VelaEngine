//! Audit PoC (frame path): CPU cost of `queue.write_buffer` per call vs per byte.
//! `cargo run --release --example audit_write_buffer`
//! Each sample = 200 frames; a frame = writes (timed) + `submit([])` (untimed);
//! 40 samples after 5 warm-up; prints microseconds of write_buffer time per frame.
use std::time::Instant;
use vela::gpu::wgpu as w;

pub struct Case {
    pub name: &'static str,
    pub calls: usize,
    pub bytes_per_call: usize,
    pub stride: u64,
}

pub fn run_case(device: &w::Device, queue: &w::Queue, buf: &w::Buffer, c: &Case) -> [f64; 3] {
    let data = vec![7u8; c.bytes_per_call];
    let mut samples = Vec::with_capacity(40);
    for s in 0..45 {
        let mut ns = 0u128;
        for _ in 0..200 {
            let t = Instant::now();
            for i in 0..c.calls {
                queue.write_buffer(buf, i as u64 * c.stride, &data);
            }
            ns += t.elapsed().as_nanos();
            queue.submit([]);
        }
        let _ = device.poll(w::PollType::wait_indefinitely());
        if s >= 5 {
            samples.push(ns as f64 / 1e3 / 200.0);
        }
    }
    samples.sort_by(f64::total_cmp);
    let q = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
    [q(0.5), q(0.1), q(0.9)]
}

fn main() -> anyhow::Result<()> {
    let instance = w::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    let buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("audit write target"),
        size: 4 << 20,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cases = [
        Case {
            name: "4 x 64 B (shadow views, today)",
            calls: 4,
            bytes_per_call: 64,
            stride: 256,
        },
        Case {
            name: "1 x 1024 B (shadow views merged)",
            calls: 1,
            bytes_per_call: 1024,
            stride: 0,
        },
        Case {
            name: "10 x 256 B (all uniforms, today)",
            calls: 10,
            bytes_per_call: 256,
            stride: 256,
        },
        Case {
            name: "1 x 2560 B (all uniforms merged)",
            calls: 1,
            bytes_per_call: 2560,
            stride: 0,
        },
        Case {
            name: "1 x 64 KiB",
            calls: 1,
            bytes_per_call: 65536,
            stride: 0,
        },
        Case {
            name: "1 x 733456 B (instance scatter)",
            calls: 1,
            bytes_per_call: 733_456,
            stride: 0,
        },
    ];
    println!(
        "{:<36} {:>10} {:>10} {:>10}  (us per frame: median p10 p90)",
        "case", "p50", "p10", "p90"
    );
    for c in &cases {
        let [m, lo, hi] = run_case(&device, &queue, &buf, c);
        println!("{:<36} {m:>10.2} {lo:>10.2} {hi:>10.2}", c.name);
    }
    Ok(())
}
