//! Shared native application loop, recorder and agent transports.
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
#[path = "native.rs"]
pub mod native;
use crate::common::*;
use anyhow::Context;
use std::{
    thread,
    time::{Duration, Instant},
};
use vela::{devtools::*, prelude::*, software::ShadowMap};

pub const WIDTH: u32 = 768;
pub const HEIGHT: u32 = 432;
pub const SHADOW_SIZE: u32 = 512;

pub fn run(title: &str, mut garden: Garden) -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut stdio = false;
    let mut web = false;
    let mut frames = None;
    let mut port = web::DEFAULT_PORT;
    let mut headless = false;
    let mut capacity = 90;
    let mut paused = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stdio" => stdio = true,
            "--headless" => headless = true,
            "--web" => web = true,
            "--paused" => paused = true,
            "--frames" => {
                frames = Some(args.next().context("missing frame count")?.parse::<u64>()?)
            }
            "--history" => capacity = args.next().context("missing capacity")?.parse()?,
            "--port" => port = args.next().context("missing port")?.parse()?,
            _ => anyhow::bail!(
                "Usage: {} [--port N] [--history N] [--headless] [--paused] [--stdio [--web]] [--frames N]",
                env!("CARGO_CRATE_NAME")
            ),
        }
    }
    if capacity == 0 || frames == Some(0) || ((paused || web || stdio) && frames.is_some()) {
        anyhow::bail!(
            "use positive counts; --frames cannot be combined with --paused, --stdio or --web"
        );
    }
    let mut shadow = ShadowMap::new(SHADOW_SIZE)?;
    let mut canvas = Canvas::new(WIDTH, HEIGHT)?;
    let mut inspector = Inspector::new(capacity);
    inspector.set_paused(paused);
    inspector.probe.watch::<Spin>(|s| json!({"rad_s":s.0}));
    let dt = Duration::from_secs_f64(1. / 30.);
    let mut update = |inspector: &mut Inspector| -> Result<bool> {
        inspector.update(&mut garden.app, dt, |app, probe| -> Result<Frame> {
            let scene = &app.world.scene;
            let start = Instant::now();
            garden.view.extract(scene, garden.camera, WIDTH, HEIGHT)?;
            garden
                .shadows
                .extract(scene, garden.sun, SHADOW_SIZE, SHADOW_SIZE)?;
            let extract_ms = ms(start.elapsed());
            let start = Instant::now();
            shadow.update(&garden.shadows);
            canvas.render_lit(&garden.view, garden.light, CLEAR, Some(&shadow));
            let render_ms = ms(start.elapsed());
            let mut frame = probe.capture(&app.world, garden.camera, &garden.view)?;
            frame.sample.extract_ms = extract_ms;
            frame.sample.render_ms = render_ms;
            frame
                .pixels(Image::new(WIDTH, HEIGHT, canvas.pixels().to_vec())?)
                .metric("Application", title)
                .metric("Backend", "Vela software")
                .metric("Light direction", garden.light.direction.to_array())
                .metric("Shadow map", format!("{SHADOW_SIZE} × {SHADOW_SIZE}"))
                .metric("Shadow draws", garden.shadows.batches().len())
                .metric("Shadow triangles", garden.shadows.stats().triangles);
            Ok(frame)
        })
    };
    // Publish before accepting initialize so even an immediate tools/call has a scene.
    update(&mut inspector)?;
    let hub = inspector.hub();
    let _panel = if web || (!stdio && frames.is_none()) {
        let server = web::listen(hub.clone(), port).with_context(|| {
            format!("cannot bind 127.0.0.1:{port} (use --port 0 for a free port)")
        })?;
        eprintln!("Interface: http://{}/", server.addr);
        eprintln!("MCP: http://{}/mcp", server.addr);
        Some(server)
    } else {
        None
    };
    let bridge = if stdio {
        let hub = hub.clone();
        Some(thread::spawn(move || {
            mcp::serve(hub, std::io::stdin().lock(), std::io::stdout().lock())
        }))
    } else {
        None
    };
    let stopped = || bridge.as_ref().is_some_and(|handle| handle.is_finished());
    if frames.is_none() && !headless {
        #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
        native::run(title, &mut inspector, &mut update, &stopped, dt)?;
        #[cfg(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))]
        anyhow::bail!("native presentation requires a desktop OS");
    } else {
        let mut last = Instant::now();
        let mut reported = last;
        while frames.is_none_or(|limit| inspector.recorder.sequence < limit) && !stopped() {
            if frames.is_none() {
                let interval = if inspector.paused {
                    Duration::from_millis(6)
                } else {
                    dt
                };
                thread::sleep(interval.saturating_sub(last.elapsed()));
            }
            last = Instant::now();
            if update(&mut inspector)? && reported.elapsed() >= Duration::from_secs(2) && !stdio {
                report(&hub);
                reported = last;
            }
        }
    }
    if !stdio {
        report(&hub);
    }
    if let Some(handle) = bridge
        && handle.is_finished()
    {
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("MCP thread failed"))??;
    }
    Ok(())
}

pub fn report(hub: &Hub) {
    let history = hub.history.read().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = history.frames.back() {
        let n = history.frames.len() as f64;
        let intervals = history
            .frames
            .iter()
            .filter(|f| f.sample.wall_ms > 0.)
            .count()
            .max(1) as f64;
        let mean = |value: fn(&Sample) -> f64| {
            history.frames.iter().map(|f| value(&f.sample)).sum::<f64>() / n
        };
        eprintln!(
            "#{} · {} objects · {} tris · {:.2} ms wall · {:.3} step · {:.3} view · {:.2} render · {:.3} capture ({} samples)",
            f.sample.capture,
            f.sample.objects,
            f.sample.triangles,
            mean(|s| s.wall_ms) * n / intervals,
            mean(|s| s.step_ms),
            mean(|s| s.extract_ms),
            mean(|s| s.render_ms),
            mean(|s| s.capture_ms),
            n
        );
    }
}
