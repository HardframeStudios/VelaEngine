use super::*;
use std::{num::NonZeroU32, time::Duration};
use vela::{
    audio::output::{Output, cpal},
    devtools::{Action, Command, Frame, Inspector, json, softbuffer, web},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{MouseButton, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        window::{Window, WindowId},
    },
};

pub fn listen(music: Option<&str>, gates: [bool; 3]) -> Result<(Lab, cpal::Stream)> {
    let output = Output::system()?;
    let rate = output.config.sample_rate();
    let (tx, pulse) = Music::channel(rate as usize / 2);
    let mut mixer = Mixer::new(rate, 0);
    mixer.music.push(pulse);
    if let Some(path) = music {
        #[cfg(any(
            feature = "audio-wav",
            feature = "audio-vorbis",
            feature = "audio-opus",
            feature = "audio-flac"
        ))]
        {
            let (mut track, worker) =
                vela::audio::decode::Decoder::open(path)?.stream(rate, rate as usize)?;
            track.gain = 0.15;
            mixer.music.push(track);
            std::thread::spawn(move || {
                if let Ok(Err(err)) = worker.join() {
                    eprintln!("stream: {err}");
                }
            });
        }
        #[cfg(not(any(
            feature = "audio-wav",
            feature = "audio-vorbis",
            feature = "audio-opus",
            feature = "audio-flac"
        )))]
        anyhow::bail!("enable the audio codec feature for {path}");
    }
    let lab = Lab::new(rate, Some(tx), gates)?;
    let stream = output.play(
        move |block| mixer.render(block),
        |err| eprintln!("audio: {err}"),
    )?;
    Ok((lab, stream))
}
pub struct Host {
    pub lab: Lab,
    pub image: Vec<u32>,
    pub inspector: Inspector,
    pub surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    pub window: Option<Arc<Window>>,
    pub pointer: [usize; 2],
    pub clock: Instant,
    pub phase: f32,
    pub frames: Option<u64>,
    pub count: u64,
    pub error: Option<anyhow::Error>,
}
impl Host {
    pub fn open(&mut self, events: &ActiveEventLoop) -> Result<()> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("Vela / Echo Labyrinth")
                    .with_inner_size(PhysicalSize::new(SIZE[0] as u32, SIZE[1] as u32)),
            )?,
        );
        let context =
            softbuffer::Context::new(window.clone()).map_err(|e| anyhow::anyhow!("{e}"))?;
        self.surface = Some(
            softbuffer::Surface::new(&context, window.clone())
                .map_err(|e| anyhow::anyhow!("{e}"))?,
        );
        window.request_redraw();
        self.window = Some(window);
        self.clock = Instant::now();
        Ok(())
    }
    pub fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        let Some(win) = &self.window else {
            return Ok(());
        };
        let size = win.inner_size();
        let (w, h) = (size.width as usize, size.height as usize);
        if matches!(event, WindowEvent::CloseRequested) {
            events.exit();
            return Ok(());
        }
        if w == 0 || h == 0 {
            return Ok(());
        }
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                self.pointer = [
                    position.x as usize * SIZE[0] / w,
                    position.y as usize * SIZE[1] / h,
                ]
            }
            WindowEvent::MouseInput { state, button, .. } if state.is_pressed() => {
                let p = [
                    self.pointer[0].wrapping_sub(view::LEFT) / view::SCALE,
                    self.pointer[1].wrapping_sub(view::TOP) / view::SCALE,
                ];
                if !matches!(button, MouseButton::Left | MouseButton::Right)
                    || !self.lab.place(p, button == MouseButton::Right)
                {
                    return Ok(());
                }
                self.lab.simulate();
                self.phase = 0.;
                self.clock = Instant::now();
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                let PhysicalKey::Code(key) = event.physical_key else {
                    return Ok(());
                };
                match key {
                    KeyCode::Escape => events.exit(),
                    KeyCode::Space => self.inspector.set_paused(!self.inspector.paused),
                    KeyCode::Digit1
                    | KeyCode::Digit2
                    | KeyCode::Digit3
                    | KeyCode::KeyD
                    | KeyCode::KeyA
                    | KeyCode::Backspace => {
                        let lab = &mut self.lab;
                        match key {
                            KeyCode::Digit1 => lab.gates[0] ^= true,
                            KeyCode::Digit2 => lab.gates[1] ^= true,
                            KeyCode::Digit3 => lab.gates[2] ^= true,
                            KeyCode::KeyD => lab.gates = [!lab.gates.iter().all(|&g| g); 3],
                            KeyCode::KeyA => lab.soft ^= true,
                            _ => {
                                lab.source = maze::SOURCE;
                                lab.probe = maze::PROBE;
                                lab.gates = [false; 3];
                                lab.soft = false;
                                lab.dry = false;
                            }
                        }
                        lab.simulate();
                        self.phase = 0.;
                        self.clock = Instant::now();
                    }
                    KeyCode::KeyH | KeyCode::KeyR => {
                        if key == KeyCode::KeyH {
                            self.lab.dry = !self.lab.dry;
                            self.lab.monitor();
                        } else {
                            self.lab.play();
                        }
                        self.phase = 0.;
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = self
                    .clock
                    .elapsed()
                    .max(Duration::from_micros(1))
                    .as_secs_f32();
                self.clock = Instant::now();
                let req = self.inspector.recorder.pending();
                let mut step = false;
                if let Some(request) = &req
                    && let Command::Control(action) = &request.command
                {
                    self.inspector.set_paused(!matches!(action, Action::Resume));
                    step = matches!(action, Action::Step);
                }
                if step {
                    self.phase += STRIDE as f32;
                } else if !self.inspector.paused {
                    self.phase += dt.min(0.1) * 300.;
                }
                if self.phase >= STEPS as f32 {
                    self.phase = 0.;
                    self.lab.play();
                }
                let tick = self.phase as usize;
                let image = &mut self.image;
                view::draw(&self.lab, tick, dt.recip(), self.lab.tx.is_none(), image);
                let surface = self.surface.as_mut().context("surface")?;
                surface
                    .resize(
                        NonZeroU32::new(size.width).context("width")?,
                        NonZeroU32::new(size.height).context("height")?,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut buffer = surface.buffer_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
                if [w, h] == SIZE {
                    buffer.copy_from_slice(image);
                } else {
                    for (y, row) in buffer.chunks_exact_mut(w).enumerate() {
                        for (x, c) in row.iter_mut().enumerate() {
                            *c = image[y * SIZE[1] / h * SIZE[0] + x * SIZE[0] / w];
                        }
                    }
                }
                win.pre_present_notify();
                buffer.present().map_err(|e| anyhow::anyhow!("{e}"))?;
                self.count += 1;
                if self.count % 6 == 1 || req.is_some() {
                    let mut frame = Frame::default();
                    frame.sample.frame = self.count;
                    frame.sample.wall_ms = f64::from(dt) * 1000.;
                    frame
                        .metric("Acoustic time (ms)", tick as f32 * self.lab.room.dt * 1000.)
                        .metric("Solve (ms)", self.lab.elapsed_ms)
                        .metric(
                            "Gates open",
                            self.lab.gates.iter().filter(|&&g| g).count() as u32,
                        )
                        .metric("Probe peak", self.lab.peak)
                        .metric("Challenge solved", self.lab.solved())
                        .metric("Binaural", self.lab.dry);
                    let seq = self
                        .inspector
                        .recorder
                        .publish(frame, self.inspector.paused);
                    if let Some(r) = req {
                        let _ = r.reply.send(match r.command {
                            Command::Control(_) => {
                                Ok(json!({"capture":seq,"paused":self.inspector.paused}))
                            }
                            Command::Edit(_) => Err(anyhow::anyhow!("no scene nodes")),
                        });
                    }
                }
                if self.frames == Some(self.count) {
                    events.exit();
                } else {
                    win.request_redraw();
                }
            }
            _ => {}
        }
        Ok(())
    }
}
impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Err(e) = self.open(events) {
            self.error = Some(e);
            events.exit();
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let Err(e) = self.event(events, event) {
            self.error = Some(e);
            events.exit();
        }
    }
}
pub fn run(music: Option<String>, frames: Option<u64>, gates: [bool; 3]) -> Result<()> {
    let (lab, _stream) = match listen(music.as_deref(), gates) {
        Ok((lab, s)) => (lab, Some(s)),
        Err(e) if music.is_none() => {
            eprintln!("audio unavailable: {e}");
            (Lab::new(48000, None, gates)?, None)
        }
        Err(e) => return Err(e),
    };
    let inspector = Inspector::new(32);
    let _server = web::listen_with_fallback(inspector.hub(), None)
        .inspect(|s| eprintln!("DevTools: http://{}/", s.addr))
        .inspect_err(|e| eprintln!("DevTools: {e}"));
    let mut host = Host {
        image: vec![0; SIZE[0] * SIZE[1]],
        lab,
        inspector,
        window: None,
        surface: None,
        pointer: [0; 2],
        clock: Instant::now(),
        phase: 0.,
        frames,
        count: 0,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    host.error.map_or(Ok(()), Err)
}
