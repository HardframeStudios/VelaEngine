use super::*;
use std::{num::NonZeroU32, time::Duration};
use vela::{
    audio::output::{Output, cpal},
    devtools::{Action, Command, Frame, Inspector, json, softbuffer, web},
    input::Actions,
    ui::{Ui, column},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{MouseButton, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        window::{Window, WindowId},
    },
};

pub fn listen(
    music: Option<&str>,
    gates: [bool; 3],
    walls: Walls,
    mode: Monitor,
) -> Result<(Lab, cpal::Stream)> {
    let output = Output::system()?;
    let rate = output.config.sample_rate();
    let (tx, pulse) = Music::channel(rate as usize * 3 / 2);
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
    let lab = Lab::new(rate, Some(tx), gates, walls, mode)?;
    let stream = output.play(
        move |block| mixer.render(block),
        |err| eprintln!("audio: {err}"),
    )?;
    Ok((lab, stream))
}
impl Lab {
    pub fn panel_at(&self, pointer: [usize; 2]) -> Option<[usize; 2]> {
        let p = view::cell(pointer)?;
        self.room.walls[p[1] * W + p[0]]?;
        let panel = maze::grid(p);
        Walls::editable(panel).then_some(panel)
    }
    /// Return true only when an edit changes the acoustic scene.
    pub fn click(&mut self, pointer: [usize; 2], right: bool) -> bool {
        let Some(p) = view::cell(pointer) else {
            return false;
        };
        if let Some([x, y]) = self.panel_at(pointer) {
            let panel = &mut self.walls.panels[y][x];
            if right {
                self.walls.brush = *panel;
                return false;
            }
            return std::mem::replace(panel, self.walls.brush) != self.walls.brush;
        }
        self.place(p, right)
    }
    pub fn edit_key(&mut self, key: KeyCode) -> bool {
        let walls = &mut self.walls;
        match key {
            KeyCode::Digit1 => self.gates[0] ^= true,
            KeyCode::Digit2 => self.gates[1] ^= true,
            KeyCode::Digit3 => self.gates[2] ^= true,
            KeyCode::KeyD => self.gates = [!self.gates.iter().all(|&g| g); 3],
            KeyCode::KeyA => walls.absorb ^= true,
            KeyCode::KeyT => walls.transmit ^= true,
            KeyCode::KeyF => walls.hz = walls.hz % 585 + 195,
            KeyCode::KeyU => walls.paint_all(Some(walls.brush)),
            KeyCode::KeyM => *walls = Walls::default(),
            KeyCode::BracketLeft | KeyCode::BracketRight => {
                let mass = &mut walls.palette[walls.brush].mass;
                let factor = if key == KeyCode::BracketLeft { 0.5 } else { 2. };
                *mass = (*mass * factor).clamp(0.1, 500.);
            }
            KeyCode::Minus | KeyCode::Equal => {
                let a = &mut walls.palette[walls.brush].absorption;
                *a = if key == KeyCode::Minus {
                    a.saturating_sub(5)
                } else {
                    (*a + 5).min(100)
                };
            }
            KeyCode::Backspace => {
                self.source = maze::SOURCE;
                self.probe = maze::PROBE;
                self.gates = [false; 3];
                *walls = Walls::classic();
                self.mode = Monitor::Probe;
            }
            _ => return false,
        }
        true
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ActionKey {
    Select,
    Previous,
    Next,
    Accept,
}

pub struct Host {
    pub actions: Actions<ActionKey>,
    pub brushes: Ui<usize>,
    pub lab: Lab,
    pub image: Vec<u32>,
    pub inspector: Inspector,
    pub surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    pub surface_size: [u32; 2],
    pub window: Option<Arc<Window>>,
    pub clock: Instant,
    pub phase: f32,
    pub frames: Option<u64>,
    pub count: u64,
    pub error: Option<anyhow::Error>,
    pub vsync: bool,
    pub pacer: vela::pacing::FramePacer,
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
    pub fn event(&mut self, events: &ActiveEventLoop, mut event: WindowEvent) -> Result<()> {
        self.pacer.window_event(&event);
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
        // Map to the same fixed-resolution surface used by presentation before
        // recording pointer edges. Commit selection before a subsequent paint.
        if let WindowEvent::CursorMoved { position, .. } = &mut event {
            position.x *= SIZE[0] as f64 / w as f64;
            position.y *= SIZE[1] as f64 / h as f64;
        }
        self.actions.window_event(&event);
        self.lab.pointer = self.actions.cursor.map(|p| [p.x as usize, p.y as usize]);
        if matches!(
            event,
            WindowEvent::MouseInput { .. }
                | WindowEvent::KeyboardInput { .. }
                | WindowEvent::Focused(false)
        ) {
            use ActionKey::*;
            self.brushes.focus.get_or_insert(self.lab.walls.brush);
            let input = self.actions.ui_input(Select, Previous, Next, Accept);
            if let Some(id) = self.brushes.update(
                view::ORIGIN,
                input,
                column(&view::brushes(&self.lab.walls)).gap(6.),
            ) {
                self.lab.walls.brush = id;
            }
        }
        self.actions.end_frame();
        match event {
            WindowEvent::MouseInput { state, button, .. } if state.is_pressed() => {
                let Some(pointer) = self.lab.pointer else {
                    return Ok(());
                };
                if !matches!(button, MouseButton::Left | MouseButton::Right)
                    || !self.lab.click(pointer, button == MouseButton::Right)
                {
                    return Ok(());
                }
                self.lab.simulate()?;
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
                    KeyCode::KeyV => self.lab.show_flow ^= true,
                    _ if self.lab.edit_key(key) => {
                        self.lab.simulate()?;
                        self.phase = 0.;
                        self.clock = Instant::now();
                    }
                    KeyCode::KeyH | KeyCode::KeyB | KeyCode::KeyR => {
                        if key != KeyCode::KeyR {
                            let mode = if key == KeyCode::KeyH {
                                Monitor::Dry
                            } else {
                                Monitor::Reverb
                            };
                            self.lab.mode = if self.lab.mode == mode {
                                Monitor::Probe
                            } else {
                                mode
                            };
                            self.lab.monitor()?;
                        } else {
                            self.lab.play();
                        }
                        self.phase = 0.;
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => self.frame(events)?,
            _ => {}
        }
        Ok(())
    }
    /// Step the playhead, paint the field and present it.
    pub fn frame(&mut self, events: &ActiveEventLoop) -> Result<()> {
        let Some(win) = self.window.clone() else {
            return Ok(());
        };
        let size = win.inner_size();
        let (w, h) = (size.width as usize, size.height as usize);
        if w == 0 || h == 0 {
            return Ok(());
        }
        self.lab.flush_playback();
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
        view::draw(
            &self.lab,
            &mut self.brushes,
            tick,
            dt.recip(),
            self.lab.tx.is_none(),
            image,
        );
        let surface = self.surface.as_mut().context("surface")?;
        if self.surface_size != [size.width, size.height] {
            surface
                .resize(
                    NonZeroU32::new(size.width).context("width")?,
                    NonZeroU32::new(size.height).context("height")?,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            self.surface_size = [size.width, size.height];
        }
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
        #[cfg(feature = "devtools-capture")]
        {
            let media = &self.inspector.recorder.hub.media;
            media.present(|| {
                if buffer.len() > vela::devtools::media::MAX_PIXELS {
                    return Box::new(|| anyhow::bail!("capture exceeds 9 megapixels"));
                }
                let pixels = buffer.to_vec();
                Box::new(move || {
                    let mut rgb = Vec::with_capacity(pixels.len() * 3);
                    for pixel in pixels {
                        rgb.extend_from_slice(&pixel.to_be_bytes()[1..]);
                    }
                    let mut frame = Frame::default();
                    frame.pixels(vela::devtools::Image::new(w as u32, h as u32, rgb)?);
                    Ok(std::sync::Arc::new(frame))
                })
            });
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
                .metric("Panel links", self.lab.room.panels.len() as u32)
                .metric("Pulse (Hz)", u32::from(self.lab.walls.hz))
                .metric("Transmission", self.lab.walls.transmit)
                .metric("Absorption", self.lab.walls.absorb)
                .metric("Challenge solved", self.lab.solved())
                .metric("Binaural", self.lab.mode != Monitor::Probe)
                .metric("Reverb", self.lab.mode == Monitor::Reverb);
            if let Some(budget) = &self.lab.preview.renderer.mixer.budget {
                frame
                    .metric("Dry voices", budget.stats.audible as u32)
                    .metric("Virtual voices", budget.stats.virtualized as u32);
            }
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
                    Command::Custom { name, .. } => {
                        Err(anyhow::anyhow!("unknown custom command: {name}"))
                    }
                });
            }
        }
        if self.frames == Some(self.count) {
            events.exit();
        } else {
            self.pacer.presented(&win, self.vsync);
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
    // Uncapped frames come from here: a compositor paces `request_redraw` to the display.
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if self.window.is_some()
            && self.pacer.about_to_wait(events, self.vsync)
            && let Err(e) = self.frame(events)
        {
            self.error = Some(e);
            events.exit();
        }
    }
}
pub fn run(
    music: Option<String>,
    frames: Option<u64>,
    vsync: bool,
    gates: [bool; 3],
    walls: Walls,
    mode: Monitor,
) -> Result<()> {
    anyhow::ensure!(
        !cfg!(target_os = "android"),
        "use --output FILE.ppm or --benchmark from adb; a window requires an AndroidApp"
    );
    let (lab, _stream) = match listen(music.as_deref(), gates, walls, mode) {
        Ok((lab, s)) => (lab, Some(s)),
        Err(e) if music.is_none() => {
            eprintln!("audio unavailable: {e}");
            (Lab::new(48000, None, gates, walls, mode)?, None)
        }
        Err(e) => return Err(e),
    };
    let inspector = Inspector::new(32);
    let _server = web::listen_with_fallback(inspector.hub(), None)
        .inspect(|s| eprintln!("DevTools: http://{}/", s.addr))
        .inspect_err(|e| eprintln!("DevTools: {e}"));
    use ActionKey::*;
    let mut actions = Actions::default();
    actions
        .bind(Select, MouseButton::Left)
        .bind(Previous, KeyCode::ArrowUp)
        .bind(Next, KeyCode::ArrowDown)
        .bind(Accept, KeyCode::Enter);
    let mut host = Host {
        actions,
        brushes: Ui::default(),
        image: vec![0; SIZE[0] * SIZE[1]],
        lab,
        inspector,
        window: None,
        surface: None,
        surface_size: [0, 0],
        clock: Instant::now(),
        phase: 0.,
        frames,
        count: 0,
        error: None,
        vsync,
        pacer: vela::pacing::FramePacer::new(),
    };
    EventLoop::new()?.run_app(&mut host)?;
    host.error.map_or(Ok(()), Err)
}
