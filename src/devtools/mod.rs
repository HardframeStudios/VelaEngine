//! Opt-in owner-thread debugger. No listener is started by enabling a feature.
//! See `examples/atom_sim/devtools.rs` for a host with HTTP and MCP support.
pub mod capture;
#[cfg(not(target_arch = "wasm32"))]
pub mod readback;
pub use capture::*;
#[cfg(all(
    feature = "softbuffer",
    not(any(target_arch = "wasm32", target_os = "android", target_os = "ios"))
))]
pub use softbuffer;
pub use vela_devtools::*;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
pub use winit;

use crate::{prelude::*, runtime::FrameStats};
use std::time::Duration;
use vela_time::Instant;

pub fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.
}

pub struct Inspector {
    #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
    pub fallback: Option<(Instant, wgpu::TextureView)>,
    #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
    pub staging: readback::Pool,
    #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
    pub occluded_seeded: bool,
    pub recorder: Recorder,
    pub probe: Probe,
    pub paused: bool,
    pub previous: Option<Instant>,
    pub pick_serial: u64,
    pub profile_capacity: usize,
}
/// Pending DevTools command reply channel plus optional custom JSON payload.
pub type PendingReply = (std::sync::mpsc::SyncSender<Reply>, Option<Value>);

impl Inspector {
    pub fn new(capacity: usize) -> Self {
        Self {
            #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
            fallback: None,
            #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
            staging: Default::default(),
            #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
            occluded_seeded: false,
            recorder: Recorder::new(capacity),
            probe: Probe::default(),
            paused: false,
            previous: None,
            pick_serial: 0,
            profile_capacity: 0,
        }
    }
    pub fn hub(&self) -> Hub {
        self.recorder.hub.clone()
    }

    /// Pause or resume directly from the application event loop, without waiting
    /// for a command that would have to be serviced on the same thread.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.previous = None;
        self.recorder.set_paused(paused);
    }

    /// Install an event-loop wake hook invoked when remote/in-process inspector demand arrives.
    pub fn set_wake_hook(&self, hook: impl Fn() + Send + Sync + 'static) {
        self.recorder.hub.set_wake_hook(hook);
    }

    /// Remove any installed event-loop wake hook.
    pub fn clear_wake_hook(&self) {
        self.recorder.hub.clear_wake_hook();
    }

    /// Whether an active media capture or queued command currently needs a host tick.
    pub fn has_active_demand(&self) -> bool {
        self.recorder.hub.has_active_demand()
    }

    /// Pick the latest native frame in NDC (Y up). A hit freezes the scene
    /// and publishes its triangle details to attached dashboards and agents.
    pub fn select(&mut self, x: f32, y: f32) -> Result<bool, Error> {
        let capture = self.recorder.sequence;
        let hit = self.recorder.hub.execute(Query::Pick {
            capture: Some(capture),
            x,
            y,
        })?;
        if hit.is_null() {
            return Ok(false);
        }
        self.paused = true;
        self.previous = None;
        let mut history = self
            .recorder
            .hub
            .history
            .write()
            .unwrap_or_else(|e| e.into_inner());
        history.paused = true;
        self.pick_serial += 1;
        history.selection = Some(json!({"capture":capture,"hit":hit,"serial":self.pick_serial}));
        Ok(true)
    }

    /// Call instead of `App::step`, including while paused. One queued operation per
    /// invocation, so an acknowledgement always identifies its own resulting pose.
    /// The closure extracts/renders the host's view and builds a frame via `Probe`. It
    /// runs for the first frame, for every command, and while a client is watching
    /// ([`Audience::watched`]); otherwise the application steps without a capture.
    /// Returns whether a frame was published.
    pub fn update<E: std::fmt::Display>(
        &mut self,
        app: &mut App,
        dt: Duration,
        capture: impl FnOnce(&App, &Probe) -> Result<Frame, E>,
    ) -> Result<bool, E> {
        self.update_with_commands(
            app,
            dt,
            |_, name, _| Err(Error::msg(format!("unhandled custom command: {name}"))),
            capture,
        )
    }

    /// Like [`Self::update`], also dispatching application-registered [`Command::Custom`]
    /// requests on the host thread before stepping/capturing.
    pub fn update_with_commands<E: std::fmt::Display>(
        &mut self,
        app: &mut App,
        dt: Duration,
        mut on_command: impl FnMut(&mut App, &str, Value) -> Reply,
        capture: impl FnOnce(&App, &Probe) -> Result<Frame, E>,
    ) -> Result<bool, E> {
        let mut advance = !self.paused;
        let mut edited = false;
        let mut reply = None;
        let mut custom_response: Option<Value> = None;
        if let Some(request) = self.recorder.pending() {
            match request.command {
                Command::Control(action) => {
                    self.paused = !matches!(action, Action::Resume);
                    advance = !matches!(action, Action::Pause);
                }
                Command::Edit(change) => {
                    if let Err(e) = edit(&mut app.world.scene, &change) {
                        let _ = request.reply.send(Err(Error::msg(e)));
                        return Ok(false);
                    }
                    self.paused = true;
                    advance = false;
                    edited = true;
                }
                Command::Custom { name, args } => match on_command(app, &name, args) {
                    Ok(value) => {
                        custom_response = Some(value);
                        edited = true;
                    }
                    Err(err) => {
                        let _ = request.reply.send(Err(err));
                        return Ok(false);
                    }
                },
            }
            reply = Some(request.reply);
        }
        let start = Instant::now();
        // An idle inspector costs the frame nothing: with no client inside the audience
        // window, no command to acknowledge and a first capture already published, the
        // application only steps. `Hub::await_fresh` holds a late request for the capture
        // of the frame after it.
        if advance
            && reply.is_none()
            && self.recorder.sequence != 0
            && !self.recorder.hub.watch.watched()
        {
            app.step(dt);
            self.previous = Some(start);
            return Ok(false);
        }
        let published = advance || edited || self.recorder.sequence == 0;
        if published {
            let stats = if advance {
                app.profile = Some(Vec::with_capacity(self.profile_capacity));
                app.step(dt)
            } else {
                FrameStats {
                    transforms: app.world.scene.update_world(),
                    ..Default::default()
                }
            };
            let step_ms = ms(start.elapsed());
            let systems = if advance {
                let s = app.profile.take().unwrap_or_default();
                self.profile_capacity = self.profile_capacity.max(s.len());
                s
            } else {
                Vec::new()
            };
            let capture_start = Instant::now();
            let mut frame = match capture(app, &self.probe) {
                Ok(frame) => frame,
                Err(e) => {
                    if let Some(tx) = reply {
                        let _ = tx.send(Err(Error::msg(e.to_string())));
                    }
                    return Err(e);
                }
            };
            frame.systems = systems;
            let s = &mut frame.sample;
            s.capture_ms = (ms(capture_start.elapsed()) - s.extract_ms - s.render_ms).max(0.);
            s.wall_ms = self.previous.map_or(0., |t| ms(start.duration_since(t)));
            s.step_ms = step_ms;
            if !advance {
                s.dt_ms = 0.;
            }
            s.fixed_steps = stats.fixed_steps;
            s.clamped_ms = ms(stats.clamped);
            s.skipped_ticks = stats.skipped_ticks;
            s.transforms = stats.transforms;
            if !stats.clamped.is_zero() {
                frame
                    .warnings
                    .push(format!("Clamped {:.2} ms of host delta", s.clamped_ms));
            }
            if stats.skipped_ticks > 0 {
                frame
                    .warnings
                    .push(format!("Skipped {} fixed ticks", stats.skipped_ticks));
            }
            s.warnings = frame.warnings.len();
            self.recorder.publish(frame, self.paused);
        } else if reply.is_some() {
            self.recorder.set_paused(self.paused);
        }
        self.previous = (!self.paused).then_some(start);
        if let Some(tx) = reply {
            let payload = custom_response.unwrap_or_else(|| {
                json!({
                    "paused":self.paused, "capture":self.recorder.sequence, "frame":app.world.time.frame()
                })
            });
            let _ = tx.send(Ok(payload));
        }
        Ok(published)
    }
}

/// Validate the complete patch before touching any scene state. A handle is
/// resolved again on the owner thread, never by a name or just a slot index.
pub fn edit(scene: &mut Scene, patch: &Edit) -> Result<Object, String> {
    let id = scene
        .resolve_debug_id(&patch.id)
        .ok_or("stale or foreign object id")?;
    let mesh_edit = patch.color.is_some()
        || patch.emissive.is_some()
        || patch.metalness.is_some()
        || patch.roughness.is_some()
        || patch.layers.is_some();
    let trs = patch.position.is_some() || patch.scale.is_some() || patch.rotation.is_some();
    if !mesh_edit && !trs && patch.visible.is_none() {
        return Err("no properties to change".into());
    }
    if mesh_edit && scene.get::<Mesh>(id).is_none() {
        return Err("object has no mesh".into());
    }
    for v in [patch.color, patch.emissive]
        .into_iter()
        .flatten()
        .flatten()
    {
        if !v.is_finite() || v < 0. {
            return Err("expected nonnegative finite linear RGB".into());
        }
    }
    for v in [patch.metalness, patch.roughness].into_iter().flatten() {
        if !(0.0..=1.0).contains(&v) {
            return Err("metalness and roughness must be in [0,1]".into());
        }
    }
    if trs {
        let mut t = *scene.transform(id).map_err(|e| e.to_string())?;
        if let Some(p) = patch.position {
            t.position = Vec3::from_array(p);
        }
        if let Some(s) = patch.scale {
            t.scale = Vec3::from_array(s);
        }
        if let Some(r) = patch.rotation {
            let q = Vec4::from_array(r)
                .try_normalize()
                .ok_or("expected nonzero finite quaternion")?;
            t.rotation = Quat::from_array(q.to_array());
        }
        let matrix = t.affine();
        let det = matrix.matrix3.determinant();
        if !matrix.is_finite() || !det.is_finite() || det == 0. || !matrix.inverse().is_finite() {
            return Err("expected finite and invertible transform".into());
        }
        *scene.transform_mut(id).map_err(|e| e.to_string())? = t;
    }
    if let Some(v) = patch.visible {
        scene.set_visible(id, v).map_err(|e| e.to_string())?;
    }
    if mesh_edit && let Some(m) = scene.get_mut::<Mesh>(id) {
        let mat = &mut m.material;
        if let Some(v) = patch.color {
            mat.color = v.into();
        }
        if let Some(v) = patch.emissive {
            mat.emissive = v.into();
        }
        if let Some(v) = patch.roughness {
            mat.roughness = v;
        }
        if let Some(v) = patch.metalness {
            mat.metalness = v;
        }
        if let Some(v) = patch.layers {
            m.layers = v;
        }
    }
    Ok(id)
}

impl Inspector {
    /// Create an [`Inspector`] that starts an HTTP/MCP listener on `port` only when `!headless`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn for_mode(
        capacity: usize,
        port: u16,
        headless: bool,
    ) -> std::io::Result<(Self, Option<web::Server>)> {
        let inspector = Self::new(capacity);
        let server = if headless {
            None
        } else {
            Some(web::listen(inspector.hub(), port)?)
        };
        Ok((inspector, server))
    }

    /// Process at most one queued DevTools command (`Control` or `Custom`) for non-`App` hosts,
    /// returning `(should_advance, pending_reply)` and automatically updating `self.paused`.
    pub fn poll_custom(
        &mut self,
        mut on_command: impl FnMut(&str, Value) -> Reply,
    ) -> (bool, Option<PendingReply>) {
        let mut advance = !self.paused;
        let mut pending = None;
        if let Some(request) = self.recorder.pending() {
            match request.command {
                Command::Control(action) => {
                    self.paused = !matches!(action, Action::Resume);
                    advance = !matches!(action, Action::Pause);
                    self.recorder.set_paused(self.paused);
                    pending = Some((request.reply, None));
                }
                Command::Custom { name, args } => match on_command(&name, args) {
                    Ok(payload) => {
                        pending = Some((request.reply, Some(payload)));
                    }
                    Err(e) => {
                        let _ = request.reply.send(Err(e));
                    }
                },
                Command::Edit(_) => {
                    let _ = request
                        .reply
                        .send(Err(Error::msg("scene edit unsupported by this host")));
                }
            }
        }
        (advance, pending)
    }

    /// Finish a [`Self::poll_custom`] tick: publish `frame` if a reply is pending or
    /// the throttled audience wants an update, and acknowledge the pending command.
    pub fn finish_custom(
        &mut self,
        pending: Option<PendingReply>,
        build_frame: impl FnOnce() -> Frame,
    ) -> bool {
        let wants =
            pending.is_some() || self.recorder.sequence == 0 || self.recorder.hub.watch.watched();
        if !wants {
            return false;
        }
        let frame = build_frame();
        let seq = self.recorder.publish(frame, self.paused);
        if let Some((reply, payload)) = pending {
            let body = match payload {
                Some(v) => v,
                None => json!({ "capture": seq, "paused": self.paused }),
            };
            let _ = reply.send(Ok(body));
        }
        true
    }
}

/// Frame inputs captured by [`LiveBridge::publish`].
#[cfg(not(target_arch = "wasm32"))]
pub struct LiveTarget<'a> {
    pub scene: &'a Scene,
    pub time: Time,
    pub camera: Object,
    pub view: &'a RenderList,
    pub paused: bool,
}

/// Non-blocking DevTools HTTP/MCP bridge for standalone render loops that own a
/// [`Scene`] and [`RenderList`] directly instead of driving [`App`].
/// Inputs for [`LiveBridge::publish_world`] (`App`-owning hosts with [`World`], [`FrameStats`],
/// and optional per-system timing [`Span`]s).
#[cfg(not(target_arch = "wasm32"))]
pub struct LiveWorldTarget<'a> {
    pub world: &'a World,
    pub camera: Object,
    pub view: &'a RenderList,
    pub paused: bool,
    pub stats: Option<FrameStats>,
    pub systems: Vec<Span>,
}

#[cfg(not(target_arch = "wasm32"))]
pub struct LiveBridge {
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub last_publish: std::time::Instant,
    pub pending_reply: Option<std::sync::mpsc::SyncSender<Reply>>,
    /// Deferred custom-command JSON payload sent only after the fresh frame is published.
    pub pending_payload: Option<Value>,
    pub force_publish: bool,
    pub interval: std::time::Duration,
    pub publish_while_paused: bool,
    pub pause_on_edit: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl LiveBridge {
    /// Start an inspector and, unless `headless`, bind an HTTP/MCP listener on `port`
    /// (falling back to an ephemeral port if taken).
    pub fn start(
        capacity: usize,
        port: Option<u16>,
        headless: bool,
        interval: std::time::Duration,
    ) -> std::io::Result<Self> {
        let inspector = Inspector::new(capacity);
        let server = if headless {
            None
        } else {
            let s = web::listen_with_fallback(inspector.hub(), port)?;
            eprintln!("DevTools UI:  http://{}/", s.addr);
            eprintln!("DevTools MCP: http://{}/mcp", s.addr);
            Some(s)
        };
        Ok(Self {
            inspector,
            server,
            last_publish: std::time::Instant::now() - std::time::Duration::from_secs(1),
            pending_reply: None,
            pending_payload: None,
            force_publish: false,
            interval,
            publish_while_paused: false,
            pause_on_edit: true,
        })
    }

    /// Consume at most one queued DevTools control or scene-edit command.
    /// Returns `(step_once, edited_object)`.
    pub fn poll_command(&mut self, scene: &mut Scene, paused: &mut bool) -> (bool, Option<Object>) {
        self.poll_command_with_custom(scene, paused, |name, _| {
            Err(format!("unknown custom command: {name}"))
        })
    }

    /// Variant of [`Self::poll_command`] that routes `Command::Custom { name, args }`
    /// to `on_custom` and publishes a fresh frame on `Ok(payload)`.
    pub fn poll_command_with_custom(
        &mut self,
        scene: &mut Scene,
        paused: &mut bool,
        on_custom: impl FnOnce(&str, &Value) -> Result<Value, String>,
    ) -> (bool, Option<Object>) {
        let Some(req) = self.inspector.recorder.pending() else {
            return (false, None);
        };
        match req.command {
            Command::Control(Action::Pause) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (false, None)
            }
            Command::Control(Action::Resume) => {
                *paused = false;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (false, None)
            }
            Command::Control(Action::Step) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (true, None)
            }
            Command::Edit(patch) => match edit(scene, &patch) {
                Ok(id) => {
                    if self.pause_on_edit {
                        *paused = true;
                    }
                    self.force_publish = true;
                    self.pending_reply = Some(req.reply);
                    (false, Some(id))
                }
                Err(msg) => {
                    let _ = req.reply.send(Err(Error::msg(msg)));
                    (false, None)
                }
            },
            Command::Custom { name, args } => match on_custom(&name, &args) {
                Ok(value) => {
                    self.force_publish = true;
                    self.pending_reply = Some(req.reply);
                    self.pending_payload = Some(value);
                    (false, None)
                }
                Err(msg) => {
                    let _ = req.reply.send(Err(Error::msg(msg)));
                    (false, None)
                }
            },
        }
    }

    /// Install an event-loop wake hook on the underlying [`Inspector`].
    pub fn set_wake_hook(&self, hook: impl Fn() + Send + Sync + 'static) {
        self.inspector.set_wake_hook(hook);
    }

    /// Remove any event-loop wake hook installed on the underlying [`Inspector`].
    pub fn clear_wake_hook(&self) {
        self.inspector.clear_wake_hook();
    }

    /// Return whether the next [`Self::try_publish`] / [`Self::try_publish_world`] call will
    /// capture and publish a frame, allowing callers to sample expensive diagnostics (such as
    /// `App` system spans) only on publish frames without duplicating cadence logic.
    pub fn publication_due(&self, paused: bool) -> bool {
        let watched = self.inspector.recorder.hub.watch.watched();
        if self.server.is_none() && self.pending_reply.is_none() && !self.force_publish && !watched
        {
            return false;
        }
        self.force_publish
            || self.pending_reply.is_some()
            || self.inspector.recorder.sequence == 0
            || (watched
                && (self.publish_while_paused || !paused)
                && self.last_publish.elapsed() >= self.interval)
    }

    /// Fallible variant of [`Self::publish`]: returns `Ok(true)` when a frame was published,
    /// `Ok(false)` when no publication was due, or `Err(ViewError)` when scene probing failed
    /// (also forwarding the error to any deferred command reply).
    pub fn try_publish(
        &mut self,
        target: &LiveTarget<'_>,
        fill: impl FnOnce(&mut Frame),
    ) -> Result<bool, crate::view::ViewError> {
        let due = self.publication_due(target.paused);
        let reply = self.pending_reply.take();
        let payload = self.pending_payload.take();
        self.force_publish = false;
        if due {
            self.last_publish = std::time::Instant::now();
            match self.inspector.probe.capture_scene(
                target.scene,
                target.time,
                target.camera,
                target.view,
            ) {
                Ok(mut frame) => {
                    fill(&mut frame);
                    self.inspector.recorder.publish(frame, target.paused);
                }
                Err(e) => {
                    if let Some(tx) = reply {
                        let _ = tx.send(Err(Error::msg(e.to_string())));
                    }
                    return Err(e);
                }
            }
        }
        if let Some(tx) = reply {
            let body = payload.unwrap_or_else(|| {
                json!({
                    "paused": target.paused,
                    "capture": self.inspector.recorder.sequence,
                    "frame": target.time.frame()
                })
            });
            let _ = tx.send(Ok(body));
        }
        Ok(due)
    }

    /// Capture the live [`Scene`] & [`RenderList`] when due (on first frame, pending command,
    /// or throttled while a client is watching), call `fill` to attach app metrics, and send any
    /// deferred command reply (including `Command::Custom` payloads) after publishing.
    pub fn publish(&mut self, target: &LiveTarget<'_>, fill: impl FnOnce(&mut Frame)) {
        let _ = self.try_publish(target, fill);
    }

    /// Fallible variant of [`Self::publish_world`]: returns `Ok(true)` when a frame was published,
    /// `Ok(false)` when no publication was due, or `Err(ViewError)` when world probing failed
    /// (including when a watched hub has no pending command).
    pub fn try_publish_world(
        &mut self,
        target: LiveWorldTarget<'_>,
        fill: impl FnOnce(&mut Frame),
    ) -> Result<bool, crate::view::ViewError> {
        let due = self.publication_due(target.paused);
        let reply = self.pending_reply.take();
        let payload = self.pending_payload.take();
        self.force_publish = false;
        if due {
            self.last_publish = std::time::Instant::now();
            match self
                .inspector
                .probe
                .capture(target.world, target.camera, target.view)
            {
                Ok(mut frame) => {
                    if !target.systems.is_empty() {
                        frame.systems = target.systems;
                    }
                    if let Some(stats) = target.stats {
                        let s = &mut frame.sample;
                        s.fixed_steps = stats.fixed_steps;
                        s.clamped_ms = ms(stats.clamped);
                        s.skipped_ticks = stats.skipped_ticks;
                        s.transforms = stats.transforms;
                        if !stats.clamped.is_zero() {
                            frame
                                .warnings
                                .push(format!("Clamped {:.2} ms of host delta", s.clamped_ms));
                        }
                        if stats.skipped_ticks > 0 {
                            frame
                                .warnings
                                .push(format!("Skipped {} fixed ticks", stats.skipped_ticks));
                        }
                        s.warnings = frame.warnings.len();
                    }
                    fill(&mut frame);
                    self.inspector.recorder.publish(frame, target.paused);
                }
                Err(e) => {
                    if let Some(tx) = reply {
                        let _ = tx.send(Err(Error::msg(e.to_string())));
                    }
                    return Err(e);
                }
            }
        }
        if let Some(tx) = reply {
            let body = payload.unwrap_or_else(|| {
                json!({
                    "paused": target.paused,
                    "capture": self.inspector.recorder.sequence,
                    "frame": target.world.time.frame()
                })
            });
            let _ = tx.send(Ok(body));
        }
        Ok(due)
    }

    /// Capture a full [`World`] (including watched resources, optional [`FrameStats`],
    /// and system timing spans) when due, call `fill` to attach app metrics, and release any
    /// deferred command reply after the fresh frame is published.
    pub fn publish_world(&mut self, target: LiveWorldTarget<'_>, fill: impl FnOnce(&mut Frame)) {
        let _ = self.try_publish_world(target, fill);
    }

    /// Forward surface capture for screenshots / video recording to [`Inspector::capture_surface`].
    #[cfg(feature = "devtools-capture")]
    pub fn capture_surface(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) {
        self.inspector.capture_surface(device, queue, texture);
    }

    /// Forward occluded offscreen target acquisition to [`Inspector::occluded_target`].
    #[cfg(feature = "devtools-capture")]
    pub fn occluded_target(
        &mut self,
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
    ) -> Option<wgpu::TextureView> {
        self.inspector.occluded_target(device, config)
    }
}
