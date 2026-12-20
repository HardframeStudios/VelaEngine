//! Opt-in owner-thread debugger. No listener is started by enabling a feature.
//! See `examples/atom_sim/devtools.rs` for a host with HTTP and MCP support.
pub mod capture;
#[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
pub mod readback;
pub use capture::*;
pub use vela_devtools::*;
#[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
pub use {softbuffer, winit};

use crate::{prelude::*, runtime::FrameStats};
use std::time::{Duration, Instant};

pub fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1000.
}

pub struct Inspector {
    #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
    pub fallback: Option<(Instant, wgpu::TextureView)>,
    #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
    pub staging: readback::Pool,
    pub recorder: Recorder,
    pub probe: Probe,
    pub paused: bool,
    pub previous: Option<Instant>,
    pub pick_serial: u64,
}
impl Inspector {
    pub fn new(capacity: usize) -> Self {
        Self {
            #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
            fallback: None,
            #[cfg(all(feature = "devtools-capture", not(target_arch = "wasm32")))]
            staging: Default::default(),
            recorder: Recorder::new(capacity),
            probe: Probe::default(),
            paused: false,
            previous: None,
            pick_serial: 0,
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
                app.profile = Some(Vec::new());
                app.step(dt)
            } else {
                FrameStats {
                    transforms: app.world.scene.update_world(),
                    ..Default::default()
                }
            };
            let step_ms = ms(start.elapsed());
            let systems = if advance {
                app.profile.take().unwrap_or_default()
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
