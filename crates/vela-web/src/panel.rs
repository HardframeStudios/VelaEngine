//! DevTools in the page: live numbers over the canvas, and the inspector's tools for code
//! of the page. A browser cannot serve the panel that native applications open on a port.
use crate::{Context, Host, Result, Waker, WebApp, WebError, dom, dom::Listener};
use std::{cell::Cell, fmt::Write, rc::Rc, time::Duration};
use vela::devtools::{Action, COMMAND_TIMEOUT, Command, Query, Value, json};
use wasm_bindgen::JsCast;
use web_sys::{Event, HtmlCanvasElement, HtmlElement};

/// How often the numbers change.
pub const PANEL_INTERVAL_MS: f64 = 250.;
/// How often [`Host::tool`] looks whether its answer is there.
pub const TOOL_POLL: Duration = Duration::from_millis(5);

const PANEL_STYLE: &str = "position:absolute;z-index:1;margin:8px;padding:6px 8px;\
    border-radius:4px;background:rgba(12,16,22,.72);color:#dfe7f0;\
    font:11px/1.45 ui-monospace,Menlo,Consolas,monospace;white-space:pre;pointer-events:none";
const BUTTON_STYLE: &str = "margin:4px 6px 0 0;font:inherit;pointer-events:auto";

/// What a button asked for since the last frame.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Press {
    Pause,
    Step,
}

pub struct Panel {
    pub root: HtmlElement,
    pub numbers: HtmlElement,
    pub text: String,
    pub shown_ms: f64,
    pub pressed: Rc<Cell<Option<Press>>>,
    pub buttons: [Listener; 2],
}

impl Panel {
    pub fn new(canvas: &HtmlCanvasElement) -> Result<Self> {
        Self::with_waker(canvas, &Waker::default())
    }

    /// `waker`: of the host that carries the buttons out.
    pub fn with_waker(canvas: &HtmlCanvasElement, waker: &Waker) -> Result<Self> {
        let document = dom::document()?;
        let element = |tag: &str, style: &str| -> Result<HtmlElement> {
            let element: HtmlElement = document
                .create_element(tag)
                .map_err(WebError::js)?
                .unchecked_into();
            element
                .set_attribute("style", style)
                .map_err(WebError::js)?;
            Ok(element)
        };
        let root = element("div", PANEL_STYLE)?;
        // Next to the canvas and in its corner, wherever the page puts it.
        for (side, offset) in [("left", canvas.offset_left()), ("top", canvas.offset_top())] {
            root.style()
                .set_property(side, &format!("{offset}px"))
                .map_err(WebError::js)?;
        }
        let numbers = element("div", "")?;
        root.append_child(&numbers).map_err(WebError::js)?;
        let pressed = Rc::new(Cell::new(None));
        let button = |label: &str, press: Press| -> Result<Listener> {
            let button = element("button", BUTTON_STYLE)?;
            button.set_text_content(Some(label));
            root.append_child(&button).map_err(WebError::js)?;
            let (pressed, waker) = (Rc::clone(&pressed), waker.clone());
            Listener::new(&button, "click", move |_: Event| {
                pressed.set(Some(press));
                waker.wake();
            })
        };
        let buttons = [button("Pause", Press::Pause)?, button("Step", Press::Step)?];
        if let Some(parent) = canvas.parent_node() {
            parent
                .insert_before(&root, canvas.next_sibling().as_ref())
                .map_err(WebError::js)?;
        }
        Ok(Self {
            root,
            numbers,
            text: String::with_capacity(256),
            shown_ms: f64::NEG_INFINITY,
            pressed,
            buttons,
        })
    }

    /// Carry out a pressed button and refresh the numbers when they are due.
    pub fn show(&mut self, context: &mut Context, time_ms: f64) {
        if let Some(press) = self.pressed.take() {
            let paused = press == Press::Step || !context.inspector.paused;
            context.inspector.set_paused(paused);
            if press == Press::Step {
                request_step(context);
            }
        }
        if time_ms - self.shown_ms < PANEL_INTERVAL_MS {
            return;
        }
        self.shown_ms = time_ms;
        self.write(context);
    }

    /// Say that the numbers stand still. The next frame shows them anew.
    pub fn rest(&mut self, context: &Context) {
        self.shown_ms = f64::NEG_INFINITY;
        self.write(context);
    }

    pub fn write(&mut self, context: &Context) {
        self.text.clear();
        // Writing to a string does not fail.
        let _ = write_numbers(&mut self.text, context);
        self.numbers.set_text_content(Some(&self.text));
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        self.root.remove();
    }
}

/// Queue one step for the next frame.
pub fn request_step(context: &mut Context) {
    context.step = context
        .inspector
        .hub()
        .submit(Command::Control(Action::Step))
        .is_ok();
}

pub fn write_numbers(text: &mut String, context: &Context) -> std::fmt::Result {
    let (stats, view) = (&context.stats, context.lighting.list.stats());
    let [width, height] = context.gpu.size();
    let fps = if stats.interval_ms > 0. {
        1000. / stats.interval_ms
    } else {
        0.
    };
    if stats.resting {
        write!(text, "at rest")?;
    } else {
        write!(text, "{fps:.0} fps")?;
    }
    write!(text, "  cpu {:.1} ms", stats.cpu_ms)?;
    if let Some(gpu) = stats.gpu_ms {
        write!(text, "  gpu {gpu:.1} ms")?;
    }
    if context.inspector.paused {
        write!(text, "  paused")?;
    }
    write!(
        text,
        "\n{width}x{height} @{:.2}  {} batches  {} triangles",
        context.pixel_ratio,
        context.lighting.list.batches().len(),
        view.triangles
    )?;
    write!(
        text,
        "\nfirst frame {:.0} ms  stalls {}",
        stats.drawn_ms, stats.stalls
    )
}

impl<A: WebApp> Host<A> {
    /// Run a tool of DevTools: `frame`, `scene`, `inspect`, `pick`, `diff`, `timeline`,
    /// `control`, `edit`. Takes and returns JSON, like the MCP server of a native host.
    pub async fn tool(&self, name: &str, args: &str) -> Result<String> {
        let args: Value = if args.is_empty() {
            json!({})
        } else {
            vela::devtools::serde_json::from_str(args).map_err(WebError::app)?
        };
        let command = match Query::parse(name, args.clone()).map_err(WebError::app)? {
            Query::Control { action } => Some(Command::Control(action)),
            Query::Edit(edit) => Some(Command::Edit(edit)),
            Query::Command { name, args } => Some(Command::Custom { name, args }),
            _ => None,
        };
        let stepping = matches!(command, Some(Command::Control(Action::Step)));
        let (hub, seen) = self.with(|_, context| {
            context.step |= stepping;
            (context.inspector.hub(), context.inspector.recorder.sequence)
        })?;
        // From now on the host captures its frames, for a while.
        hub.watch.touch();
        let until = dom::now() + COMMAND_TIMEOUT.as_secs_f64() * 1000.;
        let late = || WebError::app("no frame was drawn in time to answer");
        if let Some(command) = command {
            let reply = hub.submit(command).map_err(WebError::app)?;
            loop {
                if let Ok(reply) = reply.try_recv() {
                    return Ok(reply.map_err(WebError::app)?.to_string());
                }
                if dom::now() > until {
                    return Err(late());
                }
                dom::sleep(TOOL_POLL).await?;
            }
        }
        while !self.with(|_, context| {
            context.inspector.paused || context.inspector.recorder.sequence > seen
        })? {
            if dom::now() > until {
                return Err(late());
            }
            dom::sleep(TOOL_POLL).await?;
        }
        hub.query_json(name, args).map_err(WebError::app)
    }
}
