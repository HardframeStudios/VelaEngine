//! Describe a view from current state; apply the returned message to change it.
//! Elements borrow labels and children for one render, no retained widget tree.
//! Use a distinct, stable message per button so focus survives reordering.
//!
//! Enable `kit` (engine: `ui-kit`) for `kit::Surface` and composable function
//! components, forms, responsive layout, theming and custom drawing. Add
//! `charts` (engine: `ui-charts`) for `bars`, `waveform` and `sparkline`.
//! Run `cargo run --release --example studio` for a live editor.
//!
//! ```
//! use vela_ui::{Ui, UiInput, column, text, button};
//! let mut ui = Ui::default();
//! let action = ui.update([0.,0.], UiInput { accept: true, ..Default::default() },
//!     column(&[text("Paused"), button("Continue", 1), button("Exit", 2)]));
//! assert_eq!(action, Some(1));
//! ```

#[cfg(feature = "kit")]
pub mod kit;
pub mod metrics;

pub type Color = [u8; 4];
pub type Point = [f32; 2];
pub type Rect = [f32; 4];

/// Opaque handle to a backend-registered HUD texture (atlas or cached surface).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

/// Intersect two `[x, y, w, h]` rectangles, returning `[0.; 4]` if disjoint or empty.
#[inline]
pub fn intersect_rect(a: Rect, b: Rect) -> Rect {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2].max(0.)).min(b[0] + b[2].max(0.));
    let y1 = (a[1] + a[3].max(0.)).min(b[1] + b[3].max(0.));
    if x1 <= x0 || y1 <= y0 {
        [0.; 4]
    } else {
        [x0, y0, x1 - x0, y1 - y0]
    }
}

/// Bitmap metrics: 8×8 cells, 11-pixel line advance at scale 1.
pub trait Painter {
    fn rect(&mut self, rect: Rect, color: Color);
    fn text(&mut self, origin: Point, scale: f32, color: Color, label: &str);
    /// Backends can batch this as one analytic quad. The default needs only rectangles.
    #[cfg(feature = "kit")]
    fn panel(&mut self, rect: Rect, paint: kit::Paint) {
        paint.rasterize(self, rect);
    }
    /// Constrain subsequent draw calls to `rect` in painter coordinates, or clear with `None`.
    fn set_clip(&mut self, _rect: Option<Rect>) {}
    /// Draw a registered texture with normalized UV rectangle `[u, v, du, dv]` and linear RGBA8 tint.
    fn image(&mut self, _rect: Rect, _texture: TextureId, _uv: Rect, _tint: Color) {}
    /// Draw a connected polyline with pixel `thickness`. GPU backends override this with
    /// an analytically antialiased batched capsule primitive; fallback painters step rects.
    fn polyline(&mut self, points: &[Point], thickness: f32, color: Color) {
        if points.len() < 2 || thickness <= 0. || color[3] == 0 {
            return;
        }
        let t = thickness.max(1.);
        let half = t * 0.5;
        for seg in points.windows(2) {
            let [x0, y0] = seg[0];
            let [x1, y1] = seg[1];
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy).sqrt();
            if len <= 1e-4 {
                self.rect([x0 - half, y0 - half, t, t], color);
                continue;
            }
            if dx.abs() <= 1e-3 {
                self.rect([x0 - half, y0.min(y1), t, dy.abs().max(t)], color);
            } else if dy.abs() <= 1e-3 {
                self.rect([x0.min(x1), y0 - half, dx.abs().max(t), t], color);
            } else {
                let steps = (len / (t * 0.5).max(1.)).ceil().max(1.) as usize;
                let inv = 1. / steps as f32;
                for s in 0..=steps {
                    let f = s as f32 * inv;
                    self.rect([x0 + dx * f - half, y0 + dy * f - half, t, t], color);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Axis {
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy)]
pub enum Content<'a, M> {
    Label(&'a str),
    Button(&'a str, M),
    Stack {
        axis: Axis,
        children: &'a [Element<'a, M>],
    },
}
#[derive(Clone, Copy)]
pub struct Element<'a, M> {
    pub content: Content<'a, M>,
    pub size: Point,
    pub min_size: Point,
    pub padding: f32,
    pub gap: f32,
    pub scale: f32,
    pub color: Option<Color>,
    pub background: Option<Color>,
    pub disabled: bool,
}
pub fn text<M>(label: &str) -> Element<'_, M> {
    Element::new(Content::Label(label))
}
pub fn button<M>(label: &str, message: M) -> Element<'_, M> {
    let mut element = Element::raw(Content::Button(label, message));
    element.padding = 10.;
    element.measure()
}
pub fn row<'a, M>(children: &'a [Element<'a, M>]) -> Element<'a, M> {
    Element::new(Content::Stack {
        axis: Axis::Horizontal,
        children,
    })
}
pub fn column<'a, M>(children: &'a [Element<'a, M>]) -> Element<'a, M> {
    Element::new(Content::Stack {
        axis: Axis::Vertical,
        children,
    })
}
pub fn menu<'a, M>(children: &'a [Element<'a, M>]) -> Element<'a, M> {
    let mut element = Element::raw(Content::Stack {
        axis: Axis::Vertical,
        children,
    });
    element.padding = 16.;
    element.background = Some([12, 22, 38, 245]);
    element.measure()
}
impl<'a, M> Element<'a, M> {
    /// Set layout fields directly, then call `measure` once before use.
    pub fn raw(content: Content<'a, M>) -> Self {
        Self {
            content,
            size: [0.; 2],
            min_size: [0.; 2],
            padding: 0.,
            gap: 8.,
            scale: 2.,
            color: None,
            background: None,
            disabled: false,
        }
    }
    pub fn new(content: Content<'a, M>) -> Self {
        Self::raw(content).measure()
    }
    /// Intrinsic size is computed bottom up, not recursively at each parent.
    pub fn measure(mut self) -> Self {
        let mut size = [0_f32; 2];
        match &self.content {
            Content::Label(label) | Content::Button(label, _) => {
                size = metrics::measure(label, self.scale);
            }
            Content::Stack { axis, children } => {
                let a = *axis as usize;
                for child in *children {
                    size[a] += child.size[a];
                    size[1 - a] = size[1 - a].max(child.size[1 - a]);
                }
                size[a] += children.len().saturating_sub(1) as f32 * self.gap;
            }
        }
        self.size = std::array::from_fn(|i| (size[i] + self.padding * 2.).max(self.min_size[i]));
        self
    }
    pub fn padding(mut self, pixels: f32) -> Self {
        self.padding = pixels.max(0.);
        self.measure()
    }
    pub fn gap(mut self, pixels: f32) -> Self {
        self.gap = pixels.max(0.);
        self.measure()
    }
    pub fn scale(mut self, scale: f32) -> Self {
        self.scale = scale.max(0.);
        self.measure()
    }
    pub fn width(mut self, pixels: f32) -> Self {
        self.min_size[0] = pixels.max(0.);
        self.measure()
    }
    pub fn height(mut self, pixels: f32) -> Self {
        self.min_size[1] = pixels.max(0.);
        self.measure()
    }
    pub fn color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }
    pub fn background(mut self, color: Color) -> Self {
        self.background = Some(color);
        self
    }
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
    #[inline(always)]
    pub fn visit(&self, [x, y]: Point, disabled: bool, f: &mut impl FnMut(&Self, Rect, bool)) {
        let disabled = disabled || self.disabled;
        f(self, [x, y, self.size[0], self.size[1]], disabled);
        if matches!(self.content, Content::Stack { .. }) {
            self.visit_children([x, y], disabled, f);
        }
    }
    pub fn visit_children(
        &self,
        [x, y]: Point,
        disabled: bool,
        f: &mut impl FnMut(&Self, Rect, bool),
    ) {
        if let Content::Stack { axis, children } = &self.content {
            let mut p = [x + self.padding, y + self.padding];
            for child in *children {
                child.visit(p, disabled, f);
                p[*axis as usize] += child.size[*axis as usize] + self.gap;
            }
        }
    }
}

/// Cursor location at the time of each edge; `None` means outside the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointerTransition {
    Press(Option<Point>),
    Release(Option<Point>),
    /// A device or binding changed. Drop capture without completing a click.
    Cancel,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct UiInput<'a> {
    pub pointer: Option<Point>,
    /// Ordered edges take precedence over the single-tap fields below.
    pub transitions: &'a [PointerTransition],
    pub pressed: bool,
    pub released: bool,
    /// Optional edge locations. If absent, the current pointer is used.
    pub pressed_at: Option<Point>,
    pub released_at: Option<Point>,
    /// Signed traversal delta, e.g. down/tab = 1 and up/shift-tab = -1.
    pub navigate: i32,
    pub accept: bool,
    /// Clear prior capture before replaying any post-reset transitions.
    pub cancel: bool,
    /// Mouse-wheel detent scroll delta in logical lines (`[x, y]`, positive `y` = up).
    pub scroll_lines: Point,
    /// Precision/trackpad scroll delta in physical pixels (`[x, y]`, positive `y` = up).
    pub scroll_pixels: Point,
}
#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub text: Color,
    pub button: Color,
    pub focus: Color,
    pub active: Color,
    pub muted: Color,
}
impl Default for Theme {
    fn default() -> Self {
        Self {
            text: [237, 247, 255, 255],
            button: [34, 52, 76, 255],
            focus: [23, 111, 139, 255],
            active: [12, 72, 97, 255],
            muted: [125, 141, 158, 255],
        }
    }
}
/// Topmost enabled button at this point in the last layout. Use the event's
/// position rather than last frame's hover when routing a press to the scene.
pub fn hit_test<M: Copy>(buttons: &[(M, Rect)], [px, py]: Point) -> Option<M> {
    buttons.iter().rev().find_map(|&(id, [x, y, w, h])| {
        (px >= x && px < x + w && py >= y && py < y + h).then_some(id)
    })
}

pub struct Ui<M> {
    pub focus: Option<M>,
    pub capture: Option<M>,
    pub hover: Option<M>,
    pub buttons: Vec<(M, Rect)>,
    pub theme: Theme,
}
impl<M> Default for Ui<M> {
    fn default() -> Self {
        Self::with_capacity(8)
    }
}
impl<M> Ui<M> {
    pub fn with_capacity(controls: usize) -> Self {
        Self {
            focus: None,
            capture: None,
            hover: None,
            buttons: Vec::with_capacity(controls),
            theme: Theme::default(),
        }
    }
}
impl<M: Copy + Eq> Ui<M> {
    /// Return the first completed click, replaying later edges for focus and capture.
    pub fn update(&mut self, origin: Point, input: UiInput<'_>, root: Element<'_, M>) -> Option<M> {
        self.buttons.clear();
        root.visit(origin, false, &mut |node, r, disabled| {
            if !disabled && let Content::Button(_, id) = node.content {
                self.buttons.push((id, r));
            }
        });
        self.interact(input, |_, _, _| {})
    }

    /// Resolve input against `buttons` in paint order. Report each captured
    /// release through the first click with its position and hit status, so a
    /// drag can commit outside its target. Later edges still update capture.
    #[inline]
    pub fn interact(
        &mut self,
        input: UiInput<'_>,
        mut release: impl FnMut(M, Option<Point>, bool),
    ) -> Option<M> {
        let hit = |point: Option<Point>| hit_test(&self.buttons, point?);
        self.hover = hit(input.pointer);
        if self.buttons.is_empty() {
            self.focus = None;
            self.capture = None;
            return None;
        }
        let index = |key| self.buttons.iter().position(|&(id, _)| id == key);
        if input.cancel || self.capture.is_some_and(|key| index(key).is_none()) {
            self.capture = None;
        }
        let current = self.focus.and_then(index).unwrap_or(0);
        let next = if input.navigate == 0 {
            current
        } else {
            (current as i64 + i64::from(input.navigate)).rem_euclid(self.buttons.len() as i64)
                as usize
        };
        self.focus = Some(self.buttons[next].0);
        // Most taps stay at the current pointer. Only re-test the layout
        // for historical edges that happened somewhere else.
        let edge_hit = |point| {
            if point == input.pointer {
                self.hover
            } else {
                hit(point)
            }
        };
        let mut activated = None;
        let mut released_capture = false;
        let mut replay = |edge| match edge {
            PointerTransition::Cancel => self.capture = None,
            PointerTransition::Press(point) => {
                self.capture = edge_hit(point);
                self.focus = self.capture.or(self.focus);
            }
            PointerTransition::Release(point) => {
                if let Some(id) = self.capture.take() {
                    released_capture = true;
                    if activated.is_none() {
                        let inside = edge_hit(point) == Some(id);
                        release(id, point, inside);
                        activated = inside.then_some(id);
                    }
                }
            }
        };
        if !input.transitions.is_empty() {
            input.transitions.iter().copied().for_each(replay);
        } else if !input.cancel {
            // Only ordered edges distinguish fresh gestures after a reset.
            if input.pressed {
                replay(PointerTransition::Press(input.pressed_at.or(input.pointer)));
            }
            if input.released {
                replay(PointerTransition::Release(
                    input.released_at.or(input.pointer),
                ));
            }
        }
        if released_capture {
            return activated;
        }
        self.focus
            .filter(|_| input.accept && self.capture.is_none())
    }
    pub fn show(
        &mut self,
        painter: &mut impl Painter,
        origin: Point,
        input: UiInput<'_>,
        root: Element<'_, M>,
    ) -> Option<M> {
        let message = self.update(origin, input, root);
        let theme = self.theme;
        root.visit(origin, false, &mut |node, rect, disabled| {
            let background = match node.content {
                Content::Button(_, id) if !disabled && self.capture == Some(id) => {
                    Some(theme.active)
                }
                Content::Button(_, id)
                    if !disabled && (self.focus == Some(id) || self.hover == Some(id)) =>
                {
                    Some(theme.focus)
                }
                Content::Button(..) => Some(node.background.unwrap_or(theme.button)),
                _ => node.background,
            };
            if let Some(color) = background {
                painter.rect(rect, color);
            }
            if let Content::Label(s) | Content::Button(s, _) = node.content {
                let color = if disabled {
                    theme.muted
                } else {
                    node.color.unwrap_or(theme.text)
                };
                painter.text(
                    [rect[0] + node.padding, rect[1] + node.padding],
                    node.scale,
                    color,
                    s,
                );
            }
        });
        message
    }
}
