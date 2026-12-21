//! Shared HUD vocabulary for the examples, composed only from the engine's
//! declarative `vela::ui` elements and the `vela::ui::Painter` trait that
//! `vela::hud::Hud` implements. Nothing here owns GPU state or allocates per
//! frame: elements are plain values measured bottom up, so a helper returns
//! fixed-size arrays the caller keeps alive for one `Ui::show`.
//!
//! ```ignore
//! let bar = hud_kit::meter(0.62, [180., 6.], ACCENT, TRACK);
//! let body = [text("SHIELD"), row(&bar).gap(0.)];
//! let panel = column(&body).padding(12.);
//! let rail = hud_kit::rail(&panel, 3., ACCENT);
//! let root = row(&[rail, panel]).gap(0.).background(SHADE);
//! let at = hud_kit::anchor(root.size, screen, Corner::TopRight, 16.);
//! panels.show(hud, at, UiInput::default(), root);
//! hud_kit::brackets(hud, hud_kit::bounds(at, root.size), 10., 2., ACCENT);
//! ```
use crate::ui::{Color, Element, Painter, Point, Rect, column, text};

/// Fully transparent; useful as a meter track that should not draw.
pub const CLEAR: Color = [0; 4];

/// Screen corner or edge midpoint used by [`anchor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    TopLeft,
    Top,
    TopRight,
    Left,
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

/// Origin that places an element of `size` against `corner` of `screen`,
/// inset by `margin` physical pixels. Elements report their measured size
/// before they are shown, so layout never needs a second pass.
pub fn anchor(size: Point, [sw, sh]: Point, corner: Corner, margin: f32) -> Point {
    use Corner::*;
    let x = match corner {
        TopLeft | Left | BottomLeft => margin,
        Top | Center | Bottom => (sw - size[0]) * 0.5,
        TopRight | Right | BottomRight => sw - size[0] - margin,
    };
    let y = match corner {
        TopLeft | Top | TopRight => margin,
        Left | Center | Right => (sh - size[1]) * 0.5,
        BottomLeft | Bottom | BottomRight => sh - size[1] - margin,
    };
    [x.max(0.), y.max(0.)]
}

/// Rectangle covered by an element of `size` shown at `origin`.
pub fn bounds([x, y]: Point, [w, h]: Point) -> Rect {
    [x, y, w, h]
}

/// Solid block of exactly `w × h` pixels (an unscaled empty label).
pub fn fill<M>(w: f32, h: f32, color: Color) -> Element<'static, M> {
    text("").scale(0.).width(w).height(h).background(color)
}

/// Invisible spacer of exactly `w × h` pixels.
pub fn space<M>(w: f32, h: f32) -> Element<'static, M> {
    text("").scale(0.).width(w).height(h)
}

/// Vertical accent rail matching the measured height of `body`.
pub fn rail<M>(body: &Element<'_, M>, width: f32, color: Color) -> Element<'static, M> {
    fill(width, body.size[1], color)
}

/// Horizontal rule matching the measured width of `body`.
pub fn rule<M>(body: &Element<'_, M>, height: f32, color: Color) -> Element<'static, M> {
    fill(body.size[0], height, color)
}

/// Two-part progress bar; lay it out with `row(&meter(..)).gap(0.)`.
pub fn meter<M>(value: f32, [w, h]: Point, color: Color, track: Color) -> [Element<'static, M>; 2] {
    let lit = (value.clamp(0., 1.) * w).round();
    [fill(lit, h, color), fill(w - lit, h, track)]
}

/// Segmented gauge of `N` cells; lay it out with `row(&cells).gap(gap)`.
/// Cells past `value` use `off`, the partially filled cell uses `on`.
pub fn segments<M, const N: usize>(
    value: f32,
    [w, h]: Point,
    gap: f32,
    on: Color,
    off: Color,
) -> [Element<'static, M>; N] {
    let cell = ((w - gap * N.saturating_sub(1) as f32) / N.max(1) as f32).max(1.);
    let lit = (value.clamp(0., 1.) * N as f32).ceil() as usize;
    std::array::from_fn(|i| fill(cell, h, if i < lit { on } else { off }))
}

/// Key cap or tag: a padded label on a solid background.
pub fn chip<M>(label: &str, scale: f32, ink: Color, background: Color) -> Element<'_, M> {
    text(label)
        .scale(scale)
        .padding((3. * scale).max(2.))
        .color(ink)
        .background(background)
}

/// Visual style for [`spark`].
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, Debug)]
pub struct Spark {
    pub size: Point,
    /// Sample value (milliseconds) that fills the full height.
    pub ceiling: f32,
    /// Samples above this value use `hot`.
    pub alarm: f32,
    pub color: Color,
    pub hot: Color,
    pub track: Color,
}

/// Bar-chart cells for the engine's frame-time ring, oldest on the left.
/// Each cell is headroom over bar; wrap with [`bars`] for the row children.
#[cfg(feature = "diagnostics")]
pub fn spark<M, const N: usize>(
    frames: &crate::diagnostics::FrameTimes<N>,
    style: Spark,
) -> [[Element<'static, M>; 2]; N] {
    let Spark {
        size: [w, h],
        ceiling,
        alarm,
        color,
        hot,
        track,
    } = style;
    let bar_w = (w / N as f32).max(1.);
    let pad = N - frames.count;
    let mut values = frames.history();
    std::array::from_fn(|i| {
        let v = if i < pad {
            0.
        } else {
            values.next().unwrap_or(0.) as f32
        };
        let lit = (v / ceiling.max(f32::EPSILON)).clamp(0., 1.) * h;
        let lit = if v > 0. { lit.max(1.) } else { 0. }.round();
        [
            fill(bar_w, h - lit, track),
            fill(bar_w, lit, if v > alarm { hot } else { color }),
        ]
    })
}

/// Turn bar chart cells into columns for `row(&bars(&cells)).gap(0.)`.
pub fn bars<'a, M, const N: usize>(
    cells: &'a [[Element<'static, M>; 2]; N],
) -> [Element<'a, M>; N] {
    std::array::from_fn(|i| column(&cells[i]).gap(0.))
}

/// Targeting-reticle corners around `rect`, drawn straight into the painter.
pub fn brackets(p: &mut impl Painter, [x, y, w, h]: Rect, len: f32, thick: f32, color: Color) {
    let len = len.min(w * 0.5).min(h * 0.5);
    for [cx, cy, dx, dy] in [
        [x, y, 1., 1.],
        [x + w, y, -1., 1.],
        [x, y + h, 1., -1.],
        [x + w, y + h, -1., -1.],
    ] {
        let ox = if dx > 0. { cx } else { cx - len };
        let oy = if dy > 0. { cy } else { cy - thick };
        p.rect([ox, oy, len, thick], color);
        let ox = if dx > 0. { cx } else { cx - thick };
        let oy = if dy > 0. { cy } else { cy - len };
        p.rect([ox, oy, thick, len], color);
    }
}

/// Evenly spaced tick marks along a horizontal ruler starting at `origin`.
pub fn ticks(
    p: &mut impl Painter,
    [x, y]: Point,
    count: usize,
    spacing: f32,
    size: Point,
    color: Color,
) {
    for i in 0..count {
        let major = i % 5 == 0;
        let h = if major { size[1] } else { size[1] * 0.5 };
        p.rect([x + i as f32 * spacing, y, size[0], h], color);
    }
}

/// Mix two colors; `t = 0` returns `a`, `t = 1` returns `b`.
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0., 1.);
    std::array::from_fn(|i| {
        (f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * t).round() as u8
    })
}

/// Same color with a new alpha.
pub fn alpha([r, g, b, _]: Color, a: u8) -> Color {
    [r, g, b, a]
}

/// Width in pixels of `label`'s widest line at `scale` (8×8 bitmap cells).
pub fn text_width(label: &str, scale: f32) -> f32 {
    label
        .split('\n')
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0) as f32
        * 8.
        * scale
}

/// Colors are linear (the HUD targets sRGB surfaces), hence the low values.
/// Minimal palette and chrome shared by every example:
/// dark translucent MFD glass, thin bevelled teal frames, phosphor text,
/// terse uppercase labels, red/blue segmented bars and amber alerts.
pub mod chrome {
    use super::{Color, Element, Painter, Point, Rect, bounds, fill, text};
    use crate::ui::{Theme, Ui, UiInput};

    /// Panel glass behind every readout.
    pub const GLASS: Color = [0, 2, 3, 208];
    /// Darker glass for nested wells (graphs, meter tracks).
    pub const WELL: Color = [0, 0, 0, 228];
    /// Bevel highlight (top/left edges) and main frame line.
    pub const EDGE: Color = [20, 62, 54, 255];
    /// Bevel shadow (bottom/right edges).
    pub const SHADOW: Color = [2, 9, 8, 255];
    /// Primary phosphor text.
    pub const INK: Color = [40, 172, 132, 255];
    /// Labels, units and inactive states.
    pub const DIM: Color = [13, 42, 37, 255];
    /// Bright selection / live value.
    pub const LIT: Color = [150, 255, 214, 255];
    /// Health-style bars and critical states.
    pub const RED: Color = [182, 12, 8, 255];
    /// Psi-style bars and secondary channels.
    pub const BLUE: Color = [18, 52, 205, 255];
    /// Warnings, paused, over budget.
    pub const AMBER: Color = [222, 112, 10, 255];
    /// Unlit meter segment.
    pub const OFF: Color = [3, 12, 11, 255];

    /// Button colors for `Ui::theme`.
    pub const THEME: Theme = Theme {
        text: INK,
        button: [1, 7, 7, 235],
        focus: [6, 30, 26, 245],
        active: [22, 76, 62, 255],
        muted: DIM,
    };

    /// A `Ui` already wearing [`THEME`].
    pub fn ui<M>() -> Ui<M> {
        Ui {
            theme: THEME,
            ..Ui::default()
        }
    }

    /// One-pixel bevelled frame drawn around `rect` (light top/left, dark
    /// bottom/right). `px` is the line width.
    pub fn bevel(p: &mut impl Painter, [x, y, w, h]: Rect, px: f32) {
        p.rect([x, y, w, px], EDGE);
        p.rect([x, y, px, h], EDGE);
        p.rect([x, y + h - px, w, px], SHADOW);
        p.rect([x + w - px, y, px, h], SHADOW);
    }

    /// Paint a passive panel and return its framed bounds.
    pub fn panel<M: Copy + Eq>(
        painter: &mut impl Painter,
        ui: &mut Ui<M>,
        at: Point,
        root: Element<'_, M>,
        px: f32,
    ) -> Rect {
        ui.show(painter, at, UiInput::default(), root);
        let rect = bounds(at, root.size);
        bevel(painter, rect, px);
        rect
    }

    pub fn lit(on: bool) -> Color {
        if on { LIT } else { DIM }
    }

    /// Small uppercase caption, e.g. `label("HLTH", s)`.
    pub fn label<M>(caption: &str, scale: f32) -> Element<'_, M> {
        text(caption).scale(scale).color(DIM)
    }

    /// Primary readout value.
    pub fn value<M>(reading: &str, scale: f32) -> Element<'_, M> {
        text(reading).scale(scale).color(INK)
    }

    /// Thin separator line of `width` pixels.
    pub fn divider<M>(width: f32, px: f32) -> Element<'static, M> {
        fill(width, px, SHADOW)
    }

    /// Two-column `LABEL  VALUE` readout row.
    pub fn line<'a, M>(
        caption: &'a str,
        reading: &'a str,
        scale: f32,
        color: Color,
    ) -> [Element<'a, M>; 2] {
        [
            label(caption, scale),
            text(reading).scale(scale).color(color),
        ]
    }

    /// Append `label` in ASCII uppercase into `out` without allocating.
    pub fn fmt_upper(out: &mut String, label: &str) {
        out.extend(label.chars().map(|c| c.to_ascii_uppercase()));
    }

    /// Format a compact human count (`950`, `24.3K`, `4.61M`) into `out`.
    pub fn fmt_count(out: &mut String, n: u64) -> std::fmt::Result {
        use std::fmt::Write as _;
        match n {
            0..1_000 => write!(out, "{n}"),
            1_000..1_000_000 => write!(out, "{:.1}K", n as f64 / 1e3),
            _ => write!(out, "{:.2}M", n as f64 / 1e6),
        }
    }

    /// Format an optional millisecond timing (`{:5.2}`) or `"   --"` into `out`.
    pub fn fmt_millis(out: &mut String, ms: Option<f64>) -> std::fmt::Result {
        use std::fmt::Write as _;
        match ms {
            Some(ms) => write!(out, "{ms:5.2}"),
            None => out.write_str("   --"),
        }
    }
}

/// Physical-pixel MFD layout metrics derived from viewport dimensions.
#[derive(Clone, Copy, Debug)]
pub struct MfdLayout {
    pub screen: Point,
    /// Integer text scale; keeps the 8×8 bitmap font crisp on HiDPI targets.
    pub k: f32,
    pub px: f32,
    pub margin: f32,
    pub pad: f32,
    pub gap: f32,
}
impl MfdLayout {
    #[inline]
    pub fn for_height(height: u32) -> Self {
        let k = (height as f32 / 540.).clamp(1., 3.).round();
        Self {
            screen: [0., height as f32],
            k,
            px: k.max(1.),
            margin: 12. * k,
            pad: 8. * k,
            gap: 4. * k,
        }
    }

    /// Integer HiDPI layout metrics (`k = 2` at >= 2200x1200, else `1`; `margin = 14 * k`).
    #[inline]
    pub fn for_viewport(width: u32, height: u32) -> Self {
        let k = if width >= 2200 && height >= 1200 {
            2.
        } else {
            1.
        };
        Self {
            screen: [width as f32, height as f32],
            k,
            px: k,
            margin: 14. * k,
            pad: 8. * k,
            gap: 4. * k,
        }
    }
}

/// Reusable pointer/keyboard state for interactive HUD docks (clears cleanly when hidden).
#[derive(Clone, Copy, Debug, Default)]
pub struct DockPointer {
    pub cursor: Option<Point>,
    pub down: bool,
    pub pressed: bool,
    pub released: bool,
    pub rect: Option<Rect>,
}

impl DockPointer {
    /// Reset transient hover/press state (call whenever the dock is hidden or loses focus).
    pub fn reset(&mut self) {
        self.cursor = None;
        self.down = false;
        self.pressed = false;
        self.released = false;
    }

    /// True if `point` lies inside the last rendered dock rectangle.
    #[inline]
    pub fn hits(&self, [px, py]: Point) -> bool {
        self.rect
            .is_some_and(|[x, y, w, h]| px >= x && px <= x + w && py >= y && py <= y + h)
    }

    /// Consume one frame's [`crate::ui::UiInput`] from pointer state, resetting edge flags.
    pub fn take_input(&mut self) -> crate::ui::UiInput<'_> {
        let input = crate::ui::UiInput {
            pointer: self.cursor,
            pressed: self.pressed,
            released: self.released,
            ..Default::default()
        };
        self.pressed = false;
        self.released = false;
        input
    }
}
