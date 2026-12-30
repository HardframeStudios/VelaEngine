use super::{Layout, Role, Surface, field_window, unit};
use crate::{Color, Painter, Point, Rect, TextureId};

/// Linear RGBA8. `stroke > 0` draws only the inner rim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Paint {
    pub top: Color,
    pub bottom: Color,
    pub radius: f32,
    pub stroke: f32,
}
impl From<Color> for Paint {
    fn from(color: Color) -> Self {
        Self::solid(color, 0.)
    }
}
impl Paint {
    pub fn solid(color: Color, radius: f32) -> Self {
        Self::gradient(color, color, radius)
    }
    pub fn gradient(top: Color, bottom: Color, radius: f32) -> Self {
        Self {
            top,
            bottom,
            radius: radius.max(0.),
            stroke: 0.,
        }
    }
    pub fn outline(mut self, width: f32) -> Self {
        self.stroke = width.max(0.);
        self
    }
    /// Scanline fallback for rect-only backends. No overlapping alpha at seams.
    pub fn rasterize(self, p: &mut (impl Painter + ?Sized), [x, y, w, h]: Rect) {
        if !w.is_finite() || !h.is_finite() || w <= 0. || h <= 0. {
            return;
        }
        if self.radius == 0. && self.stroke == 0. && self.top == self.bottom {
            p.rect([x, y, w, h], self.top);
            return;
        }
        let r = self.radius.min(w.min(h) * 0.5);
        let s = self.stroke;
        for i in 0..h.ceil() as usize {
            let dy = i as f32;
            let dh = (h - dy).min(1.);
            let mid = dy + dh * 0.5;
            let edge = mid.min(h - mid);
            let inset = |r: f32| r - (r * r - (r - edge).max(0.).powi(2)).max(0.).sqrt();
            let outer = inset(r);
            let color = mix(self.top, self.bottom, mid / h);
            if s > 0. && edge >= s && w > 2. * s {
                let inner_r = (r - s).max(0.);
                let inner = s + inner_r
                    - (inner_r * inner_r - (r - edge).max(0.).powi(2))
                        .max(0.)
                        .sqrt();
                p.rect([x + outer, y + dy, inner - outer, dh], color);
                p.rect([x + w - inner, y + dy, inner - outer, dh], color);
            } else {
                p.rect([x + outer, y + dy, w - 2. * outer, dh], color);
            }
        }
    }
}
pub fn mix(a: Color, b: Color, t: f32) -> Color {
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * unit(t)).round() as u8)
}

/// Semantic tokens shared by every component. Supply linear, not sRGB, bytes.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub canvas: Color,
    pub card: Color,
    pub raised: Color,
    pub line: Color,
    pub ink: Color,
    pub muted: Color,
    pub accent: Color,
    pub on_accent: Color,
    pub focus: Color,
    pub shadow: Color,
}
impl Palette {
    pub const NIGHT: Self = Self {
        canvas: [2, 3, 6, 255],
        card: [5, 7, 13, 255],
        raised: [11, 15, 25, 255],
        line: [21, 27, 42, 255],
        ink: [217, 228, 253, 255],
        muted: [89, 105, 137, 255],
        accent: [43, 221, 174, 255],
        on_accent: [1, 6, 10, 255],
        focus: [214, 234, 255, 255],
        shadow: [0, 0, 0, 52],
    };
    pub const DAY: Self = Self {
        canvas: [208, 219, 240, 255],
        card: [250, 252, 255, 255],
        raised: [215, 227, 246, 255],
        line: [134, 156, 185, 255],
        ink: [3, 6, 14, 255],
        muted: [28, 40, 59, 255],
        accent: [4, 65, 60, 255],
        on_accent: [245, 255, 252, 255],
        focus: [20, 32, 93, 255],
        shadow: [7, 19, 35, 22],
    };
}
impl Default for Palette {
    fn default() -> Self {
        Self::NIGHT
    }
}

pub struct Scaled<'a, P> {
    pub painter: &'a mut P,
    pub zoom: f32,
    pub origin: Point,
}
impl<P> Scaled<'_, P> {
    pub fn project(&self, [x, y, w, h]: Rect) -> Rect {
        [
            self.origin[0] + x * self.zoom,
            self.origin[1] + y * self.zoom,
            w * self.zoom,
            h * self.zoom,
        ]
    }
}
impl<P: Painter> Painter for Scaled<'_, P> {
    fn rect(&mut self, rect: Rect, color: Color) {
        self.painter.rect(self.project(rect), color);
    }
    fn text(&mut self, [x, y]: Point, scale: f32, color: Color, label: &str) {
        let [x, y, _, _] = self.project([x, y, 0., 0.]);
        self.painter
            .text([x.round(), y.round()], scale * self.zoom, color, label);
    }
    fn panel(&mut self, rect: Rect, paint: Paint) {
        self.painter.panel(
            self.project(rect),
            Paint {
                radius: paint.radius * self.zoom,
                stroke: paint.stroke * self.zoom,
                ..paint
            },
        );
    }
    fn set_clip(&mut self, rect: Option<Rect>) {
        self.painter.set_clip(rect.map(|r| self.project(r)));
    }
    fn image(&mut self, rect: Rect, texture: TextureId, uv: Rect, tint: Color) {
        self.painter.image(self.project(rect), texture, uv, tint);
    }
}

impl<M: Copy + Eq> Surface<M> {
    pub fn paint_node(&self, p: &mut impl Painter, node: &Layout<M>) {
        use Role::*;
        let [x, y, w, h] = node.rect;
        if w <= 0. || h <= 0. {
            return;
        }
        let t = self.palette;
        let style = node.style;
        let mut label = &self.tree.labels[node.label.clone()];
        let interactive =
            !node.disabled && node.id.is_some() && super::is_focusable_role(node.role);
        let focused = interactive && node.id == self.ui.focus;
        let hover = interactive && node.id == self.ui.hover;
        let down = interactive && node.id == self.ui.capture;
        let accent = if node.disabled {
            t.muted
        } else {
            node.accent.unwrap_or(t.accent)
        };
        let soft = mix(t.card, accent, 0.13);
        let tint = if down {
            0.23
        } else if hover {
            0.1
        } else {
            0.
        };
        let surface = mix(t.raised, accent, tint);
        let mut ink = t.ink;
        let mut tx = x + style.padding[0];
        let cy = y + h * 0.5;
        let mut ty = cy - node.content[1] * 0.5;
        let mut radius = 8.;
        let bg = |p: &mut _, paint: Paint| {
            Painter::panel(p, node.rect, style.background.unwrap_or(paint))
        };
        let mut center = false;
        match node.role {
            Card | Dialog => {
                if node.role == Dialog {
                    p.rect(self.tree.nodes[0].rect, [0, 0, 0, 155]);
                }
                p.panel([x, y + 4., w, h], Paint::solid(t.shadow, 18.));
                bg(p, Paint::solid(t.card, 18.));
                p.panel(node.rect, Paint::solid(t.line, 18.).outline(1.));
            }
            #[cfg(feature = "editor")]
            Popup { .. } => {
                radius = 10.;
                p.panel([x, y + 4., w, h], Paint::solid(t.shadow, radius));
                bg(p, Paint::solid(t.card, radius));
                p.panel(node.rect, Paint::solid(t.line, radius).outline(1.));
            }
            SelectableRow(selected) => {
                radius = 6.;
                if let Some(fill) = style.background {
                    p.panel(node.rect, fill);
                } else if selected {
                    p.panel(node.rect, Paint::solid(mix(soft, accent, tint), radius));
                    p.panel(node.rect, Paint::solid(accent, radius).outline(1.));
                } else if hover || down {
                    p.panel(node.rect, Paint::solid(surface, radius));
                }
            }
            Image { texture, uv } => {
                if let Some(fill) = style.background {
                    p.panel(node.rect, fill);
                }
                p.image(
                    node.rect,
                    texture,
                    uv,
                    style.color.unwrap_or([255, 255, 255, 255]),
                );
            }
            Button | Primary | Chip(_) | Badge | Keycap | Avatar | Tab(_) => {
                center = true;
                let fill = match node.role {
                    Primary | Avatar if node.disabled => Paint::solid(t.raised, radius),
                    Primary | Avatar => {
                        ink = t.on_accent;
                        if node.role == Avatar {
                            radius = h * 0.5;
                        }
                        Paint::gradient(
                            mix(accent, t.ink, tint),
                            mix(accent, t.card, 0.14 + tint),
                            radius,
                        )
                    }
                    Chip(_) | Badge => {
                        radius = h * 0.5;
                        let selected = node.role != Chip(false);
                        ink = if selected { accent } else { t.muted };
                        Paint::solid(
                            if selected {
                                mix(soft, accent, tint)
                            } else {
                                surface
                            },
                            radius,
                        )
                    }
                    Tab(selected) => {
                        ink = if selected { accent } else { t.muted };
                        Paint::solid(if hover || down { surface } else { [0; 4] }, radius)
                    }
                    Keycap => {
                        radius = 5.;
                        Paint::solid(t.raised, radius)
                    }
                    _ => Paint::solid(surface, radius),
                };
                bg(p, fill);
                if matches!(node.role, Keycap | Button) {
                    p.panel(node.rect, Paint::solid(t.line, radius).outline(1.));
                }
                if node.role == Tab(true) {
                    p.panel([x + 6., y + h - 3., w - 12., 3.], Paint::solid(accent, 1.5));
                }
            }
            Swatch(selected) => {
                radius = w.min(h) * 0.5;
                p.panel(
                    [x + 4., y + 4., w - 8., h - 8.],
                    Paint::solid(accent, radius),
                );
                if selected || hover {
                    p.panel(node.rect, Paint::solid(accent, radius).outline(2.));
                }
            }
            Switch(on) | Checkbox(on) | Radio(on) | Disclosure(on) => {
                if let Some(fill) = style.background {
                    p.panel(node.rect, fill);
                }
                if hover || down {
                    ink = accent;
                }
                let mark = if on { accent } else { t.line };
                match node.role {
                    Switch(_) => {
                        let left = x + w - 40. - style.padding[0];
                        p.panel([left, cy - 11., 40., 22.], Paint::solid(mark, 11.));
                        p.panel(
                            [left + if on { 21. } else { 3. }, cy - 8., 16., 16.],
                            Paint::solid(if on { t.on_accent } else { t.ink }, 8.),
                        );
                    }
                    Disclosure(_) => {
                        p.rect([tx + 3., cy - 1., 14., 2.], accent);
                        if !on {
                            p.rect([tx + 9., cy - 7., 2., 14.], accent);
                        }
                        tx += 30.;
                    }
                    _ => {
                        let round = matches!(node.role, Radio(_));
                        let r = if round { 10. } else { 5. };
                        p.panel([tx, cy - 10., 20., 20.], Paint::solid(mark, r).outline(2.));
                        if on {
                            if round {
                                p.panel([tx + 5., cy - 5., 10., 10.], Paint::solid(accent, 5.));
                            } else {
                                p.text([tx + 4., cy - 6.], 1.5, accent, "x");
                            }
                        }
                        tx += 30.;
                    }
                }
            }
            Slider { value, .. } => {
                let track = w - 16.;
                p.panel([x + 8., cy - 3., track, 6.], Paint::solid(t.line, 3.));
                if value > 0. {
                    p.panel(
                        [x + 8., cy - 3., track * value, 6.],
                        Paint::solid(accent, 3.),
                    );
                }
                let cx = x + 8. + value * track;
                if down || hover {
                    p.panel([cx - 12., cy - 12., 24., 24.], Paint::solid(soft, 12.));
                }
                p.panel([cx - 8., cy - 8., 16., 16.], Paint::solid(accent, 8.));
                p.panel([cx - 3., cy - 3., 6., 6.], Paint::solid(t.on_accent, 3.));
            }
            Field { cursor, empty } => {
                bg(p, Paint::solid(t.canvas, 8.));
                p.panel(
                    node.rect,
                    Paint::solid(if hover { accent } else { t.line }, 8.).outline(1.),
                );
                let (visible, _, caret) =
                    field_window(label, if empty { 0 } else { cursor }, node.field_cells());
                label = visible;
                ty = cy - style.scale * 4.;
                if empty {
                    ink = t.muted;
                }
                if focused {
                    p.rect(
                        [
                            tx + caret as f32 * style.scale * 8. - 1.,
                            ty - 2.,
                            2.,
                            style.scale * 8. + 4.,
                        ],
                        accent,
                    );
                }
            }
            Progress(value) => {
                bg(p, Paint::solid(t.line, h * 0.5));
                if value > 0. {
                    p.panel([x, y, w * value, h], Paint::solid(accent, h * 0.5));
                }
            }
            Meter(value) => {
                let count = (w / 10.).floor().max(1.) as usize;
                let step = w / count as f32;
                for i in 0..count {
                    let fill = if i < (value * count as f32).round() as usize {
                        accent
                    } else {
                        t.line
                    };
                    p.panel(
                        [x + i as f32 * step, y, step - 2., h],
                        Paint::solid(fill, 2.),
                    );
                }
            }
            Divider => p.rect(node.rect, style.color.unwrap_or(t.line)),
            #[cfg(feature = "charts")]
            Bars | Waveform | Sparkline => {
                if let Some(fill) = style.background {
                    p.panel(node.rect, fill);
                }
                plot(
                    p,
                    node.rect,
                    node.role,
                    &self.tree.samples[node.samples.clone()],
                    accent,
                );
            }
            _ => {
                if node.role == Caption {
                    ink = t.muted;
                }
                if let Some(fill) = style.background {
                    p.panel(node.rect, fill);
                }
            }
        }
        if !label.is_empty() {
            if center {
                tx = x + (w - node.content[0]) * 0.5;
            }
            let color = if node.disabled {
                t.muted
            } else {
                style.color.unwrap_or(ink)
            };
            p.text([tx, ty], style.scale, color, label);
        }
        if focused {
            p.panel(
                [x - 3., y - 3., w + 6., h + 6.],
                Paint::solid(t.focus, radius + 3.).outline(1.5),
            );
        }
    }

    pub fn paint_scrollbar(&self, p: &mut impl Painter, rect: Rect, offset: f32, content_h: f32) {
        let style = super::ScrollbarStyle::default();
        let Some(geom) = super::scrollbar_geometry(rect, offset, content_h, style) else {
            return;
        }
        let track_h = h - 4.;
        let thumb_h = (track_h * (h / content_h)).max(16.).min(track_h);
        let max_scroll = (content_h - h).max(1.);
        let frac = (offset / max_scroll).clamp(0., 1.);
        let thumb_y = y + 2. + frac * (track_h - thumb_h);
        let thumb_x = x + w - 5.;
        p.panel(
            geom.thumb,
            Paint::solid(
                mix(self.palette.line, self.palette.muted, 0.5),
                style.radius,
            ),
        );
    }
}

/// Normalized samples; bin dense data by peak to avoid drawing subpixel bars.
#[cfg(feature = "charts")]
pub fn plot(p: &mut impl Painter, [x, y, w, h]: Rect, role: Role, samples: &[f32], color: Color) {
    if samples.is_empty() || w <= 0. || h <= 0. {
        return;
    }
    let bins = samples.len().min((w / 2.).max(1.) as usize);
    let step = w / bins as f32;
    let mut previous = None;
    for i in 0..bins {
        let slice = &samples[i * samples.len() / bins..(i + 1) * samples.len() / bins];
        let peak = slice.iter().copied().fold(0., f32::max);
        let height = (unit(peak) * h).max(1.).min(h);
        let left = x + i as f32 * step;
        match role {
            Role::Sparkline => {
                let last = previous.unwrap_or(height);
                let thickness = 2_f32.min(h);
                let top = height.max(last).max(thickness);
                p.rect(
                    [
                        left,
                        y + h - top,
                        step,
                        top - (height.min(last) - thickness).max(0.),
                    ],
                    color,
                );
                previous = Some(height);
            }
            _ => {
                let top = if role == Role::Waveform {
                    (h - height) * 0.5
                } else {
                    h - height
                };
                let width = step * 0.72;
                p.panel(
                    [left + step * 0.14, y + top, width, height],
                    Paint::solid(color, width.min(6.) * 0.5),
                );
            }
        }
    }
}
