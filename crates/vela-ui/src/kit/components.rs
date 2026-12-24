use super::{Editor, Paint, Tree, View};
use crate::{Color, Point, Rect, TextureId};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Align {
    Start,
    Center,
    End,
    #[default]
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Role {
    Row,
    Column,
    Tabs,
    RadioGroup,
    Card,
    Layers,
    Dialog,
    SelectableRow(bool),
    Table,
    ScrollY {
        offset: f32,
        max_height: f32,
        line_height: f32,
    },
    Image {
        texture: TextureId,
        uv: Rect,
    },
    #[cfg(feature = "editor")]
    Popup {
        max_height: f32,
    },
    #[cfg(feature = "editor")]
    VirtualList {
        offset: f32,
        max_height: f32,
        row_extent: f32,
        total_rows: usize,
        first_row: usize,
    },
    Text,
    Caption,
    Badge,
    Avatar,
    Keycap,
    Button,
    Primary,
    Checkbox(bool),
    Switch(bool),
    Radio(bool),
    Tab(bool),
    Chip(bool),
    Disclosure(bool),
    Swatch(bool),
    Field {
        cursor: usize,
        empty: bool,
    },
    Slider {
        value: f32,
        step: f32,
    },
    Progress(f32),
    Meter(f32),
    Divider,
    Spacer,
    Canvas(u32),
    #[cfg(feature = "charts")]
    Bars,
    #[cfg(feature = "charts")]
    Waveform,
    #[cfg(feature = "charts")]
    Sparkline,
}

#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub min: Point,
    pub padding: Point,
    pub gap: f32,
    pub grow: f32,
    pub align: Align,
    pub scale: f32,
    pub color: Option<Color>,
    pub accent: Option<Color>,
    pub background: Option<Paint>,
    pub disabled: bool,
}
impl Default for Style {
    fn default() -> Self {
        Self {
            min: [0.; 2],
            padding: [0.; 2],
            gap: 10.,
            grow: 0.,
            align: Align::Stretch,
            scale: 1.5,
            color: None,
            accent: None,
            background: None,
            disabled: false,
        }
    }
}

/// Transient props. Children are values, not references to temporary arrays.
pub struct Node<'a, M, C = ()> {
    pub role: Role,
    pub label: &'a str,
    pub id: Option<M>,
    pub style: Style,
    pub children: C,
    #[cfg(feature = "charts")]
    pub samples: &'a [f32],
}
impl<'a, M, C> Node<'a, M, C> {
    pub fn new(role: Role, label: &'a str, id: Option<M>, children: C) -> Self {
        Self {
            role,
            label,
            id,
            style: Style::default(),
            children,
            #[cfg(feature = "charts")]
            samples: &[],
        }
    }
    pub fn width(mut self, width: f32) -> Self {
        self.style.min[0] = width.max(0.);
        self
    }
    pub fn height(mut self, height: f32) -> Self {
        self.style.min[1] = height.max(0.);
        self
    }
    pub fn padding(self, pixels: f32) -> Self {
        self.inset(pixels, pixels)
    }
    pub fn inset(mut self, horizontal: f32, vertical: f32) -> Self {
        self.style.padding = [horizontal.max(0.), vertical.max(0.)];
        self
    }
    pub fn gap(mut self, pixels: f32) -> Self {
        self.style.gap = pixels.max(0.);
        self
    }
    pub fn grow(mut self, weight: f32) -> Self {
        self.style.grow = weight.max(0.);
        self
    }
    pub fn align(mut self, align: Align) -> Self {
        self.style.align = align;
        self
    }
    pub fn scale(mut self, scale: f32) -> Self {
        self.style.scale = scale.max(0.1);
        self
    }
    pub fn color(mut self, color: Color) -> Self {
        self.style.color = Some(color);
        self
    }
    /// Inherited by descendants unless overridden.
    pub fn accent(mut self, color: Color) -> Self {
        self.style.accent = Some(color);
        self
    }
    pub fn background(mut self, paint: impl Into<Paint>) -> Self {
        self.style.background = Some(paint.into());
        self
    }
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.style.disabled = disabled;
        self
    }
    /// Keyboard increment for a normalized slider.
    pub fn step(mut self, amount: f32) -> Self {
        if let Role::Slider { step, .. } = &mut self.role {
            *step = unit(amount).max(f32::EPSILON);
        }
        self
    }
    /// Attach an interaction ID to make a `canvas` emit `Event::Drag(id, Drag)`.
    pub fn draggable(mut self, id: M) -> Self {
        self.id = Some(id);
        self
    }
    /// Logical vertical distance scrolled per wheel line detent on `scroll_y`.
    pub fn line_height(mut self, pixels: f32) -> Self {
        if let Role::ScrollY { line_height, .. } = &mut self.role
            && pixels.is_finite()
            && pixels > 0.
        {
            *line_height = pixels;
        }
        self
    }
}
impl<M, C: View<M>> View<M> for Node<'_, M, C> {
    fn mount(self, tree: &mut Tree<M>) {
        let index = tree.begin(self.role, self.label, self.id, self.style);
        #[cfg(feature = "charts")]
        if !self.samples.is_empty() {
            let start = tree.samples.len();
            tree.samples.extend_from_slice(self.samples);
            tree.nodes[index].samples = start..tree.samples.len();
        }
        self.children.mount(tree);
        tree.finish(index);
    }
}

pub fn row<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Row, "", None, children).align(Align::Center)
}
/// One focus stop. Use direct `tab` children; Step wraps, Home/End select.
pub fn tabs<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Tabs, "", None, children).gap(4.)
}
/// Like `tabs`, with vertically arranged `radio` children.
pub fn radio_group<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::RadioGroup, "", None, children)
}
pub fn column<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Column, "", None, children)
}
pub fn card<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Card, "", None, children)
        .padding(20.)
        .gap(14.)
}
/// Paint back-to-front in one shared rectangle. The topmost hit wins.
/// Dialogs are centered at their intrinsic size rather than stretched.
pub fn layers<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Layers, "", None, children)
}
/// Put one conditional dialog last in `layers((page, open.then(...)))`.
/// Only its children receive input. Put the safe action first, and handle
/// `Event::Click(dismiss)` in the reducer to close it on `Command::Dismiss`.
pub fn dialog<M, C>(dismiss: M, children: C) -> Node<'static, M, C> {
    Node::new(Role::Dialog, "", Some(dismiss), children)
        .padding(26.)
        .gap(18.)
}
pub fn text<M>(label: &str) -> Node<'_, M> {
    Node::new(Role::Text, label, None, ())
}
pub fn heading<M>(label: &str) -> Node<'_, M> {
    text(label).scale(2.5)
}
pub fn caption<M>(label: &str) -> Node<'_, M> {
    Node::new(Role::Caption, label, None, ()).scale(1.25)
}
pub fn badge<M>(label: &str) -> Node<'_, M> {
    Node::new(Role::Badge, label, None, ())
        .scale(1.25)
        .inset(10., 6.)
}
pub fn keycap<M>(label: &str) -> Node<'_, M> {
    Node::new(Role::Keycap, label, None, ())
        .scale(1.25)
        .inset(7., 5.)
}
pub fn avatar<M>(initials: &str) -> Node<'_, M> {
    Node::new(Role::Avatar, initials, None, ())
        .padding(8.)
        .width(40.)
        .height(40.)
}
pub fn button<M>(label: &str, id: M) -> Node<'_, M> {
    Node::new(Role::Button, label, Some(id), ()).inset(16., 12.)
}
pub fn primary<M>(label: &str, id: M) -> Node<'_, M> {
    Node::new(Role::Primary, label, Some(id), ()).inset(16., 12.)
}
pub fn checkbox<M>(label: &str, checked: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Checkbox(checked), label, Some(id), ()).height(30.)
}
pub fn switch<M>(label: &str, on: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Switch(on), label, Some(id), ()).height(32.)
}
pub fn radio<M>(label: &str, selected: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Radio(selected), label, Some(id), ()).height(30.)
}
pub fn tab<M>(label: &str, selected: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Tab(selected), label, Some(id), ()).inset(14., 12.)
}
pub fn chip<M>(label: &str, selected: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Chip(selected), label, Some(id), ()).inset(12., 9.)
}
pub fn disclosure<M>(label: &str, expanded: bool, id: M) -> Node<'_, M> {
    Node::new(Role::Disclosure(expanded), label, Some(id), ()).height(32.)
}
pub fn swatch<M>(color: Color, selected: bool, id: M) -> Node<'static, M> {
    Node::new(Role::Swatch(selected), "", Some(id), ())
        .accent(color)
        .width(32.)
        .height(32.)
}
/// Single line, horizontally scrolled to keep the caret visible. The caller owns the editor.
pub fn field<'a, M>(editor: &'a Editor, placeholder: &'a str, id: M) -> Node<'a, M> {
    let empty = editor.value.is_empty();
    Node::new(
        Role::Field {
            cursor: editor.cursor,
            empty,
        },
        if empty { placeholder } else { &editor.value },
        Some(id),
        (),
    )
    .width(140.)
    .height(38.)
    .inset(12., 8.)
}
/// Normalized value, continuous while dragging. Emits `Event::Change`.
pub fn slider<M>(value: f32, id: M) -> Node<'static, M> {
    Node::new(
        Role::Slider {
            value: unit(value),
            step: 0.05,
        },
        "",
        Some(id),
        (),
    )
    .width(96.)
    .height(28.)
}
pub fn progress<M>(value: f32) -> Node<'static, M> {
    Node::new(Role::Progress(unit(value)), "", None, ())
        .width(48.)
        .height(8.)
}
pub fn meter<M>(value: f32) -> Node<'static, M> {
    Node::new(Role::Meter(unit(value)), "", None, ())
        .width(64.)
        .height(12.)
}
pub fn divider<M>() -> Node<'static, M> {
    Node::new(Role::Divider, "", None, ()).height(1.)
}
pub fn spacer<M>() -> Node<'static, M> {
    Node::new(Role::Spacer, "", None, ()).grow(1.)
}
/// Reserve a measured slot for `Surface::paint_with` in normal paint order.
pub fn canvas<M>(key: u32) -> Node<'static, M> {
    Node::new(Role::Canvas(key), "", None, ())
        .width(64.)
        .height(64.)
}
/// Interactive `canvas` slot that captures pointer drags and emits `Event::Drag(id, Drag)`.
pub fn canvas_drag<M>(key: u32, id: M) -> Node<'static, M> {
    canvas(key).draggable(id)
}
/// Draw a registered HUD texture sub-rectangle `uv = [u0, v0, du, dv]`.
pub fn image<M>(texture: TextureId, uv: Rect) -> Node<'static, M> {
    Node::new(Role::Image { texture, uv }, "", None, ())
        .width(64.)
        .height(64.)
}
/// Draw a full registered HUD texture (`uv = [0, 0, 1, 1]`).
pub fn image_full<M>(texture: TextureId) -> Node<'static, M> {
    image(texture, [0., 0., 1., 1.])
}
pub fn unit(value: f32) -> f32 {
    if value.is_nan() {
        0.
    } else {
        value.clamp(0., 1.)
    }
}

#[cfg(feature = "charts")]
pub fn bars<M>(samples: &[f32]) -> Node<'_, M> {
    chart(Role::Bars, samples)
}
#[cfg(feature = "charts")]
pub fn waveform<M>(samples: &[f32]) -> Node<'_, M> {
    chart(Role::Waveform, samples)
}
#[cfg(feature = "charts")]
pub fn sparkline<M>(samples: &[f32]) -> Node<'_, M> {
    chart(Role::Sparkline, samples)
}
#[cfg(feature = "charts")]
pub fn chart<M>(role: Role, samples: &[f32]) -> Node<'_, M> {
    Node {
        samples,
        ..Node::new(role, "", None, ()).width(64.).height(48.)
    }
}
