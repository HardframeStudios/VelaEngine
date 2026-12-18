use super::{Layout, Palette, Role, Scaled, Tree, View, column, unit};
use crate::{Painter, Point, Rect, Ui, UiInput};

/// Optional editing command in addition to the existing pointer/navigation input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command<'a> {
    Step(i32),
    Home,
    End,
    Insert(&'a str),
    Backspace,
    Delete,
    /// Escape or platform Back. Dispatch the active dialog's dismissal message.
    Dismiss,
    /// Byte offset; snapped down to a character boundary.
    Place(usize),
}
#[derive(Default, Clone, Copy)]
pub struct Input<'a> {
    pub ui: UiInput<'a>,
    pub command: Option<Command<'a>>,
}
impl<'a> From<UiInput<'a>> for Input<'a> {
    fn from(ui: UiInput<'a>) -> Self {
        Self { ui, command: None }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event<'a, M> {
    Click(M),
    Change(M, f32),
    Edit(M, Command<'a>),
}

/// Controlled one-line editor. Offsets are UTF-8 bytes; movement and deletion
/// use Unicode scalar cells, matching the bitmap painter (not grapheme shaping).
#[derive(Clone, Debug)]
pub struct Editor {
    pub value: String,
    pub cursor: usize,
}
impl Default for Editor {
    fn default() -> Self {
        Self {
            value: String::with_capacity(64),
            cursor: 0,
        }
    }
}
impl Editor {
    pub fn apply(&mut self, command: Command<'_>) {
        self.cursor = self.value.floor_char_boundary(self.cursor);
        let at = self.cursor;
        match command {
            Command::Place(i) => self.cursor = self.value.floor_char_boundary(i),
            Command::Home => self.cursor = 0,
            Command::End => self.cursor = self.value.len(),
            Command::Step(delta) if delta < 0 => {
                self.cursor = self.value[..at]
                    .char_indices()
                    .rev()
                    .nth(delta.unsigned_abs() as usize - 1)
                    .map_or(0, |(i, _)| i);
            }
            Command::Step(delta) => {
                self.cursor = self.value[at..]
                    .char_indices()
                    .nth(delta as usize)
                    .map_or(self.value.len(), |(i, _)| at + i);
            }
            Command::Backspace if at > 0 => {
                self.cursor = self.value.floor_char_boundary(at - 1);
                self.value.remove(self.cursor);
            }
            Command::Delete if at < self.value.len() => {
                self.value.remove(at);
            }
            Command::Insert(text) => {
                for part in text.split(char::is_control).filter(|s| !s.is_empty()) {
                    self.value.insert_str(self.cursor, part);
                    self.cursor += part.len();
                }
            }
            _ => (),
        }
    }
}

/// The visible substring and caret column. Used for both painting and clicks.
pub fn field_window(label: &str, cursor: usize, cells: usize) -> (&str, usize, usize) {
    let cursor = label.floor_char_boundary(cursor);
    let start = label[..cursor]
        .char_indices()
        .rev()
        .take(cells)
        .last()
        .map_or(cursor, |(i, _)| i);
    let end = label[start..]
        .char_indices()
        .nth(cells)
        .map_or(label.len(), |(i, _)| start + i);
    (
        &label[start..end],
        start,
        label[start..cursor].chars().count(),
    )
}
impl<M> Layout<M> {
    pub fn field_cells(&self) -> usize {
        ((self.rect[2] - self.style.padding[0] * 2. - 2.) / (8. * self.style.scale))
            .floor()
            .max(1.) as usize
    }
}

/// A focus stop spans one button, or all enabled controls of a choice group.
pub struct Stop {
    pub buttons: std::ops::Range<usize>,
    pub selected: usize,
}

/// Persistent focus/capture, design tokens and reusable frame storage. IDs are
/// typed messages, not indices: reordering siblings preserves interaction.
pub struct Surface<M> {
    pub ui: Ui<M>,
    pub stops: Vec<Stop>,
    pub tree: Tree<M>,
    pub palette: Palette,
    pub zoom: f32,
    pub origin: Point,
    /// Active dismissal message and focus to restore on close.
    pub dialog: Option<(M, Option<M>)>,
}
impl<M> Default for Surface<M> {
    fn default() -> Self {
        Self::with_capacity(64, 16, 512)
    }
}
impl<M> Surface<M> {
    /// Preallocate for the largest expected frame, including the implicit root.
    pub fn with_capacity(nodes: usize, controls: usize, label_bytes: usize) -> Self {
        Self {
            ui: Ui::with_capacity(controls),
            stops: Vec::with_capacity(controls),
            tree: Tree::with_capacity(nodes, label_bytes),
            palette: Palette::default(),
            zoom: 1.,
            origin: [0.; 2],
            dialog: None,
        }
    }
}
impl<M: Copy + Eq> Surface<M> {
    /// Layout once, collecting physical hit bounds for the shared input router.
    /// `tree.nodes` retains logical coordinates relative to `origin`.
    pub fn build(&mut self, [x, y, w, h]: Rect, view: impl View<M>) {
        self.tree.clear();
        self.ui.buttons.clear();
        self.stops.clear();
        column(view).mount(&mut self.tree);
        let nodes = &mut self.tree.nodes;
        let [mw, mh] = nodes[0].size;
        self.origin = [x, y];
        self.zoom = (w.max(0.) / mw.max(1.)).min(h.max(0.) / mh.max(1.)).min(1.);
        if self.zoom <= 0. {
            return;
        }
        if nodes.get(1).is_some_and(|child| child.end == nodes.len()) {
            nodes[1].style.grow = 1.;
            nodes[0].weight = 1.;
        }
        self.tree
            .arrange(0, [0., 0., w / self.zoom, h / self.zoom], false, None);
        let scope = self.tree.dialog.and_then(|i| {
            let node = &self.tree.nodes[i];
            Some((node.id?, i + 1..node.end))
        });
        let dismiss = scope.as_ref().map(|(id, _)| *id);
        if dismiss != self.dialog.map(|(id, _)| id) {
            let restore = self.dialog.map_or(self.ui.focus, |(_, focus)| focus);
            self.ui.capture = None;
            self.ui.hover = None;
            self.ui.focus = if dismiss.is_none() { restore } else { None };
            self.dialog = dismiss.map(|id| (id, restore));
        }
        let active = scope.map_or(0..self.tree.nodes.len(), |(_, range)| range);
        let mut group_end = 0;
        let mut group_start = 0;
        for index in active {
            let node = &self.tree.nodes[index];
            if matches!(node.role, Role::Tabs | Role::RadioGroup) {
                group_end = node.end;
                group_start = self.ui.buttons.len();
            }
            if !node.disabled
                && let Some(id) = node.id
            {
                let button = self.ui.buttons.len();
                if index < group_end
                    && button > group_start
                    && let Some(stop) = self.stops.last_mut()
                {
                    stop.buttons.end = button + 1;
                    if matches!(node.role, Role::Tab(true) | Role::Radio(true)) {
                        stop.selected = button;
                    }
                } else {
                    self.stops.push(Stop {
                        buttons: button..button + 1,
                        selected: button,
                    });
                }
                let [left, top, width, height] = node.rect.map(|v| v * self.zoom);
                self.ui
                    .buttons
                    .push((id, [x + left, y + top, width, height]));
            }
        }
    }
    pub fn control(&self, id: M) -> Option<&Layout<M>> {
        self.tree
            .nodes
            .iter()
            .find(|n| n.id == Some(id) && !n.disabled && n.role != Role::Dialog)
    }
    pub fn update<'a>(&mut self, input: impl Into<Input<'a>>) -> Option<Event<'a, M>> {
        let Input { mut ui, command } = input.into();
        if command == Some(Command::Dismiss)
            && let Some((dismiss, _)) = self.dialog
        {
            self.ui.capture = None;
            return Some(Event::Click(dismiss));
        }
        if self.ui.buttons.len() != self.stops.len() {
            let current = self
                .ui
                .focus
                .and_then(|id| self.ui.buttons.iter().position(|b| b.0 == id));
            if current.is_none() || ui.navigate != 0 {
                let stop =
                    current.map_or(0, |i| self.stops.partition_point(|s| s.buttons.end <= i));
                let next =
                    (stop as i64 + i64::from(ui.navigate)).rem_euclid(self.stops.len() as i64);
                self.ui.focus = Some(self.ui.buttons[self.stops[next as usize].selected].0);
                ui.navigate = 0;
            }
        }
        let mut release = None;
        let click = self.ui.interact(ui, |id, point, inside| {
            if release.is_none()
                && point.is_some()
                && (inside
                    || self
                        .tree
                        .nodes
                        .iter()
                        .any(|n| n.id == Some(id) && matches!(n.role, Role::Slider { .. })))
            {
                release = Some((id, point));
            }
        });
        // A slider keeps capture outside its track. Historical release points
        // must win over a later cursor move in the same frame.
        let drag = release.or_else(|| self.ui.capture.map(|id| (id, ui.pointer)));
        if let Some((id, Some([px, _]))) = drag
            && let Some(node) = self.control(id)
        {
            let x = (px - self.origin[0]) / self.zoom - node.rect[0];
            match node.role {
                Role::Slider { value, .. } => {
                    let next = unit((x - 8.) / (node.rect[2] - 16.));
                    return (next != value).then_some(Event::Change(id, next));
                }
                Role::Field { cursor, empty } if click == Some(id) => {
                    let label = if empty {
                        ""
                    } else {
                        &self.tree.labels[node.label.clone()]
                    };
                    let (visible, start, _) = field_window(label, cursor, node.field_cells());
                    let cell =
                        ((x - node.style.padding[0]) / (node.style.scale * 8.)).round() as usize;
                    let at = visible
                        .char_indices()
                        .nth(cell)
                        .map_or(visible.len(), |(i, _)| i);
                    return Some(Event::Edit(id, Command::Place(start + at)));
                }
                _ => (),
            }
        }
        if command.is_none() && click.is_none() {
            return None;
        }
        let id = click.or(self.ui.focus)?;
        let node = self.control(id)?;
        match node.role {
            Role::Slider { value, step } => {
                let next = match command? {
                    Command::Home => 0.,
                    Command::End => 1.,
                    Command::Step(delta) => unit(value + delta as f32 * step),
                    _ => return None,
                };
                (next != value).then_some(Event::Change(id, next))
            }
            Role::Field { .. } => command.map(|key| Event::Edit(id, key)),
            Role::Tab(_) | Role::Radio(_) if click.is_none() => {
                let i = self.ui.buttons.iter().position(|b| b.0 == id)?;
                let range = &self.stops.iter().find(|s| s.buttons.contains(&i))?.buttons;
                if range.len() <= 1 {
                    return None;
                }
                let next = match command? {
                    Command::Home => range.start,
                    Command::End => range.end - 1,
                    Command::Step(delta) => {
                        range.start
                            + ((i - range.start) as i64 + i64::from(delta))
                                .rem_euclid(range.len() as i64)
                                as usize
                    }
                    _ => return None,
                };
                let selected = self.ui.buttons[next].0;
                self.ui.focus = Some(selected);
                (selected != id).then_some(Event::Click(selected))
            }
            _ => click.map(Event::Click),
        }
    }
    pub fn paint(&self, painter: &mut impl Painter) {
        self.paint_with(painter, |_, _, _| {});
    }
    /// Draw custom canvases at their position in the tree, in logical pixels.
    pub fn paint_with<P: Painter>(
        &self,
        painter: &mut P,
        mut draw: impl FnMut(u32, &mut Scaled<'_, P>, Rect),
    ) {
        if self.zoom <= 0. {
            return;
        }
        let mut scaled = Scaled {
            painter,
            zoom: self.zoom,
            origin: self.origin,
        };
        for node in &self.tree.nodes {
            self.paint_node(&mut scaled, node);
            if let Role::Canvas(key) = node.role {
                draw(key, &mut scaled, node.rect);
            }
        }
    }
    pub fn show<'a>(
        &mut self,
        painter: &mut impl Painter,
        viewport: Rect,
        input: impl Into<Input<'a>>,
        view: impl View<M>,
    ) -> Option<Event<'a, M>> {
        self.build(viewport, view);
        let event = self.update(input);
        self.paint(painter);
        event
    }
}
