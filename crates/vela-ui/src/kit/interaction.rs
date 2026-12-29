#[cfg(feature = "editor")]
use super::point_in_rect;
use super::{
    Layout, Palette, Role, Scaled, Tree, View, column, inner_rect, is_scroll_role, scroll_metrics,
    unit,
};
use crate::{Painter, Point, PointerTransition, Rect, Ui, UiInput, intersect_rect};

/// Optional editing or paging command in addition to pointer/navigation input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command<'a> {
    Step(i32),
    /// Signed page delta (`-1` = PageUp, `+1` = PageDown).
    Page(i32),
    Home,
    End,
    Insert(&'a str),
    Backspace,
    Delete,
    /// Escape or platform Back. Dispatch the active dialog or popup's dismissal message.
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

/// Lifecycle phase of a captured `canvas_drag` gesture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragPhase {
    Start,
    Move,
    End,
    Cancel,
}

/// Logical-coordinate drag payload emitted by `canvas_drag`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drag {
    pub phase: DragPhase,
    /// Current pointer position relative to the canvas top-left, in logical pixels.
    pub position: Point,
    /// Logical delta since the previous drag position (`[0., 0.]` on `Start` and `Cancel`).
    pub delta: Point,
    /// Logical press origin relative to the canvas top-left.
    pub origin: Point,
}

/// Persistent active drag state stored on [`Surface`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragState<M> {
    pub id: M,
    pub origin: Point,
    pub last: Point,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event<'a, M> {
    Click(M),
    Change(M, f32),
    Edit(M, Command<'a>),
    Drag(M, Drag),
    Scroll(M, f32),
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

/// True for roles that participate in button focus/hit registration when `id.is_some()`.
#[inline]
pub fn is_focusable_role(role: Role) -> bool {
    match role {
        Role::Dialog | Role::ScrollY { .. } => false,
        #[cfg(feature = "editor")]
        Role::Popup { .. } | Role::VirtualList { .. } => false,
        _ => true,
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
    /// Active captured `canvas_drag` gesture, if any.
    pub drag: Option<DragState<M>>,
    /// Focus observed at the end of the previous `update`, used for reveal-on-focus.
    pub last_focus: Option<M>,
    /// Reusable clip stack populated during `build_scaled`.
    pub clip_stack: Vec<(usize, Rect)>,
    /// True when the current frame contains at least one scrolling viewport.
    pub has_scroll: bool,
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
            drag: None,
            last_focus: None,
            clip_stack: Vec::with_capacity(4),
            has_scroll: false,
        }
    }
}
impl<M: Copy + Eq> Surface<M> {
    /// Layout once, collecting physical hit bounds for the shared input router.
    /// `tree.nodes` retains logical coordinates relative to `origin`.
    pub fn build(&mut self, viewport: Rect, view: impl View<M>) {
        self.build_scaled(viewport, 1., view);
    }

    /// Like [`Surface::build`], composing display DPI (`pixels_per_unit`) with fit-to-viewport
    /// scaling and projecting hit rectangles in the same pass.
    pub fn build_scaled(&mut self, [x, y, w, h]: Rect, pixels_per_unit: f32, view: impl View<M>) {
        self.tree.clear();
        self.ui.buttons.clear();
        self.stops.clear();
        self.clip_stack.clear();
        column(view).mount(&mut self.tree);
        self.has_scroll = self.tree.has_scroll;
        let nodes = &mut self.tree.nodes;
        let [mw, mh] = nodes[0].size;
        self.origin = [x, y];
        let ppu = if pixels_per_unit.is_finite() && pixels_per_unit > 0. {
            pixels_per_unit
        } else {
            1.
        };
        self.zoom = (w.max(0.) / mw.max(1.))
            .min(h.max(0.) / mh.max(1.))
            .min(ppu);
        if self.zoom <= 0. {
            return;
        }
        if nodes.get(1).is_some_and(|child| child.end == nodes.len()) {
            nodes[1].style.grow = 1.;
            nodes[0].weight = 1.;
        }
        self.tree
            .arrange(0, [0., 0., w / self.zoom, h / self.zoom], false, None);
        let scope = self.overlay_scope();
        let dismiss = scope.as_ref().map(|(id, _, _)| *id);
        if dismiss != self.dialog.map(|(id, _)| id) {
            let restore = scope
                .as_ref()
                .and_then(|(_, _, explicit)| *explicit)
                .or_else(|| self.dialog.map_or(self.ui.focus, |(_, focus)| focus));
            #[cfg(feature = "editor")]
            let initial_focus = self
                .tree
                .popup
                .filter(|(pi, _, _)| self.tree.nodes[*pi].id == dismiss)
                .and(self.tree.popup_focus);
            #[cfg(not(feature = "editor"))]
            let initial_focus: Option<M> = None;
            self.ui.capture = None;
            self.ui.hover = None;
            self.drag = None;
            self.ui.focus = if dismiss.is_none() {
                self.dialog.and_then(|(_, focus)| focus)
            } else {
                initial_focus
            };
            self.last_focus = if dismiss.is_none() {
                self.ui.focus
            } else {
                None
            };
            self.dialog = dismiss.map(|id| (id, restore));
        }
        let active = scope.map_or(0..self.tree.nodes.len(), |(_, range, _)| range);
        #[cfg(feature = "editor")]
        if let Some((popup_idx, _, _)) = self.tree.popup {
            let popup = &self.tree.nodes[popup_idx];
            if active.start == popup_idx + 1 && active.end == popup.end {
                self.clip_stack.push((popup.end, inner_rect(popup)));
            }
        }
        let mut group_end = 0;
        let mut group_start = 0;
        for index in active {
            while self.clip_stack.last().is_some_and(|&(end, _)| end <= index) {
                self.clip_stack.pop();
            }
            let node = &self.tree.nodes[index];
            if is_scroll_role(node.role) {
                let inner = inner_rect(node);
                let clipped = match self.clip_stack.last() {
                    Some(&(_, parent)) => intersect_rect(parent, inner),
                    None => inner,
                };
                self.clip_stack.push((node.end, clipped));
                continue;
            }
            if matches!(node.role, Role::Tabs | Role::RadioGroup) {
                group_end = node.end;
                group_start = self.ui.buttons.len();
            }
            if !node.disabled
                && is_focusable_role(node.role)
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
                let hit = match self.clip_stack.last() {
                    Some(&(_, clip)) => intersect_rect(node.rect, clip),
                    None => node.rect,
                };
                let [left, top, width, height] = hit.map(|v| v * self.zoom);
                let projected = if width <= 0. || height <= 0. {
                    [0.; 4]
                } else {
                    [x + left, y + top, width, height]
                };
                self.ui.buttons.push((id, projected));
            }
        }
        self.clip_stack.clear();
    }

    pub fn overlay_scope(&self) -> Option<(M, std::ops::Range<usize>, Option<M>)> {
        let dialog = self.tree.dialog.and_then(|i| {
            let node = &self.tree.nodes[i];
            Some((i, node.id?, i + 1..node.end, None))
        });
        #[cfg(feature = "editor")]
        let popup = self.tree.popup.and_then(|(i, _, anchor)| {
            let node = &self.tree.nodes[i];
            Some((i, node.id?, i + 1..node.end, Some(anchor)))
        });
        #[cfg(not(feature = "editor"))]
        let popup: Option<(usize, M, std::ops::Range<usize>, Option<M>)> = None;

        let chosen = match (dialog, popup) {
            (Some(d), Some(p)) => {
                if p.0 > d.0 {
                    Some(p)
                } else {
                    Some(d)
                }
            }
            (Some(d), None) => Some(d),
            (None, Some(p)) => Some(p),
            (None, None) => None,
        };
        chosen.map(|(_, id, range, restore)| (id, range, restore))
    }

    pub fn control(&self, id: M) -> Option<&Layout<M>> {
        self.tree
            .nodes
            .iter()
            .find(|n| n.id == Some(id) && !n.disabled && is_focusable_role(n.role))
    }

    /// Project a logical layout rectangle into physical surface coordinates using the
    /// most recent [`Self::build`] / [`Self::build_scaled`] `origin` and `zoom`.
    #[inline]
    pub fn project(&self, [x, y, w, h]: Rect) -> Rect {
        [
            self.origin[0] + x * self.zoom,
            self.origin[1] + y * self.zoom,
            w * self.zoom,
            h * self.zoom,
        ]
    }

    /// Physical screen rectangle of the laid-out node with `id`, independent of the
    /// active modal input scope (dialogs and popups). Hit testing stays modal via
    /// [`Self::hit_rect`]. Returns `None` when `id` is absent or the surface has zero size.
    pub fn screen_rect(&self, id: M) -> Option<Rect> {
        if self.zoom <= 0. {
            return None;
        }
        let node = self.tree.nodes.iter().find(|n| n.id == Some(id))?;
        let rect = self.project(node.rect);
        (rect[2] > 0. && rect[3] > 0.).then_some(rect)
    }

    /// Physical hit rectangle registered for `id` in the most recent `build` / `build_scaled`.
    pub fn hit_rect(&self, id: M) -> Option<Rect> {
        self.ui.buttons.iter().find(|b| b.0 == id).map(|b| b.1)
    }

    /// Center of the physical hit rectangle for `id`, or `None` if hidden or clipped offscreen.
    pub fn hit_center(&self, id: M) -> Option<Point> {
        let [x, y, w, h] = self.hit_rect(id)?;
        (w > 0. && h > 0.).then_some([x + w * 0.5, y + h * 0.5])
    }

    #[inline]
    pub fn to_logical(&self, [px, py]: Point) -> Point {
        [
            (px - self.origin[0]) / self.zoom,
            (py - self.origin[1]) / self.zoom,
        ]
    }

    #[inline]
    fn to_local(&self, point: Point, rect: Rect) -> Point {
        let [lx, ly] = self.to_logical(point);
        [lx - rect[0], ly - rect[1]]
    }

    pub fn update<'a>(&mut self, input: impl Into<Input<'a>>) -> Option<Event<'a, M>> {
        let Input { mut ui, command } = input.into();
        if self.zoom <= 0. {
            return None;
        }
        let prev_focus = self.last_focus;

        // 1. Escape / Back dismissal of active dialog or anchored popup.
        if command == Some(Command::Dismiss)
            && let Some((dismiss, _)) = self.dialog
        {
            self.ui.capture = None;
            self.drag = None;
            return Some(Event::Click(dismiss));
        }

        // 2. Click-outside dismissal for active anchored popup.
        #[cfg(feature = "editor")]
        if let Some((popup_idx, _, _)) = self.tree.popup
            && let Some((dismiss, _)) = self.dialog
            && self.tree.nodes.get(popup_idx).and_then(|n| n.id) == Some(dismiss)
        {
            let press_at = if !ui.transitions.is_empty() {
                ui.transitions.iter().find_map(|t| match *t {
                    PointerTransition::Press(p) => Some(p.or(ui.pointer)),
                    _ => None,
                })
            } else if !ui.cancel && ui.pressed {
                Some(ui.pressed_at.or(ui.pointer))
            } else {
                None
            };
            if let Some(point_opt) = press_at {
                let inside = point_opt.is_some_and(|pt| {
                    point_in_rect(self.to_logical(pt), self.tree.nodes[popup_idx].rect)
                });
                if !inside {
                    self.ui.capture = None;
                    self.drag = None;
                    return Some(Event::Click(dismiss));
                }
            }
        }

        // 3. Cancel active `canvas_drag` before `Ui::interact` clears capture.
        if let Some(active_drag) = self.drag {
            let cancelled = ui.cancel
                || ui.transitions.contains(&PointerTransition::Cancel)
                || self.control(active_drag.id).is_none();
            if cancelled {
                self.drag = None;
                self.ui.capture = None;
                return Some(Event::Drag(
                    active_drag.id,
                    Drag {
                        phase: DragPhase::Cancel,
                        position: active_drag.last,
                        delta: [0.; 2],
                        origin: active_drag.origin,
                    },
                ));
            }
        }

        // 4. PageUp/PageDown and popup Home/End handling.
        if let Some(Command::Page(delta)) = command
            && delta != 0
            && let Some(ev) = self.handle_page(delta, ui.pointer)
        {
            self.last_focus = self.ui.focus;
            return Some(ev);
        }
        #[cfg(feature = "editor")]
        if self.tree.popup.is_some()
            && matches!(command, Some(Command::Home | Command::End))
            && !self.stops.is_empty()
            && self
                .ui
                .focus
                .and_then(|id| self.control(id))
                .is_none_or(|n| {
                    !matches!(
                        n.role,
                        Role::Field { .. } | Role::Slider { .. } | Role::Tab(_) | Role::Radio(_)
                    )
                })
        {
            let target_stop = if command == Some(Command::Home) {
                0
            } else {
                self.stops.len() - 1
            };
            self.ui.focus = Some(self.ui.buttons[self.stops[target_stop].selected].0);
            let reveal = self.reveal_focused();
            self.last_focus = self.ui.focus;
            return reveal;
        }

        // 5. Stop-based keyboard traversal.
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

        // Snapshot first press position for single-frame `canvas_drag` press+release transitions.
        let first_press = if !ui.transitions.is_empty() {
            ui.transitions.iter().find_map(|t| match *t {
                PointerTransition::Press(p) => p.or(ui.pointer),
                _ => None,
            })
        } else if !ui.cancel && ui.pressed {
            ui.pressed_at.or(ui.pointer)
        } else {
            None
        };

        #[cfg(feature = "editor")]
        let keep_popup_unfocused = if self.tree.popup.is_some() && self.ui.focus.is_none() {
            if ui.navigate != 0 && !self.ui.buttons.is_empty() {
                let len = self.ui.buttons.len() as i64;
                let idx = if ui.navigate > 0 {
                    (i64::from(ui.navigate) - 1).rem_euclid(len)
                } else {
                    i64::from(ui.navigate).rem_euclid(len)
                } as usize;
                self.ui.focus = Some(self.ui.buttons[idx].0);
                ui.navigate = 0;
                false
            } else {
                ui.accept = false;
                true
            }
        } else {
            false
        };

        let mut release = None;
        let click = self.ui.interact(ui, |id, point, inside| {
            if release.is_none()
                && point.is_some()
                && (inside
                    || self.tree.nodes.iter().any(|n| {
                        n.id == Some(id) && matches!(n.role, Role::Slider { .. } | Role::Canvas(_))
                    }))
            {
                release = Some((id, point));
            }
        });
        #[cfg(feature = "editor")]
        if keep_popup_unfocused && self.ui.capture.is_none() && click.is_none() && release.is_none()
        {
            self.ui.focus = None;
        }

        // 6. Native `canvas_drag` capture, move, end (including single-frame press+release).
        if let Some((id, Some(end_pt))) = release
            && let Some(node) = self.control(id)
            && matches!(node.role, Role::Canvas(_))
        {
            let rect = node.rect;
            let pos = self.to_local(end_pt, rect);
            let (origin, delta) = if let Some(prev) = self.drag.take().filter(|d| d.id == id) {
                (prev.origin, [pos[0] - prev.last[0], pos[1] - prev.last[1]])
            } else {
                let origin = first_press.map_or(pos, |pt| self.to_local(pt, rect));
                (origin, [pos[0] - origin[0], pos[1] - origin[1]])
            };
            self.last_focus = self.ui.focus;
            return Some(Event::Drag(
                id,
                Drag {
                    phase: DragPhase::End,
                    position: pos,
                    delta,
                    origin,
                },
            ));
        }
        if let Some(id) = self.ui.capture
            && let Some(node) = self.control(id)
            && matches!(node.role, Role::Canvas(_))
        {
            let rect = node.rect;
            let active_pt = ui.pointer.or(first_press);
            if let Some(pt) = active_pt {
                let pos = self.to_local(pt, rect);
                match self.drag {
                    Some(prev) if prev.id == id => {
                        let delta = [pos[0] - prev.last[0], pos[1] - prev.last[1]];
                        if delta[0].abs() > 1e-5 || delta[1].abs() > 1e-5 {
                            self.drag = Some(DragState {
                                id,
                                origin: prev.origin,
                                last: pos,
                            });
                            self.last_focus = self.ui.focus;
                            return Some(Event::Drag(
                                id,
                                Drag {
                                    phase: DragPhase::Move,
                                    position: pos,
                                    delta,
                                    origin: prev.origin,
                                },
                            ));
                        }
                    }
                    _ => {
                        let origin = first_press.map_or(pos, |p0| self.to_local(p0, rect));
                        self.drag = Some(DragState {
                            id,
                            origin,
                            last: pos,
                        });
                        self.last_focus = self.ui.focus;
                        return Some(Event::Drag(
                            id,
                            Drag {
                                phase: DragPhase::Start,
                                position: pos,
                                delta: [0.; 2],
                                origin,
                            },
                        ));
                    }
                }
            }
        } else if let Some(prev) = self.drag.take() {
            // Capture dropped without an explicit release point.
            self.last_focus = self.ui.focus;
            return Some(Event::Drag(
                prev.id,
                Drag {
                    phase: DragPhase::Cancel,
                    position: prev.last,
                    delta: [0.; 2],
                    origin: prev.origin,
                },
            ));
        }

        // 7. Slider & Field pointer interactions.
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
                    self.last_focus = self.ui.focus;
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
                    self.last_focus = self.ui.focus;
                    return Some(Event::Edit(id, Command::Place(start + at)));
                }
                _ => (),
            }
        }

        // 8. Mouse wheel / trackpad scroll on innermost hovered scroll container.
        if (ui.scroll_lines != [0.; 2] || ui.scroll_pixels != [0.; 2])
            && let Some(ptr) = ui.pointer
            && let Some(ev) = self.handle_wheel(ptr, ui.scroll_lines, ui.scroll_pixels)
        {
            self.last_focus = self.ui.focus;
            return Some(ev);
        }

        // 9. Keyboard command / button click dispatch.
        let mut emitted = None;
        if (command.is_some() || click.is_some())
            && let Some(id) = click.or(self.ui.focus)
            && let Some(node) = self.control(id)
        {
            emitted = match node.role {
                Role::Slider { value, step } => match command {
                    Some(Command::Home) => (value != 0.).then_some(Event::Change(id, 0.)),
                    Some(Command::End) => (value != 1.).then_some(Event::Change(id, 1.)),
                    Some(Command::Step(delta)) => {
                        let next = unit(value + delta as f32 * step);
                        (next != value).then_some(Event::Change(id, next))
                    }
                    _ => None,
                },
                Role::Field { .. } => command.map(|key| Event::Edit(id, key)),
                Role::Tab(_) | Role::Radio(_) if click.is_none() => {
                    self.step_choice_group(id, command)
                }
                Role::Canvas(_) => None,
                _ => click.map(Event::Click),
            };
        }

        // 10. Reveal-on-focus whenever keyboard navigation moved focus inside a scroll container.
        let focus_changed = self.ui.focus != prev_focus;
        self.last_focus = self.ui.focus;
        if emitted.is_some() {
            return emitted;
        }
        if focus_changed {
            return self.reveal_focused();
        }
        None
    }

    fn step_choice_group<'a>(
        &mut self,
        id: M,
        command: Option<Command<'a>>,
    ) -> Option<Event<'a, M>> {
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
                    + ((i - range.start) as i64 + i64::from(delta)).rem_euclid(range.len() as i64)
                        as usize
            }
            _ => return None,
        };
        let selected = self.ui.buttons[next].0;
        self.ui.focus = Some(selected);
        (selected != id).then_some(Event::Click(selected))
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
        #[cfg(feature = "editor")]
        let has_popup = self.tree.popup.is_some();
        #[cfg(not(feature = "editor"))]
        let has_popup = false;
        if !self.has_scroll && !has_popup {
            for node in &self.tree.nodes {
                self.paint_node(&mut scaled, node);
                if let Role::Canvas(key) = node.role {
                    draw(key, &mut scaled, node.rect);
                }
            }
            return;
        }
        // Stack-allocated clip stack (zero heap allocations) for nested scroll & popup viewports.
        type ClipEntry = (usize, Rect, Option<(Rect, f32, f32)>);
        let mut stack: [ClipEntry; 8] = [(0, [0.; 4], None); 8];
        let mut depth = 0usize;
        let mut clip_active = false;
        for (i, node) in self.tree.nodes.iter().enumerate() {
            while depth > 0 && stack[depth - 1].0 <= i {
                depth -= 1;
                let (_, _, bar) = stack[depth];
                let restored = if depth > 0 {
                    Some(stack[depth - 1].1)
                } else {
                    None
                };
                scaled.set_clip(restored);
                clip_active = restored.is_some();
                if let Some((bar_rect, offset, content_h)) = bar {
                    self.paint_scrollbar(&mut scaled, bar_rect, offset, content_h);
                }
            }
            if depth > 0 && node.end == i + 1 {
                let clip = stack[depth - 1].1;
                if intersect_rect(node.rect, clip)[2] <= 0. {
                    continue;
                }
            }
            self.paint_node(&mut scaled, node);
            if let Role::Canvas(key) = node.role {
                draw(key, &mut scaled, node.rect);
            }
            #[cfg(feature = "editor")]
            let is_popup = matches!(node.role, Role::Popup { .. });
            #[cfg(not(feature = "editor"))]
            let is_popup = false;
            if let Some((offset, content_h, _)) = scroll_metrics(node)
                && depth < stack.len()
            {
                let inner = inner_rect(node);
                let clipped = if depth > 0 {
                    intersect_rect(stack[depth - 1].1, inner)
                } else {
                    inner
                };
                stack[depth] = (node.end, clipped, Some((node.rect, offset, content_h)));
                depth += 1;
                scaled.set_clip(Some(clipped));
                clip_active = true;
            } else if is_popup && depth < stack.len() {
                let inner = inner_rect(node);
                let clipped = if depth > 0 {
                    intersect_rect(stack[depth - 1].1, inner)
                } else {
                    inner
                };
                stack[depth] = (node.end, clipped, None);
                depth += 1;
                scaled.set_clip(Some(clipped));
                clip_active = true;
            }
        }
        while depth > 0 {
            depth -= 1;
            let (_, _, bar) = stack[depth];
            let restored = if depth > 0 {
                Some(stack[depth - 1].1)
            } else {
                None
            };
            scaled.set_clip(restored);
            clip_active = restored.is_some();
            if let Some((bar_rect, offset, content_h)) = bar {
                self.paint_scrollbar(&mut scaled, bar_rect, offset, content_h);
            }
        }
        if clip_active {
            scaled.set_clip(None);
        }
    }

    pub fn show<'a>(
        &mut self,
        painter: &mut impl Painter,
        viewport: Rect,
        input: impl Into<Input<'a>>,
        view: impl View<M>,
    ) -> Option<Event<'a, M>> {
        self.show_scaled(painter, viewport, 1., input, view)
    }

    /// Combine [`Surface::build_scaled`], [`Surface::update`], and [`Surface::paint`].
    pub fn show_scaled<'a>(
        &mut self,
        painter: &mut impl Painter,
        viewport: Rect,
        pixels_per_unit: f32,
        input: impl Into<Input<'a>>,
        view: impl View<M>,
    ) -> Option<Event<'a, M>> {
        self.build_scaled(viewport, pixels_per_unit, view);
        let event = self.update(input);
        self.paint(painter);
        event
    }
}
