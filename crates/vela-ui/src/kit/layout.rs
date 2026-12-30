use super::{Align, Role, Style};
use crate::{Color, Point, Rect, metrics};
use std::ops::Range;

/// Emit into a flat, reusable frame. Functions returning `impl View<M>` can
/// compose arbitrary subtrees without heap allocation or trait objects.
pub trait View<M> {
    fn mount(self, tree: &mut Tree<M>);
}
impl<M> View<M> for () {
    fn mount(self, _: &mut Tree<M>) {}
}
impl<M, T: View<M>> View<M> for Option<T> {
    fn mount(self, tree: &mut Tree<M>) {
        if let Some(child) = self {
            child.mount(tree);
        }
    }
}
impl<M, T: View<M>, const N: usize> View<M> for [T; N] {
    fn mount(self, tree: &mut Tree<M>) {
        each(self).mount(tree);
    }
}
pub struct Each<I>(pub I);
pub fn each<I: IntoIterator>(items: I) -> Each<I> {
    Each(items)
}
impl<M, I: IntoIterator<Item: View<M>>> View<M> for Each<I> {
    fn mount(self, tree: &mut Tree<M>) {
        for child in self.0 {
            child.mount(tree);
        }
    }
}
macro_rules! siblings {
    ($first:ident:$index:tt $(, $next:ident:$i:tt)*) => {
        impl<M, $first: View<M>, $($next: View<M>),*> View<M> for ($first, $($next,)*) {
            fn mount(self, tree: &mut Tree<M>) {
                self.$index.mount(tree);
                $(self.$i.mount(tree);)*
            }
        }
    };
}
macro_rules! tuples {
    ($($t:ident:$i:tt,)* @ $next:ident:$index:tt $(, $rest:ident:$n:tt)*) => {
        siblings!($($t:$i,)* $next:$index);
        tuples!($($t:$i,)* $next:$index, @ $($rest:$n),*);
    };
    ($($t:ident:$i:tt,)* @) => {};
}
tuples!(@ A:0, B:1, C:2, D:3, E:4, F:5, G:6, H:7, I:8, J:9, K:10, L:11);

/// A preorder span, with `end` pointing past all descendants. Label and
/// sample ranges are valid for the current frame, not across a rebuild.
pub struct Layout<M> {
    pub role: Role,
    pub id: Option<M>,
    pub style: Style,
    pub label: Range<usize>,
    #[cfg(feature = "charts")]
    pub samples: Range<usize>,
    pub end: usize,
    pub size: Point,
    pub content: Point,
    pub weight: f32,
    pub rect: Rect,
    pub disabled: bool,
    pub accent: Option<Color>,
}

pub struct Tree<M> {
    pub nodes: Vec<Layout<M>>,
    pub dialog: Option<usize>,
    pub has_scroll: bool,
    #[cfg(feature = "editor")]
    pub popup: Option<(usize, Option<usize>, M)>,
    #[cfg(feature = "editor")]
    pub popup_focus: Option<M>,
    pub labels: String,
    #[cfg(feature = "charts")]
    pub samples: Vec<f32>,
    /// Scratch buffer reused for `Role::Table` shared column width alignment.
    pub col_widths: Vec<f32>,
}
impl<M> Default for Tree<M> {
    fn default() -> Self {
        Self::with_capacity(64, 512)
    }
}
impl<M> Tree<M> {
    pub fn with_capacity(nodes: usize, bytes: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            dialog: None,
            has_scroll: false,
            #[cfg(feature = "editor")]
            popup: None,
            #[cfg(feature = "editor")]
            popup_focus: None,
            labels: String::with_capacity(bytes),
            #[cfg(feature = "charts")]
            samples: Vec::with_capacity(256),
            col_widths: Vec::with_capacity(8),
        }
    }
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.dialog = None;
        self.has_scroll = false;
        #[cfg(feature = "editor")]
        {
            self.popup = None;
            self.popup_focus = None;
        }
        self.labels.clear();
        #[cfg(feature = "charts")]
        self.samples.clear();
        self.col_widths.clear();
    }
    pub fn begin(&mut self, role: Role, label: &str, id: Option<M>, style: Style) -> usize {
        let index = self.nodes.len();
        if role == Role::Dialog {
            self.dialog = Some(index);
        }
        if super::is_scroll_role(role) {
            self.has_scroll = true;
        }
        let start = self.labels.len();
        self.labels.push_str(label);
        self.nodes.push(Layout {
            role,
            id,
            style,
            label: start..self.labels.len(),
            #[cfg(feature = "charts")]
            samples: 0..0,
            end: index + 1,
            size: [0.; 2],
            content: [0.; 2],
            weight: 0.,
            rect: [0.; 4],
            disabled: false,
            accent: None,
        });
        index
    }
    /// Measure only direct children; their intrinsic sizes are already known.
    pub fn finish(&mut self, index: usize) {
        let end = self.nodes.len();
        self.nodes[index].end = end;
        if self.nodes[index].role == Role::Table {
            self.align_table_columns(index);
        }
        let (head, children) = self.nodes.split_at_mut(index + 1);
        let node = &mut head[index];
        let style = node.style;
        let mut size = [0_f32; 2];
        if !children.is_empty() {
            let axis = usize::from(!is_horizontal(node.role));
            let mut i = 0;
            while let Some(child) = children.get(i) {
                if node.role == Role::Layers {
                    size[axis] = size[axis].max(child.size[axis]);
                } else {
                    if i != 0 {
                        size[axis] += style.gap;
                    }
                    size[axis] += child.size[axis];
                }
                size[1 - axis] = size[1 - axis].max(child.size[1 - axis]);
                node.weight += child.style.grow;
                i = child.end - index - 1;
            }
        } else {
            if !node.label.is_empty() && !matches!(node.role, Role::Field { .. }) {
                size = metrics::measure(&self.labels[node.label.clone()], style.scale);
            }
            size[0] += match node.role {
                Role::Checkbox(_) | Role::Radio(_) | Role::Disclosure(_) => 30.,
                Role::Switch(_) => 56.,
                _ => 0.,
            };
            if matches!(node.role, Role::Field { .. }) {
                size = [style.scale * 8. + 2., style.scale * 8.];
            }
        }
        #[cfg(feature = "editor")]
        if let Role::VirtualList {
            row_extent,
            total_rows,
            ..
        } = node.role
        {
            size[1] = if total_rows == 0 {
                0.
            } else {
                total_rows as f32 * row_extent + total_rows.saturating_sub(1) as f32 * style.gap
            };
        }
        node.content = size;
        node.size = std::array::from_fn(|i| (size[i] + 2. * style.padding[i]).max(style.min[i]));
        match node.role {
            Role::ScrollY { max_height, .. } => {
                node.size[1] = node.size[1].min(max_height.max(style.min[1]));
            }
            #[cfg(feature = "editor")]
            Role::VirtualList { max_height, .. } | Role::Popup { max_height } => {
                node.size[1] = node.size[1].min(max_height.max(style.min[1]));
            }
            _ => (),
        }
    }

    fn align_table_columns(&mut self, table_index: usize) {
        let table_end = self.nodes[table_index].end;
        self.col_widths.clear();
        // Pass 1: find maximum intrinsic width for each non-grow column across sibling rows.
        let mut r = table_index + 1;
        while r < table_end {
            let row_end = self.nodes[r].end;
            if matches!(self.nodes[r].role, Role::Row | Role::SelectableRow(_)) {
                let mut col = 0;
                let mut c = r + 1;
                while c < row_end {
                    let cell = &self.nodes[c];
                    if cell.style.grow == 0. {
                        if col >= self.col_widths.len() {
                            self.col_widths.resize(col + 1, 0.);
                        }
                        self.col_widths[col] = self.col_widths[col].max(cell.size[0]);
                    }
                    c = cell.end;
                    col += 1;
                }
            }
            r = row_end;
        }
        if self.col_widths.is_empty() {
            return;
        }
        // Pass 2: apply shared column widths and recompute each row's horizontal extent.
        let mut r = table_index + 1;
        while r < table_end {
            let row_end = self.nodes[r].end;
            if matches!(self.nodes[r].role, Role::Row | Role::SelectableRow(_)) {
                let row_style = self.nodes[r].style;
                let mut total_w = 0_f32;
                let mut col = 0;
                let mut c = r + 1;
                while c < row_end {
                    if self.nodes[c].style.grow == 0.
                        && let Some(&shared_w) = self.col_widths.get(col)
                    {
                        self.nodes[c].size[0] = self.nodes[c].size[0].max(shared_w);
                    }
                    if col != 0 {
                        total_w += row_style.gap;
                    }
                    total_w += self.nodes[c].size[0];
                    c = self.nodes[c].end;
                    col += 1;
                }
                self.nodes[r].content[0] = total_w;
                self.nodes[r].size[0] = (total_w + 2. * row_style.padding[0]).max(row_style.min[0]);
            }
            r = row_end;
        }
    }

    /// Assign logical rectangles, propagating disabled state and accent. No
    /// remeasurement, temporary child lists or searches for matching end tags.
    pub fn arrange(&mut self, index: usize, rect: Rect, disabled: bool, accent: Option<Color>) {
        let node = &mut self.nodes[index];
        node.rect = rect;
        let disabled = disabled || node.style.disabled;
        let accent = node.style.accent.or(accent);
        node.disabled = disabled;
        node.accent = accent;
        let end = node.end;
        let mut i = index + 1;
        if i == end {
            return;
        }
        let style = node.style;
        let role = node.role;
        let content = node.content;
        let weight = node.weight;
        let [x, y, w, h] = rect;
        let [px, py] = style.padding;
        let mut pos = [x + px, y + py];
        let inner = [(w - 2. * px).max(0.), (h - 2. * py).max(0.)];
        if role == Role::Layers {
            while i < end {
                let child_role = self.nodes[i].role;
                let child_size = self.nodes[i].size;
                let next = self.nodes[i].end;
                let bounds = match child_role {
                    Role::Dialog => {
                        let [cw, ch] = child_size;
                        [x + (w - cw) * 0.5, y + (h - ch) * 0.5, cw, ch]
                    }
                    #[cfg(feature = "editor")]
                    Role::Popup { max_height } => {
                        self.popup_bounds(i, child_size, max_height, rect)
                    }
                    _ => [pos[0], pos[1], inner[0], inner[1]],
                };
                self.arrange(i, bounds, disabled, accent);
                i = next;
            }
            return;
        }
        if let Role::ScrollY {
            offset,
            max_height,
            line_height,
        } = role
        {
            let max_scroll = (content[1] - inner[1]).max(0.);
            let clamped = offset.clamp(0., max_scroll);
            self.nodes[index].role = Role::ScrollY {
                offset: clamped,
                max_height,
                line_height,
            };
            pos[1] -= clamped;
            while i < end {
                let child = &self.nodes[i];
                let next = child.end;
                let mut size = child.size;
                let mut at = pos;
                let slack = (inner[0] - size[0]).max(0.);
                match style.align {
                    Align::Start => (),
                    Align::Center => at[0] += slack * 0.5,
                    Align::End => at[0] += slack,
                    Align::Stretch => size[0] += slack,
                }
                self.arrange(i, [at[0], at[1], size[0], size[1]], disabled, accent);
                pos[1] += size[1] + style.gap;
                i = next;
            }
            return;
        }
        #[cfg(feature = "editor")]
        if let Role::VirtualList {
            offset,
            max_height,
            row_extent,
            total_rows,
            first_row,
        } = role
        {
            let max_scroll = (content[1] - inner[1]).max(0.);
            let clamped = offset.clamp(0., max_scroll);
            self.nodes[index].role = Role::VirtualList {
                offset: clamped,
                max_height,
                row_extent,
                total_rows,
                first_row,
            };
            let stride = row_extent + style.gap;
            pos[1] += first_row as f32 * stride - clamped;
            while i < end {
                let child = &self.nodes[i];
                let next = child.end;
                let mut size = [child.size[0], row_extent.max(child.size[1])];
                let mut at = pos;
                let slack = (inner[0] - size[0]).max(0.);
                match style.align {
                    Align::Start => (),
                    Align::Center => at[0] += slack * 0.5,
                    Align::End => at[0] += slack,
                    Align::Stretch => size[0] += slack,
                }
                self.arrange(i, [at[0], at[1], size[0], size[1]], disabled, accent);
                pos[1] += stride;
                i = next;
            }
            return;
        }
        #[cfg(feature = "editor")]
        let popup_scroll_cap = if matches!(role, Role::Popup { .. }) && content[1] > inner[1] {
            let mut fixed = 0.0f32;
            let mut scroll_children = 0usize;
            let mut child_count = 0usize;
            let mut scan = i;
            while scan < end {
                let child = &self.nodes[scan];
                if super::is_scroll_role(child.role) {
                    scroll_children += 1;
                } else {
                    fixed += child.size[1];
                }
                child_count += 1;
                scan = child.end;
            }
            let gaps = style.gap * child_count.saturating_sub(1) as f32;
            let remaining = (inner[1] - fixed - gaps).max(0.0);
            Some(if scroll_children > 0 {
                remaining / scroll_children as f32
            } else {
                inner[1]
            })
        } else {
            None
        };
        let a = usize::from(!is_horizontal(role));
        let b = 1 - a;
        let extra = if weight > 0. {
            (inner[a] - content[a]).max(0.) / weight
        } else {
            0.
        };
        while i < end {
            let child = &self.nodes[i];
            let child_role = child.role;
            let next = child.end;
            let mut size = child.size;
            size[a] += child.style.grow * extra;
            #[cfg(feature = "editor")]
            if let Some(cap) = popup_scroll_cap {
                if super::is_scroll_role(child_role) {
                    size[1] = size[1].min(cap);
                } else {
                    let avail = (y + py + inner[1] - pos[1]).max(0.0);
                    size[1] = size[1].min(avail);
                }
            }
            #[cfg(not(feature = "editor"))]
            let _ = child_role;
            let mut at = pos;
            let slack = (inner[b] - size[b]).max(0.);
            match style.align {
                Align::Start => (),
                Align::Center => at[b] += slack * 0.5,
                Align::End => at[b] += slack,
                Align::Stretch => size[b] += slack,
            }
            self.arrange(i, [at[0], at[1], size[0], size[1]], disabled, accent);
            pos[a] += size[a] + style.gap;
            i = next;
        }
    }

    #[cfg(feature = "editor")]
    fn popup_bounds(
        &self,
        popup_index: usize,
        child_size: Point,
        max_height: f32,
        [vx, vy, vw, vh]: Rect,
    ) -> Rect {
        let anchor_rect = self
            .popup
            .as_ref()
            .filter(|(idx, _, _)| *idx == popup_index)
            .and_then(|(_, anchor_node, _)| *anchor_node)
            .and_then(|ai| self.nodes.get(ai))
            .map(|n| n.rect);
        let Some([ax, ay, aw, ah]) = anchor_rect else {
            let pw = child_size[0].min(vw);
            let ph = child_size[1].min(max_height).min(vh);
            return [vx + (vw - pw) * 0.5, vy + (vh - ph) * 0.5, pw, ph];
        };
        let pw = child_size[0].max(aw).min(vw);
        let below_space = (vy + vh - (ay + ah + 4.)).max(0.);
        let above_space = (ay - 4. - vy).max(0.);
        let desired_h = child_size[1].min(max_height);
        let (py, ph) = if desired_h <= below_space || below_space >= above_space {
            let avail = if below_space > 0. {
                below_space
            } else {
                vh.min(48.)
            };
            let h = desired_h.min(avail).min(vh);
            let y = (ay + ah + 4.).min(vy + vh - h).max(vy);
            (y, h)
        } else {
            let avail = if above_space > 0. {
                above_space
            } else {
                vh.min(48.)
            };
            let h = desired_h.min(avail).min(vh);
            let y = (ay - 4. - h).max(vy);
            (y, h)
        };
        let px = ax.min(vx + vw - pw).max(vx);
        [px, py, pw, ph]
    }
}

#[inline]
pub fn is_horizontal(role: Role) -> bool {
    matches!(role, Role::Row | Role::Tabs | Role::SelectableRow(_))
}
