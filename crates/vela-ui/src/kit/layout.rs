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
    pub labels: String,
    #[cfg(feature = "charts")]
    pub samples: Vec<f32>,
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
            labels: String::with_capacity(bytes),
            #[cfg(feature = "charts")]
            samples: Vec::with_capacity(256),
        }
    }
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.dialog = None;
        self.labels.clear();
        #[cfg(feature = "charts")]
        self.samples.clear();
    }
    pub fn begin(&mut self, role: Role, label: &str, id: Option<M>, style: Style) -> usize {
        let index = self.nodes.len();
        if role == Role::Dialog {
            self.dialog = Some(index);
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
        let (head, children) = self.nodes.split_at_mut(index + 1);
        let node = &mut head[index];
        node.end = index + 1 + children.len();
        let style = node.style;
        let mut size = [0_f32; 2];
        if !children.is_empty() {
            let axis = usize::from(!matches!(node.role, Role::Row | Role::Tabs));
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
        node.content = size;
        node.size = std::array::from_fn(|i| (size[i] + 2. * style.padding[i]).max(style.min[i]));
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
        let [x, y, w, h] = rect;
        let [px, py] = style.padding;
        let mut pos = [x + px, y + py];
        let inner = [w - 2. * px, h - 2. * py];
        if node.role == Role::Layers {
            while i < end {
                let child = &self.nodes[i];
                let next = child.end;
                let bounds = if child.role == Role::Dialog {
                    let [cw, ch] = child.size;
                    [x + (w - cw) * 0.5, y + (h - ch) * 0.5, cw, ch]
                } else {
                    [pos[0], pos[1], inner[0], inner[1]]
                };
                self.arrange(i, bounds, disabled, accent);
                i = next;
            }
            return;
        }
        let a = usize::from(!matches!(node.role, Role::Row | Role::Tabs));
        let b = 1 - a;
        let extra = if node.weight > 0. {
            (inner[a] - node.content[a]).max(0.) / node.weight
        } else {
            0.
        };
        while i < end {
            let child = &self.nodes[i];
            let next = child.end;
            let mut size = child.size;
            size[a] += child.style.grow * extra;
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
}
