use super::{Align, Node, Role, Tree, View, caption, each, scroll_y, selectable_row, spacer, text};

/// An item in a grouped [`dropdown_popup`]. `Group` headings are non-interactive labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropdownItem<'a> {
    Group(&'a str),
    Option {
        label: &'a str,
        value: usize,
        disabled: bool,
    },
}

/// Host-owned open/scroll/selection state for an anchored grouped dropdown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropdownState {
    pub open: bool,
    pub selected: usize,
    pub scroll: f32,
}

impl Default for DropdownState {
    fn default() -> Self {
        Self {
            open: false,
            selected: 0,
            scroll: 0.,
        }
    }
}

impl DropdownState {
    pub fn new(selected: usize) -> Self {
        Self {
            open: false,
            selected,
            scroll: 0.,
        }
    }

    #[inline]
    pub fn toggle(&mut self) {
        self.open = !self.open;
    }

    #[inline]
    pub fn close(&mut self) {
        self.open = false;
    }

    #[inline]
    pub fn select(&mut self, value: usize) {
        self.selected = value;
        self.open = false;
    }
}

/// Compact inline trigger button for a grouped dropdown. Place in normal inspector flow;
/// opening the menu never expands or shrinks the surrounding layout.
pub type DropdownTriggerNode<'a, M> =
    Node<'a, M, (Node<'a, M>, Node<'static, M>, Node<'static, M>)>;

pub fn dropdown_trigger<'a, M>(label: &'a str, open: bool, id: M) -> DropdownTriggerNode<'a, M> {
    selectable_row(
        open,
        id,
        (text(label), spacer(), caption(if open { "^" } else { "v" })),
    )
    .height(34.)
}

/// Anchored, height-limited overlay wrapper. Mount last inside `layers((page, open.then(...)))`.
/// Automatically positions below (or flips above) `anchor`, clips inside `max_height`,
/// dismisses on Escape or outside click, and restores focus to `anchor` when closed.
pub struct AnchoredPopup<M, C> {
    pub anchor: M,
    pub dismiss: M,
    pub max_height: f32,
    /// Optional focus target applied once when the popup's modal scope opens.
    pub initial_focus: Option<M>,
    pub children: C,
}

impl<M, C> AnchoredPopup<M, C> {
    pub fn with_initial_focus(mut self, focus: Option<M>) -> Self {
        self.initial_focus = focus;
        self
    }
}

impl<M: Copy + Eq, C: View<M>> View<M> for AnchoredPopup<M, C> {
    fn mount(self, tree: &mut Tree<M>) {
        let node = Node::new(
            Role::Popup {
                max_height: self.max_height.max(48.),
            },
            "",
            Some(self.dismiss),
            self.children,
        )
        .padding(6.)
        .gap(4.)
        .align(Align::Stretch);
        let anchor_node = tree.nodes.iter().rposition(|n| n.id == Some(self.anchor));
        let index = tree.begin(node.role, node.label, node.id, node.style);
        tree.popup = Some((index, anchor_node, self.anchor));
        tree.popup_focus = self.initial_focus;
        node.children.mount(tree);
        tree.finish(index);
    }
}

/// Mount an anchored, height-limited grouped dropdown overlay for `items`.
/// `Group` rows are non-focusable headings; `Option` rows navigate with Arrow/Tab/PageUp/PageDown/Home/End
/// without premature commit and emit `Event::Click(map_option(value))` on Enter/Space/click.
/// Opening requests initial focus and scroll-to-visible for the enabled option whose `value` matches
/// `state.selected` (leaving initial focus unset when no enabled option matches).
pub fn dropdown_popup<'a, M: Copy + Eq + 'a>(
    anchor: M,
    dismiss: M,
    scroll_id: M,
    max_height: f32,
    state: DropdownState,
    items: &'a [DropdownItem<'a>],
    map_option: impl Fn(usize) -> M + Copy + 'a,
) -> impl View<M> + 'a {
    let max_h = if max_height.is_finite() {
        max_height.max(64.)
    } else {
        240.
    };
    let inner_max = (max_h - 12.).max(48.);
    let initial_focus = items.iter().find_map(|item| match *item {
        DropdownItem::Option {
            value,
            disabled: false,
            ..
        } if value == state.selected => Some(map_option(value)),
        _ => None,
    });
    AnchoredPopup {
        anchor,
        dismiss,
        max_height: max_h,
        initial_focus,
        children: scroll_y(
            scroll_id,
            state.scroll,
            inner_max,
            each(items.iter().copied().map(move |item| {
                match item {
                    DropdownItem::Group(title) => DropdownRow::Group(caption(title).inset(8., 4.)),
                    DropdownItem::Option {
                        label,
                        value,
                        disabled,
                    } => DropdownRow::Option(
                        selectable_row(value == state.selected, map_option(value), text(label))
                            .height(30.)
                            .disabled(disabled),
                    ),
                }
            })),
        )
        .gap(2.),
    }
}

enum DropdownRow<'a, M> {
    Group(Node<'a, M>),
    Option(Node<'static, M, Node<'a, M>>),
}

impl<M> View<M> for DropdownRow<'_, M> {
    fn mount(self, tree: &mut Tree<M>) {
        match self {
            Self::Group(node) => node.mount(tree),
            Self::Option(node) => node.mount(tree),
        }
    }
}
