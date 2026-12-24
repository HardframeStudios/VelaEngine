use super::{Align, Node, Role};

/// Horizontal selectable row whose children are measured and arranged side-by-side
/// under a single keyboard/pointer target (`id`), preventing overlapping columns.
pub fn selectable_row<M, C>(selected: bool, id: M, children: C) -> Node<'static, M, C> {
    Node::new(Role::SelectableRow(selected), "", Some(id), children)
        .align(Align::Center)
        .inset(10., 6.)
        .gap(10.)
}

/// Vertical stack of rows (`row` or `selectable_row`) that synchronizes the widths
/// of non-growing sibling columns across every row in the table.
pub fn table<M, C>(children: C) -> Node<'static, M, C> {
    Node::new(Role::Table, "", None, children)
        .align(Align::Stretch)
        .gap(4.)
}
