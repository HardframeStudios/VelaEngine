use super::{Align, Node, Role};
use std::ops::Range;

/// Host-owned state for a bounded virtualized vertical list (`virtual_list`).
/// Only rows within [`VirtualListState::visible_range`] need to be mounted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualListState {
    pub offset: f32,
    pub total_rows: usize,
    pub row_extent: f32,
    pub viewport: f32,
    pub gap: f32,
}

impl Default for VirtualListState {
    fn default() -> Self {
        Self {
            offset: 0.,
            total_rows: 0,
            row_extent: 32.,
            viewport: 240.,
            gap: 4.,
        }
    }
}

impl VirtualListState {
    pub fn new(total_rows: usize, row_extent: f32, viewport: f32) -> Self {
        Self {
            offset: 0.,
            total_rows,
            row_extent: if row_extent.is_finite() && row_extent > 0. {
                row_extent
            } else {
                32.
            },
            viewport: if viewport.is_finite() && viewport > 0. {
                viewport
            } else {
                240.
            },
            gap: 4.,
        }
    }

    #[inline]
    pub fn with_gap(mut self, gap: f32) -> Self {
        self.gap = if gap.is_finite() { gap.max(0.) } else { 0. };
        self
    }

    #[inline]
    pub fn stride(&self) -> f32 {
        self.row_extent.max(1.) + self.gap.max(0.)
    }

    #[inline]
    pub fn content_height(&self) -> f32 {
        if self.total_rows == 0 {
            0.
        } else {
            self.total_rows as f32 * self.row_extent.max(1.)
                + self.total_rows.saturating_sub(1) as f32 * self.gap.max(0.)
        }
    }

    #[inline]
    pub fn max_offset(&self) -> f32 {
        (self.content_height() - self.viewport.max(0.)).max(0.)
    }

    #[inline]
    pub fn clamp(&mut self) {
        if !self.offset.is_finite() {
            self.offset = 0.;
        }
        self.offset = self.offset.clamp(0., self.max_offset());
    }

    /// Contiguous row indices intersecting the viewport, padded by `overscan` rows on each side.
    pub fn visible_range(&self, overscan: usize) -> Range<usize> {
        if self.total_rows == 0 || self.viewport <= 0. {
            return 0..0;
        }
        let stride = self.stride();
        let offset = if self.offset.is_finite() {
            self.offset.clamp(0., self.max_offset())
        } else {
            0.
        };
        let first = (offset / stride).floor().max(0.) as usize;
        let last_visible = ((offset + self.viewport) / stride).ceil().max(0.) as usize;
        let start = first.saturating_sub(overscan).min(self.total_rows);
        let end = last_visible.saturating_add(overscan).min(self.total_rows);
        start..end.max(start)
    }

    /// Number of full rows that fit in the viewport (minimum 1).
    #[inline]
    pub fn page_rows(&self) -> usize {
        (self.viewport / self.stride()).floor().max(1.) as usize
    }

    /// Apply a signed page delta (`-1` = PageUp, `+1` = PageDown).
    pub fn page(&mut self, delta: i32) -> bool {
        self.scroll_by(delta as f32 * self.page_rows() as f32 * self.stride())
    }

    /// Apply a signed logical pixel scroll delta (positive moves down).
    pub fn scroll_by(&mut self, delta: f32) -> bool {
        if !delta.is_finite() {
            return false;
        }
        let prev = self.offset;
        self.offset = (self.offset + delta).clamp(0., self.max_offset());
        (self.offset - prev).abs() > 1e-4
    }

    /// Scroll minimally so row `index` is completely inside the viewport.
    pub fn reveal_index(&mut self, index: usize) -> bool {
        if index >= self.total_rows {
            return false;
        }
        let prev = self.offset;
        let top = index as f32 * self.stride();
        let bottom = top + self.row_extent.max(1.);
        if top < self.offset {
            self.offset = top;
        } else if bottom > self.offset + self.viewport {
            self.offset = bottom - self.viewport;
        }
        self.clamp();
        (self.offset - prev).abs() > 1e-4
    }

    /// Find the first item equal to `target` and scroll minimally to reveal it.
    pub fn reveal_by_id<I, T>(&mut self, items: I, target: &T) -> Option<usize>
    where
        I: IntoIterator<Item = T>,
        T: PartialEq,
    {
        let idx = items.into_iter().position(|item| &item == target)?;
        self.reveal_index(idx);
        Some(idx)
    }
}

/// Bounded virtualized vertical list. Mount only `visible_range` rows inside `children`;
/// layout positions them at their virtual offsets while clipping and scrolling across
/// all `state.total_rows`. Emits `Event::Scroll(id, offset)` on wheel or `Command::Page`.
pub fn virtual_list<M, C>(
    id: M,
    state: VirtualListState,
    visible_range: Range<usize>,
    children: C,
) -> Node<'static, M, C> {
    let offset = if state.offset.is_finite() {
        state.offset.max(0.)
    } else {
        0.
    };
    let max_height = if state.viewport.is_finite() {
        state.viewport.max(1.)
    } else {
        240.
    };
    Node::new(
        Role::VirtualList {
            offset,
            max_height,
            row_extent: state.row_extent.max(1.),
            total_rows: state.total_rows,
            first_row: visible_range.start.min(state.total_rows),
        },
        "",
        Some(id),
        children,
    )
    .gap(state.gap.max(0.))
    .align(Align::Stretch)
}
