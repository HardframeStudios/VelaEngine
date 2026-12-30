use super::{Align, Node, Role};
use crate::Point;

/// Host-owned state for a vertically scrolling viewport (`scroll_y`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollState {
    pub offset: f32,
    pub content: f32,
    pub viewport: f32,
    /// Logical vertical distance scrolled per wheel line detent.
    pub line_height: f32,
}

impl Default for ScrollState {
    fn default() -> Self {
        Self {
            offset: 0.,
            content: 0.,
            viewport: 0.,
            line_height: 36.,
        }
    }
}

impl ScrollState {
    pub fn new(line_height: f32) -> Self {
        Self {
            line_height: if line_height.is_finite() && line_height > 0. {
                line_height
            } else {
                36.
            },
            ..Self::default()
        }
    }

    #[inline]
    pub fn max_offset(&self) -> f32 {
        (self.content - self.viewport).max(0.)
    }

    #[inline]
    pub fn clamp(&mut self) {
        if !self.offset.is_finite() {
            self.offset = 0.;
        }
        self.offset = self.offset.clamp(0., self.max_offset());
    }

    /// Apply a signed logical scroll delta (positive moves down into content).
    pub fn scroll_by(&mut self, delta: f32) -> bool {
        if !delta.is_finite() {
            return false;
        }
        let prev = self.offset;
        self.offset = (self.offset + delta).clamp(0., self.max_offset());
        (self.offset - prev).abs() > 1e-4
    }

    /// Convert distinct wheel line detents and physical pixel deltas to a logical offset delta.
    #[inline]
    pub fn wheel_delta(
        scroll_lines: Point,
        scroll_pixels: Point,
        line_height: f32,
        zoom: f32,
    ) -> f32 {
        let z = if zoom.is_finite() && zoom > 0. {
            zoom
        } else {
            1.
        };
        let lh = if line_height.is_finite() && line_height > 0. {
            line_height
        } else {
            36.
        };
        let lines = if scroll_lines[1].is_finite() {
            scroll_lines[1] * lh
        } else {
            0.
        };
        let pixels = if scroll_pixels[1].is_finite() {
            scroll_pixels[1] / z
        } else {
            0.
        };
        // Standard wheel convention: positive Y scrolls up (decreasing offset).
        -(lines + pixels)
    }

    /// Minimally adjust `offset` so `[top, top + height]` lies within the visible viewport.
    pub fn reveal(&mut self, top: f32, height: f32) -> bool {
        if !top.is_finite() || !height.is_finite() {
            return false;
        }
        let prev = self.offset;
        let bottom = top + height.max(0.);
        if top < self.offset {
            self.offset = top;
        } else if bottom > self.offset + self.viewport {
            self.offset = bottom - self.viewport;
        }
        self.clamp();
        (self.offset - prev).abs() > 1e-4
    }
}

/// Constants and computed geometry shared between [`Surface::paint_scrollbar`] and
/// pointer drag/track-click handling so rendering and hit-testing always match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollbarGeometry {
    /// Scrollbar track rect in logical coordinates.
    pub track: crate::Rect,
    /// Visual thumb rect in logical coordinates.
    pub thumb: crate::Rect,
    /// Expanded interactive hit rect along the scrollbar edge.
    pub hit: crate::Rect,
    /// Maximum scroll offset (`(content_h - viewport_h).max(0)`).
    pub max_scroll: f32,
    /// Vertical thumb travel range (`(track_h - thumb_h).max(0)`).
    pub travel: f32,
}

/// Active scrollbar drag session stored on [`Surface`] or user state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollbarDrag<M> {
    pub id: M,
    /// Pointer offset from the thumb top edge at drag start.
    pub grab_offset: f32,
}

impl ScrollState {
    pub const TRACK_INSET: f32 = 2.0;
    pub const THUMB_WIDTH: f32 = 3.5;
    pub const THUMB_RIGHT_INSET: f32 = 5.0;
    pub const THUMB_MIN_HEIGHT: f32 = 16.0;
    pub const HIT_WIDTH: f32 = 12.0;

    /// Compute scrollbar track, thumb, and hit geometry for a scroll viewport rect.
    /// Returns `None` when the content fits without scrolling or the viewport is too small.
    pub fn scrollbar_geometry(
        [x, y, w, h]: crate::Rect,
        offset: f32,
        content_h: f32,
    ) -> Option<ScrollbarGeometry> {
        if content_h <= h + 1. || w < 8. || h < 12. {
            return None;
        }
        let track_h = (h - Self::TRACK_INSET * 2.).max(4.);
        let thumb_h = (track_h * (h / content_h)).clamp(Self::THUMB_MIN_HEIGHT, track_h);
        let max_scroll = (content_h - h).max(1.);
        let frac = (offset / max_scroll).clamp(0., 1.);
        let travel = (track_h - thumb_h).max(0.);
        let track_y = y + Self::TRACK_INSET;
        let thumb_y = track_y + frac * travel;
        let thumb_x = x + w - Self::THUMB_RIGHT_INSET;
        let hit_w = Self::HIT_WIDTH.min(w);
        Some(ScrollbarGeometry {
            track: [thumb_x, track_y, Self::THUMB_WIDTH, track_h],
            thumb: [thumb_x, thumb_y, Self::THUMB_WIDTH, thumb_h],
            hit: [x + w - hit_w, y, hit_w, h],
            max_scroll,
            travel,
        })
    }

    /// Map a logical pointer Y coordinate during thumb dragging back to a clamped scroll offset.
    #[inline]
    pub fn drag_offset_at(geom: ScrollbarGeometry, local_y: f32, grab_offset: f32) -> f32 {
        if geom.travel <= 1e-4 {
            return 0.;
        }
        let frac = ((local_y - grab_offset - geom.track[1]) / geom.travel).clamp(0., 1.);
        frac * geom.max_scroll
    }

    /// Stateless drag reducer for custom callers: updates `self.offset` and `drag_grab`
    /// (`Some(grab_offset)` while active) given logical pointer coordinates and button state.
    /// Returns `true` when the pointer event was consumed by the scrollbar.
    pub fn reduce_scrollbar_drag(
        &mut self,
        viewport_rect: crate::Rect,
        pointer: Option<Point>,
        pressed: bool,
        down: bool,
        drag_grab: &mut Option<f32>,
    ) -> bool {
        let Some(geom) = Self::scrollbar_geometry(viewport_rect, self.offset, self.content) else {
            *drag_grab = None;
            return false;
        };
        if let Some(grab) = *drag_grab {
            if !down {
                *drag_grab = None;
                return false;
            }
            if let Some(pt) = pointer {
                self.offset = Self::drag_offset_at(geom, pt[1], grab);
                self.clamp();
            }
            return true;
        }
        if pressed
            && let Some(pt) = pointer
            && point_in_rect(pt, geom.hit)
        {
            let grab = if pt[1] >= geom.thumb[1] && pt[1] <= geom.thumb[1] + geom.thumb[3] {
                pt[1] - geom.thumb[1]
            } else {
                geom.thumb[3] * 0.5
            };
            self.offset = Self::drag_offset_at(geom, pt[1], grab);
            self.clamp();
            *drag_grab = Some(grab);
            return true;
        }
        false
    }
}

/// Bounded vertical scroll viewport with scissored painting, clipped hit rectangles,
/// wheel scrolling, and automatic reveal-on-focus. Emits `Event::Scroll(id, offset)`.
pub fn scroll_y<M, C>(id: M, offset: f32, max_height: f32, children: C) -> Node<'static, M, C> {
    let offset = if offset.is_finite() {
        offset.max(0.)
    } else {
        0.
    };
    let max_height = if max_height.is_finite() {
        max_height.max(1.)
    } else {
        240.
    };
    Node::new(
        Role::ScrollY {
            offset,
            max_height,
            line_height: 36.,
        },
        "",
        Some(id),
        children,
    )
    .align(Align::Stretch)
}

/// Variant of [`scroll_y`] configured from a [`ScrollState`].
pub fn scroll_y_with<M, C>(
    id: M,
    state: ScrollState,
    max_height: f32,
    children: C,
) -> Node<'static, M, C> {
    scroll_y(id, state.offset, max_height, children).line_height(state.line_height)
}

/// True for scrolling viewport roles (`ScrollY` and `VirtualList`).
#[inline]
pub fn is_scroll_role(role: Role) -> bool {
    match role {
        Role::ScrollY { .. } => true,
        #[cfg(feature = "editor")]
        Role::VirtualList { .. } => true,
        _ => false,
    }
}

/// Extract `(offset, content_height, line_stride)` from a scrolling viewport node.
#[inline]
pub fn scroll_metrics<M: Copy>(node: &super::Layout<M>) -> Option<(f32, f32, f32)> {
    match node.role {
        Role::ScrollY {
            offset,
            line_height,
            ..
        } => Some((offset, node.content[1], line_height)),
        #[cfg(feature = "editor")]
        Role::VirtualList {
            offset, row_extent, ..
        } => Some((offset, node.content[1], row_extent + node.style.gap)),
        _ => None,
    }
}

/// Inner content rectangle of `node` after subtracting its padding.
#[inline]
pub fn inner_rect<M: Copy>(node: &super::Layout<M>) -> crate::Rect {
    let [x, y, w, h] = node.rect;
    let [px, py] = node.style.padding;
    [x + px, y + py, (w - 2. * px).max(0.), (h - 2. * py).max(0.)]
}

#[inline]
pub fn point_in_rect([px, py]: Point, [x, y, w, h]: crate::Rect) -> bool {
    px >= x && px < x + w && py >= y && py < y + h
}

impl<M: Copy + Eq> super::Surface<M> {
    pub fn active_range(&self) -> std::ops::Range<usize> {
        self.overlay_scope()
            .map_or(0..self.tree.nodes.len(), |(_, range, _)| range)
    }

    pub fn handle_wheel<'a>(
        &self,
        pointer: Point,
        scroll_lines: Point,
        scroll_pixels: Point,
    ) -> Option<super::Event<'a, M>> {
        let lp = self.to_logical(pointer);
        let range = self.active_range();
        let target = range.rev().find(|&i| {
            let n = &self.tree.nodes[i];
            !n.disabled && is_scroll_role(n.role) && point_in_rect(lp, n.rect)
        })?;
        let node = &self.tree.nodes[target];
        let id = node.id?;
        let (offset, content_h, line_height) = scroll_metrics(node)?;
        let inner = inner_rect(node);
        let max_scroll = (content_h - inner[3]).max(0.);
        let delta = ScrollState::wheel_delta(scroll_lines, scroll_pixels, line_height, self.zoom);
        let next = (offset + delta).clamp(0., max_scroll);
        ((next - offset).abs() > 1e-4).then_some(super::Event::Scroll(id, next))
    }

    pub fn handle_page<'a>(
        &mut self,
        delta: i32,
        pointer: Option<Point>,
    ) -> Option<super::Event<'a, M>> {
        #[cfg(feature = "editor")]
        if self.tree.popup.is_some() && !self.stops.is_empty() {
            let current = self
                .ui
                .focus
                .and_then(|id| self.ui.buttons.iter().position(|b| b.0 == id))
                .map_or(0, |i| self.stops.partition_point(|s| s.buttons.end <= i));
            let range = self.active_range();
            let page_stops = range
                .clone()
                .find_map(|i| {
                    let n = &self.tree.nodes[i];
                    let (_, _, lh) = scroll_metrics(n)?;
                    Some((inner_rect(n)[3] / lh.max(1.)).floor().max(1.) as i64)
                })
                .unwrap_or(5);
            let next = (current as i64 + i64::from(delta) * page_stops)
                .clamp(0, (self.stops.len() - 1) as i64) as usize;
            self.ui.focus = Some(self.ui.buttons[self.stops[next].selected].0);
            return self.reveal_focused();
        }
        let range = self.active_range();
        let target = self
            .ui
            .focus
            .and_then(|fid| {
                let fi = range.clone().find(|&i| {
                    self.tree.nodes[i].id == Some(fid)
                        && super::is_focusable_role(self.tree.nodes[i].role)
                })?;
                (range.start..fi).rev().find(|&i| {
                    is_scroll_role(self.tree.nodes[i].role) && fi < self.tree.nodes[i].end
                })
            })
            .or_else(|| {
                let lp = self.to_logical(pointer?);
                range.rev().find(|&i| {
                    let n = &self.tree.nodes[i];
                    !n.disabled && is_scroll_role(n.role) && point_in_rect(lp, n.rect)
                })
            })?;
        let node = &self.tree.nodes[target];
        let id = node.id?;
        let (offset, content_h, line_height) = scroll_metrics(node)?;
        let inner = inner_rect(node);
        let max_scroll = (content_h - inner[3]).max(0.);
        let step = (inner[3] / line_height.max(1.)).floor().max(1.) * line_height.max(1.);
        let next = (offset + delta as f32 * step).clamp(0., max_scroll);
        ((next - offset).abs() > 1e-4).then_some(super::Event::Scroll(id, next))
    }

    pub fn reveal_focused<'a>(&self) -> Option<super::Event<'a, M>> {
        if !self.has_scroll {
            return None;
        }
        let focused_id = self.ui.focus?;
        let range = self.active_range();
        let fi = range.clone().find(|&i| {
            let n = &self.tree.nodes[i];
            n.id == Some(focused_id) && super::is_focusable_role(n.role)
        })?;
        let si = (range.start..fi)
            .rev()
            .find(|&i| is_scroll_role(self.tree.nodes[i].role) && fi < self.tree.nodes[i].end)?;
        let scroll_node = &self.tree.nodes[si];
        let scroll_id = scroll_node.id?;
        let (offset, content_h, _) = scroll_metrics(scroll_node)?;
        let inner = inner_rect(scroll_node);
        let child = self.tree.nodes[fi].rect;
        let max_scroll = (content_h - inner[3]).max(0.);
        let view_top = inner[1];
        let view_bottom = inner[1] + inner[3];
        let child_top = child[1];
        let child_bottom = child[1] + child[3];
        let next = if child_top < view_top {
            (offset - (view_top - child_top)).clamp(0., max_scroll)
        } else if child_bottom > view_bottom {
            (offset + (child_bottom - view_bottom)).clamp(0., max_scroll)
        } else {
            return None;
        };
        ((next - offset).abs() > 1e-4).then_some(super::Event::Scroll(scroll_id, next))
    }

    /// Pointer press/drag/track-click handling for native scrollbars using [`ScrollState::scrollbar_geometry`].
    pub fn handle_scrollbar_drag(
        &mut self,
        ui: &crate::UiInput<'_>,
    ) -> Option<Option<super::Event<'static, M>>> {
        if !self.has_scroll && self.scroll_drag.is_none() {
            return None;
        }
        let cancelled = ui.cancel || ui.transitions.contains(&crate::PointerTransition::Cancel);
        if cancelled {
            self.scroll_drag = None;
            return None;
        }
        let press_at = if !ui.transitions.is_empty() {
            ui.transitions.iter().find_map(|t| match *t {
                crate::PointerTransition::Press(p) => Some(p.or(ui.pointer)),
                _ => None,
            })
        } else if ui.pressed {
            Some(ui.pressed_at.or(ui.pointer))
        } else {
            None
        };
        let released = if !ui.transitions.is_empty() {
            ui.transitions
                .iter()
                .any(|t| matches!(t, crate::PointerTransition::Release(_)))
        } else {
            ui.released
        };
        let active = self.active_range();

        // Active drag continuation.
        if let Some(drag) = self.scroll_drag {
            let mut found = None;
            for i in active.clone() {
                let node = &self.tree.nodes[i];
                if node.id == Some(drag.id)
                    && let Some((offset, content_h, _)) = scroll_metrics(node)
                    && let Some(geom) =
                        ScrollState::scrollbar_geometry(inner_rect(node), offset, content_h)
                {
                    found = Some((offset, geom));
                    break;
                }
            }
            let Some((offset, geom)) = found else {
                self.scroll_drag = None;
                return None;
            };
            let next = ui.pointer.map(|pt| {
                ScrollState::drag_offset_at(geom, self.to_logical(pt)[1], drag.grab_offset)
            });
            if released {
                self.scroll_drag = None;
            }
            if let Some(next_off) = next
                && (next_off - offset).abs() > 1e-4
            {
                return Some(Some(super::Event::Scroll(drag.id, next_off)));
            }
            return Some(None);
        }

        // Start a scrollbar thumb grab or track jump on press.
        if let Some(Some(phys)) = press_at {
            let pt = self.to_logical(phys);
            for i in active.rev() {
                let node = &self.tree.nodes[i];
                if let Some(id) = node.id
                    && let Some((offset, content_h, _)) = scroll_metrics(node)
                    && let Some(geom) =
                        ScrollState::scrollbar_geometry(inner_rect(node), offset, content_h)
                    && point_in_rect(pt, geom.hit)
                {
                    let grab = if pt[1] >= geom.thumb[1] && pt[1] <= geom.thumb[1] + geom.thumb[3] {
                        pt[1] - geom.thumb[1]
                    } else {
                        geom.thumb[3] * 0.5
                    };
                    let next = ScrollState::drag_offset_at(geom, pt[1], grab);
                    if !released {
                        self.scroll_drag = Some(ScrollbarDrag {
                            id,
                            grab_offset: grab,
                        });
                    }
                    self.ui.capture = None;
                    if (next - offset).abs() > 1e-4 {
                        return Some(Some(super::Event::Scroll(id, next)));
                    }
                    return Some(None);
                }
            }
        }
        None
    }
}
