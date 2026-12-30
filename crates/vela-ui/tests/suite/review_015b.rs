//! Review probes for ed7fd4cbb.
use vela_ui::{Color, Painter, Point, Rect, UiInput, kit::*};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Msg {
    Outer,
    Inner,
    Row(usize),
    Below,
}

pub struct Nothing;
impl Painter for Nothing {
    fn rect(&mut self, _: Rect, _: Color) {}
    fn text(&mut self, _: Point, _: f32, _: Color, _: &str) {}
}

pub fn press(at: Point) -> UiInput<'static> {
    UiInput {
        pointer: Some(at),
        pressed: true,
        ..Default::default()
    }
}

pub fn small() -> Surface<Msg> {
    let mut s = Surface::<Msg>::default();
    s.build_scaled(
        [0., 0., 200., 300.],
        1.,
        column((
            scroll_y(
                Msg::Outer,
                0.,
                16.,
                each((0..8).map(|i| button("row", Msg::Row(i)).height(30.))),
            )
            .height(16.),
            spacer(),
        )),
    );
    let node = s.tree.nodes.iter().find(|n| n.id == Some(Msg::Outer));
    println!("scroll rect {:?}", node.map(inner_rect));
    s
}

/// A click anywhere on a surface whose scroll view is 12..20 units high.
#[test]
fn small_scroll_click_does_not_panic() {
    let _ = small().update(press([100., 200.]));
}

/// The same viewport painted: this one is on 31f7636c2 too.
#[test]
fn small_scroll_paint_does_not_panic() {
    small().paint(&mut Nothing);
}

/// A disabled scroll view ignores the wheel, so it must ignore its scrollbar.
#[test]
fn disabled_scrollbar_is_inert() {
    let mut s = Surface::<Msg>::default();
    s.build_scaled(
        [0., 0., 200., 160.],
        1.,
        scroll_y(
            Msg::Outer,
            0.,
            140.,
            each((0..16).map(|i| button("row", Msg::Row(i)).height(30.))),
        )
        .disabled(true),
    );
    let rect = s.tree.nodes.iter().find(|n| n.id == Some(Msg::Outer)).map(inner_rect);
    let [x, y, w, h] = rect.unwrap_or_default();
    let got = s.update(press([x + w - 4., y + h - 6.]));
    assert!(!matches!(got, Some(Event::Scroll(..))), "{got:?}");
}

/// An inner list scrolled out of its parent must not take a click on the button below.
#[test]
fn clipped_inner_scrollbar_is_inert() {
    let mut s = Surface::<Msg>::default();
    s.build_scaled(
        [0., 0., 200., 400.],
        1.,
        column((
            scroll_y(
                Msg::Outer,
                0.,
                100.,
                column((
                    spacer().height(110.),
                    scroll_y(
                        Msg::Inner,
                        0.,
                        120.,
                        each((0..16).map(|i| button("row", Msg::Row(i)).height(30.))),
                    ),
                )),
            )
            .height(100.),
            button("below", Msg::Below).height(120.),
        )),
    );
    let find = |id| s.tree.nodes.iter().find(|n| n.id == Some(id)).map(|n| n.rect);
    let (inner, below) = (find(Msg::Inner), find(Msg::Below));
    println!("inner {inner:?} below {below:?}");
    let ([x, y, w, _], [_, top, _, tall]) =
        (inner.unwrap_or_default(), below.unwrap_or_default());
    let at = [x + w - 6., (y + 60.).clamp(top + 1., top + tall - 1.)];
    let got = s.update(press(at));
    assert!(!matches!(got, Some(Event::Scroll(..))), "press at {at:?}: {got:?}");
}
