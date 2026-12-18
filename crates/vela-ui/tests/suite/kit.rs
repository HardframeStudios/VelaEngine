use vela_ui::{Color, Painter, Point, PointerTransition as Edge, Rect, UiInput, kit::*};

#[test]
fn flex_resize_and_dynamic_children_preserve_identity_and_storage() {
    let mut s = Surface::default();
    let view = |ids: [u8; 2], off| {
        row(each(ids.map(|id| button("go", id).width(80.).grow(1.))))
            .gap(0.)
            .disabled(off)
    };
    s.build([10., 20., 320., 56.], view([1, 2], false));
    assert_eq!(
        s.ui.buttons,
        [(1, [10., 30., 160., 36.]), (2, [170., 30., 160., 36.])]
    );
    let storage = (s.tree.nodes.as_ptr(), s.tree.labels.as_ptr());
    s.update(UiInput {
        pointer: Some([171., 31.]),
        pressed: true,
        ..Default::default()
    });
    assert_eq!(s.ui.capture, Some(2));
    s.build([10., 20., 80., 40.], view([2, 1], false));
    assert_eq!(s.zoom, 0.5);
    assert_eq!(
        s.update(UiInput {
            pointer: Some([12., 40.]),
            released: true,
            ..Default::default()
        }),
        Some(Event::Click(2))
    );
    assert_eq!(storage, (s.tree.nodes.as_ptr(), s.tree.labels.as_ptr()));
    s.build([0., 0., 90., 40.], view([1, 2], true));
    assert_eq!(
        s.update(UiInput {
            accept: true,
            ..Default::default()
        }),
        None
    );
    assert!(s.ui.focus.is_none());
    s.build([0.; 4], view([1, 2], false));
    assert!(s.ui.buttons.is_empty());
}

#[test]
fn slider_replays_release_drag_and_keyboard_without_mutating_props() {
    let mut s = Surface::default();
    s.build([10., 10., 116., 32.], slider(0.25, 1).step(0.125));
    let pointer = |x, pressed| UiInput {
        pointer: Some([x, 22.]),
        pressed,
        ..Default::default()
    };
    assert_eq!(s.update(pointer(68., true)), Some(Event::Change(1, 0.5)));
    assert_eq!(s.update(pointer(-20., false)), Some(Event::Change(1, 0.)));
    let release = [Edge::Release(Some([250., 88.]))];
    assert_eq!(
        s.update(UiInput {
            transitions: &release,
            ..pointer(20., false)
        }),
        Some(Event::Change(1, 1.))
    );
    assert!(s.ui.capture.is_none());
    for (cmd, value) in [
        (Command::Step(-1), 0.125),
        (Command::Home, 0.),
        (Command::End, 1.),
    ] {
        assert_eq!(
            s.update(Input {
                command: Some(cmd),
                ..Default::default()
            }),
            Some(Event::Change(1, value))
        );
    }
    s.update(pointer(68., true));
    assert_eq!(
        s.update(UiInput {
            cancel: true,
            ..pointer(90., false)
        }),
        None
    );
    assert!(s.ui.capture.is_none());
}

#[test]
fn missed_release_does_not_mask_a_later_slider_tap() {
    let mut s = Surface::default();
    s.build(
        [0., 0., 116., 100.],
        column((button("ok", 0), slider(0., 1))),
    );
    let edges = [
        Edge::Press(Some([8., 8.])),
        Edge::Release(Some([250., 0.])),
        Edge::Press(Some([8., 55.])),
        Edge::Release(Some([58., 55.])),
        Edge::Press(Some([8., 8.])),
    ];
    let event = s.update(UiInput {
        transitions: &edges,
        ..Default::default()
    });
    assert_eq!(event, Some(Event::Change(1, 0.5)));
    assert_eq!(s.ui.capture, Some(0));
}

#[test]
fn modal_is_centered_traps_input_and_restores_focus() {
    let mut s = Surface::default();
    let view = |open: bool| {
        layers((
            row((button("One", 1), button("Two", 2))),
            open.then(|| dialog(3, row((button("No", 3), primary("Yes", 4))))),
        ))
    };
    let bounds = [5., 15., 400., 200.];
    s.build(bounds, view(false));
    let nav = |navigate| UiInput {
        navigate,
        ..Default::default()
    };
    s.update(nav(1));
    assert_eq!(s.ui.focus, Some(2));
    s.ui.capture = Some(2);
    s.build(bounds, view(true));
    assert!(s.ui.capture.is_none());
    assert_eq!(s.ui.buttons.len(), 2);
    assert!(s.tree.nodes.iter().any(|n| n.role == Role::Dialog
        && n.rect[0] + n.rect[2] * 0.5 == 200.
        && n.rect[1] + n.rect[3] * 0.5 == 100.));
    assert_eq!(
        s.update(UiInput {
            pointer: Some([10., 105.]),
            pressed: true,
            released: true,
            ..Default::default()
        }),
        None
    );
    assert_eq!(s.ui.focus, Some(3));
    s.update(nav(-1));
    assert_eq!(s.ui.focus, Some(4));
    assert_eq!(
        s.update(Input {
            command: Some(Command::Dismiss),
            ..Default::default()
        }),
        Some(Event::Click(3))
    );
    s.build(bounds, view(false));
    s.update(nav(0));
    assert_eq!(s.ui.focus, Some(2));
}
#[test]
fn groups_use_one_stop_skip_disabled_and_wrap() {
    let mut s = Surface::default();
    s.build(
        [0., 0., 340., 300.],
        column((
            tabs((
                tab("a", false, 1),
                tab("b", false, 2).disabled(true),
                tab("c", true, 3),
            )),
            None::<Node<'_, i32>>,
            radio_group([radio("a", false, 4), radio("b", true, 5)]),
            switch("on", true, 6),
        )),
    );
    let nav = |navigate| UiInput {
        navigate,
        accept: true,
        ..Default::default()
    };
    assert_eq!(s.update(nav(0)), Some(Event::Click(3)));
    assert_eq!(
        s.update(Input {
            command: Some(Command::Step(1)),
            ..Default::default()
        }),
        Some(Event::Click(1))
    );
    assert_eq!(s.update(nav(1)), Some(Event::Click(5)));
    assert_eq!(s.update(nav(1)), Some(Event::Click(6)));
    assert_eq!(s.update(nav(1)), Some(Event::Click(3)));
}

#[test]
fn editor_navigates_utf8_scrolls_and_places_caret() {
    let mut editor = Editor::default();
    editor.apply(Command::Insert("A\nβ猫"));
    editor.apply(Command::Step(-1));
    editor.apply(Command::Backspace);
    assert_eq!(editor.value, "A猫");
    editor.apply(Command::Place(2));
    editor.apply(Command::Delete);
    assert_eq!(editor.value, "A");
    editor.apply(Command::Insert("1234567890β"));
    assert_eq!(field_window(&editor.value, editor.cursor, 3), ("90β", 9, 3));
    let mut s = Surface::default();
    s.build([0., 0., 140., 38.], field(&editor, "Name", 1));
    let tap = UiInput {
        pointer: Some([12., 12.]),
        pressed: true,
        released: true,
        ..Default::default()
    };
    assert_eq!(s.update(tap), Some(Event::Edit(1, Command::Place(3))));
}

#[derive(Default)]
pub struct Probe {
    pub rects: usize,
    pub labels: usize,
}
impl Painter for Probe {
    fn rect(&mut self, rect: Rect, _: Color) {
        assert!(rect.into_iter().all(f32::is_finite) && rect[2] >= 0. && rect[3] >= 0.);
        self.rects += 1;
    }
    fn text(&mut self, _: Point, _: f32, _: Color, _: &str) {
        self.labels += 1;
    }
}
#[test]
fn portable_painter_draws_panels_and_controls() {
    let mut p = Probe::default();
    let mut s = Surface::default();
    let root = card((
        heading("View"),
        row((avatar("AA"), caption("team"), badge("live"), keycap("K"))),
        checkbox("check", true, 1),
        chip("chip", true, 2),
        disclosure("more", false, 3),
        swatch([0; 4], true, 4),
        divider(),
        progress(f32::NAN),
        meter(1.1),
        primary("ok", 5),
    ));
    s.show(&mut p, [0., 0., 400., 600.], UiInput::default(), root);
    assert_eq!(p.labels, 10);
    assert!(p.rects > 20);
    #[cfg(feature = "charts")]
    s.show(
        &mut p,
        [0., 0., 80., 160.],
        UiInput::default(),
        column((
            bars(&[]),
            waveform(&[f32::NAN; 128]),
            sparkline(&[0., 0.8, 1.]),
        )),
    );
}
