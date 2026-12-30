use vela_ui::{
    Color, Painter, Point, PointerTransition, PointerTransition as Edge, Rect, TextureId, UiInput,
    kit::*,
};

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

#[derive(Default)]
struct ClipImageProbe {
    clips: Vec<Option<Rect>>,
    images: Vec<(Rect, TextureId, Rect, Color)>,
    rects: Vec<Rect>,
}
impl Painter for ClipImageProbe {
    fn rect(&mut self, rect: Rect, _: Color) {
        self.rects.push(rect);
    }
    fn text(&mut self, _: Point, _: f32, _: Color, _: &str) {}
    fn set_clip(&mut self, rect: Option<Rect>) {
        self.clips.push(rect);
    }
    fn image(&mut self, rect: Rect, texture: TextureId, uv: Rect, tint: Color) {
        self.images.push((rect, texture, uv, tint));
    }
}

#[test]
fn build_scaled_composes_dpi_with_fit_and_projects_hit_rects() {
    let mut s = Surface::default();
    let view = column((
        button("A", 1u32).width(200.).height(40.),
        button("B", 2).width(200.).height(40.),
    ));
    // Plenty of room at 2x Retina DPI -> zoom == 2.0, hit rects projected by 2x in one pass.
    s.build_scaled([10., 20., 1000., 600.], 2.0, view);
    assert_eq!(s.zoom, 2.0);
    let r1 = s.hit_rect(1).unwrap_or([0.; 4]);
    assert_eq!(r1[0], 10.0);
    assert_eq!(r1[1], 20.0);
    assert!(r1[2] >= 400.0 && (r1[3] - 80.0).abs() < 1e-3);

    // Narrow viewport -> clamps below ppu to fit without clipping horizontally.
    let view2 = column((
        button("A", 1u32).width(200.).height(40.),
        button("B", 2).width(200.).height(40.),
    ));
    s.build_scaled([0., 0., 100., 600.], 2.0, view2);
    assert!((s.zoom - 0.5).abs() < 1e-4);
}

#[test]
fn scroll_y_clips_hits_handles_distinct_wheel_units_reveals_focus_and_scissors() {
    let mut s = Surface::default();
    let mut offset = 0.0_f32;
    let build = |s: &mut Surface<u32>, off: f32| {
        s.build_scaled(
            [0., 0., 400., 300.],
            2.0,
            column((
                scroll_y(
                    100,
                    off,
                    80.,
                    each((0..10u32).map(|i| button("Item", i + 1).height(30.))),
                )
                .line_height(25.)
                .gap(0.),
                button("Below", 99).height(30.),
            )),
        );
    };

    build(&mut s, offset);
    // Bounded scroll height never shrinks surrounding editor (total height 80+10+30 = 120 <= 150 logical).
    assert_eq!(s.zoom, 2.0);
    // Offscreen row 10 has empty [0; 4] physical hit rect so pointer cannot click it.
    assert_eq!(s.hit_rect(10), Some([0.; 4]));
    assert!(s.hit_center(1).is_some());

    // Wheel line detent scrolls by line_height (25 logical px).
    let ev = s.update(UiInput {
        pointer: Some([40., 40.]),
        scroll_lines: [0., -1.],
        ..Default::default()
    });
    assert_eq!(ev, Some(Event::Scroll(100, 25.)));
    offset = 25.;
    build(&mut s, offset);

    // Trackpad pixel delta divides by zoom (2.0): -40 physical px -> +20 logical px.
    let ev2 = s.update(UiInput {
        pointer: Some([40., 40.]),
        scroll_pixels: [0., -40.],
        ..Default::default()
    });
    assert_eq!(ev2, Some(Event::Scroll(100, 45.)));
    offset = 45.;
    build(&mut s, offset);

    // Reveal-on-focus: Tab down to an offscreen item emits Event::Scroll to bring it into view.
    s.ui.focus = Some(2);
    s.last_focus = Some(2);
    let mut revealed = None;
    for _ in 0..8 {
        if let Some(Event::Scroll(100, next)) = s.update(UiInput {
            navigate: 1,
            ..Default::default()
        }) {
            revealed = Some(next);
            offset = next;
            break;
        }
    }
    assert!(
        revealed.is_some_and(|v| v > 45.),
        "expected reveal-on-focus scroll, got {revealed:?}"
    );

    // Painting sets and restores scissor clips and emits image draws.
    build(&mut s, offset);
    let mut probe = ClipImageProbe::default();
    s.paint(&mut probe);
    assert!(probe.clips.iter().any(|c| c.is_some()));
    assert_eq!(probe.clips.last(), Some(&None));
}

#[test]
fn table_aligns_columns_and_selectable_row_sums_children() {
    let mut s = Surface::default();
    s.build(
        [0., 0., 500., 300.],
        table((
            selectable_row(
                true,
                1u32,
                (
                    text("Short"),
                    text("A").width(20.),
                    image_full(TextureId(7)).width(24.).height(24.),
                ),
            ),
            selectable_row(
                false,
                2u32,
                (
                    text("Much Longer Name"),
                    text("B").width(20.),
                    image_full(TextureId(8)).width(24.).height(24.),
                ),
            ),
        )),
    );
    // Find the two text cells for column 0 and the two images for column 2.
    let imgs: Vec<Rect> = s
        .tree
        .nodes
        .iter()
        .filter(|n| matches!(n.role, Role::Image { .. }))
        .map(|n| n.rect)
        .collect();
    assert_eq!(imgs.len(), 2);
    assert!(
        (imgs[0][0] - imgs[1][0]).abs() < 1e-3,
        "column 2 images must align: {imgs:?}"
    );
    // Row width sums children (no overlap between name and trailing thumbnail).
    let texts: Vec<Rect> = s
        .tree
        .nodes
        .iter()
        .filter(|n| n.role == Role::Text)
        .map(|n| n.rect)
        .collect();
    assert!(texts[0][0] + texts[0][2] < imgs[0][0]);
    assert!(texts[2][0] + texts[2][2] < imgs[1][0]);

    let mut probe = ClipImageProbe::default();
    s.paint(&mut probe);
    assert_eq!(probe.images.len(), 2);
    assert_eq!(probe.images[0].1, TextureId(7));
    assert_eq!(probe.images[1].1, TextureId(8));
}

#[test]
fn canvas_drag_emits_start_move_end_cancel_and_single_frame_gesture() {
    let mut s = Surface::default();
    let build = |s: &mut Surface<u32>| {
        s.build_scaled(
            [10., 10., 400., 400.],
            2.0,
            canvas_drag(0, 42).width(100.).height(100.),
        );
    };
    build(&mut s);
    // Start at physical (30, 50) -> logical local (10, 20).
    let ev = s.update(UiInput {
        pointer: Some([30., 50.]),
        transitions: &[PointerTransition::Press(Some([30., 50.]))],
        ..Default::default()
    });
    assert_eq!(
        ev,
        Some(Event::Drag(
            42,
            Drag {
                phase: DragPhase::Start,
                position: [10., 20.],
                delta: [0., 0.],
                origin: [10., 20.],
            }
        ))
    );
    // Move to physical (50, 80) -> logical local (20, 35), delta (10, 15).
    let ev2 = s.update(UiInput {
        pointer: Some([50., 80.]),
        ..Default::default()
    });
    assert_eq!(
        ev2,
        Some(Event::Drag(
            42,
            Drag {
                phase: DragPhase::Move,
                position: [20., 35.],
                delta: [10., 15.],
                origin: [10., 20.],
            }
        ))
    );
    // Cancel mid-drag emits DragPhase::Cancel cleanly.
    let ev3 = s.update(UiInput {
        cancel: true,
        ..Default::default()
    });
    assert_eq!(
        ev3,
        Some(Event::Drag(
            42,
            Drag {
                phase: DragPhase::Cancel,
                position: [20., 35.],
                delta: [0., 0.],
                origin: [10., 20.],
            }
        ))
    );
    // Single-frame press+release transition computes exact delta and emits End.
    let ev4 = s.update(UiInput {
        pointer: Some([70., 90.]),
        transitions: &[
            PointerTransition::Press(Some([30., 50.])),
            PointerTransition::Release(Some([70., 90.])),
        ],
        ..Default::default()
    });
    assert_eq!(
        ev4,
        Some(Event::Drag(
            42,
            Drag {
                phase: DragPhase::End,
                position: [30., 40.],
                delta: [20., 20.],
                origin: [10., 20.],
            }
        ))
    );
}

#[cfg(feature = "editor")]
#[test]
fn dropdown_anchors_flips_pages_dismisses_and_restores_focus() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Trigger,
        Close,
        Scroll,
        Pick(usize),
    }
    let items = [
        DropdownItem::Group("Masonry"),
        DropdownItem::Option {
            label: "Brick",
            value: 0,
            disabled: false,
        },
        DropdownItem::Option {
            label: "Mortar",
            value: 1,
            disabled: true,
        },
        DropdownItem::Option {
            label: "Stone",
            value: 2,
            disabled: false,
        },
        DropdownItem::Group("Plaster"),
        DropdownItem::Option {
            label: "Lime",
            value: 3,
            disabled: false,
        },
        DropdownItem::Option {
            label: "Stucco",
            value: 4,
            disabled: false,
        },
        DropdownItem::Option {
            label: "Clay",
            value: 5,
            disabled: false,
        },
    ];
    let mut state = DropdownState::new(0);
    let mut s = Surface::default();
    let build = |s: &mut Surface<Msg>, st: DropdownState| {
        s.build(
            [0., 0., 400., 320.],
            layers((
                column((
                    spacer(),
                    dropdown_trigger("Brick", st.open, Msg::Trigger).width(200.),
                )),
                st.open.then(|| {
                    dropdown_popup(
                        Msg::Trigger,
                        Msg::Close,
                        Msg::Scroll,
                        120.,
                        st,
                        &items,
                        Msg::Pick,
                    )
                }),
            )),
        );
    };

    // Open dropdown near bottom edge -> popup automatically flips ABOVE trigger!
    state.open = true;
    build(&mut s, state);
    let trigger_rect = s
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::Trigger))
        .map(|n| n.rect)
        .unwrap_or([0.; 4]);
    let popup_rect = s
        .tree
        .nodes
        .iter()
        .find(|n| matches!(n.role, Role::Popup { .. }))
        .map(|n| n.rect)
        .unwrap_or([0.; 4]);
    assert!(
        popup_rect[1] + popup_rect[3] <= trigger_rect[1],
        "bottom-edge dropdown should flip above trigger: popup={popup_rect:?}, trigger={trigger_rect:?}"
    );
    // Group headings and disabled options are skipped from stops (5 enabled options).
    assert_eq!(s.ui.buttons.len(), 5);

    // Arrow / PageDown moves focus without committing (may emit Scroll for reveal-on-focus, never Click)!
    let nav_ev = s.update(UiInput {
        navigate: 1,
        ..Default::default()
    });
    assert!(
        !matches!(nav_ev, Some(Event::Click(_))),
        "navigating dropdown must never commit prematurely: {nav_ev:?}"
    );
    let focused_after_nav = s.ui.focus;
    assert_eq!(focused_after_nav, Some(Msg::Pick(2)));
    let _ = s.update(Input {
        ui: UiInput::default(),
        command: Some(Command::Page(1)),
    });
    assert_ne!(s.ui.focus, Some(Msg::Pick(0)));

    // Click outside dismisses cleanly.
    let ev = s.update(UiInput {
        pointer: Some([5., 5.]),
        pressed: true,
        pressed_at: Some([5., 5.]),
        ..Default::default()
    });
    assert_eq!(ev, Some(Event::Click(Msg::Close)));

    // Closing popup automatically restores focus to trigger!
    state.close();
    build(&mut s, state);
    assert_eq!(s.ui.focus, Some(Msg::Trigger));
}

#[cfg(feature = "editor")]
#[test]
fn virtual_list_mounts_only_visible_rows_pages_and_reveals_by_id() {
    let mut state = VirtualListState::new(10_000, 28., 160.).with_gap(4.);
    let range = state.visible_range(1);
    assert!(
        range.len() <= 10,
        "expected bounded visible range, got {range:?}"
    );
    let mut s = Surface::default();
    let ids: Vec<u32> = (0..10_000).collect();

    s.build(
        [0., 0., 320., 220.],
        virtual_list(
            999_999u32,
            state,
            range.clone(),
            each(
                range
                    .clone()
                    .map(|i| selectable_row(i == 0, i as u32, text("Row"))),
            ),
        ),
    );
    assert!(s.ui.buttons.len() == range.len());
    // PageDown emits Event::Scroll advancing by one page of rows.
    let ev = s.update(Input {
        ui: UiInput {
            pointer: Some([40., 40.]),
            ..Default::default()
        },
        command: Some(Command::Page(1)),
    });
    assert!(matches!(ev, Some(Event::Scroll(999_999, next)) if next > 0.));

    // reveal_by_id jumps directly to row 5000 without mounting 0..4999.
    assert_eq!(state.reveal_by_id(ids.iter().copied(), &5000), Some(5000));
    let new_range = state.visible_range(1);
    assert!(new_range.contains(&5000) && new_range.len() <= 10);
}

#[cfg(feature = "editor")]
#[test]
fn color_editor_converts_srgb_and_supports_palette_and_cancel_restore() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Ch(usize),
        Swatch(usize),
        Cancel,
        Apply,
    }
    // Verify IEC 61966-2-1 LUT endpoints and mid-gray (~186 sRGB ≈ 0.5 linear -> 127).
    assert_eq!(srgb_to_linear_rgb([0, 186, 255]), [0, 125, 255, 255]);
    assert_eq!(linear_to_srgb([0, 125, 255, 255])[0], 0);
    assert!((i16::from(linear_to_srgb([0, 125, 255, 255])[1]) - 186).abs() <= 1);

    let palette = [[200, 80, 60], [40, 140, 210]];
    let ids = ColorInputIds {
        channels: [Msg::Ch(0), Msg::Ch(1), Msg::Ch(2)],
        palette: Msg::Swatch,
        cancel: Msg::Cancel,
        apply: Msg::Apply,
    };
    let mut ed = ColorEditor::new([100, 120, 140]);
    ed.open();
    let mut s = Surface::default();
    s.build([0., 0., 360., 360.], color_input(ed, &palette, ids));

    // Click palette swatch 1 via real hit center.
    let pt = s.hit_center(Msg::Swatch(1)).unwrap_or([0.; 2]);
    let click_swatch = [
        PointerTransition::Press(Some(pt)),
        PointerTransition::Release(Some(pt)),
    ];
    let ev = s.update(UiInput {
        pointer: Some(pt),
        transitions: &click_swatch,
        ..Default::default()
    });
    assert!(ev.is_some_and(|e| color_input_reduce(&mut ed, &palette, &ids, e)));
    assert_eq!(ed.srgb, [40, 140, 210]);
    assert_eq!(ed.saved, [100, 120, 140]);

    // Cancel restores saved sRGB cleanly.
    let cancel_pt = s.hit_center(Msg::Cancel).unwrap_or([0.; 2]);
    let click_cancel = [
        PointerTransition::Press(Some(cancel_pt)),
        PointerTransition::Release(Some(cancel_pt)),
    ];
    let ev2 = s.update(UiInput {
        pointer: Some(cancel_pt),
        transitions: &click_cancel,
        ..Default::default()
    });
    assert!(ev2.is_some_and(|e| color_input_reduce(&mut ed, &palette, &ids, e)));
    assert_eq!(ed.srgb, [100, 120, 140]);
    assert!(!ed.open);
}

#[cfg(feature = "editor")]
#[test]
fn screen_rect_and_project_survive_modal_popup_while_hit_rect_stays_modal() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Viewport,
        Trigger,
        Close,
        Scroll,
        Pick(usize),
    }
    let items = [
        DropdownItem::Option {
            label: "Alpha",
            value: 0,
            disabled: false,
        },
        DropdownItem::Option {
            label: "Beta",
            value: 1,
            disabled: false,
        },
    ];
    let mut state = DropdownState::new(0);
    let mut s = Surface::default();
    let build = |s: &mut Surface<Msg>, st: DropdownState| {
        s.build_scaled(
            [16., 12., 800., 500.],
            1.5,
            layers((
                row((
                    column((dropdown_trigger("Alpha", st.open, Msg::Trigger).width(180.),)),
                    canvas_drag(0, Msg::Viewport)
                        .grow(1.)
                        .width(200.)
                        .height(200.),
                )),
                st.open.then(|| {
                    dropdown_popup(
                        Msg::Trigger,
                        Msg::Close,
                        Msg::Scroll,
                        140.,
                        st,
                        &items,
                        Msg::Pick,
                    )
                }),
            )),
        );
    };

    // Before opening popup: screen_rect, project(control.rect), and hit_rect all agree.
    build(&mut s, state);
    let before_screen = s.screen_rect(Msg::Viewport);
    let before_hit = s.hit_rect(Msg::Viewport);
    let projected = s.control(Msg::Viewport).map(|n| s.project(n.rect));
    assert!(before_screen.is_some());
    assert_eq!(before_screen, before_hit);
    assert_eq!(before_screen, projected);

    // While popup owns modal input: hit_rect is None, screen_rect is unchanged.
    state.open = true;
    build(&mut s, state);
    assert_eq!(s.hit_rect(Msg::Viewport), None);
    assert_eq!(s.screen_rect(Msg::Viewport), before_screen);
    assert_eq!(
        s.control(Msg::Viewport).map(|n| s.project(n.rect)),
        before_screen
    );

    // After dismissing popup: hit_rect returns and screen_rect stays identical.
    state.close();
    build(&mut s, state);
    assert_eq!(s.hit_rect(Msg::Viewport), before_screen);
    assert_eq!(s.screen_rect(Msg::Viewport), before_screen);
}

#[cfg(feature = "editor")]
#[test]
fn dropdown_focuses_and_scrolls_selected_option_once_and_leaves_unmatched_unfocused() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Trigger,
        Close,
        Scroll,
        Preset(usize),
    }
    // 2 Group headings + 13 selectable options with non-contiguous values (to catch index vs value bugs).
    let items = [
        DropdownItem::Group("Metals"),
        DropdownItem::Option {
            label: "P0",
            value: 10,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P1",
            value: 11,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P2",
            value: 12,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P3",
            value: 13,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P4",
            value: 14,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P5",
            value: 15,
            disabled: false,
        },
        DropdownItem::Group("Masonry"),
        DropdownItem::Option {
            label: "P6",
            value: 20,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P7",
            value: 21,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P8",
            value: 22,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P9",
            value: 23,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P10",
            value: 24,
            disabled: false,
        },
        DropdownItem::Option {
            label: "P11",
            value: 25,
            disabled: true,
        },
        DropdownItem::Option {
            label: "P12",
            value: 26,
            disabled: false,
        },
    ];
    let build = |s: &mut Surface<Msg>, st: DropdownState| {
        s.build_scaled(
            [0., 0., 420., 480.],
            1.0,
            layers((
                column((dropdown_trigger("Preset", st.open, Msg::Trigger).width(200.),)),
                st.open.then(|| {
                    dropdown_popup(
                        Msg::Trigger,
                        Msg::Close,
                        Msg::Scroll,
                        140.,
                        st,
                        &items,
                        Msg::Preset,
                    )
                }),
            )),
        );
    };

    // 1. Last option (value 26) selected: open focuses it immediately and requests scroll-to-visible.
    let mut s = Surface::default();
    let mut state = DropdownState::new(26);
    build(&mut s, state);
    s.ui.focus = Some(Msg::Trigger);
    state.open = true;
    build(&mut s, state);
    assert_eq!(s.ui.focus, Some(Msg::Preset(26)));

    let scroll_ev = s.update(UiInput::default());
    let Some(Event::Scroll(Msg::Scroll, next_scroll)) = scroll_ev else {
        panic!(
            "expected initial scroll-to-visible for offscreen selected option, got {scroll_ev:?}"
        );
    };
    assert!(
        next_scroll > 0.,
        "scroll offset must advance: {next_scroll}"
    );
    state.scroll = next_scroll;

    // 2. Subsequent build does NOT reapply initial focus; Arrow Up continues from Preset(26) -> Preset(24) (skipping disabled 25).
    build(&mut s, state);
    assert_eq!(s.ui.focus, Some(Msg::Preset(26)));
    let _ = s.update(UiInput {
        navigate: -1,
        ..Default::default()
    });
    assert_eq!(s.ui.focus, Some(Msg::Preset(24)));
    build(&mut s, state);
    assert_eq!(
        s.ui.focus,
        Some(Msg::Preset(24)),
        "rebuilding an already-open popup must not reset focus back to state.selected"
    );

    // 3. Escape dismisses and restores trigger without committing Preset(24).
    let esc = s.update(Input {
        ui: UiInput::default(),
        command: Some(Command::Dismiss),
    });
    assert_eq!(esc, Some(Event::Click(Msg::Close)));
    state.close();
    build(&mut s, state);
    assert_eq!(s.ui.focus, Some(Msg::Trigger));
    assert_eq!(state.selected, 26);

    // 4. Disabled selected option (value 25) and custom unmatched value (999) leave initial focus unset.
    for unmatched in [25, 999] {
        state = DropdownState::new(unmatched);
        state.open = true;
        build(&mut s, state);
        assert_eq!(s.ui.focus, None);
        let idle = s.update(UiInput::default());
        assert_eq!(idle, None);
        assert_eq!(
            s.ui.focus, None,
            "idle update must keep unmatched popup unfocused"
        );
        let accept_idle = s.update(UiInput {
            accept: true,
            ..Default::default()
        });
        assert_eq!(accept_idle, None);
        assert_eq!(s.ui.focus, None);
        // Arrow Down starts at the first enabled option (value 10).
        let _ = s.update(UiInput {
            navigate: 1,
            ..Default::default()
        });
        assert_eq!(s.ui.focus, Some(Msg::Preset(10)));
        // Escape restores trigger without committing.
        let esc = s.update(Input {
            ui: UiInput::default(),
            command: Some(Command::Dismiss),
        });
        assert_eq!(esc, Some(Event::Click(Msg::Close)));
        state.close();
        build(&mut s, state);
        assert_eq!(s.ui.focus, Some(Msg::Trigger));
        assert_eq!(state.selected, unmatched);
    }
}

#[cfg(feature = "editor")]
#[test]
fn modal_keeps_background_scroll_clipped_and_dropdown_clamps_child_scroll_above_anchor() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Scroll,
        Item(usize),
        ModalDismiss,
        ModalOk,
        Trigger,
        MenuScroll,
        MenuClose,
        Option(usize),
    }

    struct ClipProbe {
        clips: Vec<Option<Rect>>,
    }
    impl Painter for ClipProbe {
        fn rect(&mut self, _: Rect, _: Color) {}
        fn text(&mut self, _: Point, _: f32, _: Color, _: &str) {}
        fn set_clip(&mut self, rect: Option<Rect>) {
            self.clips.push(rect);
        }
    }

    // C1: scroll_y rack + non-scrolling modal sibling in layers must keep `has_scroll` true and clip paint.
    let mut s = Surface::<Msg>::default();
    s.build_scaled(
        [0., 0., 400., 300.],
        1.0,
        layers((
            scroll_y(
                Msg::Scroll,
                40.,
                120.,
                each((0..12).map(|i| button("row", Msg::Item(i)).height(30.))),
            ),
            dialog(Msg::ModalDismiss, button("OK", Msg::ModalOk)),
        )),
    );
    assert!(
        s.has_scroll,
        "modal must not clear has_scroll for background scroll_y"
    );
    let mut probe = ClipProbe { clips: Vec::new() };
    s.paint(&mut probe);
    assert!(
        probe.clips.iter().any(|c| c.is_some()),
        "paint_with must keep scissor clipping active for background scroll_y behind modal"
    );

    // C2: Dormitory repro — 1250x720 right-docked dropdown with 12 options & 384px limit flipping above anchor.
    let mut ds = Surface::<Msg>::default();
    let items: Vec<DropdownItem<'_>> = (0..12)
        .map(|i| DropdownItem::Option {
            label: "Facade option",
            value: i,
            disabled: false,
        })
        .collect();
    let mut state = DropdownState::new(0);
    state.open = true;
    ds.build_scaled(
        [0., 0., 1250., 720.],
        1.0,
        layers((
            row((
                spacer(),
                column((
                    spacer().height(420.),
                    dropdown_trigger("Option 0", true, Msg::Trigger),
                    spacer().height(250.),
                ))
                .width(240.),
            )),
            dropdown_popup(
                Msg::Trigger,
                Msg::MenuClose,
                Msg::MenuScroll,
                384.,
                state,
                &items,
                Msg::Option,
            ),
        )),
    );
    let trigger_rect = ds
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::Trigger))
        .map(|n| n.rect)
        .unwrap_or([0.; 4]);
    let popup_rect = ds
        .tree
        .nodes
        .iter()
        .find(|n| matches!(n.role, Role::Popup { .. }))
        .map(|n| n.rect)
        .unwrap_or([0.; 4]);
    let scroll_rect = ds
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::MenuScroll))
        .map(|n| n.rect)
        .unwrap_or([0.; 4]);
    assert!(
        popup_rect[1] + popup_rect[3] <= trigger_rect[1],
        "flipped popup {popup_rect:?} must stay above trigger {trigger_rect:?}"
    );
    assert!(
        scroll_rect[1] + scroll_rect[3] <= popup_rect[1] + popup_rect[3] + 0.5,
        "child scroll_y {scroll_rect:?} must be clamped inside popup {popup_rect:?}"
    );
    // Every hit rect inside the popup must stay clipped above the trigger.
    for b in &ds.ui.buttons {
        assert!(
            b.1[1] + b.1[3] <= trigger_rect[1] + 0.5,
            "popup option hit rect {:?} overlapped trigger {trigger_rect:?}",
            b.1
        );
    }
}

#[cfg(feature = "editor")]
#[test]
fn scrollbar_drag_reducer_native_drag_and_color_input_grid_readouts() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Msg {
        Scroll,
        Row(usize),
        Chan(usize),
        Pal(usize),
        Cancel,
        Apply,
    }

    // C3: ScrollState::scrollbar_geometry & reduce_scrollbar_drag
    let mut st = ScrollState {
        offset: 0.,
        content: 600.,
        viewport: 150.,
        line_height: 30.,
    };
    let vp = [10., 20., 200., 150.];
    let geom = ScrollState::scrollbar_geometry(vp, st.offset, st.content);
    assert!(geom.is_some());
    let g = geom.unwrap_or(ScrollbarGeometry {
        track: [0.; 4],
        thumb: [0.; 4],
        hit: [0.; 4],
        max_scroll: 0.,
        travel: 0.,
    });
    let mut grab = None;
    // Click near bottom of track jumps offset near max_offset.
    assert!(st.reduce_scrollbar_drag(
        vp,
        Some([g.hit[0] + 4., g.track[1] + g.track[3] - 2.]),
        true,
        true,
        &mut grab
    ));
    assert!(grab.is_some());
    assert!(
        st.offset > 300.,
        "track click should scroll near bottom, got {}",
        st.offset
    );
    // Drag back to top of track.
    assert!(st.reduce_scrollbar_drag(
        vp,
        Some([g.hit[0] + 4., g.track[1]]),
        false,
        true,
        &mut grab
    ));
    assert!(
        st.offset < 1.0,
        "dragging thumb to top should return to 0, got {}",
        st.offset
    );

    // Native Surface scrollbar drag emits Event::Scroll before child buttons.
    let mut surf = Surface::<Msg>::default();
    let build = |surf: &mut Surface<Msg>, off: f32| {
        surf.build_scaled(
            [0., 0., 220., 160.],
            1.0,
            scroll_y(
                Msg::Scroll,
                off,
                140.,
                each((0..16).map(|i| button("item", Msg::Row(i)).height(30.))),
            ),
        );
    };
    build(&mut surf, 0.);
    let snode = surf
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::Scroll))
        .map(inner_rect)
        .unwrap_or([0.; 4]);
    let sg = ScrollState::scrollbar_geometry(snode, 0., 480.);
    assert!(sg.is_some());
    let sg = sg.unwrap_or(g);
    let ev = surf.update(UiInput {
        pointer: Some([sg.hit[0] + 4., sg.track[1] + sg.track[3] - 4.]),
        pressed: true,
        released: false,
        ..Default::default()
    });
    match ev {
        Some(Event::Scroll(Msg::Scroll, off)) => assert!(off > 100.),
        other => panic!("expected Event::Scroll from scrollbar track press, got {other:?}"),
    }

    // C4: color_input_with multi-column palette grid + numeric sRGB readouts
    let mut cs = Surface::<Msg>::default();
    let palette: Vec<[u8; 3]> = (0..12).map(|i| [i * 20, 128, 255 - i * 20]).collect();
    let mut ed = ColorEditor::new([18, 52, 86]);
    ed.srgb = [171, 205, 239];
    let ids = ColorInputIds {
        channels: [Msg::Chan(0), Msg::Chan(1), Msg::Chan(2)],
        palette: Msg::Pal,
        cancel: Msg::Cancel,
        apply: Msg::Apply,
    };
    cs.build_scaled(
        [0., 0., 400., 500.],
        1.0,
        color_input_with(
            ed,
            &palette,
            ids,
            ColorInputOptions {
                palette_columns: 4,
                show_srgb_readouts: true,
            },
        ),
    );
    assert!(
        cs.tree.labels.contains("#123456"),
        "missing Before hex readout"
    );
    assert!(
        cs.tree.labels.contains("#ABCDEF"),
        "missing After hex readout"
    );
    assert!(cs.tree.labels.contains("171"), "missing R byte readout");
    assert!(cs.tree.labels.contains("205"), "missing G byte readout");
    assert!(cs.tree.labels.contains("239"), "missing B byte readout");
    // Swatch 0 and swatch 4 should be on different Y rows (4 columns).
    let y0 = cs
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::Pal(0)))
        .map(|n| n.rect[1])
        .unwrap_or(0.);
    let y4 = cs
        .tree
        .nodes
        .iter()
        .find(|n| n.id == Some(Msg::Pal(4)))
        .map(|n| n.rect[1])
        .unwrap_or(0.);
    assert!(
        y4 > y0 + 20.,
        "palette_columns=4 should wrap swatch 4 onto row 2: y0={y0}, y4={y4}"
    );
}
