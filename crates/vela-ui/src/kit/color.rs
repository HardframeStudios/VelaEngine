use super::{
    Align, Event, Paint, View, button, caption, column, each, primary, row, slider, spacer, swatch,
    text,
};
use crate::Color;

/// Exact IEC 61966-2-1 sRGB byte (`0..=255`) to linear byte (`0..=255`) lookup table.
/// Allows O(1), allocation-free conversion to linear HUD colors without runtime `powf`.
pub const SRGB_TO_LINEAR_U8: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 12,
    12, 12, 13, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 17, 18, 18, 19, 19, 20, 20, 21, 22, 22, 23,
    23, 24, 24, 25, 25, 26, 27, 27, 28, 29, 29, 30, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 37, 38,
    39, 40, 41, 41, 42, 43, 44, 45, 45, 46, 47, 48, 49, 50, 51, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 76, 77, 78, 79, 80, 81, 82, 84, 85,
    86, 87, 88, 90, 91, 92, 93, 95, 96, 97, 99, 100, 101, 103, 104, 105, 107, 108, 109, 111, 112,
    114, 115, 116, 118, 119, 121, 122, 124, 125, 127, 128, 130, 131, 133, 134, 136, 138, 139, 141,
    142, 144, 146, 147, 149, 151, 152, 154, 156, 157, 159, 161, 163, 164, 166, 168, 170, 171, 173,
    175, 177, 179, 181, 183, 184, 186, 188, 190, 192, 194, 196, 198, 200, 202, 204, 206, 208, 210,
    212, 214, 216, 218, 220, 222, 224, 226, 229, 231, 233, 235, 237, 239, 242, 244, 246, 248, 250,
    253, 255,
];

/// Convert an opaque sRGB byte triple to linear RGBA8 for Vela's HUD/UI painters.
#[inline]
pub const fn srgb_to_linear_rgb([r, g, b]: [u8; 3]) -> Color {
    [
        SRGB_TO_LINEAR_U8[r as usize],
        SRGB_TO_LINEAR_U8[g as usize],
        SRGB_TO_LINEAR_U8[b as usize],
        255,
    ]
}

/// Convert sRGB RGBA8 to linear RGBA8 (alpha stays linear).
#[inline]
pub const fn srgb_to_linear([r, g, b, a]: Color) -> Color {
    [
        SRGB_TO_LINEAR_U8[r as usize],
        SRGB_TO_LINEAR_U8[g as usize],
        SRGB_TO_LINEAR_U8[b as usize],
        a,
    ]
}

/// Convert linear RGBA8 back to sRGB RGBA8 (alpha stays linear).
#[inline]
pub fn linear_to_srgb([r, g, b, a]: Color) -> Color {
    let encode = |v: u8| -> u8 {
        let c = f32::from(v) / 255.;
        let s = if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1. / 2.4) - 0.055
        };
        (s.clamp(0., 1.) * 255.).round() as u8
    };
    [encode(r), encode(g), encode(b), a]
}

/// Host-owned pigment editor state with sRGB bytes and cancel/restore snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorEditor {
    pub srgb: [u8; 3],
    pub saved: [u8; 3],
    pub open: bool,
}

impl Default for ColorEditor {
    fn default() -> Self {
        Self::new([180, 140, 120])
    }
}

impl ColorEditor {
    pub const fn new(srgb: [u8; 3]) -> Self {
        Self {
            srgb,
            saved: srgb,
            open: false,
        }
    }

    /// Snapshot the current color for before/after comparison and cancel/restore.
    #[inline]
    pub fn open(&mut self) {
        self.saved = self.srgb;
        self.open = true;
    }

    #[inline]
    pub fn set_channel(&mut self, channel: usize, value: u8) {
        if let Some(slot) = self.srgb.get_mut(channel) {
            *slot = value;
        }
    }

    #[inline]
    pub fn set_channel_norm(&mut self, channel: usize, t: f32) {
        if let Some(slot) = self.srgb.get_mut(channel) {
            let v = if t.is_finite() { t.clamp(0., 1.) } else { 0. };
            *slot = (v * 255.).round() as u8;
        }
    }

    #[inline]
    pub fn set_srgb(&mut self, srgb: [u8; 3]) {
        self.srgb = srgb;
    }

    /// Restore the pre-edit color and close the editor.
    #[inline]
    pub fn cancel(&mut self) {
        self.srgb = self.saved;
        self.open = false;
    }

    /// Accept the edited color as the new baseline and close the editor.
    #[inline]
    pub fn commit(&mut self) -> [u8; 3] {
        self.saved = self.srgb;
        self.open = false;
        self.srgb
    }

    /// Current edited color converted to linear RGBA8 for HUD rendering.
    #[inline]
    pub const fn linear(&self) -> Color {
        srgb_to_linear_rgb(self.srgb)
    }

    /// Pre-edit saved color converted to linear RGBA8 for before/after preview.
    #[inline]
    pub const fn saved_linear(&self) -> Color {
        srgb_to_linear_rgb(self.saved)
    }

    /// Current edited color in exact IEC 61966-2-1 linear `f32` RGB (`0.0..=1.0`).
    #[inline]
    pub fn linear_f32(&self) -> [f32; 3] {
        self.srgb.map(|byte| {
            let s = f32::from(byte) / 255.;
            if s <= 0.040_45 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
    }
}

/// Message identifiers wired to [`color_input`] and [`color_input_reduce`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInputIds<M, F> {
    /// Messages for the Red, Green, and Blue sRGB sliders (`Event::Change`).
    pub channels: [M; 3],
    /// Maps a palette swatch index `0..palette.len()` to a click message.
    pub palette: F,
    /// Restores `editor.saved` and closes the editor.
    pub cancel: M,
    /// Commits `editor.srgb` and closes the editor.
    pub apply: M,
}

/// Zero-allocation static decimal strings `"0"`..`"255"` for numeric sRGB byte readouts.
pub const U8_LABELS: [&str; 256] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
    "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48",
    "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64",
    "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80",
    "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96",
    "97", "98", "99", "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "110",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "120", "121", "122", "123",
    "124", "125", "126", "127", "128", "129", "130", "131", "132", "133", "134", "135", "136",
    "137", "138", "139", "140", "141", "142", "143", "144", "145", "146", "147", "148", "149",
    "150", "151", "152", "153", "154", "155", "156", "157", "158", "159", "160", "161", "162",
    "163", "164", "165", "166", "167", "168", "169", "170", "171", "172", "173", "174", "175",
    "176", "177", "178", "179", "180", "181", "182", "183", "184", "185", "186", "187", "188",
    "189", "190", "191", "192", "193", "194", "195", "196", "197", "198", "199", "200", "201",
    "202", "203", "204", "205", "206", "207", "208", "209", "210", "211", "212", "213", "214",
    "215", "216", "217", "218", "219", "220", "221", "222", "223", "224", "225", "226", "227",
    "228", "229", "230", "231", "232", "233", "234", "235", "236", "237", "238", "239", "240",
    "241", "242", "243", "244", "245", "246", "247", "248", "249", "250", "251", "252", "253",
    "254", "255",
];

/// Zero-allocation `#RRGGBB` sRGB caption view formatting onto a 7-byte stack buffer during mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HexSrgbLabel {
    pub srgb: [u8; 3],
}

impl<M: Copy> View<M> for HexSrgbLabel {
    fn mount(self, tree: &mut super::Tree<M>) {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let [r, g, b] = self.srgb;
        let bytes = [
            b'#',
            HEX[(r >> 4) as usize],
            HEX[(r & 15) as usize],
            HEX[(g >> 4) as usize],
            HEX[(g & 15) as usize],
            HEX[(b >> 4) as usize],
            HEX[(b & 15) as usize],
        ];
        let text = core::str::from_utf8(&bytes).unwrap_or("#000000");
        caption(text).mount(tree);
    }
}

/// Configuration options for [`color_input_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorInputOptions {
    /// Optional number of swatches per palette row. `None` keeps a single row.
    pub palette_columns: Option<usize>,
    /// Show numeric `0..=255` sRGB byte readouts beside each channel slider.
    pub show_srgb_readouts: bool,
    /// Show a `#RRGGBB` sRGB hex readout beside the preview header.
    pub show_hex: bool,
    /// Logical pixel gap between palette swatches (both horizontally and vertically).
    pub swatch_gap: f32,
}

impl Default for ColorInputOptions {
    fn default() -> Self {
        Self {
            palette_columns: None,
            show_srgb_readouts: false,
            show_hex: false,
            swatch_gap: 6.0,
        }
    }
}

impl ColorInputOptions {
    pub fn with_palette_columns(mut self, columns: usize) -> Self {
        self.palette_columns = (columns > 0).then_some(columns);
        self
    }

    pub fn with_srgb_readouts(mut self, show: bool) -> Self {
        self.show_srgb_readouts = show;
        self
    }

    pub fn with_hex(mut self, show: bool) -> Self {
        self.show_hex = show;
        self
    }
}

/// Composable pigment editor with before/after linear HUD preview, stepped sRGB byte sliders,
/// preset palette swatches, and cancel/apply actions.
pub fn color_input<'a, M: Copy + 'a, F: Fn(usize) -> M + Copy + 'a>(
    editor: ColorEditor,
    palette: &'a [[u8; 3]],
    ids: ColorInputIds<M, F>,
) -> impl View<M> + 'a {
    color_input_with(editor, palette, ids, ColorInputOptions::default())
}

/// Configurable variant of [`color_input`] supporting multi-column palette grids and numeric
/// `0..=255` / `#RRGGBB` sRGB readouts without per-frame heap allocations.
pub fn color_input_with<'a, M: Copy + 'a, F: Fn(usize) -> M + Copy + 'a>(
    editor: ColorEditor,
    palette: &'a [[u8; 3]],
    ids: ColorInputIds<M, F>,
    options: ColorInputOptions,
) -> impl View<M> + 'a {
    const NAMES: [&str; 3] = ["R", "G", "B"];
    const ACCENTS: [Color; 3] = [[220, 48, 48, 255], [48, 200, 72, 255], [64, 132, 240, 255]];
    let step = 1. / 255.;
    let gap = if options.swatch_gap.is_finite() && options.swatch_gap >= 0. {
        options.swatch_gap
    } else {
        6.0
    };
    let cols = options.palette_columns.filter(|&c| c > 0);
    let show_readouts = options.show_srgb_readouts;
    let show_hex = options.show_hex;
    column((
        row((
            column((
                caption("Before"),
                text("")
                    .width(96.)
                    .height(28.)
                    .background(Paint::solid(editor.saved_linear(), 6.)),
            ))
            .gap(4.)
            .grow(1.),
            column((
                row((
                    caption("After"),
                    spacer(),
                    show_hex.then_some(HexSrgbLabel { srgb: editor.srgb }),
                )),
                text("")
                    .width(96.)
                    .height(28.)
                    .background(Paint::solid(editor.linear(), 6.)),
            ))
            .gap(4.)
            .grow(1.),
        ))
        .gap(10.),
        each((0..3).map(move |c| {
            let value = editor.srgb[c];
            row((
                caption(NAMES[c]).width(18.),
                slider(f32::from(value) / 255., ids.channels[c])
                    .step(step)
                    .accent(ACCENTS[c])
                    .grow(1.),
                show_readouts.then(|| caption(U8_LABELS[usize::from(value)]).width(32.)),
            ))
            .gap(8.)
        })),
        (!palette.is_empty()).then(move || {
            let row_width = cols.unwrap_or(palette.len());
            column(each(palette.chunks(row_width).enumerate().map(
                move |(row_idx, chunk)| {
                    let base = row_idx * row_width;
                    row(each(chunk.iter().copied().enumerate().map(
                        move |(col_idx, rgb)| {
                            swatch(
                                srgb_to_linear_rgb(rgb),
                                editor.srgb == rgb,
                                (ids.palette)(base + col_idx),
                            )
                        },
                    )))
                    .gap(gap)
                },
            )))
            .gap(gap)
        }),
        row((
            button("Cancel", ids.cancel),
            spacer(),
            primary("Apply", ids.apply),
        ))
        .gap(8.),
    ))
    .gap(10.)
    .align(Align::Stretch)
}

/// Apply an `Event` produced by [`color_input`] to `editor`. Returns `true` if handled.
pub fn color_input_reduce<M: Copy + Eq, F: Fn(usize) -> M>(
    editor: &mut ColorEditor,
    palette: &[[u8; 3]],
    ids: &ColorInputIds<M, F>,
    event: Event<'_, M>,
) -> bool {
    match event {
        Event::Change(id, value) => {
            for (c, &channel_id) in ids.channels.iter().enumerate() {
                if id == channel_id {
                    editor.set_channel_norm(c, value);
                    return true;
                }
            }
            false
        }
        Event::Click(id) if id == ids.cancel => {
            editor.cancel();
            true
        }
        Event::Click(id) if id == ids.apply => {
            editor.commit();
            true
        }
        Event::Click(id) => {
            for (i, &rgb) in palette.iter().enumerate() {
                if id == (ids.palette)(i) {
                    editor.set_srgb(rgb);
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}
