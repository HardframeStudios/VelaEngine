use super::*;
use std::{
    fmt::{self, Write},
    sync::{Mutex, PoisonError},
};
use vela::{
    hud::software::SoftwareHud,
    ui::{Color, Element, Painter, Ui, UiInput, button, column},
};
pub const MINT: u32 = 0x55fade;
pub const GOLD: u32 = 0xffbe65;
pub const WHITE: u32 = 0xe0eef7;
pub const MUTED: u32 = 0x89a3ba;
pub const LEFT: usize = 24;
pub const TOP: usize = 80;
pub const SCALE: usize = 4;
pub const SIDE: usize = 1200;
pub const CARD: usize = 86;
pub const ENERGY: [u32; 3] = [0x86b7fa, GOLD, MINT];

pub fn cell([x, y]: [usize; 2]) -> Option<[usize; 2]> {
    let p = [x.checked_sub(LEFT)? / SCALE, y.checked_sub(TOP)? / SCALE];
    (p[0] < W && p[1] < H).then_some(p)
}

pub fn ink(rgb: u32) -> Color {
    let [_, r, g, b] = rgb.to_be_bytes();
    [r, g, b, 255]
}

pub fn hud(data: &mut [u32]) -> SoftwareHud<'_, { SIZE[0] }> {
    SoftwareHud(data.as_chunks_mut().0)
}

pub fn rect(data: &mut [u32], x: usize, y: usize, width: usize, height: usize, color: u32) {
    hud(data).rect([x, y, width, height].map(|v| v as f32), ink(color));
}

pub const ORIGIN: [f32; 2] = [SIDE as f32, TOP as f32];

pub fn brushes(walls: &Walls) -> [Element<'static, usize>; materials::PRESETS.len()] {
    std::array::from_fn(|id| {
        let m = walls.palette[id];
        button(m.name, id)
            .padding(10.)
            .width(288.)
            .height((CARD - 6) as f32)
            .color(ink(m.color))
            .background(ink(if id == walls.brush {
                0x25374b
            } else {
                0x101e30
            }))
    })
}

pub fn palette(data: &mut [u32], lab: &Lab, hover: Option<[usize; 2]>, ui: &mut Ui<usize>) {
    let walls = &lab.walls;
    let input = UiInput {
        pointer: lab.pointer.map(|p| p.map(|v| v as f32)),
        ..Default::default()
    };
    ui.focus.get_or_insert(walls.brush);
    ui.show(
        &mut hud(data),
        ORIGIN,
        input,
        column(&brushes(walls)).gap(6.),
    );
    text(data, SIDE, 21, 2, WHITE, "WALL MATERIALS");
    text(data, SIDE, 52, 1, MUTED, "UP / DOWN + ENTER OR CLICK");
    for &(id, [left, top, _, height]) in &ui.buttons {
        let m = walls.palette[id];
        let y = top as usize;
        let selected = id == walls.brush;
        let x = left as usize + 16;
        rect(data, left as usize, y, 6, height as usize, m.color);
        if selected {
            text(data, x + 205, y + 11, 1, WHITE, "BRUSH");
        }
        let split = walls.energy(id);
        if split[2] > 0. {
            text(
                data,
                x + 184,
                y + 33,
                1,
                WHITE,
                format_args!("TL {:04.1} DB", -10. * split[2].log10()),
            );
        } else {
            text(data, x + 184, y + 33, 1, WHITE, "SEALED");
        }
        text(
            data,
            x,
            y + 33,
            1,
            WHITE,
            format_args!("{:6.2} KG/M2  A0 {:3}%", m.mass, m.absorption),
        );
        let mut start = 0;
        let mut sum = 0.;
        for (i, energy) in split.into_iter().enumerate() {
            sum += energy;
            let end = (sum * 256.).round() as usize;
            rect(data, x + start, y + 50, end - start, 5, ENERGY[i]);
            let label = ["R", "A", "T"][i];
            let pos = x + 88 * i;
            if energy > 0. && energy < 0.0001 {
                text(
                    data,
                    pos,
                    y + 63,
                    1,
                    ENERGY[i],
                    format_args!("{label} <0.01%"),
                );
            } else {
                text(
                    data,
                    pos,
                    y + 63,
                    1,
                    ENERGY[i],
                    format_args!("{label} {:.2}%", 100. * energy),
                );
            }
            start = end;
        }
    }
    for (i, label) in ["R REFLECT", "A ABSORB", "T TRANSMIT"]
        .into_iter()
        .enumerate()
    {
        text(data, SIDE + i * 99, 605, 1, ENERGY[i], label);
    }
    text(
        data,
        SIDE,
        624,
        1,
        MUTED,
        "A0 BACKED ABS.  TL TRANSMISSION LOSS",
    );
    text(data, SIDE, 643, 1, MUTED, "SHELL AND POSTS: FIXED BACKING");
    text(data, SIDE, 676, 1, WHITE, "PICK A BRUSH THEN CLICK A WALL");
    text(data, SIDE, 696, 1, MUTED, "RIGHT CLICK WALL TO SAMPLE");
    text(data, SIDE, 716, 1, MUTED, "U FILL PANELS    M RESET MIX");
    text(
        data,
        SIDE,
        736,
        1,
        MUTED,
        "[ ] MASS X0.5 / X2   - + A0 +/-5%",
    );
    let id = hover.map_or(walls.brush, |[x, y]| walls.panels[y][x]);
    let label = if hover.is_some() { "WALL" } else { "BRUSH" };
    let m = walls.palette[id];
    text(
        data,
        SIDE,
        769,
        2,
        m.color,
        format_args!("{label}: {}", m.name),
    );
}

pub fn text(data: &mut [u32], x: usize, y: usize, s: usize, color: u32, label: impl fmt::Display) {
    let _ = write!(
        Glyphs {
            data,
            x,
            y,
            s,
            color
        },
        "{label}"
    );
}

/// Stream formatted labels straight to the framebuffer without temporary strings.
pub struct Glyphs<'a> {
    pub data: &'a mut [u32],
    pub x: usize,
    pub y: usize,
    pub s: usize,
    pub color: u32,
}
impl Write for Glyphs<'_> {
    fn write_str(&mut self, label: &str) -> fmt::Result {
        hud(self.data).text(
            [self.x as f32, self.y as f32],
            self.s as f32,
            ink(self.color),
            label,
        );
        self.x += label.chars().count() * 8 * self.s;
        Ok(())
    }
}
pub const DARK: [f32; 3] = [7., 17., 32.];
pub const POSITIVE: [f32; 3] = [31., 186., 226.];
pub const NEGATIVE: [f32; 3] = [235., 83., 48.];

pub fn color(p: f32) -> u32 {
    // Fourth-root display exposes weak diffracted fronts beyond the bends.
    let t = (p.abs() * 10.).sqrt().sqrt().min(1.);
    let glow = (p.abs() * 6.).min(1.);
    let tint = if p >= 0. { POSITIVE } else { NEGATIVE };
    let [r, g, b] = std::array::from_fn(|i| (DARK[i] + t * tint[i] + glow * 108.).min(255.) as u32);
    r << 16 | g << 8 | b
}
pub fn gates(data: &mut [u32], open: [bool; 3]) {
    let half = maze::PITCH * SCALE / 2;
    let edge = maze::HALF_WALL * SCALE;
    for (y, row) in maze::PLAN.iter().enumerate() {
        for (x, &tile) in row.iter().enumerate() {
            if !(b'1'..=b'3').contains(&tile) {
                continue;
            }
            let i = usize::from(tile - b'1');
            let cx = LEFT + x * half;
            let cy = TOP + y * half;
            let tint = if open[i] { MINT } else { GOLD };
            for dy in edge..2 * half - edge {
                let start = (cy + dy - half) * SIZE[0] + cx - edge;
                if !open[i] && dy % 12 < 3 {
                    data[start..start + 2 * edge].fill(0x392e26);
                }
                if dy < edge + 5 || dy >= 2 * half - edge - 5 {
                    data[start..start + 2 * edge].fill(tint);
                }
            }
            // Leave the aperture visible when open.
            let label_y = if open[i] { cy - half + edge } else { cy };
            for j in label_y - 12..=label_y + 12 {
                let start = j * SIZE[0] + cx - 12;
                data[start..start + 25].fill(tint);
            }
            text(data, cx - 8, label_y - 7, 2, 0x081320, ["1", "2", "3"][i]);
        }
    }
}
pub fn power_arrows(data: &mut [u32], lab: &Lab, tick: usize) {
    for probe in &lab.flow {
        let power = probe.history[tick / STRIDE];
        if power.abs() < 1e-10 {
            continue;
        }
        let strength = ((power.abs().log10() + 10.) / 8.).clamp(0., 1.);
        let level = (123. + 132. * strength) as u32;
        let tint = level * 0x010101;
        let x = LEFT + probe.cell[0] * SCALE;
        let y = TOP + probe.cell[1] * SCALE;
        for (pad, color) in [(1, 0x071226), (0, tint)] {
            for i in -10isize..=10 {
                let r = if i < 3 { 1 } else { 10 - i };
                let offset = if power > 0. { i } else { -i };
                let (cx, cy) = if probe.horizontal {
                    (x.saturating_add_signed(offset), y)
                } else {
                    (x, y.saturating_add_signed(offset))
                };
                let (rx, ry) = if probe.horizontal {
                    (0, r as usize)
                } else {
                    (r as usize, 0)
                };
                rect(
                    data,
                    cx - rx - pad,
                    cy - ry - pad,
                    2 * (rx + pad) + 1,
                    2 * (ry + pad) + 1,
                    color,
                );
            }
        }
    }
}
/// Row bands of the pressure field painted in parallel.
pub const BANDS: usize = 16;
/// Paint display row `y` of the pressure field and its walls into `pixels`.
pub fn field_row(
    scene: (&[Option<f32>], &Walls),
    field: &[f32],
    hover: Option<[usize; 2]>,
    y: usize,
    pixels: &mut [u32],
) {
    #[cfg(target_arch = "x86_64")]
    if SCALE == 4 && vela::simd::avx2() {
        // SAFETY: AVX2 was detected above.
        return unsafe { field_row_avx2(scene, field, hover, y, pixels) };
    }
    field_span(scene, field, hover, y, 0, pixels);
}

/// Paint two adjacent four-pixel cells per register. Mixed wall and
/// pressure pairs use the same scalar patterns as the portable path.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn field_row_avx2(
    scene: (&[Option<f32>], &Walls),
    field: &[f32],
    hover: Option<[usize; 2]>,
    y: usize,
    pixels: &mut [u32],
) {
    use core::arch::x86_64::*;
    let fy = _mm256_set1_ps((y % 4) as f32 * 0.25);
    let fx = _mm256_setr_ps(0., 0.25, 0.5, 0.75, 0., 0.25, 0.5, 0.75);
    let (pairs, tail) = pixels.as_chunks_mut::<8>();
    for (pair, dst) in pairs.iter_mut().enumerate() {
        let i = y / 4 * W + pair * 2;
        let x = pair * 8;
        if scene.0[i].is_some() || scene.0[i + 1].is_some() {
            field_span(scene, field, hover, y, x, dst);
            continue;
        }
        let mut rows = [_mm256_setzero_ps(); 2];
        for (row, j) in rows.iter_mut().zip([i, i + W]) {
            let middle = _mm_set1_ps(field[j + 1]);
            let left = _mm256_set_m128(middle, _mm_set1_ps(field[j]));
            let right = _mm256_set_m128(_mm_set1_ps(field[j + 2]), middle);
            *row = _mm256_add_ps(left, _mm256_mul_ps(_mm256_sub_ps(right, left), fx));
        }
        let [a, b] = rows;
        let p = _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(b, a), fy));
        let mag = _mm256_andnot_ps(_mm256_set1_ps(-0.), p);
        let t = _mm256_min_ps(
            _mm256_sqrt_ps(_mm256_sqrt_ps(_mm256_mul_ps(mag, _mm256_set1_ps(10.)))),
            _mm256_set1_ps(1.),
        );
        let glow = _mm256_mul_ps(
            _mm256_min_ps(_mm256_mul_ps(mag, _mm256_set1_ps(6.)), _mm256_set1_ps(1.)),
            _mm256_set1_ps(108.),
        );
        let pos = _mm256_cmp_ps::<_CMP_GE_OQ>(p, _mm256_setzero_ps());
        let mut rgb = _mm256_setzero_si256();
        for ((base, high), low) in DARK.into_iter().zip(POSITIVE).zip(NEGATIVE) {
            let tint = _mm256_blendv_ps(_mm256_set1_ps(low), _mm256_set1_ps(high), pos);
            let v = _mm256_add_ps(
                _mm256_add_ps(_mm256_set1_ps(base), _mm256_mul_ps(t, tint)),
                glow,
            );
            let ch = _mm256_cvttps_epi32(_mm256_min_ps(v, _mm256_set1_ps(255.)));
            rgb = _mm256_or_si256(_mm256_slli_epi32::<8>(rgb), ch);
        }
        // SAFETY: eight packed u32 pixels, all bit patterns valid.
        *dst = unsafe { std::mem::transmute::<__m256i, [u32; 8]>(rgb) };
        if y.is_multiple_of(100) {
            dst.iter_mut().for_each(gridline);
        } else if x.is_multiple_of(100) {
            gridline(&mut dst[0]);
        } else if (x + 4).is_multiple_of(100) {
            gridline(&mut dst[4]);
        }
    }
    field_span(scene, field, hover, y, pairs.len() * 8, tail);
}

pub fn gridline(pixel: &mut u32) {
    if *pixel < 0x303030 {
        *pixel += 0x081018;
    }
}

pub fn field_span(
    (solid, walls): (&[Option<f32>], &Walls),
    field: &[f32],
    hover: Option<[usize; 2]>,
    y: usize,
    start: usize,
    pixels: &mut [u32],
) {
    let fy = (y % SCALE) as f32 / SCALE as f32;
    let sy = y / SCALE;
    for (x, pixel) in (start..).zip(pixels) {
        let sx = x / SCALE;
        let i = sy * W + sx;
        *pixel = if solid[i].is_some() {
            let [gx, gy] = maze::grid([sx, sy]);
            let id = walls.panels[gy][gx];
            let tint = walls.palette[id].color;
            let pattern = match id {
                1 => y.is_multiple_of(8) || (x + (y / 8 % 2) * 9).is_multiple_of(18),
                2 => (x + y) % 16 < 3,
                3 => (y + x / 8).is_multiple_of(5),
                4 => x % 8 < 3,
                5 => (x ^ y).is_multiple_of(4),
                _ => (x + y) % 10 < 2,
            };
            if hover == Some([gx, gy]) {
                WHITE
            } else if pattern {
                tint
            } else {
                (tint & 0xfefefe) >> 1
            }
        } else {
            let fx = (x % SCALE) as f32 / SCALE as f32;
            let a = field[i] + (field[i + 1] - field[i]) * fx;
            let b = field[i + W] + (field[i + W + 1] - field[i + W]) * fx;
            let mut c = color(a + (b - a) * fy);
            if x.is_multiple_of(100) || y.is_multiple_of(100) {
                gridline(&mut c);
            }
            c
        };
    }
}
pub fn draw(lab: &Lab, ui: &mut Ui<usize>, tick: usize, fps: f32, muted: bool, data: &mut [u32]) {
    data.fill(0x080f1c);
    let hover = lab.pointer.and_then(|p| lab.panel_at(p));
    palette(data, lab, hover, ui);
    let offset = tick / STRIDE * W * H;
    let field = &lab.history[offset..offset + W * H];
    let ms = (tick / STRIDE * STRIDE) as f32 * lab.room.dt * 1000.;
    text(data, LEFT, 19, 3, WHITE, "ECHO LABYRINTH");
    text(
        data,
        LEFT,
        53,
        1,
        MINT,
        "2D PRESSURE    /    SLOW MOTION    /    343 M/S",
    );
    text(
        data,
        460,
        21,
        2,
        WHITE,
        format_args!("{ms:06.2} MS   {} HZ", lab.walls.hz),
    );
    for (i, (on, label)) in [
        (lab.walls.transmit, "[T] TRANSMISSION"),
        (lab.walls.absorb, "[A] ABSORPTION"),
    ]
    .into_iter()
    .enumerate()
    {
        let state = if on { "ON" } else { "OFF" };
        text(
            data,
            790,
            17 + i * 16,
            1,
            if on { MINT } else { GOLD },
            format_args!("{label:<17} {state}"),
        );
    }
    text(
        data,
        460,
        52,
        1,
        MUTED,
        format_args!(
            "{W} X {H} CELLS    4 CM PITCH    CFL 0.70    SOLVE {:.1} MS",
            lab.elapsed_ms
        ),
    );
    text(
        data,
        996,
        21,
        2,
        if muted { GOLD } else { MINT },
        if muted {
            "OFFLINE"
        } else if lab.mode == Monitor::Reverb {
            "WET HRTF"
        } else if lab.mode == Monitor::Dry {
            "DRY HRTF"
        } else {
            "ROOM MIC"
        },
    );
    text(
        data,
        996,
        52,
        1,
        MUTED,
        format_args!(
            "{fps:3.0} FPS   /   {:.1} KHZ",
            lab.mixer.bus.rate as f32 * 0.001
        ),
    );
    // The field is 660,000 bilinear fourth-root pixels, most of a frame on one thread.
    // Bands of rows are independent, so the worker pool paints them side by side.
    let rows = &mut data.as_chunks_mut::<{ SIZE[0] }>().0[TOP..TOP + H * SCALE];
    let span = rows.len().div_ceil(BANDS);
    let mut bands = rows.chunks_mut(span);
    let bands: [Mutex<&mut [[u32; SIZE[0]]]>; BANDS] =
        std::array::from_fn(|_| Mutex::new(bands.next().unwrap_or_default()));
    let scene = (lab.room.walls.as_slice(), &lab.walls);
    vela::workers::parallel_for(BANDS, vela::workers::cpu_count(), |band| {
        let mut rows = bands[band].lock().unwrap_or_else(PoisonError::into_inner);
        for (y, row) in (band * span..).zip(rows.iter_mut()) {
            field_row(scene, field, hover, y, &mut row[LEFT..LEFT + W * SCALE]);
        }
    });
    gates(data, lab.gates);
    if lab.show_flow {
        power_arrows(data, lab, tick);
    }
    for ([x, y], tint, label) in [(lab.source, GOLD, "TX"), (lab.probe, MINT, "LR")] {
        let (cx, cy) = (LEFT + x * SCALE, TOP + y * SCALE);
        for j in cy - 10..=cy + 10 {
            for i in cx - 10..=cx + 10 {
                let r = i.abs_diff(cx).pow(2) + j.abs_diff(cy).pow(2);
                if r <= 100 {
                    data[j * SIZE[0] + i] = if !(16..=66).contains(&r) {
                        tint
                    } else {
                        0x071226
                    };
                }
            }
        }
        text(data, cx.min(1150) + 13, cy - 4, 1, WHITE, label);
    }
    let scale = 17. * 256.;
    text(
        data,
        465,
        665,
        1,
        WHITE,
        format_args!("PEAK {:+.1} DB RE DRIVE", 20. * lab.peak.log10()),
    );
    text(data, 48, 665, 1, MUTED, "STEREO PROBE  /  FIXED -48 DB FS");
    if lab.limited {
        text(data, 355, 665, 1, GOLD, "LIMITER");
    }
    let goal_x = 48 + (710. * maze::GOAL_MS / (STEPS as f32 * lab.room.dt * 1000.)) as usize;
    if lab.challenge() {
        text(data, goal_x - 20, 665, 1, GOLD, "75 MS");
        for y in (678..756).step_by(3) {
            rect(data, goal_x, y, 1, 1, GOLD);
        }
    }
    for (ear, tint) in [MINT, GOLD].into_iter().enumerate() {
        let mid = 698 + ear * 39;
        text(
            data,
            LEFT,
            mid - 4,
            1,
            tint,
            if ear == 0 { "L" } else { "R" },
        );
        for x in 0..710 {
            let i = x * STEPS / 710;
            let amp = (lab.recording[i][ear] * scale).round().clamp(-17., 17.) as isize;
            let end = mid.saturating_add_signed(amp);
            rect(
                data,
                48 + x,
                mid.min(end),
                1,
                mid.abs_diff(end) + 1,
                if amp == 0 { 0x27384b } else { tint },
            );
        }
        rect(data, 48 + tick * 710 / STEPS, mid - 18, 1, 37, WHITE);
    }
    let solved = lab.solved();
    if let Some(ms) = lab.pickup_ms {
        text(
            data,
            796,
            676,
            2,
            if solved { MINT } else { WHITE },
            format_args!("PICKUP  {ms:05.1} MS"),
        );
    } else {
        text(data, 796, 676, 2, WHITE, "NO PICKUP");
    }
    let (tint, label) = if !lab.challenge() {
        (MUTED, "WALL LAB   /   BACKSPACE FOR TIMED CHALLENGE")
    } else if solved {
        (MINT, "SOLVED   /   UNDER 75 MS WITH AT MOST 2 GATES")
    } else {
        (GOLD, "GOAL   /   UNDER 75 MS WITH AT MOST 2 GATES")
    };
    text(data, 796, 704, 1, tint, label);
    for (i, open) in lab.gates.into_iter().enumerate() {
        let status = if open {
            ["[1] OPEN", "[2] OPEN", "[3] OPEN"]
        } else {
            ["[1] SHUT", "[2] SHUT", "[3] SHUT"]
        };
        text(
            data,
            796 + i * 126,
            724,
            1,
            if open { MINT } else { GOLD },
            status[i],
        );
    }
    text(data, 796, 746, 1, 0x36b6f4, "+ COMPRESSION");
    text(data, 930, 746, 1, 0xff7951, "- RAREFACTION");
    text(
        data,
        1060,
        746,
        1,
        if lab.show_flow { WHITE } else { MUTED },
        "[V] WALL FLOW",
    );
    text(
        data,
        LEFT,
        775,
        1,
        MUTED,
        "1 2 3  GATES    D  ALL    F  FREQUENCY    LEFT / RIGHT  SOURCE / PROBE    H  DRY    B  REVERB    SPACE  PAUSE    R  REPLAY    PICKUP AT 0.02%",
    );
}
