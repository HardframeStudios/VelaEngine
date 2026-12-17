use super::*;
use font8x8::legacy::BASIC_LEGACY;
pub const MINT: u32 = 0x55fade;
pub const GOLD: u32 = 0xffbe65;
pub const WHITE: u32 = 0xe0eef7;
pub const MUTED: u32 = 0x89a3ba;
pub const LEFT: usize = 24;
pub const TOP: usize = 80;
pub const SCALE: usize = 4;

pub fn text(data: &mut [u32], x: usize, y: usize, s: usize, color: u32, label: &str) {
    for (i, ch) in label.bytes().enumerate() {
        for (j, &row) in BASIC_LEGACY[usize::from(ch.min(127))].iter().enumerate() {
            for bit in 0..8 {
                if row & (1 << bit) == 0 {
                    continue;
                }
                let px = x + (i * 8 + bit) * s;
                if px + s > SIZE[0] {
                    return;
                }
                for line in y + j * s..y + (j + 1) * s {
                    data[line * SIZE[0] + px..line * SIZE[0] + px + s].fill(color);
                }
            }
        }
    }
}
pub fn color(p: f32) -> u32 {
    // Fourth-root display exposes weak diffracted fronts beyond the bends.
    let t = (p.abs() * 10.).sqrt().sqrt().min(1.);
    let glow = (p.abs() * 6.).min(1.);
    let tint = if p >= 0. {
        [31., 186., 226.]
    } else {
        [235., 83., 48.]
    };
    let [r, g, b] =
        std::array::from_fn(|i| ([7., 17., 32.][i] + t * tint[i] + glow * 108.).min(255.) as u32);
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
                if !open[i] {
                    data[start..start + 2 * edge].fill(if dy % 12 < 4 {
                        0xd7863a
                    } else {
                        0x784521
                    });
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
pub fn draw(lab: &Lab, tick: usize, fps: f32, muted: bool, data: &mut [u32]) {
    data.fill(0x080f1c);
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
        &format!(
            "{ms:06.2} MS    {FREQUENCY:.0} HZ    ABS {:02}%",
            if lab.soft { 85 } else { 4 }
        ),
    );
    text(
        data,
        460,
        52,
        1,
        MUTED,
        &format!(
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
        } else if lab.dry {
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
        &format!(
            "{fps:3.0} FPS   /   {:.1} KHZ",
            lab.mixer.bus.rate as f32 * 0.001
        ),
    );
    for y in 0..H * SCALE {
        let row = (TOP + y) * SIZE[0] + LEFT;
        let fy = (y % SCALE) as f32 / SCALE as f32;
        let sy = y / SCALE;
        for (x, pixel) in data[row..row + W * SCALE].iter_mut().enumerate() {
            let sx = x / SCALE;
            let i = sy * W + sx;
            *pixel = if lab.room.walls[i].is_some() {
                if (x + y) % 10 < 2 { 0x62798d } else { 0x405267 }
            } else {
                let fx = (x % SCALE) as f32 / SCALE as f32;
                let a = field[i] + (field[i + 1] - field[i]) * fx;
                let b = field[i + W] + (field[i + W + 1] - field[i + W]) * fx;
                let c = color(a + (b - a) * fy);
                if (x % 100 == 0 || y % 100 == 0) && c < 0x303030 {
                    c + 0x081018
                } else {
                    c
                }
            };
        }
    }
    gates(data, lab.gates);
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
    let scale = 17. / lab.peak.max(maze::PICKUP);
    text(data, 48, 665, 1, MUTED, "STEREO PROBE  /  AUTO SCALE");
    text(data, 486, 665, 1, MUTED, "PICKUP AT 0.02% OF DRIVE");
    let goal_x = 48 + (710. * maze::GOAL_MS / (STEPS as f32 * lab.room.dt * 1000.)) as usize;
    if lab.challenge() {
        text(data, goal_x - 20, 665, 1, GOLD, "75 MS");
        for y in (678..756).step_by(3) {
            data[y * SIZE[0] + goal_x] = GOLD;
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
            for y in mid.min(end)..=mid.max(end) {
                data[y * SIZE[0] + 48 + x] = if amp == 0 { 0x27384b } else { tint };
            }
        }
        for y in mid - 18..mid + 19 {
            data[y * SIZE[0] + 48 + tick * 710 / STEPS] = WHITE;
        }
    }
    let solved = lab.solved();
    let pickup = lab.pickup_ms.map_or_else(
        || "NO PICKUP".to_owned(),
        |ms| format!("PICKUP  {ms:05.1} MS"),
    );
    text(
        data,
        796,
        676,
        2,
        if solved { MINT } else { WHITE },
        &pickup,
    );
    let (tint, label) = if !lab.challenge() {
        (MUTED, "FREE PLACEMENT   /   BACKSPACE TO RESET")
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
        LEFT,
        775,
        1,
        MUTED,
        "1 2 3  GATES    D  ALL    A  ABSORPTION    LEFT / RIGHT  SOURCE / PROBE    H  DRY / ROOM    SPACE  PAUSE    R  REPLAY    BACKSPACE  RESET",
    );
}
