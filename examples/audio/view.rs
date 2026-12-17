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
    let t = (p.abs() * 14.).sqrt().min(1.);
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
pub fn draw(lab: &Lab, tick: usize, fps: f32, muted: bool, data: &mut [u32]) {
    data.fill(0x080f1c);
    let offset = tick / STRIDE * W * H;
    let field = &lab.history[offset..offset + W * H];
    let ms = (tick / STRIDE * STRIDE) as f32 * lab.room.dt * 1000.;
    text(data, LEFT, 19, 3, WHITE, "SOUNDING ROOMS");
    text(
        data,
        LEFT,
        53,
        1,
        MINT,
        "ACOUSTIC LAB  /  2D PRESSURE FIELD  /  SLOW MOTION",
    );
    text(
        data,
        460,
        21,
        2,
        WHITE,
        &format!("{ms:06.2} MS    {FREQUENCY:.0} HZ    343 M/S"),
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
            let amp = (lab.recording[i][ear] * 240.).round().clamp(-17., 17.) as isize;
            let end = mid.saturating_add_signed(amp);
            for y in mid.min(end)..=mid.max(end) {
                data[y * SIZE[0] + 48 + x] = if amp == 0 { 0x27384b } else { tint };
            }
        }
        for y in mid - 18..mid + 19 {
            data[y * SIZE[0] + 48 + tick * 710 / STEPS] = WHITE;
        }
    }
    text(
        data,
        796,
        683,
        2,
        WHITE,
        if lab.door {
            "D  OPEN PORTAL"
        } else {
            "D  SEALED"
        },
    );
    text(
        data,
        796,
        711,
        2,
        MUTED,
        if lab.soft {
            "A  ABSORPTION 85%"
        } else {
            "A  ABSORPTION 12%"
        },
    );
    text(data, 796, 743, 1, 0x36b6f4, "+ COMPRESSION");
    text(data, 930, 743, 1, 0xff7951, "- RAREFACTION");
    text(
        data,
        LEFT,
        775,
        1,
        MUTED,
        "LEFT CLICK  SOURCE     RIGHT CLICK  RECEIVER     H  DRY / ROOM     SPACE  PAUSE     R  REPLAY     ESC  EXIT",
    );
}
