//! Vela UI painter for packed 0x00RRGGBB software surfaces and captures.
use super::BASIC_LEGACY;
use crate::ui::{Color, Painter, Point, Rect};

pub struct SoftwareHud<'a, const WIDTH: usize>(pub &'a mut [[u32; WIDTH]]);

impl<const WIDTH: usize> Painter for SoftwareHud<'_, WIDTH> {
    fn rect(&mut self, [x, y, w, h]: Rect, [r, g, b, a]: Color) {
        let left = x.round() as usize;
        let top = y.round() as usize;
        let right = WIDTH.min((x + w).round() as usize);
        let bottom = self.0.len().min((y + h).round() as usize);
        if left >= right || top >= bottom || a == 0 {
            return;
        }
        let rgb = u32::from_be_bytes([0, r, g, b]);
        for row in &mut self.0[top..bottom] {
            let span = &mut row[left..right];
            if a == 255 {
                span.fill(rgb);
            } else {
                for pixel in span {
                    let blend = |src: u8, dst: u8| {
                        ((u16::from(src) * u16::from(a)
                            + u16::from(dst) * u16::from(255 - a)
                            + 127)
                            / 255) as u8
                    };
                    let [_, dr, dg, db] = pixel.to_be_bytes();
                    *pixel = u32::from_be_bytes([0, blend(r, dr), blend(g, dg), blend(b, db)]);
                }
            }
        }
    }

    fn text(&mut self, origin: Point, scale: f32, color: Color, label: &str) {
        let [mut x, mut y] = origin;
        for ch in label.chars() {
            if ch == '\n' {
                x = origin[0];
                y += 11. * scale;
                continue;
            }
            let glyph = BASIC_LEGACY
                .get(ch as usize)
                .unwrap_or(&BASIC_LEGACY[b'?' as usize]);
            for (j, &row) in glyph.iter().enumerate() {
                let mut bits = row;
                while bits != 0 {
                    let start = bits.trailing_zeros();
                    let length = (bits >> start).trailing_ones();
                    bits &= !(((1u16 << length) - 1) << start) as u8;
                    self.rect(
                        [
                            x + start as f32 * scale,
                            y + j as f32 * scale,
                            length as f32 * scale,
                            scale,
                        ],
                        color,
                    );
                }
            }
            x += 8. * scale;
        }
    }
}
