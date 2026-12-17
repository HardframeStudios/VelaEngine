//! Illustrative thin-panel presets, not measured ratings for building assemblies.
use super::*;
use vela::audio::room::panel_energy;

#[derive(Clone, Copy, PartialEq)]
pub struct Material {
    pub name: &'static str,
    pub color: u32,
    pub mass: f32,
    pub absorption: u8,
}

pub const PRESETS: [Material; 6] = [
    Material {
        name: "CONCRETE",
        color: 0x8da4be,
        mass: 240.,
        absorption: 4,
    },
    Material {
        name: "BRICK",
        color: 0xeb8668,
        mass: 90.,
        absorption: 7,
    },
    Material {
        name: "GLASS",
        color: 0x60ddf8,
        mass: 10.,
        absorption: 3,
    },
    Material {
        name: "PLYWOOD",
        color: 0xeec477,
        mass: 3.,
        absorption: 12,
    },
    Material {
        name: "CURTAIN",
        color: 0xd999fd,
        mass: 0.45,
        absorption: 38,
    },
    Material {
        name: "FELT",
        color: 0x6bd8a1,
        mass: 0.9,
        absorption: 85,
    },
];

#[derive(Clone, Copy)]
pub struct Walls {
    pub palette: [Material; PRESETS.len()],
    pub panels: [[usize; 25]; 13],
    pub brush: usize,
    pub transmit: bool,
    pub absorb: bool,
    pub hz: u16,
}
impl Default for Walls {
    fn default() -> Self {
        let mut walls = Self {
            palette: PRESETS,
            panels: [[0; 25]; 13],
            brush: 4,
            transmit: true,
            absorb: true,
            hz: 390,
        };
        walls.paint_all(None);
        walls
    }
}
impl Walls {
    pub fn classic() -> Self {
        Self {
            panels: [[0; 25]; 13],
            transmit: false,
            brush: 0,
            ..Self::default()
        }
    }
    pub fn is_classic(&self) -> bool {
        !self.transmit
            && self.absorb
            && self.hz == 390
            && self.palette[0] == PRESETS[0]
            && self.panels.iter().flatten().all(|&m| m == 0)
    }
    // Outer shell and square junction posts have no opposing air face.
    pub fn editable([x, y]: [usize; 2]) -> bool {
        (1..24).contains(&x) && (1..12).contains(&y) && (x + y) % 2 == 1 && maze::PLAN[y][x] != b' '
    }
    pub fn paint_all(&mut self, uniform: Option<usize>) {
        for (y, row) in self.panels.iter_mut().enumerate() {
            for (x, panel) in row.iter_mut().enumerate() {
                if Self::editable([x, y]) {
                    *panel = uniform.unwrap_or_else(|| {
                        if maze::PLAN[y][x].is_ascii_digit() {
                            3
                        } else {
                            (x / 4 + 2 * (y / 4)) % PRESETS.len()
                        }
                    });
                }
            }
        }
    }
    pub fn alpha(&self, id: usize) -> f32 {
        if self.absorb {
            f32::from(self.palette[id].absorption) * 0.01
        } else {
            0.
        }
    }
    pub fn energy(&self, id: usize) -> [f32; 3] {
        panel_energy(
            self.alpha(id),
            self.transmit.then_some(self.palette[id].mass),
            f32::from(self.hz),
            343.,
        )
    }
}
