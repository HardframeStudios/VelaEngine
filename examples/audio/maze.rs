//! Each chamber spans 24 solver cells. Even rows and columns in the plan
//! describe the four-cell-thick seams between chambers, not extra floor area.
use super::*;

pub const PLAN: [&[u8; 25]; 13] = [
    b"#########################",
    b"#       #       #       #",
    b"# ##### # ###   # ### ###",
    b"#   #   #   #   # 3     #",
    b"### #########   # # #####",
    b"#   #     #       #     #",
    b"# # #   ### # # ### ### #",
    b"# # 1     2 # # # # #   #",
    b"### # ### # ##### # ### #",
    b"#   #   # #   #   # #   #",
    b"# # # ### # # #   # ### #",
    b"# #     #   #     # #   #",
    b"#########################",
];
pub const PITCH: usize = 24;
pub const HALF_WALL: usize = 2;
pub const SOURCE: [usize; 2] = [12, 12];
pub const PROBE: [usize; 2] = [W - 12, H - 12];
pub const GOAL_MS: f32 = 75.;
// Absolute pressure relative to the unit drive, before monitor gain or HRTF.
pub const PICKUP: f32 = 0.0002;

pub fn grid(p: [usize; 2]) -> [usize; 2] {
    p.map(|i| (i + HALF_WALL) / PITCH + (i + PITCH - HALF_WALL) / PITCH)
}

pub fn tile(p: [usize; 2]) -> u8 {
    let [x, y] = grid(p);
    PLAN[y][x]
}

impl Lab {
    pub fn layout(&mut self) {
        let walls = &self.walls;
        for (i, wall) in self.room.walls.iter_mut().enumerate() {
            let [x, y] = grid([i % W, i / W]);
            let solid = match PLAN[y][x] {
                b'#' => true,
                g @ b'1'..=b'3' => !self.gates[usize::from(g - b'1')],
                _ => false,
            };
            *wall = solid.then(|| walls.alpha(walls.panels[y][x]));
        }
        if walls.transmit {
            self.room.prepare_panels(2 * HALF_WALL, |i| {
                let [x, y] = grid([i % W, i / W]);
                Walls::editable([x, y]).then(|| walls.palette[walls.panels[y][x]].mass)
            });
        } else {
            self.room.prepare();
        }
    }
    // Keep the source and the whole stereo probe clear of movable gate panels.
    pub fn place(&mut self, p: [usize; 2], receiver: bool) -> bool {
        let [x, y] = p;
        if x >= W || y >= H {
            return false;
        }
        let span = if receiver { 2 } else { 0 };
        if x < span || x + span >= W || (x - span..=x + span).any(|i| tile([i, y]) != b' ') {
            return false;
        }
        if receiver {
            self.probe = p;
        } else {
            self.source = p;
        }
        true
    }
    pub fn challenge(&self) -> bool {
        self.source == SOURCE && self.probe == PROBE && self.walls.is_classic()
    }
    pub fn solved(&self) -> bool {
        self.challenge()
            && self.gates.iter().filter(|&&g| g).count() <= 2
            && self.pickup_ms.is_some_and(|ms| ms < GOAL_MS)
    }
}
