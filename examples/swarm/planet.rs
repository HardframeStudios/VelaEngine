//! Dual of a subdivided octahedron: closed polar caps and no longitude seam.
//! A single reverse shortest-path search serves every beetle with the same goal.
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};
use vela::glam::{Vec2, Vec3A};

pub const HIVES: usize = 0;
pub const POLLEN: usize = 1;
pub const SAP: usize = 2;
pub const LURE: usize = 3;

pub struct Cell {
    pub p: Vec3A,
    pub east: Vec3A,
    pub north: Vec3A,
    pub adjacent: Vec<usize>,
    pub cost: u32,
}
impl Cell {
    pub fn plane(&self, p: Vec3A) -> Vec2 {
        Vec2::new(self.east.dot(p), self.north.dot(p))
    }
}

pub struct Planet {
    pub cells: Vec<Cell>,
    pub sites: [Vec<usize>; 4],
    pub flow: [Vec<usize>; 4],
    pub distance: Vec<u32>,
    pub heap: BinaryHeap<Reverse<(u32, usize)>>,
}
impl Default for Planet {
    fn default() -> Self {
        // Split shared edges only once. Level five has 8192 triangles and 4098 vertices.
        let mut points = Vec::with_capacity(4098);
        points.extend([
            Vec3A::X,
            Vec3A::Z,
            Vec3A::NEG_X,
            Vec3A::NEG_Z,
            Vec3A::Y,
            Vec3A::NEG_Y,
        ]);
        let mut faces = Vec::with_capacity(8);
        for i in 0..4 {
            faces.extend([[i, (i + 1) % 4, 4], [(i + 1) % 4, i, 5]]);
        }
        for _ in 0..5 {
            let mut edges = HashMap::with_capacity(faces.len() * 3 / 2);
            let mut split = Vec::with_capacity(faces.len() * 4);
            for [a, b, c] in faces {
                let mut midpoint = |i: usize, j: usize| {
                    *edges.entry((i.min(j), i.max(j))).or_insert_with(|| {
                        let index = points.len();
                        points.push((points[i] + points[j]).normalize());
                        index
                    })
                };
                let (x, y, z) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
                split.extend([[a, x, z], [b, y, x], [c, z, y], [x, y, z]]);
            }
            faces = split;
        }
        let mut cells: Vec<_> = points
            .into_iter()
            .map(|p| {
                let east = p.any_orthonormal_vector();
                // The same folded strata light up in the surface shader. Passes
                // are cheap; crossing the bright mineral ridges is expensive.
                let ridge = (9. * p.y + (8. * p.z).sin() * 2. + (12. * p.x).sin()).cos();
                Cell {
                    p,
                    east,
                    north: p.cross(east),
                    adjacent: Vec::with_capacity(6),
                    cost: 10 + (ridge.max(0.).powi(4) * 65.) as u32,
                }
            })
            .collect();
        for [a, b, c] in faces {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                cells[i].adjacent.push(j);
            }
        }
        let n = cells.len();
        let mut planet = Self {
            cells,
            sites: std::array::from_fn(|_| Vec::with_capacity(10)),
            flow: std::array::from_fn(|_| vec![0; n]),
            distance: vec![0; n],
            heap: BinaryHeap::with_capacity(n),
        };
        // Interleave three resource networks over the entire sphere.
        for i in 0..30 {
            let y = 1. - (i as f32 + 0.5) / 15.;
            let r = (1. - y * y).sqrt();
            let (s, c) = (i as f32 * 2.399_963_1).sin_cos();
            let site = planet.closest(Vec3A::new(c * r, y, s * r), 0);
            planet.sites[i % 3].push(site);
        }
        for k in 0..3 {
            planet.route(k, &[]);
        }
        planet
    }
}
impl Planet {
    /// Walk from last tick's cell. Comparing dot products on the unit sphere
    /// avoids inverse trig, including when crossing a pole.
    pub fn closest(&self, p: Vec3A, mut i: usize) -> usize {
        loop {
            let mut next = i;
            let mut dot = p.dot(self.cells[i].p);
            for &j in &self.cells[i].adjacent {
                let d = p.dot(self.cells[j].p);
                if d > dot {
                    dot = d;
                    next = j;
                }
            }
            if next == i {
                return i;
            }
            i = next;
        }
    }
    pub fn route(&mut self, kind: usize, traffic: &[u32]) {
        self.distance.fill(u32::MAX);
        let field = &mut self.flow[kind];
        for &i in &self.sites[kind] {
            self.distance[i] = 0;
            field[i] = i;
            self.heap.push(Reverse((0, i)));
        }
        while let Some(Reverse((d, i))) = self.heap.pop() {
            if d != self.distance[i] {
                continue;
            }
            let cell = &self.cells[i];
            let cost = d + cell.cost + traffic.get(i).copied().unwrap_or_default().min(48);
            for &j in &cell.adjacent {
                if cost < self.distance[j] {
                    self.distance[j] = cost;
                    field[j] = i;
                    self.heap.push(Reverse((cost, j)));
                }
            }
        }
    }
}
