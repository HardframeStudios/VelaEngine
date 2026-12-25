//! The collapsible edges of one group and the queue that orders them.

use super::SimplifyWorkspace;

/// Edges by collapse cost, cheapest first and by index among equal costs.
///
/// Each edge is queued at most once and its place is tracked, so a new cost
/// moves it instead of leaving a stale entry to be popped and skipped: a
/// collapse changes the cost of some seven edges. Four children per node
/// keep the tree shallow.
#[derive(Default)]
pub struct EdgeHeap {
    /// Cost bits above the edge index: one integer orders both, cost first.
    pub keys: Vec<u64>,
    /// The place of each edge in `keys`, or [`Self::NONE`].
    pub at: Vec<u32>,
}

impl EdgeHeap {
    pub const NONE: u32 = u32::MAX;
    /// Children of a node.
    pub const ARITY: usize = 4;

    /// Empty the queue and make room for `edges` edges.
    pub fn reset(&mut self, edges: usize) {
        self.keys.clear();
        self.keys.reserve(edges);
        self.at.clear();
        self.at.resize(edges, Self::NONE);
    }

    #[inline]
    pub fn key(edge: u32, cost_bits: u32) -> u64 {
        u64::from(cost_bits) << 32 | u64::from(edge)
    }

    /// Put `key` at `hole` or above it, moving larger parents down.
    #[inline]
    pub fn sift_up(&mut self, mut hole: usize, key: u64) {
        while hole > 0 {
            let parent = (hole - 1) / Self::ARITY;
            let above = self.keys[parent];
            if above <= key {
                break;
            }
            self.keys[hole] = above;
            self.at[above as u32 as usize] = hole as u32;
            hole = parent;
        }
        self.keys[hole] = key;
        self.at[key as u32 as usize] = hole as u32;
    }

    /// Put `key` at `hole` or below it, moving the smallest children up.
    #[inline]
    pub fn sift_down(&mut self, mut hole: usize, key: u64) {
        loop {
            let first = hole * Self::ARITY + 1;
            let Some(children) = self.keys.get(first..) else {
                break;
            };
            let Some((offset, &least)) = children
                .iter()
                .take(Self::ARITY)
                .enumerate()
                .min_by_key(|&(_, &child)| child)
            else {
                break;
            };
            if least >= key {
                break;
            }
            self.keys[hole] = least;
            self.at[least as u32 as usize] = hole as u32;
            hole = first + offset;
        }
        self.keys[hole] = key;
        self.at[key as u32 as usize] = hole as u32;
    }

    /// Queue `edge` at `cost_bits`, or move it there when it is queued.
    #[inline]
    pub fn set(&mut self, edge: u32, cost_bits: u32) {
        let key = Self::key(edge, cost_bits);
        let hole = self.at[edge as usize];
        if hole == Self::NONE {
            self.keys.push(key);
            self.sift_up(self.keys.len() - 1, key);
        } else if key < self.keys[hole as usize] {
            self.sift_up(hole as usize, key);
        } else {
            self.sift_down(hole as usize, key);
        }
    }

    /// Take `edge` out of the queue, if it is in it.
    #[inline]
    pub fn remove(&mut self, edge: u32) {
        let hole = self.at[edge as usize] as usize;
        if hole == Self::NONE as usize {
            return;
        }
        self.at[edge as usize] = Self::NONE;
        let (Some(last), Some(&gone)) = (self.keys.pop(), self.keys.get(hole)) else {
            // It was the last key.
            return;
        };
        if last < gone {
            self.sift_up(hole, last);
        } else {
            self.sift_down(hole, last);
        }
    }

    /// Cost bits of the cheapest edge.
    #[inline]
    pub fn first_cost(&self) -> Option<u32> {
        self.keys.first().map(|key| (key >> 32) as u32)
    }

    /// Take the cheapest edge out: its index and its cost bits.
    #[inline]
    pub fn pop(&mut self) -> Option<(u32, u32)> {
        let last = self.keys.pop()?;
        let top = match self.keys.first() {
            Some(&top) => {
                self.sift_down(0, last);
                top
            }
            None => last,
        };
        self.at[top as u32 as usize] = Self::NONE;
        Some((top as u32, (top >> 32) as u32))
    }
}

/// List the edges of the faces of `ws` once each in `ws.edges`, both ends as
/// the head wedge of their position so that seam wedges collapse together.
/// An edge between two locked vertices is left out. The others run from the
/// vertex to remove to the one to keep: off a free vertex onto a locked one,
/// and never off the open border into the interior.
///
/// The order is that of the lower then of the higher vertex, as a sort of the
/// pairs would leave them: they are bucketed by the lower one, then each short
/// bucket is ordered and the second copy of an edge between two faces dropped.
pub fn collect_edges(ws: &mut SimplifyWorkspace) {
    ws.edges.clear();
    ws.edge_start.clear();
    ws.edge_start.resize(ws.local_pos.len() + 1, 0);
    for &t in &ws.tris {
        for e in 0..3 {
            let ha = ws.canon_head[ws.local_canon[t[e] as usize] as usize];
            let hb = ws.canon_head[ws.local_canon[t[(e + 1) % 3] as usize] as usize];
            ws.edges.push((ha.min(hb), ha.max(hb)));
            ws.edge_start[ha.min(hb) as usize + 1] += 1;
        }
    }
    let mut end = 0u32;
    for slot in &mut ws.edge_start[1..] {
        end += *slot;
        *slot = end - *slot;
    }
    // `edge_start[lo + 1]` is now the start of `lo` and becomes its end below.
    ws.edge_hi.clear();
    ws.edge_hi.resize(ws.edges.len(), 0);
    for &(lo, hi) in &ws.edges {
        let slot = &mut ws.edge_start[lo as usize + 1];
        ws.edge_hi[*slot as usize] = hi;
        *slot += 1;
    }
    ws.edges.clear();
    for (lo, range) in (0u32..).zip(ws.edge_start.windows(2)) {
        let run = &mut ws.edge_hi[range[0] as usize..range[1] as usize];
        run.sort_unstable();
        let lou = lo as usize;
        let mut prev = u32::MAX;
        for &hi in run.iter() {
            if hi == prev {
                continue;
            }
            prev = hi;
            let hiu = hi as usize;
            if ws.local_locked[lou] && ws.local_locked[hiu] {
                continue;
            }
            let flip = ws.local_locked[lou] || (ws.local_open[lou] && !ws.local_open[hiu]);
            ws.edges.push(if flip { (hi, lo) } else { (lo, hi) });
        }
    }
}
