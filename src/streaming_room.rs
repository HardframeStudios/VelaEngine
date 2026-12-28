//! Evictions planned on a copy of the free lists: a page leaves only when what replaces it is
//! known to fit, in one piece, into every buffer.

use super::{ResidentGroupAlloc, VirtualStreamer};
use crate::gpu::{GeometryPool, RangeFreeList, wgpu as w};

/// Space of one growing buffer: its holes, its cursor and the most elements it can hold.
#[derive(Clone, Debug, Default)]
pub struct SlabRoom {
    pub holes: RangeFreeList,
    pub len: u64,
    pub limit: u64,
}

impl SlabRoom {
    /// Where `count` elements in one piece would go.
    pub fn find(&self, count: u64) -> Option<u64> {
        if count == 0 || self.len + count <= self.limit {
            return Some(self.len);
        }
        self.holes
            .ranges
            .iter()
            .find_map(|&[start, len]| (len >= count).then_some(start))
    }

    pub fn copy_from(&mut self, holes: &RangeFreeList, len: u64, limit: u64) {
        self.holes.ranges.clone_from(&holes.ranges);
        (self.len, self.limit) = (len, limit);
    }

    pub fn free(&mut self, start: u64, len: u64) {
        self.holes.free(start, len);
        self.holes.trim_tail(&mut self.len);
    }
}

/// What a page or the first cut of a hierarchy needs, and what it may displace.
#[derive(Clone, Copy, Debug, Default)]
pub struct PageRequest<'a> {
    /// Clusters, vertex words and triangles.
    pub need: [u64; 3],
    /// Bytes to free for the budget.
    pub missing: u64,
    pub asset: usize,
    /// Pages of `asset` that have to stay.
    pub parents: &'a [u32],
    /// Only leaves of a lower [`VirtualStreamer::retention_score`] may leave.
    pub score: u64,
}

impl ResidentGroupAlloc {
    /// Offset and length in the buffers of clusters, vertex words and triangles.
    pub fn ranges(&self) -> [[u64; 2]; 3] {
        [
            [self.cluster_offset, self.cluster_count],
            [self.vert_offset, self.vert_count],
            [self.tri_offset, self.tri_count],
        ]
        .map(|r| r.map(u64::from))
    }
}

impl VirtualStreamer {
    /// Whether a page may leave now. One that came in this frame has yet to be drawn.
    pub fn is_evictable(&self, page: &ResidentGroupAlloc) -> bool {
        page.resident
            && page.active_child_refs == 0
            && (page.priority != 0 || page.last_used_frame != self.frame_counter)
    }

    /// Fill `victims` with the least wanted leaves of [`Self::rank_leaves`] whose space, with the
    /// holes in `room`, takes the request. If there is no such set, no page should leave.
    pub fn plan_room(&mut self, request: PageRequest<'_>, room: &mut [SlabRoom; 3]) -> bool {
        let PageRequest { need, missing, .. } = request;
        self.victims.clear();
        let mut fits: [bool; 3] = std::array::from_fn(|k| room[k].find(need[k]).is_some());
        let mut freed = 0;
        for &(score, ai, gid) in self.evict_scratch.iter().rev() {
            if freed >= missing && fits == [true; 3] {
                break;
            }
            if score >= request.score {
                return self.give_up();
            }
            // A leaf of the snapshot may have gained children or gone since.
            let page = &self.assets[ai].groups[gid];
            if !self.is_evictable(page)
                || ai == request.asset && request.parents.contains(&(gid as u32))
            {
                continue;
            }
            freed += page.payload_bytes;
            for (k, [start, len]) in page.ranges().into_iter().enumerate() {
                if !fits[k] {
                    room[k].free(start, len);
                    fits[k] = room[k].find(need[k]).is_some();
                }
            }
            self.victims.push((ai, gid));
        }
        if freed < missing || fits != [true; 3] {
            return self.give_up();
        }
        // Spare the leaves that neither the chosen place nor the budget needs.
        let places: [u64; 3] = std::array::from_fn(|k| room[k].find(need[k]).unwrap_or_default());
        let in_place = |page: &ResidentGroupAlloc| {
            page.ranges()
                .into_iter()
                .zip(places.into_iter().zip(need))
                .any(|([start, len], (place, n))| start < place + n && place < start + len)
        };
        let assets = &self.assets;
        let mut missing = missing.saturating_sub(
            self.victims
                .iter()
                .map(|&(ai, gid)| &assets[ai].groups[gid])
                .filter(|page| in_place(page))
                .map(|page| page.payload_bytes)
                .sum(),
        );
        self.victims.retain(|&(ai, gid)| {
            let page = &assets[ai].groups[gid];
            if in_place(page) {
                return true;
            }
            let owed = missing > 0;
            missing = missing.saturating_sub(page.payload_bytes);
            owed
        });
        true
    }

    pub fn give_up(&mut self) -> bool {
        self.victims.clear();
        false
    }
}

impl GeometryPool {
    /// Evict what is in the way of the first cut of a hierarchy, which outranks any detail. Where
    /// all leaves are not enough their parents follow, level by level. Returns how many pages
    /// left: none if the cut would not fit without them either.
    pub fn make_first_room(&mut self, queue: &w::Queue, limits: [u64; 3], need: [u64; 3]) -> u32 {
        if !self.pages_hold(limits, need) {
            return 0;
        }
        let request = PageRequest {
            need,
            asset: usize::MAX,
            score: u64::MAX,
            ..Default::default()
        };
        self.streamer.rank_leaves();
        if let Some(count) = self.make_room(queue, limits, request) {
            return count;
        }
        if !self.fits_without_pages(limits, need) {
            return 0;
        }
        let mut evicted = 0;
        loop {
            let leaves = std::mem::take(&mut self.streamer.evict_scratch);
            for &(_, ai, gid) in &leaves {
                self.evict_leaf(queue, ai, gid);
            }
            let count = leaves.len() as u32;
            self.streamer.evict_scratch = leaves;
            evicted += count;
            self.streamer.rank_leaves();
            if let Some(count) = self.make_room(queue, limits, request) {
                return evicted + count;
            }
            if count == 0 {
                return evicted;
            }
        }
    }

    /// The pages that may leave sooner or later.
    pub fn loose_pages(&self) -> impl Iterator<Item = &ResidentGroupAlloc> {
        self.streamer
            .assets
            .iter()
            .flat_map(|asset| asset.groups.iter().skip(asset.dag.pinned_group_count()))
            .filter(|page| page.resident)
    }

    /// Whether the streamed pages and all holes together have the size of `need`. It costs far
    /// less than a ranking, for a hierarchy without room asks again whenever a page left.
    pub fn pages_hold(&self, limits: [u64; 3], need: [u64; 3]) -> bool {
        let pages = self.loose_pages().fold([0; 3], |[c, v, t], page| {
            [
                c + u64::from(page.cluster_count),
                v + u64::from(page.vert_count),
                t + u64::from(page.tri_count),
            ]
        });
        let slabs = self.payload_slabs().into_iter().zip(limits);
        slabs
            .zip(pages.into_iter().zip(need))
            .all(|(((free, len), limit), (pages, need))| {
                let holes = free.ranges.iter().map(|r| r[1]).sum::<u64>();
                len + need <= limit + holes + pages
            })
    }

    /// Whether `need` fits in one piece once all streamed pages are gone. `false` while one of
    /// them has only just come and keeps its parents.
    pub fn fits_without_pages(&mut self, limits: [u64; 3], need: [u64; 3]) -> bool {
        let fresh = |page: &ResidentGroupAlloc| {
            page.active_child_refs == 0 && !self.streamer.is_evictable(page)
        };
        if self.loose_pages().any(fresh) {
            return false;
        }
        let mut room = std::mem::take(&mut self.streamer.room_scratch);
        for ((room, (free, len)), limit) in room.iter_mut().zip(self.payload_slabs()).zip(limits) {
            room.copy_from(free, len, limit);
        }
        for page in self.loose_pages() {
            for (room, [start, len]) in room.iter_mut().zip(page.ranges()) {
                room.free(start, len);
            }
        }
        let fits = room
            .iter()
            .zip(need)
            .all(|(room, need)| room.find(need).is_some());
        self.streamer.room_scratch = room;
        fits
    }
}
