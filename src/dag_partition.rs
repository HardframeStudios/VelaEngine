//! Flat-CSR shared-border cluster graph partitioning and cross-group boundary locking.
//!
//! Eliminates `Vec<Vec<_>>` allocation churn (`B-10`) and L3..L10 DAG reduction stalls (`B-5`)
//! by building a preallocated flat CSR shared-boundary graph, seeding boundary-first, absorbing
//! singletons into highest-affinity neighbor groups, and running boundary-refinement moves to
//! maximize internal shared vertices (minimizing locked group borders).

use crate::{
    dag::{DAG_GROUP_SIZE, MeshletRaw, morton3d_10bit, radix_sort_morton},
    geometry::Bounds,
};
use glam::Vec3;

/// The canonical vertices of every cluster, each once and in order of first
/// use, as one flat stream. A cluster names a vertex about five times across its
/// triangles; the level-wide passes that only ask which clusters meet at a
/// vertex read this instead of every triangle corner.
pub struct ClusterCanon {
    /// `clusters + 1` offsets into `verts`.
    pub off: Vec<u32>,
    pub verts: Vec<u32>,
}

impl ClusterCanon {
    /// Clusters per unit of parallel work.
    pub const CHUNK: usize = 256;

    /// Deduplicate each cluster's corners in a table that stays in the
    /// first-level cache, in parallel over fixed chunks so the stream does not
    /// depend on the worker count.
    pub fn build(clusters: &[MeshletRaw], pos_remap: &[u32]) -> Self {
        let chunks: Vec<&[MeshletRaw]> = clusters.chunks(Self::CHUNK).collect();
        let workers = crate::workers::cpu_count();
        let parts = crate::workers::parallel_map(chunks.len(), workers, |at| {
            let chunk = chunks[at];
            let corner_count: usize = chunk.iter().map(|c| c.tris.len() * 3).sum();
            let mut seen: Vec<u32> = Vec::new();
            let mut counts = Vec::with_capacity(chunk.len());
            let mut verts = Vec::with_capacity(corner_count / 3);
            for c in chunk {
                let cap = (c.tris.len() * 6).next_power_of_two().max(64);
                seen.clear();
                seen.resize(cap, u32::MAX);
                let first = verts.len();
                for &corner in c.tris.iter().flatten() {
                    let cv = pos_remap[corner as usize];
                    let mut slot = (cv.wrapping_mul(0x9E37_79B9) >> 16) as usize & (cap - 1);
                    while seen[slot] != u32::MAX && seen[slot] != cv {
                        slot = (slot + 1) & (cap - 1);
                    }
                    if seen[slot] == u32::MAX {
                        seen[slot] = cv;
                        verts.push(cv);
                    }
                }
                counts.push((verts.len() - first) as u32);
            }
            (counts, verts)
        });

        let total: usize = parts.iter().map(|(_, verts)| verts.len()).sum();
        let mut off = Vec::with_capacity(clusters.len() + 1);
        let mut verts = Vec::with_capacity(total);
        off.push(0);
        let mut end = 0u32;
        for (counts, part) in &parts {
            off.extend(counts.iter().map(|&count| {
                end += count;
                end
            }));
            verts.extend_from_slice(part);
        }
        Self { off, verts }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.off.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clusters at every canonical vertex below `canon_count`.
    pub fn degrees(&self, canon_count: usize) -> Vec<u32> {
        let mut degrees = vec![0u32; canon_count];
        for &cv in &self.verts {
            degrees[cv as usize] = degrees[cv as usize].saturating_add(1);
        }
        degrees
    }

    /// The canonical vertices of one cluster.
    #[inline]
    pub fn of(&self, cluster: usize) -> &[u32] {
        &self.verts[self.off[cluster] as usize..self.off[cluster + 1] as usize]
    }

    /// Every cluster's vertices in cluster order.
    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.off
            .windows(2)
            .map(|range| &self.verts[range[0] as usize..range[1] as usize])
    }
}

/// Flat CSR cluster adjacency graph weighted by shared canonical boundary vertices.
pub struct ClusterGraphCsr {
    pub off: Vec<u32>,
    pub nbr: Vec<u32>,
    pub weight: Vec<u16>,
}

/// Build flat CSR cluster adjacency graph with zero per-cluster heap allocations.
/// `deg` is [`ClusterCanon::degrees`]; vertices of more than 16 clusters join none.
pub fn build_cluster_graph_csr(canon: &ClusterCanon, deg: &[u32]) -> ClusterGraphCsr {
    let canon_count = deg.len();
    let nc = canon.len();
    let mut csr_off = vec![0u32; canon_count + 1];
    for v in 0..canon_count {
        let d = if (2..=16).contains(&deg[v]) {
            deg[v]
        } else {
            0
        };
        csr_off[v + 1] = csr_off[v] + d;
    }
    let total_v_adj = csr_off[canon_count] as usize;
    let mut csr_cur = csr_off[..canon_count].to_vec();
    let mut csr_adj = vec![0u32; total_v_adj];
    for (ci, verts) in (0u32..).zip(canon.iter()) {
        for &cv in verts {
            let cv = cv as usize;
            if (2..=16).contains(&deg[cv]) {
                let p = csr_cur[cv] as usize;
                csr_cur[cv] = (p + 1) as u32;
                csr_adj[p] = ci;
            }
        }
    }

    // One row per cluster, in cluster order: count the vertices it shares
    // with every cluster that meets it, then emit those by ascending index.
    // The counters of a row are cleared as it is emitted.
    let raw_pairs: usize = csr_off
        .windows(2)
        .map(|range| {
            let d = (range[1] - range[0]) as usize;
            d * d.saturating_sub(1)
        })
        .sum();
    let mut off = Vec::with_capacity(nc + 1);
    let mut nbr = Vec::with_capacity(raw_pairs.min(nc * 16).max(nc));
    let mut weight = Vec::with_capacity(nbr.capacity());
    let mut shared = vec![0u32; nc];
    let mut row: Vec<u32> = Vec::with_capacity(64);
    off.push(0);
    for (ca, verts) in (0u32..).zip(canon.iter()) {
        row.clear();
        for &cv in verts {
            let cv = cv as usize;
            for &cb in &csr_adj[csr_off[cv] as usize..csr_off[cv + 1] as usize] {
                if cb != ca {
                    let count = &mut shared[cb as usize];
                    if *count == 0 {
                        row.push(cb);
                    }
                    *count += 1;
                }
            }
        }
        row.sort_unstable();
        for &cb in &row {
            let count = std::mem::take(&mut shared[cb as usize]);
            nbr.push(cb);
            weight.push(count.min(u32::from(u16::MAX)) as u16);
        }
        off.push(nbr.len() as u32);
    }
    ClusterGraphCsr { off, nbr, weight }
}

impl ClusterGraphCsr {
    /// Total weight of edges from a cluster to one group.
    pub fn affinity(&self, cluster: usize, group: u32, assignment: &[u32]) -> i32 {
        let mut weight = 0;
        for i in self.off[cluster] as usize..self.off[cluster + 1] as usize {
            let nb = self.nbr[i] as usize;
            if assignment[nb] == group {
                weight += i32::from(self.weight[i]);
            }
        }
        weight
    }

    /// Ordinary moves cannot improve two full groups. Exchange a boundary
    /// pair when doing so internalizes strictly more shared vertices. Cache
    /// internal weights for the current sweep and update only touched edges.
    pub fn refine_exchanges(&self, groups: &mut [Vec<usize>], assignment: &mut [u32]) {
        let mut internal: Vec<_> = assignment
            .iter()
            .enumerate()
            .map(|(i, &g)| self.affinity(i, g, assignment))
            .collect();
        for a in 0..assignment.len() {
            let src = assignment[a];
            let mut best = None;
            let mut gain = 0;
            let mut seen = [u32::MAX; 16];
            let mut len = 0;
            for i in self.off[a] as usize..self.off[a + 1] as usize {
                let dst = assignment[self.nbr[i] as usize];
                if dst == src || seen[..len].contains(&dst) {
                    continue;
                }
                if len == seen.len() {
                    break;
                }
                seen[len] = dst;
                len += 1;
                let to_dst = self.affinity(a, dst, assignment) - internal[a];
                for (pos, &b) in groups[dst as usize].iter().enumerate() {
                    // Each external a-b edge is included in both affinities,
                    // but would still be external after the exchange.
                    let mut delta = to_dst - internal[b];
                    for j in self.off[b] as usize..self.off[b + 1] as usize {
                        let nb = self.nbr[j] as usize;
                        if nb == a {
                            delta -= i32::from(self.weight[j]);
                        } else if assignment[nb] == src {
                            delta += i32::from(self.weight[j]);
                        }
                    }
                    if delta > gain {
                        gain = delta;
                        best = Some((dst, b, pos));
                    }
                }
            }
            let Some((dst, b, dst_pos)) = best else {
                continue;
            };
            let Some(src_pos) = groups[src as usize].iter().position(|&i| i == a) else {
                continue;
            };
            groups[src as usize][src_pos] = b;
            groups[dst as usize][dst_pos] = a;
            assignment.swap(a, b);
            for (moved, old, new) in [(a, src, dst), (b, dst, src)] {
                for i in self.off[moved] as usize..self.off[moved + 1] as usize {
                    let nb = self.nbr[i] as usize;
                    if assignment[nb] == old {
                        internal[nb] -= i32::from(self.weight[i]);
                    } else if assignment[nb] == new {
                        internal[nb] += i32::from(self.weight[i]);
                    }
                }
            }
            internal[a] = self.affinity(a, dst, assignment);
            internal[b] = self.affinity(b, src, assignment);
        }
    }
}

/// Group active level clusters into shared-border-minimizing groups of size `target_g` (`<= DAG_GROUP_SIZE`).
pub fn group_level_clusters(
    clusters: &[MeshletRaw],
    canon: &ClusterCanon,
    degrees: &[u32],
    bounds: Bounds,
    target_g: usize,
) -> Vec<Vec<usize>> {
    let nc = clusters.len();
    if nc == 0 {
        return Vec::new();
    }
    let max_g = target_g.clamp(2, DAG_GROUP_SIZE);
    let target_g = max_g;
    if nc <= max_g {
        return vec![(0..nc).collect()];
    }

    let min_b = bounds.center - bounds.half_size;
    let inv_ext = Vec3::ONE / (bounds.half_size * 2.0).max(Vec3::splat(1e-12));
    let mut order: Vec<(u32, u32)> = Vec::with_capacity(nc);
    for (i, c) in clusters.iter().enumerate() {
        order.push((morton3d_10bit(c.center, min_b, inv_ext), i as u32));
    }
    radix_sort_morton(&mut order);

    let mut morton_rank = vec![0u32; nc];
    for (rank, &(_, ci)) in order.iter().enumerate() {
        morton_rank[ci as usize] = rank as u32;
    }

    let graph = build_cluster_graph_csr(canon, degrees);
    let total_weights: Vec<i64> = graph
        .off
        .windows(2)
        .map(|range| {
            graph.weight[range[0] as usize..range[1] as usize]
                .iter()
                .map(|&w| i64::from(w))
                .sum()
        })
        .collect();

    // Seed boundary / lowest-degree clusters first (in Morton tie-break order) to avoid stranding singletons.
    let mut seed_order: Vec<(u32, u32, u32)> = Vec::with_capacity(nc);
    for &(m_key, ci) in &order {
        let ciu = ci as usize;
        let deg = graph.off[ciu + 1] - graph.off[ciu];
        // Sort connected peripheral clusters (deg > 0) from smallest degree up; isolated (deg == 0) last.
        let bucket = if deg == 0 { u32::MAX } else { deg };
        seed_order.push((bucket, m_key, ci));
    }
    seed_order.sort_unstable();

    let mut cluster_group = vec![u32::MAX; nc];
    let mut cand_stamp = vec![0u32; nc];
    let mut cand_shared = vec![0u32; nc];
    let mut cand_list = Vec::with_capacity(64);
    let mut stamp = 0u32;
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(nc.div_ceil(target_g) + 4);
    let mut singles: Vec<usize> = Vec::with_capacity(nc / 8 + 8);

    for &(_, _, seed_u) in &seed_order {
        let seed = seed_u as usize;
        if cluster_group[seed] != u32::MAX {
            continue;
        }
        let mut g = Vec::with_capacity(max_g);
        g.push(seed);
        let gid = groups.len() as u32;
        cluster_group[seed] = gid;

        while g.len() < target_g {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                cand_stamp.fill(0);
                stamp = 1;
            }
            let cur_s = stamp;
            cand_list.clear();
            for &ci in &g {
                let s = graph.off[ci] as usize;
                let e = graph.off[ci + 1] as usize;
                for idx in s..e {
                    let nb = graph.nbr[idx] as usize;
                    if cluster_group[nb] != u32::MAX {
                        continue;
                    }
                    let w = u32::from(graph.weight[idx]);
                    if cand_stamp[nb] != cur_s {
                        cand_stamp[nb] = cur_s;
                        cand_shared[nb] = w;
                        cand_list.push(nb);
                    } else {
                        cand_shared[nb] = cand_shared[nb].saturating_add(w);
                    }
                }
            }
            if cand_list.is_empty() {
                break;
            }
            // Scale-invariant score: maximize shared boundary vertices, prefer clusters that close
            // a high fraction of their own total border (prevents jagged strips), Morton tie-break.
            let mut best = usize::MAX;
            let mut best_score = i64::MIN;
            let seed_rank = morton_rank[seed] as i64;
            for &nb in &cand_list {
                let shared = i64::from(cand_shared[nb]);
                let ext_w = (total_weights[nb] - shared).max(0);
                // Reward internal shared verts heavily and penalize exposed external boundary verts.
                let rank_pen = ((morton_rank[nb] as i64) - seed_rank).abs().min(4096);
                let score = shared * 65_536 - ext_w * 4_096 - rank_pen;
                if score > best_score {
                    best_score = score;
                    best = nb;
                }
            }
            if best == usize::MAX {
                break;
            }
            cluster_group[best] = gid;
            g.push(best);
        }

        if g.len() == 1 {
            cluster_group[seed] = u32::MAX;
            singles.push(seed);
        } else {
            groups.push(g);
        }
    }

    // Absorb connected singletons into their highest-shared-border neighbor group up to `max_g`
    // before falling back to Morton spatial batching of disconnected components.
    let mut disconnected: Vec<(u32, usize)> = Vec::with_capacity(singles.len());
    for seed in singles {
        let s = graph.off[seed] as usize;
        let e = graph.off[seed + 1] as usize;
        let mut best_g = usize::MAX;
        let mut best_w = 0u32;
        for idx in s..e {
            let nb = graph.nbr[idx] as usize;
            let g_nb = cluster_group[nb];
            if g_nb == u32::MAX {
                continue;
            }
            let gu = g_nb as usize;
            if groups[gu].len() >= max_g {
                continue;
            }
            // Sum all edges from `seed` into group `gu`.
            let mut sum_w = 0u32;
            for idx2 in s..e {
                if cluster_group[graph.nbr[idx2] as usize] == g_nb {
                    sum_w = sum_w.saturating_add(u32::from(graph.weight[idx2]));
                }
            }
            if sum_w > best_w {
                best_w = sum_w;
                best_g = gu;
            }
        }
        if best_g != usize::MAX {
            cluster_group[seed] = best_g as u32;
            groups[best_g].push(seed);
        } else {
            disconnected.push((morton_rank[seed], seed));
        }
    }

    if !disconnected.is_empty() {
        disconnected.sort_unstable();
        for chunk in disconnected.chunks(target_g) {
            if chunk.len() == 1
                && let Some(last_gid) = groups.len().checked_sub(1)
                && groups[last_gid].len() < max_g
            {
                let c = chunk[0].1;
                cluster_group[c] = last_gid as u32;
                groups[last_gid].push(c);
            } else {
                let gid = groups.len() as u32;
                let mut g = Vec::with_capacity(chunk.len());
                for &(_, c) in chunk {
                    cluster_group[c] = gid;
                    g.push(c);
                }
                groups.push(g);
            }
        }
    }

    // One fast boundary-refinement pass: move boundary clusters to an adjacent group `< max_g`
    // whenever strictly more boundary vertices become internal (breaks persistent locked borders).
    for ci in 0..nc {
        let src_u = cluster_group[ci];
        if src_u == u32::MAX {
            continue;
        }
        let src_g = src_u as usize;
        if groups[src_g].len() <= 2 {
            continue;
        }
        let s = graph.off[ci] as usize;
        let e = graph.off[ci + 1] as usize;
        if s == e {
            continue;
        }
        let mut cur_internal = 0u32;
        for idx in s..e {
            if cluster_group[graph.nbr[idx] as usize] == src_u {
                cur_internal = cur_internal.saturating_add(u32::from(graph.weight[idx]));
            }
        }
        let mut best_dst = src_g;
        let mut best_gain = cur_internal;
        for idx in s..e {
            let dst_u = cluster_group[graph.nbr[idx] as usize];
            if dst_u == src_u || dst_u == u32::MAX {
                continue;
            }
            let dst_g = dst_u as usize;
            if groups[dst_g].len() >= max_g {
                continue;
            }
            let mut dst_internal = 0u32;
            for idx2 in s..e {
                if cluster_group[graph.nbr[idx2] as usize] == dst_u {
                    dst_internal = dst_internal.saturating_add(u32::from(graph.weight[idx2]));
                }
            }
            if dst_internal > best_gain {
                best_gain = dst_internal;
                best_dst = dst_g;
            }
        }
        if best_dst != src_g {
            if let Some(pos) = groups[src_g].iter().position(|&x| x == ci) {
                groups[src_g].swap_remove(pos);
            }
            groups[best_dst].push(ci);
            cluster_group[ci] = best_dst as u32;
        }
    }

    graph.refine_exchanges(&mut groups, &mut cluster_group);
    groups.retain(|g| !g.is_empty());
    groups
}

/// Two-pass cross-group boundary vertex locking: marks every canonical vertex referenced
/// by `>= 2` distinct groups at the current DAG level.
pub fn lock_group_boundaries(
    groups: &[Vec<usize>],
    canon: &ClusterCanon,
    canon_count: usize,
) -> Vec<bool> {
    let mut owner = vec![u32::MAX; canon_count];
    let mut locked = vec![false; canon_count];
    for (gi, g) in groups.iter().enumerate() {
        let g_u = gi as u32;
        for &ci in g {
            for &cv in canon.of(ci) {
                let cv = cv as usize;
                let o = owner[cv];
                if o == u32::MAX {
                    owner[cv] = g_u;
                } else if o != g_u {
                    locked[cv] = true;
                }
            }
        }
    }
    locked
}
