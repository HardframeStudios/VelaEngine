//! Baked light and the second UV set through the simplification of clusters.
//!
//! One hierarchy serves every node that shares the mesh. Vertices and edge middles of the
//! source follow the surface through every collapse and are compared with what it shows
//! there under each of the lights, so the error is measured against the source and does not
//! pile up from level to level. The light itself goes into pages of its own, one per node.
//!
//! An error of light becomes one of distance: `metres_per_unit` for a difference of one in
//! linear RGB, and for the second UV set the distance the map slides over the surface. So a
//! cut that allows `e` metres shows light at most `e / metres_per_unit` off, on a map that
//! slid at most `e * texels_per_metre` texels.
use super::{
    super::{FaceRun, NearFaces, SimplifyWorkspace, collect_wedge_ring},
    wedge_pairs,
};
use crate::{
    asset::light::{pack_rgb9e5, unpack_rgb9e5},
    dag::MeshletRaw,
    geometry::Vertex,
};
use glam::{Vec2, Vec3};

/// Floats the second UV set takes in front of the light.
pub const UV_VALUES: usize = 2;
/// Default of [`crate::dag::DagBuildConfig::light_metres_per_unit`].
pub const LIGHT_METRES_PER_UNIT: f32 = 0.5;
/// How much the light found on the surface counts beside the samples around a new vertex,
/// which alone may not say anything about it.
pub const FIT_PRIOR: f32 = 0.05;
/// End of a list of samples.
pub const NO_SAMPLE: u32 = u32::MAX;

/// The light that clusters keep, by vertex of the source.
#[derive(Clone, Copy, Debug)]
pub struct DagLight<'a> {
    /// Second UV set. It goes into the vertex pages, all nodes share it.
    pub uvs: Option<&'a [[u16; 2]]>,
    /// RGB9E5, every plane of every light of the mesh.
    pub planes: &'a [&'a [u32]],
}

/// Values of the vertices of one level, or of one group while it is simplified.
#[derive(Clone, Debug, Default)]
pub struct LightValues {
    /// Whether every vertex starts with a UV pair.
    pub uvs: bool,
    pub planes: usize,
    /// [`Self::stride`] floats per vertex: the UV pair, then linear RGB of every plane.
    pub values: Vec<f32>,
}

impl LightValues {
    pub fn new(light: &DagLight<'_>, vertices: usize) -> Self {
        let mut level = Self {
            uvs: light.uvs.is_some(),
            planes: light.planes.len(),
            values: Vec::new(),
        };
        level.values.reserve_exact(vertices * level.stride());
        for v in 0..vertices {
            if let Some(uvs) = light.uvs {
                level.values.extend(uvs[v].map(|x| f32::from(x) / 65535.));
            }
            for plane in light.planes {
                level.values.extend(unpack_rgb9e5(plane[v]));
            }
        }
        level
    }

    /// No values yet, of the same kind, in an old buffer.
    pub fn like(&self, mut values: Vec<f32>) -> Self {
        values.clear();
        Self { values, ..*self }
    }

    pub fn stride(&self) -> usize {
        self.light_at() + self.planes * 3
    }

    /// Where the light of a vertex starts in its values.
    pub fn light_at(&self) -> usize {
        usize::from(self.uvs) * UV_VALUES
    }

    pub fn of(&self, vertex: usize) -> &[f32] {
        let n = self.stride();
        &self.values[vertex * n..][..n]
    }

    pub fn push(&mut self, from: &Self, vertex: usize) {
        self.values.extend_from_slice(from.of(vertex));
    }

    pub fn packed_uv(&self, vertex: usize) -> u32 {
        let [u, v] = [0, 1].map(|i| (self.of(vertex)[i].clamp(0., 1.) * 65535.).round() as u32);
        u | v << 16
    }

    pub fn packed_light(&self, vertex: usize) -> impl Iterator<Item = u32> + '_ {
        let light = &self.of(vertex)[self.light_at()..];
        light.as_chunks().0.iter().map(|&rgb| pack_rgb9e5(rgb))
    }
}

/// A point of the source that rides on a face of the cluster that holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightSample {
    /// In [`MeshletRaw::tris`].
    pub face: u32,
    /// `3 * face + k`: the middle of the edge from corner `k` of a source face to the next.
    /// Past the last face a source vertex.
    pub point: u32,
    /// How far the light shown there is off that of the source, in metres.
    pub error: f32,
}

/// What every level is compared with.
#[derive(Debug)]
pub struct LightSource<'a> {
    pub vertices: &'a [Vertex],
    pub faces: &'a [[u32; 3]],
    pub values: LightValues,
    /// A face that uses each vertex.
    pub face_of: Vec<u32>,
    pub metres_per_unit: f32,
}

impl<'a> LightSource<'a> {
    pub fn new(
        vertices: &'a [Vertex],
        indices: &'a [u32],
        light: &DagLight<'_>,
        metres_per_unit: f32,
    ) -> Self {
        let faces = indices.as_chunks().0;
        let mut face_of = vec![u32::MAX; vertices.len()];
        for (i, face) in (0..).zip(faces) {
            face.iter().for_each(|&v: &u32| face_of[v as usize] = i);
        }
        Self {
            vertices,
            faces,
            values: LightValues::new(light, vertices.len()),
            face_of,
            metres_per_unit,
        }
    }

    /// Put the samples on the finest clusters.
    pub fn place(&self, clusters: &mut [MeshletRaw]) {
        let points = self.faces.len() as u32 * 3;
        // One face keeps the middle of an edge that several share.
        let mut edges = Vec::with_capacity(self.faces.len() * 3);
        for (first, &[a, b, c]) in (0..).step_by(3).zip(self.faces) {
            let edge = |k: u32, a: u32, b: u32| {
                (u64::from(a.min(b)) << 32 | u64::from(a.max(b)), first + k)
            };
            edges.extend([edge(0, a, b), edge(1, b, c), edge(2, c, a)]);
        }
        edges.sort_unstable();
        edges.dedup_by_key(|&mut (edge, _)| edge);
        let mut kept = vec![false; self.faces.len() * 3];
        edges
            .iter()
            .for_each(|&(_, point): &(u64, u32)| kept[point as usize] = true);
        for cluster in clusters {
            cluster.samples.reserve(cluster.tris.len() * 3);
            for (face, &source) in (0..).zip(&cluster.source_tris) {
                let own = |v: &&u32| self.face_of[**v as usize] == source;
                let corners = self.faces[source as usize].iter().filter(own);
                let middles = (source * 3..source * 3 + 3).filter(|&point| kept[point as usize]);
                let all = corners.map(|v| points + v).chain(middles);
                cluster.samples.extend(all.map(|point| LightSample {
                    face,
                    point,
                    error: 0.,
                }));
            }
        }
    }

    /// Corners and weights of a sample.
    pub fn corners(&self, point: u32) -> ([usize; 3], [f32; 3]) {
        match (point as usize).checked_sub(self.faces.len() * 3) {
            Some(v) => ([v; 3], [1., 0., 0.]),
            None => {
                let face = self.faces[point as usize / 3];
                let mut weights = [0.5; 3];
                weights[(point as usize + 2) % 3] = 0.;
                (face.map(|v| v as usize), weights)
            }
        }
    }

    pub fn position(&self, point: u32) -> Vec3 {
        let (corners, weights) = self.corners(point);
        let place = |v: usize| Vec3::from(self.vertices[v].position);
        (corners.iter().zip(weights)).fold(Vec3::ZERO, |sum, (&v, w)| sum + place(v) * w)
    }

    /// How far a step in the UV set goes over the source surface at a sample.
    pub fn slide(&self, point: u32, step: Vec2) -> f32 {
        let vertex = (point as usize).checked_sub(self.faces.len() * 3);
        let face = self.faces[vertex.map_or(point as usize / 3, |v| self.face_of[v] as usize)];
        let [a, b, c] = face.map(|v| Vec2::from_slice(self.values.of(v as usize)));
        let (s, t) = (b - a, c - a);
        let area = s.perp_dot(t);
        // A face without room in the map shows a single texel anyway.
        if area == 0. {
            return 0.;
        }
        let [p, q, r] = face.map(|v| Vec3::from(self.vertices[v as usize].position));
        let (k, l) = (step.perp_dot(t) / area, s.perp_dot(step) / area);
        ((q - p) * k + (r - p) * l).length()
    }
}

/// A sample in the list of its face while a group is simplified.
#[derive(Clone, Copy, Debug)]
pub struct Rider {
    pub sample: LightSample,
    pub next: u32,
}

/// Where a collapse puts a sample.
#[derive(Clone, Copy, Debug)]
pub struct Moved {
    pub rider: u32,
    /// In [`SimplifyWorkspace::tris`].
    pub face: u32,
    pub weights: [f32; 3],
    pub error: f32,
}

/// What a collapse does to the light of one side of a seam, or around a plain vertex.
#[derive(Clone, Debug, Default)]
pub struct LightSide {
    /// The wedge of `v` that takes in the wedge of `u`.
    pub target: u32,
    pub faces: Vec<u32>,
    pub moved: Vec<Moved>,
    /// [`LightValues::stride`] floats of the target.
    pub values: Vec<f32>,
}

/// The queue orders edges by shape and light. The light of an edge is only looked at when its
/// turn comes, until then the last look stands in for it.
#[derive(Clone, Copy, Debug, Default)]
pub struct EdgePrice {
    pub shape: f32,
    pub light: f32,
    /// Nothing around the edge changed since the light was looked at.
    pub fresh: bool,
}

/// Light of the group a worker simplifies, in buffers that go from group to group.
#[derive(Default)]
pub struct GroupLight {
    pub local: LightValues,
    pub riders: Vec<Rider>,
    /// First rider of each face.
    pub heads: Vec<u32>,
    pub prices: Vec<EdgePrice>,
    /// What the samples of the side that is being planned lack, by sample and value.
    pub lacks: Vec<f32>,
    pub sides: [LightSide; 2],
    /// Two at a seam.
    pub count: usize,
    pub near: NearFaces,
    /// The face in [`SimplifyWorkspace::tris`] of every written face.
    pub written: Vec<u32>,
}

impl GroupLight {
    /// Start a group on the buffers of the last one.
    pub fn take(ws: &mut SimplifyWorkspace, level: &LightValues) -> Self {
        let mut group = std::mem::take(&mut ws.lit);
        group.local = level.like(std::mem::take(&mut group.local.values));
        group.riders.clear();
        group.heads.clear();
        group
    }

    /// Face `face` of the cluster became the next face of the group.
    pub fn board(&mut self, samples: &[LightSample], face: u32) {
        let mut head = NO_SAMPLE;
        let first = samples.partition_point(|s| s.face < face);
        for &sample in samples[first..].iter().take_while(|s| s.face == face) {
            self.riders.push(Rider { sample, next: head });
            head = self.riders.len() as u32 - 1;
        }
        self.heads.push(head);
    }

    /// Forget the prices of all edges.
    pub fn unprice(&mut self, ws: &SimplifyWorkspace) {
        self.prices.clear();
        let shape = |&shape: &f32| EdgePrice {
            shape,
            ..EdgePrice::default()
        };
        self.prices.extend(ws.edge_cost.iter().map(shape));
    }

    /// The queue has a new cost for the shape of an edge. Add the light.
    pub fn requeue(&mut self, ws: &mut SimplifyWorkspace, edge: u32) {
        let price = &mut self.prices[edge as usize];
        price.shape = ws.edge_cost[edge as usize];
        price.fresh = false;
        if price.shape.is_finite() && price.light > 0. {
            Self::enqueue(ws, edge, price.shape + price.light);
        }
    }

    pub fn enqueue(ws: &mut SimplifyWorkspace, edge: u32, cost: f32) {
        ws.edge_cost[edge as usize] = cost;
        ws.heap.set(edge, cost.to_bits());
    }

    /// Whether an edge taken from the queue, planned with `error`, is still the cheapest. If
    /// not it goes back.
    pub fn settle(&mut self, ws: &mut SimplifyWorkspace, edge: u32, error: f32) -> bool {
        let price = &mut self.prices[edge as usize];
        if price.fresh {
            return true;
        }
        let (u, v) = ws.edges[edge as usize];
        price.light = Self::cost(ws, [u as usize, v as usize], error);
        price.fresh = true;
        let cost = price.shape + price.light;
        let cheapest = ws
            .heap
            .first_cost()
            .is_none_or(|next| cost.to_bits() <= next);
        if !cheapest {
            Self::enqueue(ws, edge, cost);
        }
        cheapest
    }

    /// Find the light at the new point `p` of the edge `u v` and how far the light is then
    /// off around it. `None` where the edge has to stay.
    pub fn plan(
        &mut self,
        ws: &SimplifyWorkspace,
        source: &LightSource<'_>,
        [u, v]: [usize; 2],
        p: Vec3,
    ) -> Option<f32> {
        let (pairs, count) = wedge_pairs(ws, u, v)?;
        self.count = count;
        let mut worst = 0f32;
        for (side, &pair) in self.sides.iter_mut().zip(&pairs[..count]) {
            let plan = SidePlan {
                ws,
                source,
                local: &self.local,
                pair,
                p,
                seam: count == 2,
            };
            let around = (self.riders.as_slice(), self.heads.as_slice());
            worst = worst.max(plan.fill(side, around, &mut self.near, &mut self.lacks)?);
        }
        worst.is_finite().then_some(worst)
    }

    /// An error in the unit of the quadrics: squared distance times weight.
    pub fn cost(ws: &SimplifyWorkspace, ends: [usize; 2], error: f32) -> f32 {
        let mut ring = [0; 32];
        let mut weight = 0.;
        for end in ends {
            let n = collect_wedge_ring(&ws.wedge_next, end, &mut ring);
            let of = |&w: &u32| ws.local_quadrics[w as usize].weight;
            weight += ring[..n].iter().map(of).sum::<f64>();
        }
        (f64::from(error).powi(2) * weight) as f32
    }

    /// Do what [`Self::plan`] found. Returns the wedges that take in those of a seam.
    pub fn commit(&mut self) -> Option<[u32; 2]> {
        let n = self.local.stride();
        for side in &self.sides[..self.count] {
            let at = side.target as usize * n;
            self.local.values[at..at + n].copy_from_slice(&side.values);
            for &face in &side.faces {
                self.heads[face as usize] = NO_SAMPLE;
            }
            for moved in &side.moved {
                let head = &mut self.heads[moved.face as usize];
                let rider = &mut self.riders[moved.rider as usize];
                rider.sample.error = moved.error;
                rider.next = std::mem::replace(head, moved.rider);
            }
        }
        (self.count == 2).then(|| [0, 1].map(|i| self.sides[i].target))
    }

    /// Hand the samples to the clusters made of the written faces.
    pub fn leave(&self, clusters: &mut [MeshletRaw]) {
        for cluster in clusters {
            for (face, &written) in (0..).zip(&cluster.source_tris) {
                let mut at = self.heads[self.written[written as usize] as usize];
                while at != NO_SAMPLE {
                    let Rider { sample, next } = self.riders[at as usize];
                    cluster.samples.push(LightSample { face, ..sample });
                    at = next;
                }
            }
        }
    }
}

/// One side of a collapse that is being tried.
pub struct SidePlan<'a> {
    pub ws: &'a SimplifyWorkspace,
    pub source: &'a LightSource<'a>,
    pub local: &'a LightValues,
    /// The wedge that goes and the one that takes it in.
    pub pair: [usize; 2],
    pub p: Vec3,
    pub seam: bool,
}

impl SidePlan<'_> {
    pub fn place(&self, vertex: u32) -> Vec3 {
        self.ws.local_pos[vertex as usize]
    }

    /// Faces of the pair in `side.faces`, those that stay in the run with their new shape.
    pub fn gather(&self, side: &mut LightSide, near: &mut NearFaces) -> (FaceRun, FaceRun) {
        let [from, to] = self.pair;
        let is_end = |c: u32| c as usize == from || c as usize == to;
        side.faces.clear();
        for (end, other) in [(from, usize::MAX), (to, from)] {
            for &t in &self.ws.local_vtris[end] {
                let twice = self.ws.tris[t as usize].contains(&(other as u32));
                if self.ws.tri_alive[t as usize] && !twice {
                    side.faces.push(t);
                }
            }
        }
        near.clear();
        let mut old = near.begin();
        for &t in &side.faces {
            near.push(&mut old, t, self.ws.tris[t as usize].map(|c| self.place(c)));
        }
        let mut new = near.begin();
        for &t in &side.faces {
            let corners = self.ws.tris[t as usize];
            if corners.iter().filter(|&&c| is_end(c)).count() == 1 {
                let shape = corners.map(|c| if is_end(c) { self.p } else { self.place(c) });
                near.push(&mut new, t, shape);
            }
        }
        (old, new)
    }

    /// Plan one side. Returns the largest error of its samples.
    pub fn fill(
        &self,
        side: &mut LightSide,
        (riders, heads): (&[Rider], &[u32]),
        near: &mut NearFaces,
        lacks: &mut Vec<f32>,
    ) -> Option<f32> {
        let [from, to] = self.pair;
        let (old, new) = self.gather(side, near);
        side.target = to as u32;
        side.values.clear();
        let ends = [from, to].map(|v| self.ws.local_pos[v]);
        let mut any = f32::INFINITY;
        if self.p == ends[1] {
            side.values.extend_from_slice(self.local.of(to));
        } else if self.p == ends[0] {
            side.values.extend_from_slice(self.local.of(from));
        } else if self.seam {
            // Both sides of a seam follow the same edge.
            let edge = ends[0] - ends[1];
            let t = (self.p - ends[1]).dot(edge) / edge.length_squared().max(1e-30);
            let (a, b, t) = (self.local.of(from), self.local.of(to), t.clamp(0., 1.));
            side.values
                .extend(a.iter().zip(b).map(|(a, b)| b + (a - b) * t));
        } else {
            // What the surface shows there now.
            let (face, [i, j, k]) = near.nearest(old, self.p, &mut any)?;
            let [a, b, c] = self.ws.tris[face as usize].map(|c| self.local.of(c as usize));
            let mix = a
                .iter()
                .zip(b)
                .zip(c)
                .map(|((a, b), c)| a * i + b * j + c * k);
            side.values.extend(mix);
        }
        side.moved.clear();
        for &face in &side.faces {
            let mut at = heads[face as usize];
            while at != NO_SAMPLE {
                let Rider { sample, next } = riders[at as usize];
                let point = self.source.position(sample.point);
                let (face, weights) = near.nearest(new, point, &mut { f32::INFINITY })?;
                side.moved.push(Moved {
                    rider: at,
                    face,
                    weights,
                    error: 0.,
                });
                at = next;
            }
        }
        self.measure(side, riders, lacks);
        Some(side.moved.iter().fold(0f32, |worst, m| worst.max(m.error)))
    }

    /// Fit the light of the new vertex to the samples by least squares, unless it is fixed,
    /// and measure what every sample is then off by.
    pub fn measure(&self, side: &mut LightSide, riders: &[Rider], lacks: &mut Vec<f32>) {
        let n = side.values.len();
        let light = self.local.light_at();
        lacks.clear();
        lacks.reserve(n * (side.moved.len() + 1));
        // The first row sums up the fit.
        lacks.extend(side.values.iter().map(|x| x * FIT_PRIOR));
        let mut weight = FIT_PRIOR;
        for moved in &side.moved {
            let (corners, [i, j, k]) = self
                .source
                .corners(riders[moved.rider as usize].sample.point);
            let [x, y, z] = corners.map(|v| self.source.values.of(v));
            // What the source has there, less what the old corners give.
            let row = lacks.len();
            lacks.extend((x.iter().zip(y).zip(z)).map(|((x, y), z)| x * i + y * j + z * k));
            let (sums, row) = lacks.split_at_mut(row);
            let mut own = 0.;
            for (&corner, w) in self.ws.tris[moved.face as usize].iter().zip(moved.weights) {
                if self.pair.contains(&(corner as usize)) {
                    own = w;
                } else {
                    let values = self.local.of(corner as usize);
                    row.iter_mut()
                        .zip(values)
                        .for_each(|(lack, x)| *lack -= x * w);
                }
            }
            weight += own * own;
            sums[..n]
                .iter_mut()
                .zip(row)
                .for_each(|(sum, lack)| *sum += *lack * own);
        }
        if !self.ws.local_locked[self.pair[1]] {
            let fitted = lacks[light..n].iter().map(|sum| (sum / weight).max(0.));
            side.values[light..]
                .iter_mut()
                .zip(fitted)
                .for_each(|(value, x)| *value = x);
        }
        for (moved, row) in side.moved.iter_mut().zip(lacks[n..].chunks_exact(n)) {
            let corners = self.ws.tris[moved.face as usize];
            let new = corners
                .iter()
                .position(|&c| self.pair.contains(&(c as usize)));
            let own = new.map_or(0., |k| moved.weights[k]);
            let off = |(lack, x): (&f32, &f32)| x * own - lack;
            let all = row.iter().zip(&side.values);
            let worst = all
                .clone()
                .skip(light)
                .fold(0f32, |worst, pair| worst.max(off(pair).abs()));
            moved.error = worst * self.source.metres_per_unit;
            if self.local.uvs {
                let step = Vec2::new(row[0] - side.values[0] * own, row[1] - side.values[1] * own);
                let point = riders[moved.rider as usize].sample.point;
                moved.error = moved.error.max(self.source.slide(point, -step));
            }
        }
    }
}
