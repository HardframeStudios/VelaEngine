//! Discrete levels of detail, recognised by node names.
//!
//! `<base>_LOD1`, `<base>.LOD1` (or lower case) and `LOD1/<base>` are levels of the
//! node `<base>` or `<base>_LOD0`. [`plan`] decides which mesh becomes a level of
//! which; it needs no scene, so the baker reports the same result it gets at run time.
use super::{AssetData, Node, Surface};
use crate::{
    geometry::{GeometryError, Mesh},
    scene::{Object, Scene, SceneError},
};
use glam::{Affine3A, Quat, Vec3, Vec3A};
use std::collections::{BTreeMap, HashMap, HashSet, hash_map::Entry};

/// Largest relative difference between the placement of a level and of its base.
pub const PLACEMENT_TOLERANCE: f32 = 1e-3;

/// Per-tier geometric error definition for [`AssetData::instantiate_with_lod_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LodTierThreshold {
    /// Fixed object-space geometric error in world units.
    Absolute(f32),
    /// Geometric error expressed as a ratio of the base mesh's bounding radius (`ratio * radius`).
    RelativeToRadius(f32),
}

/// Options for [`AssetData::instantiate_with_lod_options`].
#[derive(Clone, Copy, Debug)]
pub struct LodInstantiateOptions<'a> {
    /// Threshold per LOD tier (`thresholds[0]` = LOD1, `thresholds[1]` = LOD2, ...).
    pub thresholds: &'a [LodTierThreshold],
    /// Global error multiplier (`> 1.0` switches to coarser LODs earlier; default `1.0`).
    pub bias: f32,
    /// Optional per-tier bias multipliers (`tier_biases[0]` = LOD1, ...; default `1.0`).
    pub tier_biases: &'a [f32],
}

impl Default for LodInstantiateOptions<'_> {
    fn default() -> Self {
        Self {
            thresholds: &[],
            bias: 1.0,
            tier_biases: &[],
        }
    }
}

/// Why attaching an LOD carrier mesh failed in [`AssetData::instantiate_with_lod_options_strict`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LodAttachCause {
    /// Custom tier threshold was non-finite or `<= 0.0`.
    InvalidThreshold(LodTierThreshold),
    /// Global `bias` was non-finite or `<= 0.0`.
    InvalidBias(f32),
    /// Per-tier bias was non-finite or `<= 0.0`.
    InvalidTierBias(f32),
    /// Effective geometric error did not strictly increase relative to a finer tier on the same mesh.
    NonIncreasingThreshold {
        previous_tier: usize,
        previous_error: f32,
        error: f32,
    },
    /// Target base node did not hold a [`Mesh`] component.
    MissingBaseMesh,
    /// [`Mesh::add_level`] rejected the computed LOD error.
    Geometry(GeometryError),
}

impl std::fmt::Display for LodAttachCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::InvalidThreshold(t) => write!(f, "invalid LOD threshold {t:?}"),
            Self::InvalidBias(b) => write!(f, "invalid LOD bias {b}"),
            Self::InvalidTierBias(b) => write!(f, "invalid LOD tier bias {b}"),
            Self::NonIncreasingThreshold {
                previous_tier,
                previous_error,
                error,
            } => write!(
                f,
                "LOD error {error} is not greater than tier {previous_tier} error {previous_error}"
            ),
            Self::MissingBaseMesh => f.write_str("base node has no Mesh component"),
            Self::Geometry(err) => write!(f, "geometry LOD attachment failed: {err:?}"),
        }
    }
}

/// Identifies the exact carrier mesh, LOD tier, and cause of a strict LOD validation failure.
#[derive(Clone, Debug, PartialEq)]
pub struct LodAttachError {
    pub node: usize,
    pub mesh: String,
    pub tier: usize,
    pub cause: LodAttachCause,
}

impl std::fmt::Display for LodAttachError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "LOD tier {} on mesh '{}' (node {}): {}",
            self.tier, self.mesh, self.node, self.cause
        )
    }
}

impl std::error::Error for LodAttachError {}

/// Error returned by [`AssetData::instantiate_with_lod_options_strict`].
#[derive(Clone, Debug, PartialEq)]
pub enum LodInstantiateError {
    Scene(SceneError),
    Attach(LodAttachError),
}

impl std::fmt::Display for LodInstantiateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scene(err) => write!(f, "scene instantiation failed: {err:?}"),
            Self::Attach(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for LodInstantiateError {}

impl From<SceneError> for LodInstantiateError {
    fn from(err: SceneError) -> Self {
        Self::Scene(err)
    }
}

impl From<LodAttachError> for LodInstantiateError {
    fn from(err: LodAttachError) -> Self {
        Self::Attach(err)
    }
}

/// Output of [`AssetData::instantiate_with_lod_options`].
#[derive(Clone, Debug)]
pub struct LodInstantiation {
    /// 1:1 with `asset.nodes`: `Some(obj)` for surviving nodes, `None` for folded LOD carriers.
    /// A carrier with other nodes left below it stays as an empty node.
    pub objects: Vec<Option<Object>>,
    /// 1:1 with `asset.nodes`: every handle is live; folded carrier slots redirect to their base [`Object`].
    pub resolved: Vec<Object>,
    /// Number of LOD carrier meshes attached onto base meshes and removed from the scene.
    pub attached_levels: usize,
    /// What became of every level. [`LodPlan::hidden`] and [`LodPlan::stray`] list the
    /// meshes that did not become one.
    pub plan: LodPlan,
}

/// Split `name` into its base name and a rank of at least `lowest`. A number that
/// does not fit makes it an ordinary name.
pub fn parse_ranked(name: &str, lowest: usize) -> Option<(&str, usize)> {
    // The last number is left out, so that the rank after a rank always exists.
    let rank = |digits: &str| {
        let rank = digits.parse::<usize>().ok()?;
        (lowest..usize::MAX).contains(&rank).then_some(rank)
    };
    let prefixed = name
        .strip_prefix("LOD")
        .or_else(|| name.strip_prefix("lod"))
        .and_then(|rest| rest.split_once('/'))
        .and_then(|(digits, base)| Some((base, rank(digits)?)));
    let suffixed = || {
        ["_LOD", "_lod", ".LOD", ".lod"]
            .into_iter()
            .filter_map(|separator| name.rsplit_once(separator))
            .find_map(|(base, digits)| Some((base, rank(digits)?)))
    };
    prefixed
        .filter(|(base, _)| !base.is_empty())
        .or_else(|| suffixed().filter(|(base, _)| !base.is_empty()))
}

pub fn parse_lod_carrier_name(name: &str) -> Option<(&str, usize)> {
    parse_ranked(name, 1)
}

/// One mesh of a level and the mesh it stands in for. All numbers are node indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodFold {
    pub node: usize,
    pub base: usize,
    /// The named node of the base: `base` itself or a node above it.
    pub object: usize,
    pub rank: usize,
    /// `false` when the level has a different material and is drawn with that of the base.
    pub same_material: bool,
}

/// What [`AssetData::instantiate_with_lod_options`] does with the levels of an asset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LodPlan {
    pub folds: Vec<LodFold>,
    /// Meshes of a level without a counterpart in the base: other materials in
    /// another number of parts, or another rotation, size or place within the
    /// object. They are not drawn, the finer mesh stays instead.
    pub hidden: Vec<LodFold>,
    /// Named like a level, but the rank is taken or there is a second finest one.
    /// Drawn like any other node.
    pub stray: Vec<usize>,
}

/// A node named like an object with levels.
pub struct Group {
    pub node: usize,
    /// Number of the name.
    pub name: usize,
    /// 0 for the bare name, 1 for `_LOD0`, 2 for `_LOD1`, ...
    pub grade: usize,
    pub parts: Vec<usize>,
    /// Material and node of each part, sorted.
    pub by_material: Vec<(usize, usize)>,
}

/// Sets of the numbers below a power of two, as binary trees in one arena. Tree 0
/// is the empty set and its own child. Merging uses up both trees, so all merges
/// together cost no more than the insertions did.
pub struct Sets {
    /// Children and number of members.
    pub trees: Vec<([usize; 2], usize)>,
}
impl Sets {
    pub fn with(&mut self, value: usize, width: usize) -> usize {
        let children = if width == 1 {
            [0; 2]
        } else if value < width / 2 {
            [self.with(value, width / 2), 0]
        } else {
            [0, self.with(value - width / 2, width / 2)]
        };
        self.trees.push((children, 1));
        self.trees.len() - 1
    }
    /// Union of two sets without a common member.
    pub fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == 0 || b == 0 {
            return a + b;
        }
        let ([al, ar], count) = self.trees[a];
        let ([bl, br], more) = self.trees[b];
        self.trees[a] = ([self.merge(al, bl), self.merge(ar, br)], count + more);
        a
    }
    /// Smallest member of `all` that is not in its subset `taken`.
    pub fn first_free(&self, mut all: usize, mut taken: usize, mut width: usize) -> Option<usize> {
        let free = |all: usize, taken: usize| self.trees[all].1 > self.trees[taken].1;
        if !free(all, taken) {
            return None;
        }
        let mut first = 0;
        while width > 1 {
            width /= 2;
            let ([al, ar], [tl, tr]) = (self.trees[all].0, self.trees[taken].0);
            (all, taken) = if free(al, tl) {
                (al, tl)
            } else {
                first += width;
                (ar, tr)
            };
        }
        Some(first)
    }
}

/// Groups of one name below one node.
#[derive(Default)]
pub struct Open {
    /// Bases, as a set of positions in the list of all bases of the name.
    pub bases: usize,
    /// Those of them that have a level already, by rank.
    pub taken: BTreeMap<usize, usize>,
    /// Levels that found no base yet.
    pub levels: Vec<usize>,
}
impl Open {
    /// Moves the shorter lists into the longer ones, so deep trees stay cheap.
    pub fn merge(&mut self, mut other: Self, sets: &mut Sets) {
        self.bases = sets.merge(self.bases, other.bases);
        if self.taken.len() < other.taken.len() {
            std::mem::swap(&mut self.taken, &mut other.taken);
        }
        for (rank, taken) in other.taken {
            let mine = self.taken.entry(rank).or_default();
            *mine = sets.merge(*mine, taken);
        }
        if self.levels.len() < other.levels.len() {
            std::mem::swap(&mut self.levels, &mut other.levels);
        }
        self.levels.append(&mut other.levels);
    }
}

/// Groups below one node that still look for each other, by name.
#[derive(Default)]
pub struct Scope {
    pub open: HashMap<usize, Open>,
    /// Names that got a new group since they were last matched.
    pub touched: Vec<usize>,
}
impl Scope {
    pub fn add(&mut self, name: usize, open: Open, sets: &mut Sets) {
        match self.open.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert(open);
            }
            Entry::Occupied(mut entry) => {
                entry.get_mut().merge(open, sets);
                self.touched.push(name);
            }
        }
    }
    /// Moves the smaller map into the larger one.
    pub fn merge(&mut self, mut other: Self, sets: &mut Sets) {
        if self.open.len() < other.open.len() {
            std::mem::swap(self, &mut other);
        }
        self.touched.append(&mut other.touched);
        for (name, open) in other.open {
            self.add(name, open, sets);
        }
    }
}

/// Index of the parent. Assets list parents before their children; a parent that
/// is not an earlier node counts as none.
pub fn parent_of(nodes: &[(Node, impl Sized)], i: usize) -> Option<usize> {
    (nodes[i].0.parent as usize)
        .checked_sub(1)
        .filter(|&parent| parent < i)
}

/// Match levels with their base.
///
/// - The base is the bare name, else `_LOD0`, else the finest rank there is.
/// - A level looks among its siblings and their subtrees first, then one node
///   further up, and so on. Several bases of one name take levels in node order.
///   Where all bases have this rank already, the level is stray.
/// - An object is the mesh of the named node, else its unnamed mesh children (the
///   parts of a mesh with several materials), else all meshes below it.
/// - Parts match by material. Those left over match in order if both objects have
///   as many parts.
/// - The offset between the named nodes is taken for a layout and ignored.
///
/// Takes any `nodes`: one whose parent is not an earlier node counts as a root.
pub fn plan<N: AsRef<str>>(nodes: &[(Node, N)], materials: &[Surface]) -> LodPlan {
    let mut plan = LodPlan::default();
    let mut wanted: HashMap<&str, usize> = HashMap::new();
    for (_, name) in nodes {
        if let Some((base, _)) = parse_lod_carrier_name(name.as_ref()) {
            let number = wanted.len();
            wanted.entry(base).or_insert(number);
        }
    }
    if wanted.is_empty() {
        return plan;
    }
    let materials = distinct(materials);
    let groups = collect_groups(nodes, &wanted, &materials);
    let places = placements(nodes, &groups);
    let mut finest = vec![usize::MAX; wanted.len()];
    for g in groups.iter().filter(|g| !g.parts.is_empty()) {
        finest[g.name] = finest[g.name].min(g.grade);
    }
    // The bases of each name in the order in which they take levels.
    let mut bases: Vec<usize> = Vec::with_capacity(groups.len());
    bases.extend((0..groups.len()).filter(|&g| {
        let g = &groups[g];
        !g.parts.is_empty() && g.grade <= finest[g.name].max(1)
    }));
    bases.sort_unstable_by_key(|&g| (groups[g].name, groups[g].grade, g));
    let mut ranges = vec![0..0; wanted.len()];
    let mut position = vec![None; groups.len()];
    let mut start = 0;
    for list in bases.chunk_by(|&a, &b| groups[a].name == groups[b].name) {
        ranges[groups[list[0]].name] = start..start + list.len();
        start += list.len();
        for (i, &g) in list.iter().enumerate() {
            position[g] = Some(i);
        }
    }
    let mut sets = Sets {
        trees: Vec::with_capacity(groups.len() * 2 + 1),
    };
    sets.trees.push(([0; 2], 0));
    let mut has_level = vec![false; groups.len()];

    // Children come after their parents, so walking backwards completes every
    // subtree before the node above it: the closest pairs meet first.
    let mut scopes: Vec<Option<Box<Scope>>> = Vec::with_capacity(nodes.len() + 1);
    scopes.resize_with(nodes.len() + 1, || None);
    let mut next = groups.len();
    for i in (0..=nodes.len()).rev() {
        let mut scope = scopes[i].take();
        if let Some(g) = next.checked_sub(1).filter(|&g| groups[g].node + 1 == i) {
            next = g;
            let name = groups[g].name;
            if !groups[g].parts.is_empty() {
                let mut open = Open::default();
                match position[g] {
                    Some(at) => {
                        open.bases = sets.with(at, ranges[name].len().next_power_of_two());
                    }
                    None => open.levels.push(g),
                }
                scope.get_or_insert_default().add(name, open, &mut sets);
            }
        }
        let Some(mut scope) = scope else { continue };
        for name in std::mem::take(&mut scope.touched) {
            let Some(open) = scope.open.get_mut(&name) else {
                continue;
            };
            let list = &bases[ranges[name].clone()];
            if open.bases == 0 {
                continue;
            }
            let width = list.len().next_power_of_two();
            open.levels.sort_unstable();
            for level in std::mem::take(&mut open.levels) {
                let taken = open.taken.entry(groups[level].grade).or_default();
                let Some(at) = sets.first_free(open.bases, *taken, width) else {
                    plan.stray.extend(&groups[level].parts);
                    continue;
                };
                let one = sets.with(at, width);
                *taken = sets.merge(*taken, one);
                has_level[list[at]] = true;
                match_parts([&groups[list[at]], &groups[level]], &places, &mut plan);
            }
        }
        // Slot 0 stands for the scene.
        if let Some(node) = i.checked_sub(1) {
            let parent = parent_of(nodes, node).map_or(0, |parent| parent + 1);
            match &mut scopes[parent] {
                Some(above) => above.merge(*scope, &mut sets),
                empty => *empty = Some(scope),
            }
        }
    }
    // `X` next to `X_LOD0`: both claim to be the finest one.
    let bare: HashSet<(Option<usize>, usize)> = groups
        .iter()
        .filter(|g| g.grade == 0 && !g.parts.is_empty())
        .map(|g| (parent_of(nodes, g.node), g.name))
        .collect();
    for (g, has_level) in groups.iter().zip(has_level) {
        if g.grade == 1 && !has_level && bare.contains(&(parent_of(nodes, g.node), g.name)) {
            plan.stray.extend(&g.parts);
        }
    }
    plan.folds.sort_unstable_by_key(|f| f.node);
    plan.hidden.sort_unstable_by_key(|f| f.node);
    plan.stray.sort_unstable();
    plan
}

/// Groups in node order.
pub fn collect_groups<'a, N: AsRef<str>>(
    nodes: &'a [(Node, N)],
    wanted: &HashMap<&'a str, usize>,
    materials: &[usize],
) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::with_capacity(wanted.len() * 2);
    // Group above each node, plus one.
    let mut owner = vec![0usize; nodes.len()];
    for (i, (n, name)) in nodes.iter().enumerate() {
        let name = name.as_ref();
        let head = parse_lod_carrier_name(name)
            .or_else(|| parse_ranked(name, 0))
            .map(|(base, rank)| (base, rank + 1))
            .and_then(|(base, grade)| Some((*wanted.get(base)?, grade)))
            .or_else(|| Some((*wanted.get(name)?, 0)));
        if let Some((name, grade)) = head {
            groups.push(Group {
                node: i,
                name,
                grade,
                parts: Vec::with_capacity(1),
                by_material: Vec::new(),
            });
            owner[i] = groups.len();
        } else if let Some(parent) = parent_of(nodes, i) {
            owner[i] = owner[parent];
        }
        if n.geometry != 0
            && let Some(g) = owner[i].checked_sub(1)
        {
            groups[g].parts.push(i);
        }
    }
    for g in &mut groups {
        let head = g.node;
        let is_part =
            |&i: &usize| parent_of(nodes, i) == Some(head) && nodes[i].1.as_ref().is_empty();
        if g.parts.first() == Some(&head) {
            g.parts.truncate(1);
        } else if g.parts.iter().any(is_part) {
            g.parts.retain(is_part);
        }
        g.by_material.reserve_exact(g.parts.len());
        g.by_material.extend(g.parts.iter().map(|&i| {
            let id = (nodes[i].0.material as usize).wrapping_sub(1);
            (materials.get(id).copied().unwrap_or(id), i)
        }));
        g.by_material.sort_unstable();
    }
    groups
}

/// Placement of each node relative to the named node above it, but rotated and
/// scaled as in the world. Never holds a world position, which would cost
/// precision far from the origin.
pub fn placements<N>(nodes: &[(Node, N)], groups: &[Group]) -> Vec<Affine3A> {
    let mut places: Vec<Affine3A> = Vec::with_capacity(nodes.len());
    let mut heads = groups.iter().map(|g| g.node).peekable();
    for (i, (n, _)) in nodes.iter().enumerate() {
        let mut place = Affine3A::from_scale_rotation_translation(
            n.scale.into(),
            Quat::from_array(n.rotation),
            Vec3::from(n.translation),
        );
        if let Some(parent) = parent_of(nodes, i) {
            place = places[parent] * place;
        }
        if heads.next_if_eq(&i).is_some() {
            place.translation = Vec3A::ZERO;
        }
        places.push(place);
    }
    places
}

/// The first material equal to each one.
pub fn distinct(materials: &[Surface]) -> Vec<usize> {
    let mut first: HashMap<&[u8], usize> = HashMap::with_capacity(materials.len());
    materials
        .iter()
        .enumerate()
        .map(|(i, m)| *first.entry(bytemuck::bytes_of(m)).or_insert(i))
        .collect()
}

pub fn match_parts([base, level]: [&Group; 2], places: &[Affine3A], plan: &mut LodPlan) {
    let mut pairs: Vec<(usize, Option<usize>)> = Vec::with_capacity(level.parts.len());
    let mut rest = Vec::new();
    for parts in level.by_material.chunk_by(|a, b| a.0 == b.0) {
        let id = parts[0].0;
        // A search, not a scan: a base may have many parts and many levels with few.
        let start = base.by_material.partition_point(|&(m, _)| m < id);
        let mut same = base.by_material[start..]
            .iter()
            .map_while(|&(m, part)| (m == id).then_some(part));
        pairs.extend(parts.iter().map(|&(_, node)| (node, same.next())));
    }
    pairs.sort_unstable();
    // Equally many parts: those without a common material go together in order.
    if base.parts.len() == level.parts.len() && pairs.iter().any(|(_, base)| base.is_none()) {
        let mut used: Vec<usize> = pairs.iter().filter_map(|&(_, base)| base).collect();
        used.sort_unstable();
        rest = base.parts.clone();
        rest.retain(|part| used.binary_search(part).is_err());
    }
    let mut rest = rest.into_iter();
    for (node, pair) in pairs {
        let same_material = pair.is_some();
        let partner = pair.or_else(|| rest.next());
        let fold = LodFold {
            node,
            base: partner.unwrap_or(base.parts[0]),
            object: base.node,
            rank: level.grade - 1,
            same_material,
        };
        if partner.is_some_and(|b| is_same_place(places[b], places[node])) {
            plan.folds.push(fold);
        } else {
            plan.hidden.push(fold);
        }
    }
}

pub fn is_same_place(a: Affine3A, b: Affine3A) -> bool {
    let columns = |m: Affine3A| {
        let l = m.matrix3;
        [l.x_axis, l.y_axis, l.z_axis, m.translation]
    };
    let (a, b) = (columns(a), columns(b));
    let size = |m: &[Vec3A]| m.iter().map(|c| c.length()).fold(0f32, f32::max);
    // An offset far larger than the object must not loosen its rotation or size.
    let near = |a: &[Vec3A], b: &[Vec3A], size: f32| {
        a.iter()
            .zip(b)
            .all(|(a, b)| (*a - *b).length() <= PLACEMENT_TOLERANCE * size)
    };
    near(&a[..3], &b[..3], size(&a[..3])) && near(&a[3..], &b[3..], size(&a))
}

impl<N: AsRef<str>, I> AssetData<N, I> {
    /// The levels of detail in this asset, see [`plan`].
    pub fn lod_plan(&self) -> LodPlan {
        plan(&self.nodes, &self.materials)
    }

    /// Instantiate baked nodes while automatically attaching discrete LOD carrier
    /// nodes named `<base>_LOD1`/`<base>_LOD2`... or `LOD1/<base>`/`LOD2/<base>`... (see [`plan`])
    /// onto their base [`Mesh`] via [`Mesh::add_level`] instead of spawning duplicate
    /// scene nodes. `lod_errors` gives the object-space geometric error per LOD rank
    /// (`lod_errors[0]` for LOD1, `lod_errors[1]` for LOD2, etc.; falls back to
    /// `0.02 * 2^(rank-1) * base_radius` if shorter).
    ///
    /// Every returned handle is live in `scene`: folded LOD carrier slots redirect to
    /// their surviving base [`Object`]. Use [`Self::instantiate_with_lod_options`] for
    /// radius-relative thresholds, per-tier bias, or `Option<Object>` carrier tracking.
    pub fn instantiate_with_lods(
        &self,
        scene: &mut Scene,
        lod_errors: &[f32],
    ) -> Result<Vec<Object>, SceneError> {
        let thresholds: Vec<LodTierThreshold> = lod_errors
            .iter()
            .copied()
            .map(LodTierThreshold::Absolute)
            .collect();
        let res = self.instantiate_with_lod_options(
            scene,
            LodInstantiateOptions {
                thresholds: &thresholds,
                bias: 1.0,
                tier_biases: &[],
            },
        )?;
        Ok(res.resolved)
    }

    /// Instantiate baked nodes with discrete LOD carrier folding, optional radius-relative
    /// error thresholds, per-tier bias multipliers, and both `Option<Object>` and live
    /// redirected handle vectors.
    pub fn instantiate_with_lod_options(
        &self,
        scene: &mut Scene,
        options: LodInstantiateOptions<'_>,
    ) -> Result<LodInstantiation, SceneError> {
        let plan = self.lod_plan();
        let mut resolved = self.instantiate(scene)?;
        let mut objects: Vec<Option<Object>> = resolved.iter().copied().map(Some).collect();
        // All parts of an object switch at the same distance.
        let mut radii: HashMap<usize, f32> = HashMap::with_capacity(plan.folds.len());
        for fold in &plan.folds {
            if let Some(mesh) = scene.get::<Mesh>(resolved[fold.base]) {
                let radius = radii.entry(fold.object).or_insert(1e-4);
                *radius = radius.max(mesh.radius);
            }
        }
        let mut attached_levels = 0;
        let mut fold_order: Vec<usize> = (0..plan.folds.len()).collect();
        fold_order.sort_by_key(|&i| plan.folds[i].base);
        for group in fold_order.chunk_by(|&a, &b| plan.folds[a].base == plan.folds[b].base) {
            let base = plan.folds[group[0]].base;
            let Some(mesh) = scene.get_mut::<Mesh>(resolved[base]) else {
                continue;
            };
            if group.len() == 1 {
                let fold = &plan.folds[group[0]];
                let geometry =
                    self.geometries[(self.nodes[fold.node].0.geometry - 1) as usize].clone();
                let radius = radii.get(&fold.object).copied().unwrap_or(1e-4);
                let error = options.error(fold.rank, radius);
                if mesh.add_level(geometry, error).is_ok() {
                    attached_levels += 1;
                }
            } else {
                let mut valid = Vec::with_capacity(group.len());
                for &idx in group {
                    let fold = &plan.folds[idx];
                    let radius = radii.get(&fold.object).copied().unwrap_or(1e-4);
                    let error = options.error(fold.rank, radius);
                    if error.is_finite() && error > 0. {
                        let geometry = self.geometries
                            [(self.nodes[fold.node].0.geometry - 1) as usize]
                            .clone();
                        valid.push((geometry, error));
                    }
                }
                let count = valid.len();
                if mesh.add_levels(valid).is_ok() {
                    attached_levels += count;
                }
            }
        }
        // Children of a folded mesh move to the base. Those of a hidden one stay: it
        // may be turned or scaled, and they would change with it.
        let mut parents: Vec<Option<usize>> = (self.nodes.iter())
            .map(|(n, _)| (n.parent as usize).checked_sub(1))
            .collect();
        let mut base_of = vec![None; self.nodes.len()];
        for fold in &plan.folds {
            base_of[fold.node] = Some(fold.base);
        }
        let mut goes = vec![false; self.nodes.len()];
        for fold in plan.folds.iter().chain(&plan.hidden) {
            goes[fold.node] = true;
        }
        for (child, parent) in parents.iter_mut().enumerate() {
            if !goes[child]
                && let Some(base) = parent.and_then(|p| base_of[p])
                // Fails if the base itself is below the level.
                && scene.set_parent(resolved[child], Some(resolved[base])).is_ok()
            {
                *parent = Some(base);
            }
        }
        // Removal takes the whole subtree, so whatever has something left below it
        // stays, without its mesh.
        let mut stays: Vec<bool> = goes.iter().map(|goes| !goes).collect();
        let mut seen = vec![false; self.nodes.len()];
        for node in 0..self.nodes.len() {
            let mut above = stays[node].then_some(node);
            while let Some(node) = above.filter(|&node| !seen[node]) {
                (seen[node], stays[node]) = (true, true);
                above = parents[node];
            }
        }
        for fold in plan.folds.iter().chain(&plan.hidden) {
            let object = resolved[fold.node];
            if stays[fold.node] {
                scene.take::<Mesh>(object);
            } else if scene.contains(object) {
                scene.remove(object)?;
            }
            objects[fold.node] = None;
        }
        // A base is never a level itself, so its handle is final.
        for fold in plan.folds.iter().chain(&plan.hidden) {
            resolved[fold.node] = resolved[fold.base];
        }
        Ok(LodInstantiation {
            objects,
            resolved,
            attached_levels,
            plan,
        })
    }
}

impl<N: AsRef<str>, I> AssetData<N, I> {
    /// Resolve a human-readable mesh name for a folded LOD carrier node (falling back to its
    /// owning object/base node name for unnamed multi-material parts).
    pub fn lod_fold_mesh_name(&self, fold: &LodFold) -> String {
        let name = self.nodes[fold.node].1.as_ref();
        if !name.is_empty() {
            return name.to_owned();
        }
        let obj_name = self.nodes[fold.object].1.as_ref();
        if !obj_name.is_empty() {
            return obj_name.to_owned();
        }
        let base_name = self.nodes[fold.base].1.as_ref();
        if !base_name.is_empty() {
            return base_name.to_owned();
        }
        format!("node_{}", fold.node)
    }

    /// Strict variant of [`Self::instantiate_with_lod_options`]. Validates all custom thresholds,
    /// biases, and strictly increasing per-base tier order before mutating `scene`, and fails with
    /// [`LodAttachError`] (identifying mesh name, tier, node, and cause) if any LOD attachment is
    /// rejected instead of silently skipping it.
    pub fn instantiate_with_lod_options_strict(
        &self,
        scene: &mut Scene,
        options: LodInstantiateOptions<'_>,
    ) -> Result<LodInstantiation, LodInstantiateError> {
        let plan = self.lod_plan();
        // Precompute per-object base radii matching `Mesh::radius` without mutating `scene`.
        let mut radii: HashMap<usize, f32> = HashMap::with_capacity(plan.folds.len());
        for fold in &plan.folds {
            let geom_idx = (self.nodes[fold.base].0.geometry as usize).checked_sub(1);
            let Some(geom) = geom_idx.and_then(|g| self.geometries.get(g)) else {
                return Err(LodAttachError {
                    node: fold.node,
                    mesh: self.lod_fold_mesh_name(fold),
                    tier: fold.rank,
                    cause: LodAttachCause::MissingBaseMesh,
                }
                .into());
            };
            let mesh_radius = geom.bounds().half_size.length();
            let radius = radii.entry(fold.object).or_insert(1e-4);
            *radius = radius.max(mesh_radius);
        }

        // Validate thresholds, biases, and strict tier monotonicity ordered by `(base, rank, node)`.
        let mut ordered: Vec<(usize, usize, usize, &LodFold)> =
            Vec::with_capacity(plan.folds.len());
        for (idx, fold) in plan.folds.iter().enumerate() {
            ordered.push((fold.base, fold.rank, idx, fold));
        }
        ordered.sort_unstable_by_key(|&(base, rank, idx, _)| (base, rank, idx));

        let mut errors = vec![0.0f32; plan.folds.len()];
        let mut prev_by_base: HashMap<usize, (usize, f32)> = HashMap::with_capacity(ordered.len());
        for (base, rank, idx, fold) in ordered {
            let radius = radii.get(&fold.object).copied().unwrap_or(1e-4);
            let error = options
                .strict_error(rank, radius)
                .map_err(|cause| LodAttachError {
                    node: fold.node,
                    mesh: self.lod_fold_mesh_name(fold),
                    tier: rank,
                    cause,
                })?;
            if let Some(&(previous_tier, previous_error)) = prev_by_base.get(&base)
                && error.partial_cmp(&previous_error) != Some(std::cmp::Ordering::Greater)
            {
                return Err(LodAttachError {
                    node: fold.node,
                    mesh: self.lod_fold_mesh_name(fold),
                    tier: rank,
                    cause: LodAttachCause::NonIncreasingThreshold {
                        previous_tier,
                        previous_error,
                        error,
                    },
                }
                .into());
            }
            prev_by_base.insert(base, (rank, error));
            errors[idx] = error;
        }

        let mut resolved = self.instantiate(scene)?;
        let mut objects: Vec<Option<Object>> = resolved.iter().copied().map(Some).collect();
        let mut attached_levels = 0;
        for (fold, error) in plan.folds.iter().zip(errors) {
            let geometry = self.geometries[(self.nodes[fold.node].0.geometry - 1) as usize].clone();
            let Some(mesh) = scene.get_mut::<Mesh>(resolved[fold.base]) else {
                return Err(LodAttachError {
                    node: fold.node,
                    mesh: self.lod_fold_mesh_name(fold),
                    tier: fold.rank,
                    cause: LodAttachCause::MissingBaseMesh,
                }
                .into());
            };
            mesh.add_level(geometry, error)
                .map_err(|err| LodAttachError {
                    node: fold.node,
                    mesh: self.lod_fold_mesh_name(fold),
                    tier: fold.rank,
                    cause: LodAttachCause::Geometry(err),
                })?;
            attached_levels += 1;
        }
        let mut parents: Vec<Option<usize>> = (self.nodes.iter())
            .map(|(n, _)| (n.parent as usize).checked_sub(1))
            .collect();
        let mut base_of = vec![None; self.nodes.len()];
        for fold in &plan.folds {
            base_of[fold.node] = Some(fold.base);
        }
        let mut goes = vec![false; self.nodes.len()];
        for fold in plan.folds.iter().chain(&plan.hidden) {
            goes[fold.node] = true;
        }
        for (child, parent) in parents.iter_mut().enumerate() {
            if !goes[child]
                && let Some(base) = parent.and_then(|p| base_of[p])
                && scene
                    .set_parent(resolved[child], Some(resolved[base]))
                    .is_ok()
            {
                *parent = Some(base);
            }
        }
        let mut stays: Vec<bool> = goes.iter().map(|goes| !goes).collect();
        let mut seen = vec![false; self.nodes.len()];
        for node in 0..self.nodes.len() {
            let mut above = stays[node].then_some(node);
            while let Some(node) = above.filter(|&node| !seen[node]) {
                (seen[node], stays[node]) = (true, true);
                above = parents[node];
            }
        }
        for fold in plan.folds.iter().chain(&plan.hidden) {
            let object = resolved[fold.node];
            if stays[fold.node] {
                scene.take::<Mesh>(object);
            } else if scene.contains(object) {
                scene.remove(object)?;
            }
            objects[fold.node] = None;
        }
        for fold in plan.folds.iter().chain(&plan.hidden) {
            resolved[fold.node] = resolved[fold.base];
        }
        Ok(LodInstantiation {
            objects,
            resolved,
            attached_levels,
            plan,
        })
    }
}

impl LodInstantiateOptions<'_> {
    /// Strict geometric error calculation without silent fallback on invalid thresholds or biases.
    pub fn strict_error(&self, rank: usize, radius: f32) -> Result<f32, LodAttachCause> {
        let positive = |x: f32| x.is_finite() && x > 0.;
        if !positive(self.bias) {
            return Err(LodAttachCause::InvalidBias(self.bias));
        }
        let tier = rank.saturating_sub(1);
        let tier_bias = match self.tier_biases.get(tier).copied() {
            Some(b) if positive(b) => b,
            Some(b) => return Err(LodAttachCause::InvalidTierBias(b)),
            None => 1.0,
        };
        let base = match self.thresholds.get(tier).copied() {
            Some(LodTierThreshold::Absolute(e)) if positive(e) => e,
            Some(LodTierThreshold::RelativeToRadius(r)) if positive(r) => r * radius,
            Some(invalid) => return Err(LodAttachCause::InvalidThreshold(invalid)),
            None => 0.02 * radius * (1u32 << tier.min(12)) as f32,
        };
        let error = (base / (self.bias * tier_bias)).max(1e-6);
        if error.is_finite() && error > 0.0 {
            Ok(error)
        } else {
            Err(LodAttachCause::Geometry(GeometryError::InvalidLodError))
        }
    }

    /// Geometric error of the level `rank` of an object with this radius.
    pub fn error(&self, rank: usize, radius: f32) -> f32 {
        let positive = |x: f32| x.is_finite() && x > 0.;
        let or_one = |x: f32| if positive(x) { x } else { 1. };
        let tier = rank.saturating_sub(1);
        let base = match self.thresholds.get(tier).copied() {
            Some(LodTierThreshold::Absolute(e)) if positive(e) => e,
            Some(LodTierThreshold::RelativeToRadius(r)) if positive(r) => r * radius,
            _ => 0.02 * radius * (1u32 << tier.min(12)) as f32,
        };
        // A coarser level is drawn when `error <= budget * distance / scale`, so
        // dividing by a `bias` above one switches to it earlier.
        let bias = or_one(self.bias) * self.tier_biases.get(tier).copied().map_or(1., or_one);
        (base / bias).max(1e-6)
    }
}
