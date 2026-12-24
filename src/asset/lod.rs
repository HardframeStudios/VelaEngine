//! Discrete levels of detail, recognised by node names.
//!
//! `<base>_LOD1`, `<base>.LOD1` (or lower case) and `LOD1/<base>` are levels of the
//! node `<base>` or `<base>_LOD0`. [`plan`] decides which mesh becomes a level of
//! which; it needs no scene, so the baker reports the same result it gets at run time.
use super::{AssetData, Node, Surface};
use crate::{
    geometry::Mesh,
    scene::{Object, Scene, SceneError},
};
use glam::{Affine3A, Quat, Vec3, Vec3A};
use std::collections::{HashMap, HashSet, hash_map::Entry};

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
struct Group<'a> {
    node: usize,
    name: &'a str,
    /// 0 for the bare name, 1 for `_LOD0`, 2 for `_LOD1`, ...
    grade: usize,
    parts: Vec<usize>,
    /// Ranks this group has levels for.
    ranks: Vec<usize>,
}

/// Groups below one node that still look for each other, by name.
#[derive(Default)]
struct Scope<'a> {
    open: HashMap<&'a str, [Vec<usize>; 2]>,
    /// Names that got a new group since they were last matched.
    touched: Vec<&'a str>,
}
impl<'a> Scope<'a> {
    fn add(&mut self, name: &'a str, [bases, levels]: [Vec<usize>; 2]) {
        match self.open.entry(name) {
            Entry::Vacant(entry) => {
                entry.insert([bases, levels]);
            }
            Entry::Occupied(mut entry) => {
                let [b, l] = entry.get_mut();
                b.extend(bases);
                l.extend(levels);
                self.touched.push(name);
            }
        }
    }
    /// Moves the smaller map into the larger one, so deep trees stay cheap.
    fn merge(&mut self, mut other: Self) {
        if self.open.len() < other.open.len() {
            std::mem::swap(self, &mut other);
        }
        self.touched.append(&mut other.touched);
        for (name, groups) in other.open {
            self.add(name, groups);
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
/// - An object is the mesh of the named node, else its unnamed mesh children (the
///   parts of a mesh with several materials), else all meshes below it.
/// - Parts match by material. Those left over match in order if both objects have
///   as many parts.
/// - The offset between the named nodes is taken for a layout and ignored.
///
/// Takes any `nodes`: one whose parent is not an earlier node counts as a root.
pub fn plan<N: AsRef<str>>(nodes: &[(Node, N)], materials: &[Surface]) -> LodPlan {
    let mut plan = LodPlan::default();
    let wanted: HashSet<&str> = nodes
        .iter()
        .filter_map(|(_, name)| Some(parse_lod_carrier_name(name.as_ref())?.0))
        .collect();
    if wanted.is_empty() {
        return plan;
    }
    let mut groups = collect_groups(nodes, &wanted);
    let places = placements(nodes, &groups);
    let mut finest: HashMap<&str, usize> = HashMap::with_capacity(wanted.len());
    for g in groups.iter().filter(|g| !g.parts.is_empty()) {
        finest
            .entry(g.name)
            .and_modify(|grade| *grade = g.grade.min(*grade))
            .or_insert(g.grade);
    }
    let materials = distinct(materials);

    // Children come after their parents, so walking backwards completes every
    // subtree before the node above it: the closest pairs meet first.
    let mut scopes: Vec<Option<Box<Scope<'_>>>> = Vec::with_capacity(nodes.len() + 1);
    scopes.resize_with(nodes.len() + 1, || None);
    let mut next = groups.len();
    for i in (0..=nodes.len()).rev() {
        let mut scope = scopes[i].take();
        if let Some(g) = next.checked_sub(1).filter(|&g| groups[g].node + 1 == i) {
            next = g;
            let Group { name, grade, .. } = groups[g];
            if !groups[g].parts.is_empty() {
                let is_base = finest.get(name).is_some_and(|&f| grade <= f.max(1));
                let entry = if is_base {
                    [vec![g], Vec::new()]
                } else {
                    [Vec::new(), vec![g]]
                };
                scope.get_or_insert_default().add(name, entry);
            }
        }
        let Some(mut scope) = scope else { continue };
        for name in std::mem::take(&mut scope.touched) {
            let Some([bases, levels]) = scope.open.get_mut(name) else {
                continue;
            };
            if bases.is_empty() || levels.is_empty() {
                continue;
            }
            bases.sort_unstable_by_key(|&g| (groups[g].grade, g));
            levels.sort_unstable();
            // Per rank, the bases in front of this one are taken.
            let mut free: HashMap<usize, usize> = HashMap::with_capacity(4);
            for level in levels.drain(..) {
                let rank = groups[level].grade - 1;
                let at = free.entry(rank).or_default();
                *at += bases[*at..]
                    .iter()
                    .take_while(|&&b| groups[b].ranks.contains(&rank))
                    .count();
                let Some(&base) = bases.get(*at) else {
                    plan.stray.extend(&groups[level].parts);
                    continue;
                };
                groups[base].ranks.push(rank);
                match_parts(
                    nodes,
                    [&groups[base], &groups[level]],
                    &places,
                    &materials,
                    &mut plan,
                );
            }
        }
        // Slot 0 stands for the scene.
        if let Some(node) = i.checked_sub(1) {
            let parent = parent_of(nodes, node).map_or(0, |parent| parent + 1);
            match &mut scopes[parent] {
                Some(above) => above.merge(*scope),
                empty => *empty = Some(scope),
            }
        }
    }
    // `X` next to `X_LOD0`: both claim to be the finest one.
    let bare: HashSet<(Option<usize>, &str)> = groups
        .iter()
        .filter(|g| g.grade == 0 && !g.parts.is_empty())
        .map(|g| (parent_of(nodes, g.node), g.name))
        .collect();
    for g in groups.iter().filter(|g| g.grade == 1 && g.ranks.is_empty()) {
        if bare.contains(&(parent_of(nodes, g.node), g.name)) {
            plan.stray.extend(&g.parts);
        }
    }
    plan.folds.sort_unstable_by_key(|f| f.node);
    plan.hidden.sort_unstable_by_key(|f| f.node);
    plan.stray.sort_unstable();
    plan
}

/// Groups in node order.
fn collect_groups<'a, N: AsRef<str>>(
    nodes: &'a [(Node, N)],
    wanted: &HashSet<&'a str>,
) -> Vec<Group<'a>> {
    let mut groups: Vec<Group<'a>> = Vec::with_capacity(wanted.len() * 2);
    // Group above each node, plus one.
    let mut owner = vec![0usize; nodes.len()];
    for (i, (n, name)) in nodes.iter().enumerate() {
        let name = name.as_ref();
        let head = parse_lod_carrier_name(name)
            .or_else(|| parse_ranked(name, 0))
            .map(|(base, rank)| (base, rank + 1))
            .filter(|(base, _)| wanted.contains(base))
            .or_else(|| wanted.contains(name).then_some((name, 0)));
        if let Some((name, grade)) = head {
            groups.push(Group {
                node: i,
                name,
                grade,
                parts: Vec::with_capacity(1),
                ranks: Vec::new(),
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
    }
    groups
}

/// Placement of each node relative to the named node above it, but rotated and
/// scaled as in the world. Never holds a world position, which would cost
/// precision far from the origin.
fn placements<N>(nodes: &[(Node, N)], groups: &[Group<'_>]) -> Vec<Affine3A> {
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
fn distinct(materials: &[Surface]) -> Vec<usize> {
    let mut first: HashMap<&[u8], usize> = HashMap::with_capacity(materials.len());
    materials
        .iter()
        .enumerate()
        .map(|(i, m)| *first.entry(bytemuck::bytes_of(m)).or_insert(i))
        .collect()
}

fn match_parts<N>(
    nodes: &[(Node, N)],
    [base, level]: [&Group<'_>; 2],
    places: &[Affine3A],
    materials: &[usize],
    plan: &mut LodPlan,
) {
    let material = |i: usize| {
        let id = (nodes[i].0.material as usize).wrapping_sub(1);
        materials.get(id).copied().unwrap_or(id)
    };
    let mut free: HashMap<usize, Vec<usize>> = HashMap::with_capacity(base.parts.len());
    for &part in base.parts.iter().rev() {
        free.entry(material(part)).or_default().push(part);
    }
    let pairs: Vec<Option<usize>> = level
        .parts
        .iter()
        .map(|&part| free.get_mut(&material(part))?.pop())
        .collect();
    let mut rest: Vec<usize> = if base.parts.len() == level.parts.len() {
        free.into_values().flatten().collect()
    } else {
        Vec::new()
    };
    rest.sort_unstable();
    let mut rest = rest.into_iter();
    for (&node, pair) in level.parts.iter().zip(pairs) {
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
        for fold in &plan.folds {
            let geometry = self.geometries[(self.nodes[fold.node].0.geometry - 1) as usize].clone();
            let radius = radii.get(&fold.object).copied().unwrap_or(1e-4);
            let error = options.error(fold.rank, radius);
            if let Some(mesh) = scene.get_mut::<Mesh>(resolved[fold.base])
                && mesh.add_level(geometry, error).is_ok()
            {
                attached_levels += 1;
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

impl LodInstantiateOptions<'_> {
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
