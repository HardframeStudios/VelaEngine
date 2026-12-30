//! Which meshes become levels of detail, by the names of their nodes.
use crate::{skipped_data::TRIANGLE, skipped_data::kinds, vertices::Doc, vertices::Random};
use anyhow::{Context, Result, ensure};
use std::collections::HashSet;
use vela::{
    asset::{Asset, LodInstantiateOptions, LodInstantiation, LodTierThreshold, Node, lod},
    geometry::Mesh,
    glam::{Affine3A, Vec3},
    scene::{Object, Scene},
};
use vela_bake::{Bake, WarningKind, gltf::import};

/// A mesh node: name, the materials of its parts, further JSON such as `children`.
struct Item(&'static str, &'static [usize], &'static str);

/// Triangle `k` is `k + 1` times as large as the first, so sizes tell parts apart.
fn bake(items: &[Item], roots: &str) -> Result<Bake> {
    let mut d = Doc::default();
    let mut meshes = Vec::with_capacity(items.len());
    let mut nodes = Vec::with_capacity(items.len());
    let mut size = 0f32;
    for Item(name, materials, more) in items {
        let mut node = format!(r#""name":"{name}""#);
        if !materials.is_empty() {
            let mut parts = Vec::with_capacity(materials.len());
            for m in *materials {
                size += 1.;
                let p = d.floats(&TRIANGLE.map(|v| v.map(|x| x * size)));
                parts.push(format!(
                    r#"{{"attributes":{{"POSITION":{p}}},"material":{m}}}"#
                ));
            }
            node += &format!(r#","mesh":{}"#, meshes.len());
            meshes.push(format!(r#"{{"primitives":[{}]}}"#, parts.join(",")));
        }
        nodes.push(format!(
            "{{{node}{}{more}}}",
            if more.is_empty() { "" } else { "," }
        ));
    }
    let materials: Vec<_> = [0.1, 0.2, 0.3, 0.1]
        .iter()
        .enumerate()
        // The last one equals the first in all but its name.
        .map(|(i, r)| {
            format!(r#"{{"name":"M{i}","pbrMetallicRoughness":{{"roughnessFactor":{r}}}}}"#)
        })
        .collect();
    import(
        &d.glb(&format!(
            r#""materials":[{}],"meshes":[{}],"nodes":[{}],"scenes":[{{"nodes":[{roots}]}}]"#,
            materials.join(","),
            meshes.join(","),
            nodes.join(",")
        ))?,
        None,
    )
}

/// Which triangle this is, counted from one.
fn number(g: &vela::geometry::Geometry) -> usize {
    (g.bounds().half_size.x / 0.79).round() as usize
}

/// Every drawn mesh with its levels, sorted: `[mesh, level, level, ...]`.
fn drawn(bake: &Bake) -> Result<(Vec<Vec<usize>>, LodInstantiation, Scene)> {
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;
    let mut scene = Scene::new();
    let result =
        asset.instantiate_with_lod_options(&mut scene, LodInstantiateOptions::default())?;
    scene.update_world();
    let mut all: Vec<Vec<usize>> = scene
        .iter::<Mesh>()
        .map(|(_, mesh)| {
            let levels = mesh.lods().map(|(_, g)| number(g));
            std::iter::once(number(mesh.geometry()))
                .chain(levels)
                .collect()
        })
        .collect();
    all.sort();
    ensure!(
        result.resolved.iter().all(|&o| scene.contains(o)),
        "dead handle"
    );
    ensure!(
        result.objects.iter().flatten().all(|&o| scene.contains(o)),
        "dead object"
    );
    ensure!(result.attached_levels == result.plan.folds.len());
    Ok((all, result, scene))
}

type Case = (
    &'static str,
    Vec<Item>,
    &'static str,
    Vec<Vec<usize>>,
    usize,
);

#[test]
fn levels_find_their_base() -> Result<()> {
    let cases: Vec<Case> = vec![
        (
            "bare name",
            vec![Item("T", &[0], ""), Item("T_LOD1", &[0], "")],
            "0,1",
            vec![vec![1, 2]],
            0,
        ),
        (
            "_LOD0",
            vec![Item("T_LOD0", &[0], ""), Item("T_LOD1", &[0], "")],
            "0,1",
            vec![vec![1, 2]],
            0,
        ),
        (
            "prefixes",
            vec![Item("LOD0/T", &[0], ""), Item("LOD1/T", &[0], "")],
            "0,1",
            vec![vec![1, 2]],
            0,
        ),
        (
            "levels first",
            vec![
                Item("T_LOD2", &[0], ""),
                Item("T_LOD1", &[0], ""),
                Item("T_LOD0", &[0], ""),
            ],
            "0,1,2",
            vec![vec![3, 2, 1]],
            0,
        ),
        (
            "a rank is missing",
            vec![Item("T_LOD0", &[0], ""), Item("T_LOD2", &[0], "")],
            "0,1",
            vec![vec![1, 2]],
            0,
        ),
        (
            "the finest is missing",
            vec![
                Item("T_LOD1", &[0], ""),
                Item("T_LOD3", &[0], ""),
                Item("T_LOD2", &[0], ""),
            ],
            "0,1,2",
            vec![vec![1, 3, 2]],
            0,
        ),
        (
            "one level alone",
            vec![Item("T_LOD2", &[0], ""), Item("U", &[0], "")],
            "0,1",
            vec![vec![1], vec![2]],
            0,
        ),
        (
            "bare name and _LOD0",
            vec![
                Item("T_LOD0", &[0], ""),
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], ""),
            ],
            "0,1,2",
            vec![vec![1], vec![2, 3]],
            1,
        ),
        (
            "a rank twice",
            vec![
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], ""),
                Item("T_LOD1", &[0], ""),
            ],
            "0,1,2",
            vec![vec![1, 2], vec![3]],
            1,
        ),
        // Several materials.
        (
            "two materials",
            vec![Item("T", &[0, 1], ""), Item("T_LOD1", &[0, 1], "")],
            "0,1",
            vec![vec![1, 3], vec![2, 4]],
            0,
        ),
        (
            "another order",
            vec![Item("T", &[0, 1], ""), Item("T_LOD1", &[1, 0], "")],
            "0,1",
            vec![vec![1, 4], vec![2, 3]],
            0,
        ),
        (
            "a part less",
            vec![Item("T", &[0, 1], ""), Item("T_LOD1", &[1], "")],
            "0,1",
            vec![vec![1], vec![2, 3]],
            0,
        ),
        (
            "a part more",
            vec![Item("T", &[1], ""), Item("T_LOD1", &[0, 1], "")],
            "0,1",
            vec![vec![1, 3]],
            1,
        ),
        (
            "an atlas",
            vec![Item("T", &[0, 1], ""), Item("T_LOD1", &[2], "")],
            "0,1",
            vec![vec![1], vec![2]],
            1,
        ),
        (
            "a copy of a material",
            vec![Item("T", &[1, 0], ""), Item("T_LOD1", &[3], "")],
            "0,1",
            vec![vec![1], vec![2, 3]],
            0,
        ),
        (
            "another material",
            vec![Item("T", &[0], ""), Item("T_LOD1", &[1], "")],
            "0,1",
            vec![vec![1, 2]],
            1,
        ),
        (
            "one other material of two",
            vec![Item("T", &[0, 1], ""), Item("T_LOD1", &[2, 1], "")],
            "0,1",
            vec![vec![1, 3], vec![2, 4]],
            1,
        ),
        (
            "one material twice",
            vec![Item("T", &[0, 0], ""), Item("T_LOD1", &[0, 0], "")],
            "0,1",
            vec![vec![1, 3], vec![2, 4]],
            0,
        ),
        // Equal names.
        (
            "two parents",
            vec![
                Item("P", &[], r#""children":[1,2]"#),
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], ""),
                Item("Q", &[], r#""children":[4,5]"#),
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], ""),
            ],
            "0,3",
            vec![vec![1, 2], vec![3, 4]],
            0,
        ),
        (
            "only the second has a level",
            vec![
                Item("P", &[], r#""children":[1]"#),
                Item("T", &[0], ""),
                Item("Q", &[], r#""children":[3,5]"#),
                Item("X", &[], r#""children":[4]"#),
                Item("T", &[0], ""),
                Item("Y", &[], r#""children":[6]"#),
                Item("T_LOD1", &[0], ""),
            ],
            "0,2",
            vec![vec![1], vec![2, 3]],
            0,
        ),
        (
            "two under one parent",
            vec![
                Item("T", &[0], ""),
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], ""),
                Item("T_LOD1", &[0], ""),
            ],
            "0,1,2,3",
            vec![vec![1, 3], vec![2, 4]],
            0,
        ),
        (
            "the base in another group",
            vec![
                Item("P", &[], r#""children":[1]"#),
                Item("T", &[0], ""),
                Item("Q", &[], r#""children":[3]"#),
                Item("T_LOD1", &[0], ""),
            ],
            "0,2",
            vec![vec![1, 2]],
            0,
        ),
        // Levels above and below each other, and groups of named meshes.
        (
            "the level is a child",
            vec![
                Item("T", &[0], r#""children":[1]"#),
                Item("T_LOD1", &[0], ""),
            ],
            "0",
            vec![vec![1, 2]],
            0,
        ),
        (
            "the base is a child",
            vec![
                Item("T_LOD1", &[0], r#""children":[1]"#),
                Item("T", &[0], ""),
            ],
            "0",
            vec![vec![2, 1]],
            0,
        ),
        (
            "an empty node of that name",
            vec![
                Item("T", &[], r#""children":[1,2]"#),
                Item("T_LOD0", &[0], ""),
                Item("T_LOD1", &[0], ""),
            ],
            "0",
            vec![vec![1, 2]],
            0,
        ),
        (
            "groups",
            vec![
                Item("T_LOD0", &[], r#""children":[1,2]"#),
                Item("Trunk", &[0], r#""translation":[0.3,1,0]"#),
                Item("Leaves", &[1], r#""scale":[2,2,2]"#),
                Item("T_LOD1", &[], r#""children":[4,5]"#),
                Item("Leaves.001", &[1], r#""scale":[2,2,2]"#),
                Item("Trunk.001", &[0], r#""translation":[0.3,1,0]"#),
            ],
            "0,3",
            vec![vec![1, 4], vec![2, 3]],
            0,
        ),
        // Placement.
        (
            "side by side",
            vec![
                Item("T", &[0], r#""scale":[2,2,2]"#),
                Item("T_LOD1", &[0], r#""scale":[2,2,2],"translation":[90,0,3]"#),
            ],
            "0,1",
            vec![vec![1, 2]],
            0,
        ),
        (
            "another size",
            vec![
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], r#""scale":[0.01,0.01,0.01]"#),
            ],
            "0,1",
            vec![vec![1]],
            1,
        ),
        (
            "turned",
            vec![
                Item("T", &[0], ""),
                Item("T_LOD1", &[0], r#""rotation":[0,0.0499792,0,0.9987503]"#),
            ],
            "0,1",
            vec![vec![1]],
            1,
        ),
        (
            "a parent makes up for the size",
            vec![
                Item("P", &[], r#""scale":[4,4,4],"children":[1]"#),
                Item("T", &[0], ""),
                Item("Q", &[], r#""scale":[2,2,2],"children":[3]"#),
                Item("T_LOD1", &[0], r#""scale":[2,2,2]"#),
            ],
            "0,2",
            vec![vec![1, 2]],
            0,
        ),
        (
            "moved within the object, far away",
            vec![
                Item("P", &[], r#""translation":[3e6,0,-7e5],"children":[1,3,5]"#),
                Item("T_LOD0", &[], r#""children":[2]"#),
                Item("A", &[0], r#""translation":[0.31,0.2,0]"#),
                Item("T_LOD1", &[], r#""children":[4]"#),
                Item("B", &[0], r#""translation":[0.31,0.2,0]"#),
                Item("T_LOD2", &[], r#""children":[6]"#),
                Item("C", &[0], r#""translation":[0.37,0.2,0]"#),
            ],
            "0",
            vec![vec![1, 2]],
            1,
        ),
    ];
    for (name, items, roots, expected, warnings) in cases {
        let bake = bake(&items, roots).context(name)?;
        let (all, result, _) = drawn(&bake).context(name)?;
        ensure!(
            all == expected,
            "{name}: drawn {all:?}, expected {expected:?}, {:?}",
            result.plan
        );
        ensure!(
            kinds(&bake) == vec![WarningKind::Lod; warnings],
            "{name}: {:?}",
            bake.warnings
        );
    }
    Ok(())
}

/// Two parts may share one geometry, so only the material tells them apart.
#[test]
fn parts_with_a_shared_geometry_match_by_material() -> Result<()> {
    let mut d = Doc::default();
    let [fine, coarse] = [1., 2.].map(|s| d.floats(&TRIANGLE.map(|v| v.map(|x| x * s))));
    let part =
        |p: usize, m: usize| format!(r#"{{"attributes":{{"POSITION":{p}}},"material":{m}}}"#);
    let bake = import(
        &d.glb(&format!(
            r#""materials":[{{"pbrMetallicRoughness":{{"roughnessFactor":0.3}}}},{{}}],
            "meshes":[{{"primitives":[{},{}]}},{{"primitives":[{}]}},{{"primitives":[{},{}]}}],
            "nodes":[{{"mesh":0,"name":"T"}},{{"mesh":1,"name":"T_LOD1"}},{{"mesh":2,"name":"T_LOD2"}}],"scenes":[{{"nodes":[0,1,2]}}]"#,
            part(fine, 0), part(fine, 1), part(coarse, 1), part(coarse, 1), part(coarse, 0),
        ))?,
        None,
    )?;
    ensure!(bake.geometries.len() == 2 && bake.warnings.is_empty());
    let (_, _, scene) = drawn(&bake)?;
    let mut levels: Vec<_> = scene
        .iter::<Mesh>()
        .map(|(_, mesh)| (mesh.material.roughness, mesh.lods().count()))
        .collect();
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    ensure!(levels == [(0.3, 1), (1., 2)], "{levels:?}");
    Ok(())
}

/// Children of a folded level stay, and all parts of an object switch together.
#[test]
fn folding_keeps_children_and_one_distance() -> Result<()> {
    let bake = bake(
        &[
            Item("T", &[0, 1], ""),
            Item("T_LOD1", &[1, 0], r#""children":[2]"#),
            Item("Nest", &[2], r#""translation":[0,2,0]"#),
            Item("Low_LOD1", &[0], r#""translation":[5,0,0],"children":[4]"#),
            Item("Branch", &[], r#""translation":[0,3,0],"children":[5]"#),
            Item("Low", &[0], ""),
        ],
        "0,1,3",
    )?;
    let (all, result, scene) = drawn(&bake)?;
    ensure!(
        all == [vec![1, 4], vec![2, 3], vec![5], vec![7, 6]],
        "{all:?}"
    );
    let at = |name: &str| -> Result<Vec3> {
        let id: Object = scene
            .get_object_by_name(name)
            .with_context(|| name.to_owned())?;
        Ok(scene.world_matrix(id).context("world")?.translation.into())
    };
    ensure!(at("Nest")? == Vec3::new(0., 2., 0.));
    // The base hangs below its own level and must neither vanish nor move.
    ensure!(at("Low")? == Vec3::new(5., 3., 0.));
    let distinct: HashSet<_> = result.objects.iter().flatten().collect();
    ensure!(distinct.len() == result.objects.iter().flatten().count());

    let errors: HashSet<u32> = scene
        .iter::<Mesh>()
        .filter(|(_, mesh)| number(mesh.geometry()) <= 2)
        .flat_map(|(_, mesh)| {
            mesh.lods()
                .map(|(error, _)| error.to_bits())
                .collect::<Vec<_>>()
        })
        .collect();
    // The larger part decides, although the smaller one is folded last.
    let largest = scene
        .iter::<Mesh>()
        .filter(|(_, mesh)| number(mesh.geometry()) <= 2)
        .map(|(_, mesh)| mesh.geometry().bounds().half_size.length())
        .fold(0f32, f32::max);
    ensure!(
        errors == HashSet::from([(0.02 * largest).to_bits()]),
        "parts switch apart from each other"
    );
    Ok(())
}

/// The largest number a rank can have is an ordinary name, like any larger one.
#[test]
fn ranks_past_the_number_range_are_ordinary_names() -> Result<()> {
    for (rank, levels) in [
        (usize::MAX.to_string(), 0),
        (format!("{}0", usize::MAX), 0),
        ((usize::MAX - 1).to_string(), 1),
    ] {
        let mut bake = bake(&[Item("T", &[0], ""), Item("U", &[0], "")], "0,1")?;
        bake.nodes[1].1 = format!("T_LOD{rank}");
        bake.report_levels();
        let (all, result, _) = drawn(&bake)?;
        ensure!(result.attached_levels == levels, "{rank}: {all:?}");
        ensure!(all.len() == 2 - levels && bake.warnings.is_empty());
    }
    Ok(())
}

/// Whatever the tree looks like, only meshes that the plan names leave the scene.
#[test]
fn no_mesh_vanishes_without_a_word() -> Result<()> {
    const NAMES: [&str; 14] = [
        "A", "A_LOD0", "A_LOD1", "A_LOD1", "A_LOD2", "B", "B_LOD1", "B_LOD2", "C_LOD0", "C_LOD1",
        "LOD2/C", "Kid", "Kid", "",
    ];
    const MESHES: usize = 40;
    let mut random = Random(77);
    let template = bake(
        &[Item("T", &[0; MESHES], ""), Item("U", &[0, 1, 2], "")],
        "0,1",
    )?;
    let part = template
        .nodes
        .iter()
        .find(|(n, _)| n.geometry != 0)
        .context("part")?
        .0;
    let mut kept_empty = 0;
    for case in 0..400 {
        let mut nodes: Vec<(Node, String)> = Vec::with_capacity(MESHES);
        let mut meshes = 0;
        for _ in 0..2 + random.below(11) {
            let head = nodes.len() as u32;
            // Deep trees as often as wide ones.
            let parent = match random.below(4) {
                0 => 0,
                1 => random.below(nodes.len() + 1) as u32,
                _ => head,
            };
            let mut add = |parent, name: &str, scale: f32, material| {
                meshes += u32::from(material != 0);
                let node = Node {
                    parent,
                    translation: [head as f32, 0.7, -0.3],
                    scale: [scale; 3],
                    geometry: if material == 0 { 0 } else { meshes },
                    material,
                    ..part
                };
                nodes.push((node, name.into()));
            };
            let scale = random.pick(&[1., 1., 1., 1.7]);
            let materials = 1 + random.below(2) as u32;
            match random.below(5) {
                0 => add(parent, random.pick(&NAMES), scale, 0),
                1 => {
                    add(parent, random.pick(&NAMES), scale, 0);
                    for _ in 0..1 + random.below(3) {
                        add(head + 1, "", 1., 1 + random.below(3) as u32);
                    }
                }
                _ => add(parent, random.pick(&NAMES), scale, materials),
            }
        }
        if meshes == 0 {
            continue;
        }
        let mut bake = bake_like(&template);
        bake.nodes = nodes;
        let bytes = bake.encode()?;
        let asset = Asset::read(&bytes)?;
        let mut plain = Scene::new();
        let originals = asset.instantiate(&mut plain)?;
        plain.update_world();
        let (_, result, scene) = drawn(&bake).with_context(|| format!("case {case}"))?;
        let names: Vec<_> = (bake.nodes.iter())
            .map(|(n, name)| (n.parent, name.clone()))
            .collect();
        let context = || format!("case {case}: {names:?} {:?}", result.plan);
        let gone: HashSet<usize> = (result.plan.folds.iter())
            .chain(&result.plan.hidden)
            .map(|f| f.node)
            .collect();
        let linear = |scene: &Scene, id: Object| -> Result<Affine3A> {
            let mut m = scene.world_matrix(id).context("world")?;
            m.translation = Vec3::ZERO.into();
            Ok(m)
        };
        let mut drawn_meshes = 0;
        for (i, (n, _)) in bake.nodes.iter().enumerate() {
            if gone.contains(&i) {
                ensure!(result.objects[i].is_none(), "{}", context());
                continue;
            }
            let id = result.objects[i].with_context(context)?;
            ensure!(id == result.resolved[i]);
            if n.geometry == 0 {
                continue;
            }
            drawn_meshes += 1;
            let mesh = scene.get::<Mesh>(id).with_context(context)?;
            ensure!(
                number(mesh.geometry()) == n.geometry as usize,
                "{}",
                context()
            );
            // It may have moved along with a level, but not turned or grown.
            ensure!(
                linear(&scene, id)?.abs_diff_eq(linear(&plain, originals[i])?, 1e-3),
                "{}: node {i} changed size",
                context()
            );
        }
        ensure!(
            scene.iter::<Mesh>().count() == drawn_meshes,
            "{}",
            context()
        );
        for fold in &result.plan.folds {
            let mesh = scene
                .get::<Mesh>(result.resolved[fold.node])
                .with_context(context)?;
            let level = bake.nodes[fold.node].0.geometry as usize;
            ensure!(
                mesh.lods().any(|(_, g)| number(g) == level),
                "{}",
                context()
            );
        }
        kept_empty += usize::from(scene.len() > bake.nodes.len() - gone.len());
        bake.report_levels();
        let recolored = result
            .plan
            .folds
            .iter()
            .filter(|f| !f.same_material)
            .count();
        ensure!(
            bake.warnings.len() == result.plan.hidden.len() + result.plan.stray.len() + recolored,
            "{}",
            context()
        );
    }
    ensure!(
        kept_empty > 10,
        "only {kept_empty} trees kept an empty level"
    );
    Ok(())
}

/// Everything but the nodes and the warnings.
fn bake_like(template: &Bake) -> Bake {
    Bake {
        profile: template.profile,
        materials: template.materials.clone(),
        material_names: template.material_names.clone(),
        geometries: template.geometries.clone(),
        ..Bake::default()
    }
}

/// A base two levels below its own chain: removing the upper level took it along.
#[test]
fn a_chain_of_levels_keeps_the_base_at_its_end() -> Result<()> {
    let bake = bake(
        &[
            Item("A", &[0], ""),
            Item("A_LOD1", &[0], r#""children":[2]"#),
            Item("B_LOD1", &[0], r#""children":[3]"#),
            Item("B", &[0, 1], ""),
        ],
        "0,1",
    )?;
    let (all, result, _) = drawn(&bake)?;
    ensure!(all == [vec![1, 2], vec![4, 3], vec![5]], "{all:?}");
    ensure!(result.plan.folds.len() == 2);
    Ok(())
}

/// Once its children have moved to the base, nothing of a level is left.
#[test]
fn a_level_without_children_of_its_own_is_removed() -> Result<()> {
    let bake = bake(
        &[
            Item("T", &[0], ""),
            Item("T_LOD1", &[0], r#""children":[2]"#),
            Item("Kid", &[0], ""),
        ],
        "0,1",
    )?;
    let (all, _, scene) = drawn(&bake)?;
    ensure!(all == [vec![1, 2], vec![3]], "{all:?}");
    ensure!(scene.len() == 2, "{} nodes", scene.len());
    Ok(())
}

/// `plan` takes nodes from anywhere. A parent that is no earlier node is none.
#[test]
fn a_plan_of_broken_trees_treats_them_as_roots() -> Result<()> {
    let bake = bake(&[Item("T", &[0], "")], "0")?;
    let part = bake.nodes[0].0;
    let mut random = Random(5);
    for _ in 0..2000 {
        let mut nodes: Vec<(Node, &str)> = (0..1 + random.below(9))
            .map(|_| {
                let name = random.pick(&["T", "T_LOD1", "T_LOD0", "U_LOD1", "", "U"]);
                let parent = random.pick(&[0, 1, 2, 3, 5, 8, 9, 10, 100_001, u32::MAX]);
                let geometry = random.below(2) as u32;
                let node = Node {
                    parent,
                    geometry,
                    ..part
                };
                (node, name)
            })
            .collect();
        let broken = lod::plan(&nodes, &bake.materials);
        for (i, (n, _)) in nodes.iter_mut().enumerate() {
            if n.parent as usize > i {
                n.parent = 0;
            }
        }
        ensure!(broken == lod::plan(&nodes, &bake.materials), "{nodes:?}");
    }
    Ok(())
}

/// The rules of `plan`, written down without regard to cost.
fn slow_plan(nodes: &[(Node, String)]) -> Vec<(usize, usize)> {
    // One mesh per node and one material: (level, base) in the order of matching.
    let head = |i: usize| -> Option<(&str, usize)> {
        let name = nodes[i].1.as_str();
        (nodes[i].0.geometry != 0).then(|| match name.split_once("_LOD") {
            Some((base, rank)) => (base, rank.parse::<usize>().map_or(0, |r| r + 1)),
            None => (name, 0),
        })
    };
    let above = |mut i: usize| {
        let mut path = vec![i + 1];
        while i != usize::MAX {
            let parent = nodes[i].0.parent as usize;
            path.push(parent);
            i = parent.wrapping_sub(1);
        }
        path
    };
    let paths: Vec<Vec<usize>> = (0..nodes.len()).map(above).collect();
    let mut folds: Vec<(usize, usize)> = Vec::with_capacity(nodes.len());
    let mut settled: HashSet<usize> = HashSet::with_capacity(nodes.len());
    // Every node as the common parent, the deepest first, the scene last.
    for scope in (0..=nodes.len()).rev() {
        let inside = |i: usize| paths[i].contains(&scope);
        for level in 0..nodes.len() {
            let Some((name, grade)) =
                head(level).filter(|_| inside(level) && !settled.contains(&level))
            else {
                continue;
            };
            let same = |i: usize| head(i).filter(|(n, _)| *n == name).map(|(_, g)| g);
            let finest = (0..nodes.len()).filter_map(same).min().unwrap_or(0).max(1);
            if grade <= finest {
                continue;
            }
            let mut bases: Vec<(usize, usize)> = (0..nodes.len())
                .filter(|&i| inside(i))
                .filter_map(|i| Some((same(i)?, i)))
                .filter(|&(g, _)| g <= finest)
                .collect();
            bases.sort_unstable();
            if bases.is_empty() {
                continue;
            }
            settled.insert(level);
            let taken =
                |base: usize| (folds.iter()).any(|&(l, b)| b == base && same(l) == Some(grade));
            if let Some(&(_, base)) = bases.iter().find(|&&(_, base)| !taken(base)) {
                folds.push((level, base));
            }
        }
    }
    folds.sort_unstable();
    folds
}

#[test]
fn a_plan_follows_the_rules_in_any_tree() -> Result<()> {
    let bake = bake(&[Item("T", &[0], "")], "0")?;
    let part = bake.nodes[0].0;
    let mut random = Random(31);
    let mut folds = 0;
    for _ in 0..1500 {
        let names = [
            "T", "T", "T_LOD0", "T_LOD1", "T_LOD1", "T_LOD1", "T_LOD2", "T_LOD5", "x",
        ];
        let nodes: Vec<(Node, String)> = (0..3 + random.below(22))
            .map(|i| {
                let any = random.below(i + 1);
                let parent = random.pick(&[0, i, any]) as u32;
                let geometry = u32::from(random.below(5) != 0);
                let node = Node {
                    parent,
                    geometry,
                    ..part
                };
                (node, random.pick(&names).into())
            })
            .collect();
        // Empty nodes own the meshes below them, which `slow_plan` leaves out.
        if (nodes.iter()).any(|(n, name)| n.geometry == 0 && name != "x") {
            continue;
        }
        let plan = lod::plan(&nodes, &bake.materials);
        let found: Vec<_> = plan.folds.iter().map(|f| (f.node, f.base)).collect();
        ensure!(found == slow_plan(&nodes), "{nodes:?}");
        folds += found.len();
    }
    ensure!(folds > 500, "{folds}");
    Ok(())
}

/// Sizes at which a scan per level would take minutes.
#[test]
fn large_assets_are_planned_without_scans() -> Result<()> {
    const COUNT: usize = 60_000;
    let bake = bake(&[Item("T", &[0], "")], "0")?;
    let part = bake.nodes[0].0;
    let plan = |shape: &dyn Fn(usize) -> (u32, u32, String)| {
        let nodes: Vec<_> = (0..COUNT)
            .map(|i| {
                let (parent, material, name) = shape(i);
                (
                    Node {
                        parent,
                        material,
                        ..part
                    },
                    name,
                )
            })
            .collect();
        lod::plan(&nodes, &bake.materials)
    };
    let last = COUNT - 1;
    // One base with a level of every rank.
    let ranks = plan(&|i| (0, 1, format!("T_LOD{i}")));
    ensure!(ranks.folds.len() == last && ranks.folds.iter().all(|f| f.base == 0));
    // A chain that adds a base and a level at every step.
    let chain = plan(&|i| (i as u32, 1, if i % 2 == 0 { "T_LOD1" } else { "T" }.into()));
    ensure!(chain.folds.len() == COUNT / 2 && chain.stray.is_empty());
    // Many bases below one node, their levels one by one further up.
    let half = COUNT / 2;
    let climb = plan(&|i| match i {
        _ if i < half => (i as u32, 1, "x".into()),
        _ if i % 3 == 0 => ((i - half + 1) as u32, 1, "T_LOD1".into()),
        _ => (half as u32, 1, "T".into()),
    });
    ensure!(climb.folds.len() == COUNT / 6, "{}", climb.folds.len());
    // A base of many parts and as many levels of one part.
    let parts = plan(&|i| match i {
        0 => (0, 1, "T".into()),
        _ if i < half => (1, 1, String::new()),
        _ => (0, 1, format!("T_LOD{i}")),
    });
    ensure!(parts.folds.len() == COUNT - half);
    Ok(())
}

#[test]
fn thresholds_follow_the_rank() -> Result<()> {
    let options = LodInstantiateOptions {
        thresholds: &[
            LodTierThreshold::Absolute(0.7),
            LodTierThreshold::RelativeToRadius(0.3),
            LodTierThreshold::Absolute(f32::NAN),
        ],
        bias: 1.6,
        tier_biases: &[0.5, f32::INFINITY],
    };
    for (rank, expected) in [
        (1, 0.7 / (1.6 * 0.5)),
        (2, 0.3 * 3.1 / 1.6),
        (3, 0.02 * 3.1 * 4. / 1.6),
        (4, 0.02 * 3.1 * 8. / 1.6),
    ] {
        let error = options.error(rank, 3.1);
        ensure!(
            (error - expected).abs() < 1e-6,
            "rank {rank}: {error}, not {expected}"
        );
    }
    Ok(())
}

/// Names without a level leave the asset as it is.
#[test]
fn ordinary_names_are_left_alone() -> Result<()> {
    let bake = bake(
        &[
            Item("T", &[0, 1], ""),
            Item("T", &[0], ""),
            Item("T_LOD0", &[0], ""),
            Item("LODGE", &[0], ""),
            Item("T_LOD", &[0], ""),
            Item("T_LOD1x", &[0], ""),
            Item("_LOD1", &[0], ""),
            Item("", &[0], ""),
        ],
        "0,1,2,3,4,5,6,7",
    )?;
    let (all, result, _) = drawn(&bake)?;
    ensure!(
        all.len() == 9 && all.iter().all(|m| m.len() == 1),
        "{all:?}"
    );
    ensure!(result.plan == Default::default() && bake.warnings.is_empty());
    ensure!(result.objects.iter().all(Option::is_some));
    Ok(())
}

#[test]
fn strict_lod_instantiation_reports_mesh_tier_and_cause_without_mutating_scene() -> Result<()> {
    use vela::asset::{
        LodAttachCause, LodInstantiateError, LodInstantiateOptions, LodTierThreshold,
    };

    let bake = bake(
        &[
            Item("Door", &[0], ""),
            Item("Door_LOD2", &[0], ""),
            Item("Door_LOD1", &[0], ""),
        ],
        "0,1,2",
    )?;
    let bytes = bake.encode()?;
    let asset = Asset::read(&bytes)?;

    // 1. Invalid negative custom threshold identifies exact mesh name, tier 1, and cause.
    let mut scene = Scene::new();
    let bad = asset.instantiate_with_lod_options_strict(
        &mut scene,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(-0.5),
                LodTierThreshold::Absolute(2.0),
            ],
            ..Default::default()
        },
    );
    match bad {
        Err(LodInstantiateError::Attach(err)) => {
            ensure!(
                err.mesh == "Door_LOD1",
                "expected Door_LOD1, got {}",
                err.mesh
            );
            ensure!(err.tier == 1, "expected tier 1, got {}", err.tier);
            ensure!(matches!(err.cause, LodAttachCause::InvalidThreshold(_)));
        }
        other => anyhow::bail!("expected Attach InvalidThreshold error, got {other:?}"),
    }
    ensure!(
        scene.is_empty(),
        "failed strict instantiation must not mutate scene"
    );

    // 2. Non-increasing custom thresholds (LOD2 <= LOD1) report tier 2 and Door_LOD2 even when
    // Door_LOD2 appears before Door_LOD1 in node order.
    let mut scene = Scene::new();
    let non_inc = asset.instantiate_with_lod_options_strict(
        &mut scene,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(1.0),
                LodTierThreshold::Absolute(0.5),
            ],
            ..Default::default()
        },
    );
    match non_inc {
        Err(LodInstantiateError::Attach(err)) => {
            ensure!(
                err.mesh == "Door_LOD2",
                "expected Door_LOD2, got {}",
                err.mesh
            );
            ensure!(err.tier == 2, "expected tier 2, got {}", err.tier);
            ensure!(matches!(
                err.cause,
                LodAttachCause::NonIncreasingThreshold {
                    previous_tier: 1,
                    ..
                }
            ));
        }
        other => anyhow::bail!("expected Attach NonIncreasingThreshold error, got {other:?}"),
    }
    ensure!(
        scene.is_empty(),
        "failed strict instantiation must not mutate scene"
    );

    // 3. Valid strictly increasing thresholds succeed and attach all planned folds.
    let mut scene = Scene::new();
    let ok = asset.instantiate_with_lod_options_strict(
        &mut scene,
        LodInstantiateOptions {
            thresholds: &[
                LodTierThreshold::Absolute(0.25),
                LodTierThreshold::Absolute(1.0),
            ],
            ..Default::default()
        },
    )?;
    ensure!(ok.attached_levels == ok.plan.folds.len());
    ensure!(ok.attached_levels == 2);
    Ok(())
}
