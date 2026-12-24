//! Which meshes become levels of detail, by the names of their nodes.
use crate::{skipped_data::TRIANGLE, skipped_data::kinds, vertices::Doc};
use anyhow::{Context, Result, ensure};
use std::collections::HashSet;
use vela::{
    asset::{Asset, LodInstantiateOptions, LodInstantiation, LodTierThreshold},
    geometry::Mesh,
    glam::Vec3,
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
