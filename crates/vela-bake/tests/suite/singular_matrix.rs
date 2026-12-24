//! A node matrix that flattens an axis places the mesh like the matrix itself.
use crate::{skipped_data::TRIANGLE, vertices::Doc, vertices::Random};
use anyhow::{Context, Result, ensure};
use vela::glam::{Mat4, Quat, Vec3};
use vela_bake::gltf::import;

pub fn uneven(random: &mut Random) -> f32 {
    random.below(20_011) as f32 / 10_000. - 1.
}

fn scene(d: &Doc, p: usize, nodes: &str) -> Result<Vec<u8>> {
    d.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}}}}]}}],"nodes":[{nodes}],"scenes":[{{"nodes":[0]}}]"#
    ))
}

/// Every combination of flat, tiny, mirrored and ordinary axes.
#[test]
fn flat_matrices_survive_the_import() -> Result<()> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let mut random = Random(41);
    for case in 0..4 * 4 * 4 * 3 {
        let q = Quat::from_xyzw(
            uneven(&mut random),
            uneven(&mut random),
            uneven(&mut random),
            uneven(&mut random) + 1.2,
        )
        .normalize();
        let size = [case % 4, case / 4 % 4, case / 16 % 4].map(|kind| {
            let size = 0.13 + uneven(&mut random).abs() * 3.;
            [0., size, -size, size * 1e-30][kind]
        });
        let at = Vec3::new(uneven(&mut random) * 7., uneven(&mut random), 3.);
        let matrix = Mat4::from_scale_rotation_translation(size.into(), q, at);
        let source = scene(
            &d,
            p,
            &format!(r#"{{"mesh":0,"matrix":{:?}}}"#, matrix.to_cols_array()),
        )?;
        let check = |name: &str, scale: Vec3, rotation: Quat, translation: Vec3| {
            let back = Mat4::from_scale_rotation_translation(scale, rotation, translation);
            ensure!(rotation.is_normalized(), "{name} {size:?}: {rotation}");
            for (a, b) in [
                (matrix.x_axis, back.x_axis),
                (matrix.y_axis, back.y_axis),
                (matrix.z_axis, back.z_axis),
                (matrix.w_axis, back.w_axis),
            ] {
                // Relative to the axis itself, so a lost tiny axis shows too.
                let side = a.abs().max_element();
                ensure!(
                    (a - b).abs().max_element() <= side * 3e-6,
                    "{name} {size:?}: {a} became {b}"
                );
            }
            Ok(())
        };
        let context = || format!("axes {size:?}");
        let node = import(&source, None).with_context(context)?.nodes[0].0;
        check(
            "scene",
            node.scale.into(),
            Quat::from_array(node.rotation),
            node.translation.into(),
        )?;
        #[cfg(feature = "animation")]
        {
            let asset = vela_bake::animation::import(&source, None).with_context(context)?;
            let rest = asset.skeleton.joints[0].rest;
            check("joint", rest.scale, rest.rotation, rest.translation)?;
        }
    }
    Ok(())
}

#[test]
fn a_matrix_past_the_number_range_is_an_error() -> Result<()> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    for axis in 0..3 {
        let mut matrix = Mat4::from_scale(Vec3::new(1.3, 0., 0.7)).to_cols_array();
        matrix[axis * 4] = 3e38;
        matrix[axis * 4 + 1] = 3e38;
        matrix[axis * 4 + 2] = 3e38;
        let source = scene(&d, p, &format!(r#"{{"mesh":0,"matrix":{matrix:?}}}"#))?;
        ensure!(import(&source, None).is_err(), "axis {axis}");
    }
    Ok(())
}

/// Lights and cameras get a world transform of their own.
#[cfg(feature = "scene")]
#[test]
fn a_light_below_a_flat_node_keeps_its_direction() -> Result<()> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let turn = Quat::from_rotation_y(0.73);
    // The light looks along -Z, so only a flat X or Y leaves it a direction.
    for scale in [
        "[0,1.7,1.7]",
        "[1.7,0,1.7]",
        "[-1.7,0,1.7]",
        "[-1.7,1.7,1.7]",
    ] {
        let source = d.glb(&format!(
            r#""extensionsUsed":["KHR_lights_punctual"],"extensions":{{"KHR_lights_punctual":{{"lights":[{{"type":"spot","spot":{{}}}}]}}}},
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}}}}]}}],
            "nodes":[{{"mesh":0,"rotation":{:?},"scale":{scale},"children":[1]}},{{"translation":[0.3,0.2,0.9],"extensions":{{"KHR_lights_punctual":{{"light":0}}}}}}],"scenes":[{{"nodes":[0]}}]"#,
            turn.to_array()
        ))?;
        let bake = import(&source, None)?;
        let light = bake.components.first().context("light")?;
        let node = bake.nodes[light.node as usize - 1].0;
        let looks = Quat::from_array(node.rotation) * Vec3::NEG_Z;
        ensure!(
            looks.abs_diff_eq(turn * Vec3::NEG_Z, 1e-5),
            "{scale}: looks along {looks}"
        );
        vela::asset::Asset::read(&bake.encode()?)?;
    }
    Ok(())
}
