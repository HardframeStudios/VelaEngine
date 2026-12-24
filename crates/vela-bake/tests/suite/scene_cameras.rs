//! Cameras of a glTF file: how far they see and what they are called.
use crate::{skipped_data::TRIANGLE, skipped_data::kinds, vertices::Doc};
use anyhow::{Context, Result, ensure};
use vela::{
    asset::Asset,
    glam::Vec4,
    scene::Scene,
    view::{Camera, RenderList},
};
use vela_bake::{
    Bake, BakeOptions, WarningKind,
    gltf::{import, import_with_options},
};

/// A camera called `Data` on a node called `Node` at the origin, and a mesh
/// `distance` in front of it.
fn file(camera: &str, nested: bool, extras: &str, distance: f32) -> Result<Vec<u8>> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let roots = if nested { "0,2" } else { "0,1,2" };
    let children = if nested { r#""children":[1]"# } else { "" };
    d.glb(&format!(
        r#""extensionsUsed":["KHR_lights_punctual"],"extensions":{{"KHR_lights_punctual":{{"lights":[{{"type":"point","name":"Bulb"}}]}}}},
        "cameras":[{{"name":"Data",{camera}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}}}}]}}],
        "nodes":[{{{children}}},{{"camera":0,"name":"Node","extensions":{{"KHR_lights_punctual":{{"light":0}}}}}},{{"mesh":0,"translation":[0,0,-{distance}],"scale":[9,9,9]}}],
        "scenes":[{{"nodes":[{roots}]{extras}}}]"#
    ))
}
fn perspective(near: f32, far: &str) -> String {
    format!(r#""type":"perspective","perspective":{{"yfov":0.9,"znear":{near}{far}}}"#)
}

#[test]
fn a_camera_without_far_plane_sees_past_a_kilometre() -> Result<()> {
    let view = |source: &[u8]| -> Result<(usize, Camera)> {
        let bytes = import(source, None)?.encode()?;
        let asset = Asset::read(&bytes)?;
        let mut scene = Scene::new();
        asset.instantiate(&mut scene)?;
        scene.update_world();
        let (id, camera) = scene.iter::<Camera>().next().context("camera")?;
        let camera = *camera;
        let mut list = RenderList::new();
        list.extract(&scene, id, 64, 64)?;
        Ok((list.visible.len(), camera))
    };
    for distance in [31., 1370., 53_000., 1.9e6] {
        let (visible, _) = view(&file(&perspective(0.1, ""), false, "", distance)?)?;
        ensure!(visible == 1, "nothing at {distance} m");
    }
    let (visible, camera) = view(&file(
        &perspective(0.1, r#","zfar":900"#),
        false,
        "",
        1370.,
    )?)?;
    ensure!(visible == 0 && camera.far == 900., "zfar is not obeyed");

    // Reverse-Z depth against the infinite projection of the specification.
    for near in [1e-4, 0.013, 0.1, 7.3, 3e6] {
        let (_, camera) = view(&file(&perspective(near, ""), false, "", near * 3.)?)?;
        let projection = camera.projection_matrix(1.)?;
        for ratio in [1f32, 1.37, 29., 610.] {
            let clip = projection * Vec4::new(0., 0., -near * ratio, 1.);
            let (depth, infinite) = (clip.z / clip.w, 1. / ratio);
            ensure!(
                (depth - infinite).abs() <= 1.1e-3 && depth > 0.,
                "near {near}, {ratio} near distances away: {depth}, not {infinite}"
            );
        }
    }

    let near_sighted = BakeOptions {
        open_far: 4321.,
        ..BakeOptions::default()
    };
    let bake = import_with_options(
        &file(&perspective(0.1, ""), false, "", 2.)?,
        None,
        &near_sighted,
    )?;
    ensure!(bake.components[0].params == [0.1, 4321.]);
    Ok(())
}

#[test]
fn an_orthographic_camera_is_reported() -> Result<()> {
    let camera =
        r#""type":"orthographic","orthographic":{"xmag":2.1,"ymag":1.3,"znear":0.1,"zfar":10}"#;
    let bake = import(&file(camera, false, "", 2.)?, None)?;
    ensure!(kinds(&bake) == [WarningKind::Camera], "{:?}", bake.warnings);
    ensure!(bake.warnings[0].place == r#"camera "Data""#);
    ensure!(bake.components.len() == 1, "the light on that node stays");
    ensure!(
        import(&file(&perspective(0.1, ""), false, "", 2.)?, None)?
            .warnings
            .is_empty()
    );
    Ok(())
}

#[test]
fn cameras_and_lights_answer_to_both_names() -> Result<()> {
    let run = |nested, scene: &str| -> Result<Bake> {
        let extras = format!(r#","extras":{{"VELA_scene":{{{scene}}}}}"#);
        import(&file(&perspective(0.1, ""), nested, &extras, 2.)?, None)
    };
    for nested in [false, true] {
        for name in ["Node", "Data"] {
            let bake = run(nested, &format!(r#""active_camera":"{name}""#))
                .with_context(|| format!("camera {name}, nested {nested}"))?;
            ensure!(bake.components[0].is_active());
        }
        for name in ["Node", "Bulb"] {
            let bake = run(nested, &format!(r#""light_shadows":{{"{name}":true}}"#))
                .with_context(|| format!("light {name}, nested {nested}"))?;
            ensure!(bake.components[1].cast_shadow());
        }
        for scene in [
            r#""active_camera":"Bulb""#,
            r#""active_camera":"data""#,
            r#""light_shadows":{"Data":true}"#,
        ] {
            ensure!(run(nested, scene).is_err(), "{scene} matched");
        }
    }
    Ok(())
}
