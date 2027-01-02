//! What an import leaves out is listed, and only that.
use crate::vertices::Doc;
use anyhow::{Context, Result, ensure};
use vela_bake::{Bake, BakeOptions, WarningKind, gltf::import, gltf::import_with_options};

pub const TRIANGLE: [[f32; 3]; 3] = [[0.13, 0., 0.2], [1.71, 0.2, 0.], [0.4, 0.93, 0.6]];

pub fn kinds(bake: &Bake) -> Vec<WarningKind> {
    bake.warnings.iter().map(|w| w.kind).collect()
}

/// A triangle, plus one of everything a static scene has no place for.
fn rich() -> Result<Vec<u8>> {
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let c = d.floats(&[[0.3f32, 0.7, 0.1, 1.]; 3]);
    let view = d.view(bytemuck::cast_slice(&[0f32, 0.7]), "");
    let time = d.accessor(view, 2, r#""componentType":5126,"type":"SCALAR""#);
    d.accessors[time] = d.accessors[time].replacen('{', r#"{"min":[0],"max":[0.7],"#, 1);
    let moved = d.floats(&[[0f32, 0., 0.], [0.3, 1.1, 0.2]]);
    d.glb(&format!(
        r#""extensionsUsed":["KHR_materials_clearcoat","KHR_texture_transform"],
        "meshes":[{{"primitives":[
            {{"attributes":{{"POSITION":{p},"COLOR_0":{c}}}}},
            {{"attributes":{{"POSITION":{p},"COLOR_0":{c}}}}},
            {{"attributes":{{"POSITION":{p}}},"mode":1}}]}}],
        "nodes":[{{"mesh":0}},{{}}],"scenes":[{{"nodes":[0]}},{{"nodes":[1]}}],"scene":0,
        "animations":[{{"samplers":[{{"input":{time},"output":{moved}}}],
            "channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]"#
    ))
}

#[test]
fn an_import_lists_what_it_leaves_out() -> Result<()> {
    use WarningKind::*;
    let source = rich()?;
    let bake = import(&source, None)?;
    ensure!(
        kinds(&bake) == [Extension, Scene, Animation, Topology, VertexColor],
        "{:?}",
        bake.warnings
    );
    ensure!(bake.warnings[0].place == "KHR_materials_clearcoat");
    ensure!(bake.warnings[3].place == "mesh 0 primitive 2");
    ensure!(bake.warnings[4].detail.contains("(2 primitives)"));

    let strict = BakeOptions {
        strict: true,
        ..BakeOptions::default()
    };
    let error = import_with_options(&source, None, &strict)
        .err()
        .context("strict bake accepted lost data")?
        .to_string();
    for warning in &bake.warnings {
        ensure!(
            error.contains(&warning.to_string()),
            "{warning} not in {error}"
        );
    }

    // Nothing to lose, nothing to say.
    let mut d = Doc::default();
    let p = d.floats(&TRIANGLE);
    let plain = d.glb(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":{p}}}}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}]"#
    ))?;
    ensure!(
        import_with_options(&plain, None, &strict)?
            .warnings
            .is_empty()
    );
    Ok(())
}

#[cfg(feature = "animation")]
#[test]
fn an_animation_import_lists_what_it_leaves_out() -> Result<()> {
    use WarningKind::*;
    let mut warnings = Vec::new();
    let asset = vela_bake::animation::import_with_warnings(&rich()?, None, &mut warnings)?;
    // The line primitive no longer rejects the file.
    ensure!(asset.meshes.len() == 2 && asset.clips.len() == 1);
    let kinds: Vec<_> = warnings.iter().map(|w| w.kind).collect();
    ensure!(kinds == [Extension, Topology, VertexColor], "{warnings:?}");
    Ok(())
}

#[test]
fn the_command_line_prints_and_reports_warnings() -> Result<()> {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let [input, output, report] = ["rich.glb", "rich.vela", "rich.json"].map(|n| dir.join(n));
    std::fs::write(&input, rich()?)?;
    let run = |arguments: &[&std::ffi::OsStr]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_vela-bake"))
            .args([&input, &output])
            .args(arguments)
            .output()
    };
    let plain = run(&[])?;
    let text = String::from_utf8(plain.stderr)?;
    ensure!(plain.status.success(), "{text}");
    ensure!(
        text.lines().filter(|l| l.starts_with("warning: ")).count() == 5,
        "{text}"
    );
    ensure!(!run(&["--strict".as_ref()])?.status.success());
    if cfg!(feature = "devtools") {
        ensure!(
            run(&["--report".as_ref(), report.as_os_str()])?
                .status
                .success()
        );
        let text = std::fs::read_to_string(&report)?;
        for word in ["\"warnings\"", "\"topology\"", "\"mesh 0 primitive 2\""] {
            ensure!(text.contains(word), "{word} not in {text}");
        }
    }
    Ok(())
}

#[cfg(feature = "obj")]
#[test]
fn obj_materials_are_reported() -> Result<()> {
    let faces = b"v 0 0 0\nv 1 0 0\nv 0 1 0\n";
    let plain = [faces, &b"f 1 2 3\n"[..]].concat();
    let painted = [faces, &b"  usemtl bark\nf 1 2 3\n"[..]].concat();
    ensure!(Bake::obj(&plain)?.warnings.is_empty());
    ensure!(kinds(&Bake::obj(&painted)?) == [WarningKind::Material]);
    Ok(())
}
