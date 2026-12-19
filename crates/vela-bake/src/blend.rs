//! Static Blender import. Only the offline compiler invokes Blender.
use crate::{Bake, gltf};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, process::Command};
use vela::asset::{Node, Profile, components::Component, read::Reader};

pub fn import(path: &Path, profile: Profile) -> Result<Bake> {
    let dir = tempfile::tempdir()?;
    let script = dir.path().join("export.py");
    fs::write(&script, include_str!("blend.py"))?;
    #[cfg(feature = "blend-shaders")]
    fs::write(
        dir.path().join("blend_shaders.py"),
        include_str!("blend_shaders.py"),
    )?;
    let path = path.canonicalize()?;
    let output = Command::new(std::env::var_os("VELA_BLENDER").unwrap_or_else(|| "blender".into()))
        .args(["--background", "--factory-startup", "--disable-autoexec"])
        .arg(&path)
        .args(["--python-exit-code", "1", "--python"])
        .arg(script)
        .arg("--")
        .arg(path)
        .arg(dir.path())
        .output()
        .context("start Blender 5 (set VELA_BLENDER to its executable)")?;
    let log = String::from_utf8_lossy(&output.stdout);
    ensure!(
        output.status.success(),
        "Blender export failed: {}\n{log}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    for line in log
        .lines()
        .filter(|l| l.starts_with("Blender source:") || l.contains("ERROR:"))
    {
        eprintln!("{line}");
    }
    let mut bake = gltf::import_profile(&fs::read(dir.path().join("scene.glb"))?, None, profile)?;
    add_components(&mut bake, &fs::read(dir.path().join("components"))?)?;
    Ok(bake)
}

pub fn add_components(bake: &mut Bake, bytes: &[u8]) -> Result<()> {
    let mut r = Reader(bytes);
    let capacity = bytes.len() / 64;
    bake.components.reserve(capacity);
    bake.nodes.reserve(capacity);
    while !r.0.is_empty() {
        let len: u32 = r.pod()?;
        let kind = r.pod()?;
        let node = Node {
            translation: r.pod()?,
            rotation: r.pod()?,
            ..Node::default()
        };
        let component = Component {
            node: u32::try_from(bake.nodes.len() + 1)?,
            kind,
            color: r.pod()?,
            value: r.pod()?,
            params: r.pod()?,
            aspect: r.pod()?,
        };
        let name = std::str::from_utf8(r.take(len as usize)?)?;
        component.validate(&node).with_context(|| name.to_owned())?;
        bake.nodes.push((node, name.to_owned()));
        bake.components.push(component);
    }
    Ok(())
}
