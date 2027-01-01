#[cfg(feature = "gpu")]
extern crate vela_shader_build as vela_shader;

#[path = "src/build_features.rs"]
pub mod build_features;
#[cfg(feature = "gpu")]
#[path = "src/shader_contracts.rs"]
pub mod shader_contracts;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/build_features.rs");
    println!(
        "cargo::rustc-env=VELA_ENGINE_FEATURES={}",
        build_features::enabled()
    );
    #[cfg(feature = "gpu")]
    {
        println!("cargo::rerun-if-changed=src/shader_contracts.rs");
        for contract in shader_contracts::all_root_contracts() {
            let flags = defines(&contract.name);
            vela_shader::emit(contract, &flags)?;
        }
    }
    Ok(())
}

#[cfg(feature = "gpu")]
pub fn defines(name: &str) -> [(bool, &'static str); 7] {
    [
        (cfg!(feature = "ui-kit") && name == "hud", "VELA_PANELS"),
        (
            cfg!(feature = "morph-targets") && name == "skinning",
            "VELA_MORPHS",
        ),
        (
            cfg!(feature = "texture-buckets") && name == "scene_pbr",
            "VELA_BUCKETS",
        ),
        (
            cfg!(feature = "texture-buckets-4") && name == "scene_pbr",
            "VELA_BUCKETS_4",
        ),
        (
            cfg!(feature = "pbr-parallax") && name == "scene_pbr",
            "VELA_PARALLAX",
        ),
        (
            cfg!(feature = "pbr-glass") && name == "scene_pbr",
            "VELA_FORWARD_GLASS",
        ),
        (
            cfg!(feature = "instance-uv-phase") && name == "scene_pbr",
            "VELA_UV_PHASE",
        ),
    ]
}
