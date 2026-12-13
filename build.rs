fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "gpu")]
    {
        compile("scene", "scene");
        #[cfg(feature = "hud")]
        compile("hud", "hud");
        #[cfg(feature = "reef")]
        compile("scene", "reef");
    }
}

#[cfg(feature = "gpu")]
fn compile(module: &str, name: &str) {
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("reef", name == "reef");
    let shader = compiler
        .compile(format!("src/shaders/{module}.wesl"))
        .unwrap_or_else(|error| panic!("WESL ({name}): {error}"));
    shader.emit_rerun_if_changed();
    shader.write_artifact(name);
}
