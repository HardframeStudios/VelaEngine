#[path = "../src/build_features.rs"]
pub mod build_features;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=../src/build_features.rs");
    println!(
        "cargo::rustc-env=VELA_EXAMPLE_FEATURES={}",
        build_features::enabled()
    );
}
