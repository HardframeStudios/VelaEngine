//! Translate every engine WGSL entry point to GLSL ES 3.10 (wgpu's GL backend) and report failures.
//! cargo run --release --manifest-path audit/shading/naga_gl/Cargo.toml -- target/release/build/vela-lighting/*/out/*.wgsl
use naga::back::glsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for path in std::env::args().skip(1) {
        let src = std::fs::read_to_string(&path)?;
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => {
                println!("{path}: parse error {e}");
                continue;
            }
        };
        let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)?;
        for ep in &module.entry_points {
            let options = glsl::Options {
                version: glsl::Version::Embedded {
                    version: 310,
                    is_webgl: false,
                },
                ..glsl::Options::default()
            };
            let pipeline = glsl::PipelineOptions {
                shader_stage: ep.stage,
                entry_point: ep.name.clone(),
                multiview: None,
            };
            let mut out = String::new();
            let res = glsl::Writer::new(
                &mut out,
                &module,
                &info,
                &options,
                &pipeline,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .and_then(|mut w| w.write().map(|_| ()));
            let name = std::path::Path::new(&path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?");
            match res {
                Ok(()) => println!("OK   {name}::{}", ep.name),
                Err(e) => println!("FAIL {name}::{}: {e}", ep.name),
            }
        }
    }
    Ok(())
}
