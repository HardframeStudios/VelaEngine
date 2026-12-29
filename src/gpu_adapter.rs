//! What an adapter lacks of the needs that the enabled Cargo features have.
//!
//! Every device of [`request_device`](super::request_device) runs plain WebGPU. A few drivers
//! lack parts of it that `wgpu` calls downlevel flags, and only the adapter tells. A shader that
//! uses such a part is refused, which without a handler of errors is a panic. The feature may
//! still be enabled and never used, so this is a warning and not an error.

use super::w;
use crate::shader::{ShaderFeatures, ShaderNeed};
use std::sync::Mutex;

/// A part of [`ShaderFeatures::DEFAULT`] that an adapter lacks, and what fails without it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterLack {
    pub lacks: ShaderFeatures,
    /// Shaders of the engine that a device of this adapter refuses.
    pub shaders: Vec<&'static str>,
    /// The enabled Cargo features that bring them.
    pub cargo_features: Vec<&'static str>,
}

impl std::fmt::Display for AdapterLack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}, needed by Cargo features: {}. Passes with these shaders cannot be created: {}",
            self.lacks,
            self.cargo_features.join(", "),
            self.shaders.join(", ")
        )
    }
}

/// The needs of every shader that the enabled Cargo features compile in.
pub fn shader_needs() -> impl Iterator<Item = &'static ShaderNeed> {
    const TABLES: &[&[ShaderNeed]] = &[
        include!(concat!(env!("OUT_DIR"), "/shader_needs.rs")),
        #[cfg(any(feature = "csm", feature = "hdr"))]
        vela_lighting::gpu_layouts::SHADER_NEEDS,
        #[cfg(feature = "post")]
        vela_post::graph::SHADER_NEEDS,
    ];
    TABLES.iter().copied().flatten()
}

/// What `adapter` lacks of the needs of the engine. Empty on nearly every one. Opens no device.
/// Without what it names, turn off the Cargo features it lists, or do not create their passes.
pub fn check_adapter(adapter: &w::Adapter) -> Vec<AdapterLack> {
    lacks_with(ShaderFeatures::from_adapter(adapter))
}

/// [`check_adapter`] for an adapter that offers `offered`.
pub fn lacks_with(offered: ShaderFeatures) -> Vec<AdapterLack> {
    ShaderFeatures::DEFAULT
        .difference(offered)
        .iter()
        .filter_map(|lacks| {
            let mut lack = AdapterLack {
                lacks,
                shaders: Vec::with_capacity(8),
                cargo_features: Vec::with_capacity(4),
            };
            for need in shader_needs().filter(|need| need.needs == lacks) {
                lack.shaders.push(need.shader);
                for feature in need.cargo_features {
                    if !lack.cargo_features.contains(feature) {
                        lack.cargo_features.push(feature);
                    }
                }
            }
            (!lack.shaders.is_empty()).then_some(lack)
        })
        .collect()
}

/// Every warning of [`warn_adapter`] so far, for DevTools.
pub static ADAPTER_WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Say once what [`check_adapter`] finds: to the standard error output, and to DevTools through
/// [`ADAPTER_WARNINGS`]. Returns all of it, also what was said before.
pub fn warn_adapter(adapter: &w::Adapter) -> Vec<String> {
    let lacks = check_adapter(adapter);
    if lacks.is_empty() {
        return Vec::new();
    }
    let name = match adapter.get_info().name {
        // A browser does not tell.
        name if name.is_empty() => name,
        name => format!(" `{name}`"),
    };
    let warnings: Vec<_> = lacks
        .iter()
        .map(|lack| format!("The graphics card{name} lacks {lack}"))
        .collect();
    let mut said = ADAPTER_WARNINGS.lock().unwrap_or_else(|e| e.into_inner());
    for warning in &warnings {
        if !said.contains(warning) {
            // A browser has no standard error output: `vela-web` tells the page.
            eprintln!("Vela: {warning}");
            said.push(warning.clone());
        }
    }
    warnings
}
