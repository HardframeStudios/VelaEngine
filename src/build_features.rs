//! Shared by the engine and example build scripts. Include features Cargo
//! unified through dependencies, not just the flags on the command line.
pub fn enabled() -> String {
    // Cargo exposes each enabled package feature as CARGO_FEATURE_<NAME>.
    let mut features: Vec<String> = std::env::vars_os()
        .filter_map(|(key, _)| key.into_string().ok())
        .filter_map(|key| key.strip_prefix("CARGO_FEATURE_").map(str::to_owned))
        .map(|name| name.to_ascii_lowercase().replace('_', "-"))
        .collect();
    features.sort_unstable();
    features.dedup();
    features.join(",")
}
