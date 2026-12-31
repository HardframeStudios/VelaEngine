//! Require the same compiled feature set when merging or comparing measurements.
use anyhow::{Context, Result};
use std::{fs, path::Path};
use vela::devtools::{Value, serde_json};

pub fn canonical_features(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut names: Vec<String> = names.into_iter().collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Example features and the resolved `vela/` engine features. `examples/build.rs`
/// sets `VELA_EXAMPLE_FEATURES` for example binaries only; shared modules mounted
/// in other crates (such as the CPU tests) do not inherit it.
pub fn enabled_features() -> Vec<String> {
    let raw = option_env!("VELA_EXAMPLE_FEATURES").unwrap_or("");
    canonical_features(
        raw.split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .chain(
                vela::ENABLED_FEATURES
                    .split(',')
                    .filter(|name| !name.is_empty())
                    .map(|name| format!("vela/{name}")),
            ),
    )
}

/// Feature names stored in a record, or `None` for a legacy record without them.
pub fn record_features(root: &Value) -> Option<Vec<String>> {
    let items = root.get("metadata")?.get("features")?.as_array()?;
    let mut names = Vec::with_capacity(items.len());
    for item in items {
        names.push(item.as_str()?.to_owned());
    }
    Some(canonical_features(names))
}

pub fn feature_mismatch(root: &Value, features: &[String]) -> std::result::Result<(), String> {
    let current = canonical_features(features.iter().cloned());
    match record_features(root) {
        None => Err("record has no feature metadata (legacy record)".into()),
        Some(record) if record == current => Ok(()),
        Some(record) => Err(format!(
            "feature sets differ: record [{}], current build [{}]",
            record.join(", "),
            current.join(", ")
        )),
    }
}

pub fn read_compare_record(path: &Path) -> Result<Value> {
    let text =
        fs::read_to_string(path).with_context(|| format!("read baseline {}", path.display()))?;
    let root: Value = serde_json::from_str(&text)
        .with_context(|| format!("parse baseline {}", path.display()))?;
    root.is_object()
        .then_some(root)
        .with_context(|| format!("{} is not a benchmark record", path.display()))
}

/// Return the exact snapshot that passed feature validation. Another process
/// may publish a new record at this path while the benchmark is running.
pub fn resolve_comparison(path: &str, features: &[String]) -> Result<(String, Value)> {
    let p = Path::new(path);
    if !p.is_dir() {
        let root = read_compare_record(p)?;
        if let Err(reason) = feature_mismatch(&root, features) {
            anyhow::bail!("cannot compare with {path}: {reason}");
        }
        return Ok((path.to_string(), root));
    }
    let mut files = Vec::with_capacity(32);
    for entry in fs::read_dir(p).with_context(|| format!("read directory {path}"))? {
        let entry = entry?;
        let ep = entry.path();
        if ep.extension().and_then(|e| e.to_str()) == Some("json")
            && let Some(s) = ep.to_str()
        {
            files.push(s.to_string());
        }
    }
    files.sort();
    if files.is_empty() {
        anyhow::bail!("no .json benchmark files in {path}");
    }
    let mut rejected = 0usize;
    for file in files.into_iter().rev() {
        let Ok(root) = read_compare_record(Path::new(&file)) else {
            rejected += 1;
            continue;
        };
        if feature_mismatch(&root, features).is_ok() {
            return Ok((file, root));
        }
        rejected += 1;
    }
    let current = canonical_features(features.iter().cloned());
    anyhow::bail!(
        "no compatible .json benchmark record in {path}: {rejected} record(s) are from another feature set or lack feature metadata; current build features [{}]",
        current.join(", ")
    )
}
