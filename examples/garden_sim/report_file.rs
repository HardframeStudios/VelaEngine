//! Changes a benchmark record without losing what is already in it.

use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
};
use vela::devtools::{Value, json, serde_json};

/// Keeps other runs from saving into the directory of `path` until it is dropped. The system lets
/// go of it when a run is stopped. Windows cannot lock a directory: save one run at a time there.
pub fn lock_directory(path: &str) -> Result<Option<File>> {
    let dir = match Path::new(path).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    fs::create_dir_all(dir).with_context(|| format!("create directory {}", dir.display()))?;
    if cfg!(windows) {
        return Ok(None);
    }
    let file = File::open(dir).with_context(|| format!("open {}", dir.display()))?;
    file.lock()
        .with_context(|| format!("lock {}", dir.display()))?;
    Ok(Some(file))
}

/// The record at `path`, or an empty one when there is no file. Anything else is an error: the file
/// may hold the only copy of the other sections.
pub fn read_record(path: &str) -> Result<Value> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(json!({})),
        Err(err) => return Err(err).with_context(|| format!("read {path}")),
    };
    let hint =
        || format!("{path} is not a benchmark record: restore or delete it, then save again");
    let root = serde_json::from_str::<Value>(&text).with_context(hint)?;
    root.is_object().then_some(root).with_context(hint)
}

/// Replaces the file at `path` in one step: a stopped run or a full disk leaves the old text, never
/// a part of the new one. Call it with the directory locked.
pub fn replace_file(path: &str, text: &str) -> Result<()> {
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.into());
    ensure!(!target.exists() || target.is_file(), "{path} is not a file");
    let mut partial = target.clone().into_os_string();
    partial.push(".tmp");
    fs::write(&partial, text)
        .and_then(|()| fs::rename(&partial, &target))
        .with_context(|| format!("write {path}"))
}
