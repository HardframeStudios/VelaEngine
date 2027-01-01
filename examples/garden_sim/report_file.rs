//! Serialize read/modify/write across runs. JSON is authoritative; its page is derived.

use super::{RunMeta, SaveRequest, feature_mismatch, probe_meta, render_markdown};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
use vela::devtools::{Value, json, serde_json};

/// Only a genuinely absent directory entry may start a new record. In particular, do not
/// replace a dangling link when canonicalizing its target fails.
pub fn destination(name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    let leaf = path.file_name().context("missing output filename")?;
    ensure!(
        name.ends_with(leaf.to_str().context("invalid filename")?),
        "invalid output path {name}"
    );
    let parent = path.parent().context("missing parent")?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    fs::create_dir_all(parent)?;
    let target = match fs::symlink_metadata(path) {
        Ok(_) => fs::canonicalize(path)?,
        Err(e) if e.kind() == ErrorKind::NotFound => fs::canonicalize(parent)?.join(leaf),
        Err(e) => return Err(e.into()),
    };
    #[cfg(windows)]
    ensure!(
        !target
            .file_name()
            .is_some_and(|f| f.eq_ignore_ascii_case(std::ffi::OsStr::new(LOCK_NAME))),
        "reserved lock name"
    );
    Ok(target)
}

/// Use filesystem identity rather than spelling for both hard links and directory lock order.
#[cfg(unix)]
pub fn identity(path: &Path) -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata()?;
    Ok((m.dev(), m.ino()))
}

#[cfg(windows)]
pub fn identity(path: &Path) -> Result<(u64, u64)> {
    let h = winapi_util::Handle::from_path_any(path)?;
    let info = winapi_util::file::information(&h)?;
    Ok((info.volume_serial_number(), info.file_index()))
}

#[cfg(windows)]
pub const LOCK_NAME: &str = ".vela-benchmark.lock";

pub fn lock_directory(dir: &Path) -> Result<File> {
    #[cfg(unix)]
    let file = File::open(dir)?;
    // LockFileEx needs a regular file. Never unlink it: waiters may already have it open.
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(3)
            .open(dir.join(LOCK_NAME))?
    };
    file.lock()?;
    Ok(file)
}

pub fn read_record(path: &Path) -> Result<Value> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(json!({})),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let hint = || {
        format!(
            "{} is not a benchmark record: restore or delete it, then save again",
            path.display()
        )
    };
    let root = serde_json::from_str::<Value>(&text).with_context(hint)?;
    root.is_object().then_some(root).with_context(hint)
}

pub struct Staged<'a> {
    pub target: &'a Path,
    pub temporary: PathBuf,
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        if !self.temporary.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.temporary);
        }
    }
}

impl<'a> Staged<'a> {
    pub fn write(target: &'a Path, text: &str, other: Option<&Path>) -> Result<Self> {
        Self::stage(target, text, other).with_context(|| format!("stage {}", target.display()))
    }

    pub fn stage(target: &'a Path, text: &str, other: Option<&Path>) -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        let permissions = match fs::symlink_metadata(target) {
            Ok(m) => {
                ensure!(m.is_file(), "{} is not a regular file", target.display());
                Some(m.permissions())
            }
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        #[cfg(unix)]
        if let Some(p) = &permissions {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            options.mode(p.mode());
        }
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = format!(".vela-{}-{id}.tmp", std::process::id());
            // create_new protects existing entries, but neither output need exist yet.
            if std::iter::once(target).chain(other).any(|path| {
                path.file_name()
                    .is_some_and(|f| f.eq_ignore_ascii_case(std::ffi::OsStr::new(&name)))
            }) {
                continue;
            }
            let temporary = target.with_file_name(name);
            let mut file = match options.open(&temporary) {
                Ok(file) => file,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            };
            let staged = Self { target, temporary };
            file.write_all(text.as_bytes())?;
            if let Some(p) = permissions {
                file.set_permissions(p)?;
            }
            file.sync_all()?;
            return Ok(staged);
        }
    }

    pub fn commit(mut self) -> Result<()> {
        fs::rename(&self.temporary, self.target)
            .with_context(|| format!("replace {}", self.target.display()))?;
        self.temporary.clear();
        Ok(())
    }
}

pub fn commit_pair(record: Staged<'_>, page: Option<Staged<'_>>) -> Result<()> {
    let path = record.target;
    record.commit()?;
    if let Some(page) = page {
        let target = page.target;
        page.commit().with_context(|| {
            format!(
                "JSON saved to {}; Markdown not updated at {}",
                path.display(),
                target.display()
            )
        })?;
    }
    Ok(())
}

/// Keep both locks from before the read through both renames. The caller owns the schema.
pub fn publish(
    path: &str,
    page: Option<&str>,
    build: impl FnOnce(&Path) -> Result<(String, Option<String>)>,
) -> Result<()> {
    let resolve = |name: &str| destination(name).with_context(|| format!("resolve {name}"));
    let record = resolve(path)?;
    let page = page.map(resolve).transpose()?;
    let mut dirs = Vec::with_capacity(2);
    for target in std::iter::once(&record).chain(&page) {
        let dir = target.parent().context("missing output directory")?;
        dirs.push((identity(dir)?, dir));
    }
    dirs.sort_unstable_by_key(|&(id, _)| id);
    dirs.dedup_by_key(|(id, _)| *id);
    let mut locks = Vec::with_capacity(dirs.len());
    for &(_, dir) in &dirs {
        locks.push(lock_directory(dir).with_context(|| format!("lock {}", dir.display()))?);
    }
    for target in std::iter::once(&record).chain(&page) {
        ensure!(
            !target.try_exists()? || target.metadata()?.is_file(),
            "{} is not a file",
            target.display()
        );
    }
    if let Some(page) = &page {
        let same_name = dirs.len() == 1
            && (record.file_name() == page.file_name()
                || (cfg!(any(windows, target_os = "macos"))
                    && record
                        .file_name()
                        .zip(page.file_name())
                        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))));
        let same_file =
            record.try_exists()? && page.try_exists()? && identity(&record)? == identity(page)?;
        ensure!(
            !same_name && !same_file,
            "JSON and Markdown must be different files"
        );
    }
    let (json, md) = build(&record)?;
    ensure!(
        page.is_some() == md.is_some(),
        "missing page path or content"
    );
    let json = Staged::write(&record, &json, page.as_deref())?;
    let md = page
        .as_ref()
        .zip(md)
        .map(|(target, text)| Staged::write(target, &text, Some(&record)))
        .transpose()?;
    commit_pair(json, md)
}

/// Puts one section into the record at `path`, and the page next to it when `page` is named.
pub fn save_merged(
    path: &str,
    page: Option<&str>,
    meta: &RunMeta,
    key: &str,
    payload: &Value,
) -> Result<()> {
    publish(path, page, |record| {
        let mut root = read_record(record)?;
        let has_measurements = root
            .as_object()
            .is_some_and(|sections| sections.keys().any(|key| key != "metadata"));
        if has_measurements && let Err(reason) = feature_mismatch(&root, &meta.features) {
            anyhow::bail!(
                "refuse to merge '{}' into {}: {reason}",
                key,
                record.display()
            );
        }
        root["metadata"] = meta.to_json();
        root[key] = payload.clone();
        let text = serde_json::to_string_pretty(&root)? + "\n";
        Ok((text, page.map(|_| render_markdown(&root))))
    })
}

pub fn save_section(req: SaveRequest<'_>) -> Result<()> {
    let meta = probe_meta(req.info, req.resolution);
    if req.save_auto {
        let stem = meta.default_stem();
        let (json_path, md_path) = (format!("{stem}.json"), format!("{stem}.md"));
        save_merged(&json_path, Some(&md_path), &meta, req.key, &req.payload)?;
        println!("\nSaved {} results to {json_path} and {md_path}", req.key);
    }
    match req.explicit_path {
        Some("-") => {
            let root = json!({"metadata": meta.to_json(), req.key: req.payload});
            println!("{}", serde_json::to_string_pretty(&root)?);
        }
        Some(path) => {
            let page = path
                .strip_suffix(".json")
                .filter(|_| Path::new(path).starts_with("benchmarks"))
                .map(|stem| format!("{stem}.md"));
            save_merged(path, page.as_deref(), &meta, req.key, &req.payload)?;
            println!("\nSaved {} JSON to {path}", req.key);
        }
        None => {}
    }
    Ok(())
}
