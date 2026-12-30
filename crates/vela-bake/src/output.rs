//! Files that appear whole. An engine reads the maps of an open `.vela` for as long as it
//! runs, so an output goes to a new file that takes the place of the old one when complete.
use anyhow::{Context, Result};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, ErrorKind, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

/// Write into it, then [`Self::commit`]. Dropped before that it leaves the old file as it was.
pub struct Output {
    pub file: BufWriter<File>,
    pub target: PathBuf,
    /// Beside the target. `None` for a target that is no file, such as a pipe.
    pub temporary: Option<PathBuf>,
}

impl Output {
    pub fn create(path: &Path) -> Result<Self> {
        Self::open(path).with_context(|| format!("create {}", path.display()))
    }

    pub fn open(path: &Path) -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        // A link stays, the file behind it changes.
        let (target, old) = match fs::canonicalize(path) {
            Ok(target) => {
                // Refuse what may not be written, although a rename would replace it.
                let file = OpenOptions::new().write(true).open(&target)?;
                let old = file.metadata()?;
                if !old.is_file() {
                    return Ok(Self {
                        file: BufWriter::new(file),
                        target,
                        temporary: None,
                    });
                }
                (target, Some(old))
            }
            // A dangling link also fails canonicalization. Never rename over it.
            Err(e) if e.kind() == ErrorKind::NotFound && !path.is_symlink() => {
                (path.to_owned(), None)
            }
            Err(e) => return Err(e),
        };
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let temporary =
                target.with_file_name(format!(".vela-bake-{}-{id}.tmp", std::process::id()));
            let file = match File::create_new(&temporary) {
                Ok(file) => file,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            };
            let output = Self {
                file: BufWriter::new(file),
                target,
                temporary: Some(temporary),
            };
            if let Some(old) = old {
                output.file.get_ref().set_permissions(old.permissions())?;
            }
            return Ok(output);
        }
    }

    pub fn commit(mut self) -> Result<()> {
        self.file.flush()?;
        if let Some(temporary) = &self.temporary {
            fs::rename(temporary, &self.target)
                .with_context(|| format!("replace {}", self.target.display()))?;
        }
        self.temporary = None;
        Ok(())
    }
}

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file.write(bytes)
    }
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.file.write_all(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Some(temporary) = &self.temporary {
            let _ = fs::remove_file(temporary);
        }
    }
}

/// Write `path` in one step.
pub fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut output = Output::create(path)?;
    output.write_all(bytes)?;
    output.commit()
}
