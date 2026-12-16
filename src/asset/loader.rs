//! Single-flight native reads. Keep a handle while using its cached result;
//! dropping all handles cancels queued work and releases the CPU asset.
use super::cache::{CachedAsset, ResourceCache};
use crate::workers::global_pool;
use std::{
    collections::HashMap,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, Weak},
};

/// A worker publishes exactly once. `get` never waits, even during disk I/O.
pub type AssetHandle = Arc<OnceLock<io::Result<CachedAsset>>>;
pub type WeakAsset = Weak<OnceLock<io::Result<CachedAsset>>>;

pub struct AssetLoader {
    pub requests: Mutex<HashMap<PathBuf, WeakAsset>>,
    pub resources: Arc<ResourceCache>,
    pub max_file_bytes: u64,
    /// When set, index only the metadata (up to this many bytes) and page the
    /// compressed mips via ResidencyManager. Set before the first request.
    #[cfg(feature = "range-streaming")]
    pub metadata_budget: Option<usize>,
}

impl Default for AssetLoader {
    fn default() -> Self {
        Self {
            requests: Mutex::new(HashMap::with_capacity(32)),
            resources: Arc::new(ResourceCache::default()),
            max_file_bytes: 512 << 20,
            #[cfg(feature = "range-streaming")]
            metadata_budget: None,
        }
    }
}

impl AssetLoader {
    /// No metadata reads or canonicalization on the frame thread. Reuse the
    /// same absolute path for aliases; invalidate explicitly on a file change.
    pub fn request(&self, path: impl AsRef<Path>) -> io::Result<AssetHandle> {
        // Absolute paths are the hot path. Borrow the key on a cache hit.
        let path = path.as_ref();
        let absolute;
        let path = if path.is_absolute() {
            path
        } else {
            absolute = std::path::absolute(path)?;
            &absolute
        };
        let mut requests = self
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = requests.get(path).and_then(Weak::upgrade) {
            return Ok(existing);
        }
        let handle = Arc::new(OnceLock::new());
        let result = Arc::downgrade(&handle);
        let resources = self.resources.clone();
        let limit = self.max_file_bytes;
        #[cfg(feature = "range-streaming")]
        let metadata_budget = self.metadata_budget;
        let source = path.to_owned();
        let pool = global_pool();
        if pool.helper_count == 0 {
            return Err(io::ErrorKind::Unsupported.into());
        }
        if !pool.try_submit(move || {
            if result.strong_count() == 0 {
                return;
            }
            let loaded = std::panic::catch_unwind(|| {
                #[cfg(feature = "range-streaming")]
                if let Some(budget) = metadata_budget {
                    return super::ranges::Source::index_limited(&source, budget, limit);
                }
                Self::read(&source, limit, &resources)
            })
            .unwrap_or_else(|_| Err(io::Error::other("asset worker panicked")));
            if let Some(output) = result.upgrade() {
                let _ = output.set(loaded);
            }
        }) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if requests.len() == requests.capacity() {
            requests.retain(|_, handle| handle.strong_count() > 0);
        }
        requests.insert(path.to_owned(), Arc::downgrade(&handle));
        Ok(handle)
    }

    pub fn invalidate(&self, path: impl AsRef<Path>) -> io::Result<bool> {
        let path = path.as_ref();
        let path = if path.is_absolute() {
            path.to_owned()
        } else {
            std::path::absolute(path)?
        };
        Ok(self
            .requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&path)
            .is_some())
    }

    pub fn read(path: &Path, limit: u64, cache: &ResourceCache) -> io::Result<CachedAsset> {
        let file = std::fs::File::open(path)?;
        let metadata = file.metadata()?;
        let len = metadata.len();
        if !metadata.is_file() || len > limit || len > isize::MAX as u64 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut bytes = Vec::with_capacity(len as usize);
        file.take(len + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != len {
            return Err(io::ErrorKind::InvalidData.into());
        }
        cache
            .decode(bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
    }
}
