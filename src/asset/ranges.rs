//! Native file indexing (loading thread) and demand-paged mip I/O (shared workers).
//! The CPU budget covers resident + outstanding compressed pages. Scene metadata,
//! decoded meshes and caller-owned memory assets are pinned outside that budget.
use super::{
    cache::{CachedAsset, SharedImage},
    *,
};
use crate::{clusters::GpuClusterDesc, geometry::Vertex, workers::global_pool};
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Weak, mpsc},
};

#[derive(Debug)]
pub struct Source {
    pub path: PathBuf,
    pub len: u64,
    /// Seek-independent reads on Unix. One descriptor per pack, not per mip.
    pub file: File,
}

impl Source {
    /// Read only the record prefix and image descriptors, seeking over all mip payloads.
    /// The source must remain immutable until the last request is retired.
    pub fn index(path: impl AsRef<Path>, metadata_limit: usize) -> io::Result<CachedAsset> {
        Self::index_limited(path, metadata_limit, u64::MAX)
    }
    pub fn index_limited(
        path: impl AsRef<Path>,
        metadata_limit: usize,
        max_file_bytes: u64,
    ) -> io::Result<CachedAsset> {
        let path = std::path::absolute(path)?;
        let file = File::open(&path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() > max_file_bytes || meta.len() > usize::MAX as u64 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let source = Arc::new(Self {
            path,
            len: meta.len(),
            file,
        });
        let mut index = Index {
            file: io::BufReader::with_capacity(32 << 10, &source.file),
            bytes: Vec::with_capacity(metadata_limit.min(4096)),
            limit: metadata_limit.min(meta.len() as usize),
        };
        let h: Header = index.record()?;
        if h.magic != MAGIC || h.textures as usize > IMAGE_SLOTS {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let invalid = |e: AssetError| io::Error::new(io::ErrorKind::InvalidData, e);
        read::image_slots(h.version).map_err(invalid)?;
        index.append(u64::from(h.materials) * size_of::<Surface>() as u64)?;
        #[cfg(feature = "asset-light")]
        let mut planes = Vec::with_capacity(h.geometries.min(1 << 16) as usize);
        for _ in 0..h.geometries {
            let g: MeshHeader = index.record()?;
            let stride = size_of::<Vertex>()
                + 8 * usize::from(g.attributes & UV != 0)
                + 16 * usize::from(g.attributes & COLOR != 0)
                + 16 * usize::from(g.attributes & TANGENT != 0)
                + 4 * usize::from(g.attributes & LIGHT_UV != 0);
            #[cfg(feature = "asset-light")]
            planes.push(u64::from(g.vertices));
            index.append(
                u64::from(g.vertices) * stride as u64
                    + u64::from(g.clusters) * size_of::<GpuClusterDesc>() as u64
                    + u64::from(g.local_vertices) * 4
                    + u64::from(g.triangles) * 8,
            )?;
            if g.attributes & DAG != 0 {
                let dh: DagHeader = index.record()?;
                let bytes = dh.payload_bytes().ok_or(io::ErrorKind::InvalidData)?;
                #[cfg(feature = "asset-light")]
                let start = index.bytes.len();
                index.append(bytes)?;
                #[cfg(feature = "asset-light")]
                if let Some(plane) = planes.last_mut() {
                    let records =
                        index.bytes[start..].as_chunks::<{ size_of::<DagClusterRecord>() }>();
                    *plane += (records.0.iter().take(dh.clusters as usize))
                        .map(|record| bytemuck::pod_read_unaligned::<DagClusterRecord>(record))
                        .map(|cluster| u64::from(cluster.vert_count))
                        .sum::<u64>();
                }
            }
        }
        for _ in 0..h.nodes {
            let n: Node = index.record()?;
            index.append(u64::from(n.name_len))?;
        }
        #[cfg(not(feature = "asset-scene"))]
        if h.version >= DAG_VERSION {
            let count: u32 = index.record()?;
            if count != 0 {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        #[cfg(feature = "asset-scene")]
        if h.version >= components::SCENE_VERSION {
            let count: u32 = index.record()?;
            index.append(u64::from(count) * size_of::<components::Component>() as u64)?;
        }
        #[cfg(feature = "asset-light")]
        if h.version == LIGHT_VERSION {
            index.light(&planes)?;
        }
        let mut images = [const { None }; IMAGE_SLOTS];
        let empty = Arc::new(Vec::default());
        for _ in 0..h.textures {
            let header: ImageHeader = index.record()?;
            if header.binding() == Slot::Environment as usize {
                index.append(9 * 16)?;
            }
            let mut start = index.file.stream_position()? as usize;
            let mut levels = Vec::with_capacity(header.mip_count() as usize);
            for mip in 0..header.mip_count() {
                let end = header
                    .level_bytes(mip)
                    .and_then(|n| start.checked_add(n))
                    .filter(|&n| n <= meta.len() as usize)
                    .ok_or(io::ErrorKind::UnexpectedEof)?;
                levels.push(start..end);
                start = end;
            }
            index.file.seek(SeekFrom::Start(start as u64))?;
            *images
                .get_mut(header.binding())
                .ok_or(io::ErrorKind::InvalidData)? = Some(Arc::new(SharedImage {
                header,
                levels,
                file: empty.clone(),
                disk: Some(source.clone()),
            }));
        }
        if index.file.stream_position()? != meta.len() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let asset = Asset::parse(&index.bytes, true).map_err(invalid)?;
        Ok(CachedAsset {
            images,
            materials: asset.materials,
            geometries: asset.geometries,
            diffuse: asset.diffuse,
            #[cfg(feature = "asset-light")]
            light: asset.light,
            #[cfg(feature = "asset-scene")]
            components: asset.components,
            nodes: asset
                .nodes
                .into_iter()
                .map(|(n, s)| (n, s.into()))
                .collect(),
        })
    }
    pub fn read(&self, offset: usize, len: usize) -> io::Result<Vec<u8>> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end as u64 > self.len)
        {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        if len > isize::MAX as usize {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut bytes = vec![0; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut bytes, offset as u64)?;
        }
        #[cfg(not(unix))]
        {
            // A cloned File may share a seek position with other workers.
            let mut file = File::open(&self.path)?;
            file.seek(SeekFrom::Start(offset as u64))?;
            file.read_exact(&mut bytes)?;
        }
        Ok(bytes)
    }
}

pub struct Index<'a> {
    pub file: io::BufReader<&'a File>,
    pub bytes: Vec<u8>,
    pub limit: usize,
}
impl Index<'_> {
    pub fn append(&mut self, len: u64) -> io::Result<()> {
        let start = self.bytes.len();
        let end = usize::try_from(len)
            .ok()
            .and_then(|n| start.checked_add(n))
            .filter(|&n| n <= self.limit)
            .ok_or(io::ErrorKind::InvalidData)?;
        self.bytes.resize(end, 0);
        self.file.read_exact(&mut self.bytes[start..])
    }
    pub fn record<T: Pod>(&mut self) -> io::Result<T> {
        let start = self.bytes.len();
        self.append(size_of::<T>() as u64)?;
        Ok(bytemuck::pod_read_unaligned(&self.bytes[start..]))
    }
    /// The section [`light::AssetLight::read`] reads. `lengths` as [`light::LitGeometry::plane`]
    /// gives them for every geometry.
    #[cfg(feature = "asset-light")]
    pub fn light(&mut self, lengths: &[u64]) -> io::Result<()> {
        let h: light::LightHeader = self.record()?;
        for _ in 0..h.layers {
            let l: light::LayerRecord = self.record()?;
            self.append(u64::from(l.name_len) + u64::from(l.file_len))?;
        }
        self.append(u64::from(h.groups) * size_of::<light::GroupRecord>() as u64)?;
        self.append(u64::from(h.surfaces) * size_of::<light::SurfaceRecord>() as u64)?;
        let start = self.bytes.len();
        let words = light::stream_words(h.layers as usize);
        self.append(u64::from(h.streams) * words as u64 * 4)?;
        let mut planes = 0u64;
        for stream in self.bytes[start..].chunks_exact(words * 4) {
            let (geometry, stored) = stream.split_at(4);
            let length = light::item(lengths, bytemuck::pod_read_unaligned(geometry))
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let count: u32 = stored.iter().map(|b| b.count_ones()).sum();
            planes = planes.saturating_add((u64::from(count) * 4).saturating_mul(*length));
        }
        self.append(planes)
    }
}

/// Source identity (kept alive by Page), absolute offset and exact read length.
pub type Key = (usize, usize, usize);
pub struct Page {
    pub source: Arc<Source>,
    pub stamp: u64,
    pub data: Option<io::Result<Vec<u8>>>,
}
pub type Completion = (Key, io::Result<Vec<u8>>);
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuStats {
    pub bytes: usize,
    pub pending: usize,
    pub read: u64,
    pub evicted: u64,
    pub hits: u64,
}
pub struct PageCache {
    pub budget: usize,
    pub stats: CpuStats,
    pub pages: HashMap<Key, Page>,
    /// Failed reads quarantined outside the byte budget and LRU so one broken
    /// page never pins `stats.bytes`, evicts healthy pages, or retries forever.
    pub failed: HashMap<Key, (Weak<Source>, io::ErrorKind)>,
    /// Newly completed reads are protected from competing cold misses until
    /// first use or the next poll. They still count against the byte cap.
    pub arrivals: Vec<Key>,
    pub lru: BTreeSet<(u64, Key)>,
    pub tick: u64,
    pub tx: mpsc::Sender<Completion>,
    pub rx: mpsc::Receiver<Completion>,
}
impl PageCache {
    /// Large contiguous mip ranges should not require one frame per 64 KiB.
    /// The final read is still bounded by the exact requested suffix.
    pub const WINDOW: usize = 4 << 20;
    /// Bound quarantined failure records without charging the healthy byte cap.
    pub const MAX_FAILED: usize = 1024;
    pub fn new(budget: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            budget,
            stats: CpuStats::default(),
            pages: HashMap::with_capacity(64),
            failed: HashMap::with_capacity(16),
            arrivals: Vec::with_capacity(64),
            lru: BTreeSet::new(),
            tick: 0,
            tx,
            rx,
        }
    }
    /// Record a read failure without pinning healthy cache bytes or `File` handles.
    pub fn record_failure(&mut self, key: Key, source: &Arc<Source>, kind: io::ErrorKind) {
        if self.failed.len() >= Self::MAX_FAILED {
            self.failed.retain(|_, (owner, _)| owner.strong_count() > 0);
            if self.failed.len() >= Self::MAX_FAILED {
                self.failed.clear();
            }
        }
        self.failed.insert(key, (Arc::downgrade(source), kind));
    }
    /// Look up a cached failure for a live `Source`, pruning stale entries from dropped sources.
    pub fn failed_kind(&mut self, key: Key) -> Option<io::ErrorKind> {
        let &(ref owner, kind) = self.failed.get(&key)?;
        if owner.strong_count() > 0 {
            Some(kind)
        } else {
            self.failed.remove(&key);
            None
        }
    }
    /// In-flight pages stay charged even across budget cuts. Only completed pages are evictable.
    pub fn trim(&mut self, needed: usize) -> bool {
        while self.stats.bytes.saturating_add(needed) > self.budget {
            let Some((_, key)) = self.lru.pop_first() else {
                return false;
            };
            self.pages.remove(&key);
            self.stats.bytes -= key.2;
            self.stats.evicted += 1;
        }
        true
    }
    pub fn poll(&mut self) {
        for key in self.arrivals.drain(..) {
            if let Some(page) = self.pages.get(&key)
                && page.data.is_some()
            {
                self.lru.insert((page.stamp, key));
            }
        }
        while let Ok((key, result)) = self.rx.try_recv() {
            match result {
                Ok(bytes) => {
                    if let Some(page) = self.pages.get_mut(&key) {
                        self.stats.pending -= 1;
                        self.stats.read += bytes.len() as u64;
                        page.data = Some(Ok(bytes));
                        self.tick += 1;
                        page.stamp = self.tick;
                        if self.stats.bytes > self.budget {
                            self.lru.insert((self.tick, key));
                        } else {
                            self.arrivals.push(key);
                        }
                    }
                }
                Err(err) => {
                    if let Some(page) = self.pages.remove(&key) {
                        self.stats.pending -= 1;
                        self.stats.bytes = self.stats.bytes.saturating_sub(key.2);
                        self.record_failure(key, &page.source, err.kind());
                    }
                }
            }
        }
        self.trim(0);
    }
    /// Resolve the same key for non-blocking probes and queued reads.
    pub fn window_key(
        &self,
        source: &Arc<Source>,
        range: std::ops::Range<usize>,
        offset: usize,
    ) -> io::Result<Option<Key>> {
        let size = self.budget.min(Self::WINDOW) & !15;
        if size == 0 {
            return Ok(None);
        }
        if offset >= range.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let start = range.start + offset / size * size;
        let len = (range.end - start).min(size);
        Ok(Some((Arc::as_ptr(source).addr(), start, len)))
    }
    /// Return a contiguous block-aligned window or enqueue a single flight. Pages
    /// never cross the requested suffix, even on the first low-resolution preview.
    pub fn window(
        &mut self,
        source: &Arc<Source>,
        range: std::ops::Range<usize>,
        offset: usize,
    ) -> io::Result<Option<&[u8]>> {
        let Some(key @ (_, start, len)) = self.window_key(source, range.clone(), offset)? else {
            return Ok(None);
        };
        if let Some(kind) = self.failed_kind(key) {
            return Err(io::Error::from(kind));
        }
        if !self.pages.contains_key(&key) {
            if self.stats.pending >= 64 || !self.trim(len) {
                return Ok(None);
            }
            let tx = self.tx.clone();
            let file = source.clone();
            let workers = global_pool();
            if workers.helper_count == 0 {
                return Err(io::ErrorKind::Unsupported.into());
            }
            if !workers.try_submit(move || {
                let _ = tx.send((key, file.read(start, len)));
            }) {
                return Ok(None);
            }
            self.stats.bytes += len;
            self.stats.pending += 1;
            self.pages.insert(
                key,
                Page {
                    source: source.clone(),
                    stamp: 0,
                    data: None,
                },
            );
            return Ok(None);
        }
        let err_kind = match self.pages.get(&key).and_then(|page| page.data.as_ref()) {
            None => return Ok(None),
            Some(Err(err)) => Some(err.kind()),
            Some(Ok(_)) => None,
        };
        if let Some(kind) = err_kind {
            if let Some(removed) = self.pages.remove(&key) {
                self.lru.remove(&(removed.stamp, key));
                self.stats.bytes = self.stats.bytes.saturating_sub(key.2);
                self.record_failure(key, &removed.source, kind);
            }
            return Err(io::Error::from(kind));
        }
        let Some(page) = self.pages.get_mut(&key) else {
            return Ok(None);
        };
        if page.stamp != self.tick {
            self.lru.remove(&(page.stamp, key));
            self.tick += 1;
            page.stamp = self.tick;
        }
        self.lru.insert((page.stamp, key));
        self.stats.hits += 1;
        let Some(Ok(bytes)) = &page.data else {
            return Ok(None);
        };
        Ok(Some(&bytes[range.start + offset - start..]))
    }
}
