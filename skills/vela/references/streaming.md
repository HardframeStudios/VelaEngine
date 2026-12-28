# Streaming, Residency & Budgets

Features: `asset-cache` (`ResourceCache`/`CachedAsset`/`SharedImage`), `async-asset` (`AssetLoader`), `texture-streaming` (`ResidencyManager`/`ResourceBudget`), `range-streaming` (`Source`/`PageCache`/`InstanceStream`, `metadata_budget`), `visibility-streaming` (`prepare_view`/`request_view`, needs `pbr`), `texture-buckets`, `resource-streaming` (`range+buckets+visibility`), `mip-reuse`, `gpu-driven`, `pipeline-cache`.

## Invariants

- Keep `AssetHandle` alive while using the asset (dropping all handles cancels work and releases CPU cache). `loader.invalidate(path)` reloads changed files; `ResourceCache::prune()` drops dead entries.
- `ResourceBudget.texture_bytes` must include `manager.display_bytes` or `update()` returns `TextureError::InvalidSize`.
- Do not draw when `prepare_view` returns `Ok(false)` (budget deferred): call `queue.submit([])` and retry next frame. `Err(BufferTooLarge { required, limit })` means a mesh cannot fit into `upload_bytes_per_frame`, or into `geometry_bytes` beside what is loaded; the rest of the view is still prepared. `manager.rejected` lists each as `(Geometry::key(), error)`: raise the budget or stop drawing them.
- Budgeted hierarchies: `pool.streamer.latest_stats.refused_groups_frame` counts wanted groups that found no room. Their parents are drawn. If it stays above 0 under a camera at rest, raise `max_resident_bytes` (or `geometry_bytes`), unless a buffer is at `max_storage_buffer_binding_size`.
- `upload_bytes_per_frame` (both budgets) is exceeded in one case: a DAG group is uploaded whole, and one larger than the budget goes alone in its frame, one such group per frame at most. Set it above the largest `dag.group_payload_bytes(i)` plus its baked light to avoid that. In `ResourceBudget`, 0 pauses uploads.
- Images and instance pages that cannot be read never return `Err`: they are skipped, so check `stats.failed` every frame. Reasons: `manager.entries` (`Entry::error`), `stream.failed` (offset → `io::ErrorKind`). Replace a file in use by rename, never in place, then `loader.invalidate(path)`.
- Drop the `gpu::lock_scene` guard **before** `set_materials` or `render_captured`. Rebind materials/environment only when `manager.generation` changes.

## Setup & Frame Loop

```rust
use vela::asset::{Slot, loader::AssetLoader, residency::{ResidencyManager, ResourceBudget}};
use vela::streaming::StreamingPolicy;

// Default ResourceBudget: { geometry_bytes: 128<<20, texture_bytes: 256<<20, upload_bytes_per_frame: 8<<20 }
// (ResourceBudget::high_vram() = 512 MiB textures, 256 MiB geom, 16 MiB/frame); AssetLoader default max_file_bytes = 4 GiB
let loader = AssetLoader { metadata_budget: Some(256 << 20), ..Default::default() }; // range-streaming
let handle = loader.request("world.vela")?; // poll handle.get() (or handle.wait() in CLI tools)
// Once Some(Ok(asset)): asset.instantiate(&mut scene)?; scene.update_world();
let mut manager = ResidencyManager::new(&device, &queue, ResourceBudget::default());

// Per frame after transforms settle:
pipe.capture_view(&mut scene, camera, &target)?; // do not mutate transforms after
let mut gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
manager.begin_frame(&mut gpu.pool);
let ready = manager.prepare_view(&mut gpu.pool, asset, &pipe.list, height)?; // mesh LODs + projected mips
let stats = manager.update(&mut gpu.pool)?; // writes queue, sets Budgeted pool policy
drop(gpu);
if !ready { queue.submit([]); return Ok(()); } // skipping a captured frame is safe: shadow caches read the scene journal
if manager.generation != last_gen {
    if !asset.materials.is_empty() { pipe.set_materials(manager.materials(asset)?)?; } // or manager.materials_with_extra(asset, &extra)?
    if let Some(img) = &asset.images[Slot::Environment as usize]
        && let Some(tex) = manager.texture(img) && let Some(sh) = &asset.diffuse {
        vela::asset::upload::install_environment(&mut pipe.renderer, &queue, tex, sh);
    }
    last_gen = manager.generation;
}
pipe.render_captured(&queue, &mut scene, camera, &target, |_| {})?;
```

- **`InstanceStream` (`range-streaming`):** `let mut stream = InstanceStream::new(&device, source, page_bytes /* % 4 == 0 */, cap)?;` → `stream.request(offset, prio)?;` → `manager.stream_instances(&mut stream, allowance)?;` before `update`; draw `stream.active`.
- **Standalone DAG budget:** `gpu::lock_scene(&pipe.scene_gpu).pool.policy = StreamingPolicy::Budgeted { upload_bytes_per_frame, max_resident_bytes }` (coarse cut pinned first, `ADMISSION_FRAMES = 8`). Per-vertex baked light counts in `max_resident_bytes` and loads/evicts with its `BakedGroup`.
- **Diagnostics:** `stats` (`ResourceStats`), `gpu.pool.streaming_stats()`, `pipe.supports_gpu_cull()`.
