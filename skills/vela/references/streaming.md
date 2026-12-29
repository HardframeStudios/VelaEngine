# Streaming, Residency & Budgets

Features: `asset-cache` (`ResourceCache`/`CachedAsset`/`SharedImage`), `async-asset` (`AssetLoader`), `texture-streaming` (`ResidencyManager`/`ResourceBudget`), `range-streaming` (`Source`/`PageCache`/`InstanceStream`, `metadata_budget`), `visibility-streaming` (`prepare_view`/`request_view`, needs `pbr`), `texture-buckets`, `resource-streaming` (`range+buckets+visibility`), `mip-reuse`, `gpu-driven`, `pipeline-cache`.

## Invariants

- Keep `AssetHandle` alive while using the asset (dropping all handles cancels work and releases CPU cache). `loader.invalidate(path)` reloads changed files; `ResourceCache::prune()` drops dead entries.
- `ResourceBudget.texture_bytes` must include `manager.display_bytes` or `update()` returns `TextureError::InvalidSize`.
- Do not draw when `prepare_view` returns `Ok(false)` (budget deferred): call `queue.submit([])` and retry next frame. A single mesh exceeding `upload_bytes_per_frame`/`geometry_bytes` returns `Err(BufferTooLarge { required, limit })` once everything else is resident, and again on later frames: report it once and draw instead of leaving the frame loop with `?`. Drawing uploads that mesh past the budget; hide it to stay within.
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
let ready = manager.prepare_view(&mut gpu.pool, asset, &pipe.list, height) // mesh LODs + projected mips
    .unwrap_or_else(|error| { // a mesh over the budget, the rest is resident; `told: bool` outlives the frame
        if !std::mem::replace(&mut told, true) { eprintln!("a mesh is over the budget: {error}"); }
        true
    });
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

- **`InstanceStream` (`range-streaming`):** `let mut stream = InstanceStream::new(&device, source, page_bytes /* % 4 == 0 */, cap)?;` → `stream.request(offset, prio)?;` → `manager.stream_instances(&mut stream, allowance)?;` before `update`.
- **Standalone DAG budget:** `gpu::lock_scene(&pipe.scene_gpu).pool.policy = StreamingPolicy::Budgeted { upload_bytes_per_frame, max_resident_bytes }` (coarse cut pinned first, `ADMISSION_FRAMES = 8`). Camera demand goes before shadow-only demand (`CAMERA_PRIORITY_BAND`); shadows get one readback after `SHADOW_WAITS` without a page and never evict what the camera sees, so give `max_resident_bytes` room for both. Per-vertex baked light counts in `max_resident_bytes` and loads/evicts with its `BakedGroup`.
- **Diagnostics:** `stats` (`ResourceStats`), `gpu.pool.streaming_stats()`, `pipe.supports_gpu_cull()`.
