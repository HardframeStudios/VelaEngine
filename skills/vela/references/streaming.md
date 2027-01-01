# Streaming and residency

`asset-cache` shares decoded resources. `async-asset` adds `AssetLoader`. `texture-streaming` adds `ResidencyManager`; `range-streaming` adds file ranges and instance pages. `visibility-streaming` requests geometry and mips from a captured view. `resource-streaming` combines range, visibility and texture buckets, **not** `advanced-lighting` or `ibl`.

## Request once

```rust
use vela::asset::{Slot, loader::AssetLoader, residency::{ResidencyManager, ResourceBudget}};

let loader = AssetLoader { metadata_budget: Some(256 << 20), ..Default::default() };
let handle = loader.request("world.vela")?;
let mut manager = ResidencyManager::new(&device, &queue, ResourceBudget::default());
let mut last_gen = None;
```

Poll `handle.get()`; instantiate on `Some(Ok(asset))`. Keep the handle: dropping all handles skips queued work and discards unpublished results, but cannot interrupt a running read. To reload, `loader.invalidate(path)?` **then** `loader.request(path)?`. `ResourceCache::prune()` removes dead entries.

## Per frame

This path uses `resource-streaming`, `advanced-lighting`, `ibl` and the asset's formats. Settle transforms before capture. Release the scene GPU lock before binding or drawing. Generation starts at zero: bind the fallback table on the **first** frame too.

```rust
pipe.capture_view(&mut scene, camera, &target)?;
let ready = {
    let mut gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
    manager.begin_frame(&mut gpu.pool);
    let ready = manager.prepare_view(&mut gpu.pool, asset, &pipe.list, height)?;
    let stats = manager.update(&mut gpu.pool)?;
    ready
};
if !ready {
    queue.submit([]);
    return Ok(());
}
if last_gen != Some(manager.generation) {
    if !asset.materials.is_empty() { pipe.set_materials(manager.materials(asset)?)?; }
    if let Some(img) = &asset.images[Slot::Environment as usize]
        && let Some(tex) = manager.texture(img) && let Some(sh) = &asset.diffuse {
        vela::asset::upload::install_environment(&mut pipe.renderer, &queue, tex, sh);
    }
    last_gen = Some(manager.generation);
}
pipe.render_captured(&queue, &mut scene, camera, &target, |_| {})?;
```

`prepare_view` requests the environment at target height. `Ok(false)` defers drawing; submit uploads and retry next frame. `Err(BufferTooLarge { required, limit })` needs an explicit fallback or error path: check geometry, UV backfill, pinned DAG pages and device limits. Do not convert all errors to “ready”.

For additional layers use `let (table, map_ids) = manager.materials_with_extra(asset, &extra)?; pipe.set_materials(table)?;`.

## Budgets

- `ResourceBudget` defaults: geometry 128 MiB, textures 256 MiB, uploads 8 MiB/frame. `high_vram()` doubles each. Keep `manager.display_bytes <= manager.budget.texture_bytes` or `update()` returns `TextureError::InvalidSize`.
- GPU-only DAG admission needs GPU clusters, no CPU cluster runs and `INDIRECT_FIRST_INSTANCE`. Budget for hierarchy, feedback, residency and the pinned cut. Per-vertex light loads and evicts with its `DagGroup`. `ADMISSION_FRAMES = 8` is a fade, not an upload delay.
- Without a manager, set `gpu.pool.policy = vela::streaming::StreamingPolicy::Budgeted { upload_bytes_per_frame, max_resident_bytes }`. Inspect `gpu.pool.streamer.latest_stats` and `pipe.supports_gpu_cull()`.
- `InstanceStream::new(&device, source, page_bytes, capacity)?` takes `Arc<Source>`, positive 4-byte-aligned `usize` pages and positive `u32` capacity. Their product must fit buffer and storage-binding limits. Call `stream.request(offset, priority)?` then `manager.stream_instances(&mut stream, allowance)?` before `update`.
