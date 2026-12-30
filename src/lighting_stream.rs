use super::*;

/// Group 1 of the mesh pipelines over the instance storage buffer.
#[cfg(feature = "gpu")]
pub fn instances_group(
    device: &w::Device,
    renderer: &gpu::LitRenderer,
    instances: &InstanceBuffer,
) -> w::BindGroup {
    instances_group_for(device, renderer, &instances.buffer)
}

/// Group 1 of the mesh pipelines over an explicit instance storage buffer.
#[cfg(feature = "gpu")]
pub fn instances_group_for(
    device: &w::Device,
    renderer: &gpu::LitRenderer,
    buffer: &w::Buffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting instances"),
        layout: &renderer.instances_bgl,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

/// One pass's stream over the shared buffers.
#[cfg(feature = "gpu")]
pub fn stream_ref<'a>(
    buffers: Option<gpu::MeshBuffers<'a>>,
    stream: &'a Stream,
    draws: &'a [gpu::IndexedDraw],
    solid: bool,
) -> gpu::MeshStreamRef<'a> {
    gpu::MeshStreamRef {
        buffers,
        rows: stream.buffer.as_ref(),
        draws,
        args: None,
        indirect: stream.multi_draw(),
        solid,
        candidates: stream
            .candidates()
            .map(|(draws, boxes, count)| gpu::Candidates {
                draws,
                boxes,
                count,
            }),
    }
}

/// Resolve the draws of a stream into pooled index ranges.
#[cfg(feature = "gpu")]
pub fn resolve_draws(stream: &Stream, pool: &GeometryPool, out: &mut Vec<gpu::IndexedDraw>) {
    out.clear();
    out.extend(stream.draws.iter().filter_map(|d| {
        let slot = pool.slot(d.key)?;
        Some(gpu::IndexedDraw {
            first_index: slot.first_index,
            index_count: slot.index_count,
            base_vertex: slot.base_vertex as i32,
            instances: d.instances.clone(),
            lod_masked: false,
        })
    }));
    // Without one multi-draw for the cluster runs, each becomes a draw of one instance.
    if stream.multi_draw().is_none() {
        out.extend(
            stream
                .args
                .iter()
                .map(|&[count, _, first, base, instance]| gpu::IndexedDraw {
                    first_index: first,
                    index_count: count,
                    base_vertex: base as i32,
                    instances: instance..instance + 1,
                    lod_masked: false,
                }),
        );
    }
}

#[cfg(feature = "gpu")]
impl LightingPipeline {
    /// Synchronize shadow cache target generation before `SceneLightingExtractor::extract`.
    pub fn sync_shadow_cache(&self, extractor: &mut SceneLightingExtractor) {
        #[cfg(all(feature = "csm", feature = "shadow-cache"))]
        extractor
            .shadow_cache
            .sync_target_generation(self.renderer.shadow_targets.generation);
        #[cfg(not(all(feature = "csm", feature = "shadow-cache")))]
        let _ = extractor;
    }
}
