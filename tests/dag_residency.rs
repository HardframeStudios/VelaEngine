//! Both DAG formats must stay self-contained through relocation and lazy fallback.
use anyhow::{Context, Result};
use vela::{
    dag::{pack_dag_cluster_data, pack_full_vertex},
    prelude::*,
};

pub fn full_precision(g: &Geometry) -> Result<Geometry> {
    Ok(g.virtualized_with(DagBuildConfig {
        max_triangles: 64,
        quantize_vertices: false,
        ..Default::default()
    })?)
}

#[cfg(feature = "textured-geometry")]
#[test]
fn quantized_pages_preserve_normalized_and_tiled_charts() -> Result<()> {
    let plane = Geometry::plane_geometry(2., 2.)?;
    for scale in [1., 3.] {
        let uvs: Vec<_> = plane
            .uvs()
            .context("plane UVs")?
            .iter()
            .map(|&[u, v]| [scale * u - (scale - 1.), v * 0.375])
            .collect();
        let mesh = plane.with_uvs(uvs.clone())?.virtualized(64)?;
        let dag = mesh.dag().context("plane DAG")?;
        assert_eq!(dag.clusters[0].packed_uvs(), scale == 1.);
        let mut decoded: Vec<_> = dag.cluster_uvs(0).context("plane UVs")?.collect();
        for [u, v] in uvs {
            let i = decoded
                .iter()
                .position(|&[a, b]| (a - u).abs() + (b - v).abs() < 0.00001)
                .context("UV missing or clamped")?;
            decoded.swap_remove(i);
        }
        assert!(decoded.is_empty());
    }
    Ok(())
}

#[test]
fn full_vertices_survive_every_level_without_source_indices() -> Result<()> {
    let source = Geometry::surface(24, 20, |u, v| {
        Vertex::new(Vec3::new(u, v, (u * v * 3.).sin()), Vec3::new(-0., u, 2.))
    })?;
    let full = full_precision(&source)?;
    let dag = full.dag().context("full DAG")?;
    assert!(dag.max_lod > 0);
    let original: std::collections::HashSet<_> = source
        .vertices()
        .iter()
        .copied()
        .map(pack_full_vertex)
        .collect();
    for (ci, c) in dag.clusters.iter().enumerate() {
        assert!(!c.quantized);
        let stride = if cfg!(feature = "textured-geometry") {
            8
        } else {
            6
        };
        assert_eq!(c.vert_word_count, stride * u32::from(c.vert_count));
        #[cfg(feature = "textured-geometry")]
        {
            let uvs = dag.cluster_uvs(ci).context("missing UV plane")?;
            assert_eq!(uvs.len(), usize::from(c.vert_count));
            for (uv, v) in uvs.zip(dag.decode_cluster_vertices(ci, &[])) {
                assert!(uv.iter().all(|x| (0.0..=1.0).contains(x)));
                if c.lod_level == 0 {
                    assert_eq!(uv, v.position[..2]);
                }
            }
        }
        let decoded = dag.decode_cluster_vertices(ci, &[]);
        assert_eq!(decoded.len(), usize::from(c.vert_count));
        for (i, v) in decoded.into_iter().enumerate() {
            if c.lod_level == 0 {
                assert!(original.contains(&pack_full_vertex(v)));
            }
            let distance = (Vec3::from(v.position) - Vec3::from(c.center)).abs();
            assert!(distance.cmple(Vec3::from(c.half) + Vec3::splat(1e-5)).all());
            // The quantized simplifier snaps *before* selecting its collapses;
            // its coarse mesh need not share this mesh's topology or ordering.
            let word = c.vert_word_offset as usize + 6 * i;
            assert_eq!(pack_full_vertex(v), dag.vert_words[word..word + 6]);
            if c.lod_level != 0 {
                assert!(Vec3::from(v.normal).is_normalized());
            }
        }
    }
    // The alternate public packer must use the same format, even after a prefix.
    let mut words = vec![0; 7];
    let mut tris = Vec::with_capacity(1);
    let c = pack_dag_cluster_data(
        source.vertices(),
        &[[2, 0, 1]],
        &dag.lattice,
        false,
        &mut words,
        &mut tris,
    );
    assert_eq!((c.vert_word_offset, c.vert_word_count), (7, 18));
    assert_eq!(&words[7..13], &pack_full_vertex(source.vertices()[2]));
    Ok(())
}

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
mod gpu_tests {
    use super::*;
    use vela::{
        gpu::{self, GeometryPool, Stream, StreamInput, wgpu as w},
        streaming::StreamingPolicy,
        view::{Batch, ClusterDraw},
    };

    #[test]
    fn repack_preserves_dag_only_base_only_and_mixed_slots() -> Result<()> {
        let Ok(adapter) =
            pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
        else {
            return Ok(());
        };
        let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
        let sphere = Geometry::sphere_geometry(1., 24, 16)?;
        let raw = full_precision(&sphere)?;
        let quantized = sphere.virtualized(64)?;
        // One triangle per meshlet in tiny groups leaves a multi-page terminal cut.
        let fallback = Geometry::box_geometry(1., 1., 1.)?.virtualized_with(DagBuildConfig {
            max_triangles: 1,
            group_size: 2,
            ..Default::default()
        })?;
        let flat = Geometry::box_geometry(1., 2., 3.)?.clustered(8)?;
        for policy in [
            StreamingPolicy::Immediate,
            StreamingPolicy::Budgeted {
                upload_bytes_per_frame: 4096,
                max_resident_bytes: 8192,
            },
        ] {
            let mut pool = GeometryPool::with_capacity(&device, 1, 1);
            pool.policy = policy;
            pool.ensure(&device, &queue, &quantized)?;
            pool.ensure(&device, &queue, &raw)?;
            assert_eq!((pool.vertex_len, pool.index_len), (0, 0));
            assert_eq!((pool.vertex_capacity, pool.index_capacity), (1, 1));
            assert!(pool.streamer.assets[1].groups[0].vert_offset > 0);
            let mut bytes = 0;
            for g in [&quantized, &raw] {
                let dag = g.dag().context("DAG")?;
                let resident = match policy {
                    StreamingPolicy::Immediate => dag.groups.len(),
                    StreamingPolicy::Budgeted { .. } => dag.pinned_group_count(),
                };
                bytes += (0..resident)
                    .map(|i| dag.group_payload_bytes(i))
                    .sum::<u64>();
            }
            assert_eq!(pool.streamer.resident_bytes, bytes);
            for asset in &mut pool.streamer.assets {
                let dag = &asset.dag;
                match policy {
                    StreamingPolicy::Budgeted { .. } => {
                        // Even a very fine view can draw only the pinned fallback.
                        assert_eq!(
                            asset.resident_cut_bound(0., 0., 12, true),
                            dag.orthographic_cut_bound(f32::MAX, f32::MAX, true)
                        );
                    }
                    StreamingPolicy::Immediate => {
                        let leaves = (dag.leaf_clusters, dag.leaf_triangles);
                        assert_eq!(asset.resident_cut_bound(0., 0., 12, true), leaves);
                        for g in asset.groups.iter_mut().skip(dag.pinned_group_count()) {
                            g.admission_stamp = 10;
                        }
                        assert_eq!(
                            asset.resident_cut_bound(0., 0., 12, true),
                            dag.orthographic_cut_bound(0., 0., false)
                        );
                        assert_eq!(asset.resident_cut_bound(0., 0., 12, false), leaves);
                        assert_eq!(asset.resident_cut_bound(0., 0., 18, true), leaves);
                    }
                }
            }
            pool.ensure(&device, &queue, &flat)?;
            pool.ensure_base(&device, &queue, &fallback)?;
            let mut stream = Stream::default();
            let batch = [Batch {
                geometry: raw.clone(),
                instances: 0..1,
                clustered: 1,
            }];
            let input = StreamInput {
                rows: &[0],
                batches: &batch,
                clusters: &[],
                boxes: &[],
            };
            // A CPU run of an already streamed asset must allocate the indexed copy once.
            let runs = [ClusterDraw {
                batch: 0,
                instance: 0,
                first_index: 3,
                index_count: 6,
            }];
            stream.upload(
                &device,
                &queue,
                StreamInput {
                    clusters: &runs,
                    ..input
                },
                &mut pool,
            )?;
            pool.ensure_base(&device, &queue, &raw)?;
            pool.repack(&device, &queue, [0; 5])?;
            let slot = pool.slot(raw.key()).context("mixed slot")?;
            assert!(slot.dag_group_count > 0);
            assert_eq!(slot.index_count as usize, raw.indices().len());
            assert_eq!(
                pool.slot(quantized.key()).context("GPU only")?.index_count,
                0
            );
            assert_eq!(
                pool.slot(fallback.key())
                    .context("CPU only")?
                    .dag_group_count,
                0
            );
            assert_eq!(
                pool.vertex_len as usize,
                flat.vertices().len() + sphere.vertices().len() + fallback.vertices().len()
            );
            assert_eq!(
                pool.index_len as usize,
                flat.indices().len() + sphere.indices().len() + fallback.indices().len()
            );
            assert_eq!(pool.streamer.assets.len(), 2);
            assert_eq!(pool.streamer.resident_bytes, bytes);
            assert!(pool.streamer.verify_top_down_invariant());
            stream.resolve_clusters(&device, &queue, &pool);
            assert_eq!(
                stream.args,
                [[6, 1, slot.first_index + 3, slot.base_vertex, 0]]
            );
            stream.upload_with_culling(&device, &queue, input, &mut pool, false)?;
            assert_eq!(stream.draws.len(), 1);
            assert!(stream.clustered_instances.is_empty());
            // The reverse promotion occurs in one batch when only one instance
            // opts into cluster culling; the other still needs indexed ranges.
            let old = pool.slot(fallback.key()).context("base")?.clone();
            let mixed = [Batch {
                geometry: fallback.clone(),
                instances: 0..2,
                clustered: 1,
            }];
            stream.upload(
                &device,
                &queue,
                StreamInput {
                    batches: &mixed,
                    rows: &[0, 1],
                    ..input
                },
                &mut pool,
            )?;
            if device
                .features()
                .contains(w::Features::INDIRECT_FIRST_INSTANCE)
            {
                stream.resolve_clusters(&device, &queue, &pool);
                assert_eq!(stream.draws[0].instances, 0..1);
                assert_eq!(stream.dag_jobs.len(), 2);
            } else {
                assert_eq!(stream.draws[0].instances, 0..2);
                pool.ensure(&device, &queue, &fallback)?;
            }
            let both = pool.slot(fallback.key()).context("promoted")?;
            assert!(both.dag_group_count > 0);
            assert_eq!(
                (old.base_vertex, old.first_index),
                (both.base_vertex, both.first_index)
            );
            pool.repack(&device, &queue, [0; 5])?;
            let ai = pool
                .streamer
                .assets
                .iter()
                .position(|a| a.key == fallback.key())
                .context("promoted asset")?;
            let pinned = pool.streamer.assets[ai].dag.pinned_group_count();
            assert!(pinned > 1);
            pool.evict_leaf(&queue, ai, pinned - 1);
            assert!(
                pool.streamer.assets[ai].groups[..pinned]
                    .iter()
                    .all(|g| g.resident)
            );
        }
        queue.submit([]);
        device.poll(w::PollType::wait_indefinitely())?;
        Ok(())
    }

    #[cfg(feature = "lighting")]
    #[test]
    fn full_precision_root_draws_from_a_nonzero_page_without_base_vertices() -> Result<()> {
        use vela::lighting::{LightingPipeline, STAGE_HDR};
        let Ok(adapter) =
            pollster::block_on(w::Instance::default().request_adapter(&Default::default()))
        else {
            return Ok(());
        };
        let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
        if !device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE)
        {
            return Ok(());
        }
        let format = w::TextureFormat::Rgba8UnormSrgb;
        let mut pipe = LightingPipeline::new(&device, &queue, format, 64, 64, 64);
        let prefix = Geometry::box_geometry(1., 1., 1.)?.virtualized(64)?;
        let raw = full_precision(&Geometry::sphere_geometry(1., 24, 16)?)?;
        let pinned = |dag: &ClusterDag| {
            (0..dag.pinned_group_count())
                .map(|gid| dag.group_payload_bytes(gid))
                .sum::<u64>()
        };
        let cap = pinned(prefix.dag().context("prefix")?) + pinned(raw.dag().context("full")?);
        {
            let mut gpu = gpu::lock_scene(&pipe.scene_gpu);
            gpu.pool.policy = StreamingPolicy::Budgeted {
                upload_bytes_per_frame: 4096,
                max_resident_bytes: cap,
            };
            gpu.pool.ensure(&device, &queue, &prefix)?;
        }
        let mut scene = Scene::new();
        scene.background = Vec3::new(0., 0., 1.);
        scene
            .add("sky")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 1.));
        scene
            .add("sphere")
            .with(Mesh::new(raw, 0xff0000).with_shadows(false));
        let camera = scene
            .add("camera")
            .at(0., 0., 4.)
            .with(Camera::orthographic(4., 0.1, 10.))
            .id();
        let target = device.create_texture(&w::TextureDescriptor {
            label: None,
            size: w::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let readback = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: 256 * 64,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for hdr in [false, true] {
            pipe.settings.set_stage(STAGE_HDR, hdr);
            pipe.render(&queue, &mut scene, camera, &view)?;
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                w::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                target.size(),
            );
            queue.submit([encoder.finish()]);
            readback.slice(..).map_async(w::MapMode::Read, |_| ());
            device.poll(w::PollType::wait_indefinitely())?;
            let pixels = readback.slice(..).get_mapped_range()?;
            let center = 32 * 256 + 32 * 4;
            assert!(
                pixels[center] > pixels[center + 2],
                "missing red sphere (HDR={hdr})"
            );
            drop(pixels);
            readback.unmap();
            let gpu = gpu::lock_scene(&pipe.scene_gpu);
            assert_eq!((gpu.pool.vertex_len, gpu.pool.index_len), (0, 0));
            assert!(gpu.pool.streamer.assets[1].groups[0].vert_offset > 0);
            assert_eq!(gpu.pool.streamer.resident_bytes, cap);
        }
        Ok(())
    }
}
