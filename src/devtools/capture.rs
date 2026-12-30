use super::*;
use crate::view::{Projection, ViewError};
use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex},
};

pub type ResourceWatch = Box<dyn Fn(&World) -> Option<Value> + Send + Sync>;
pub type Watch = Box<dyn Fn(&Scene, Object) -> Option<Value> + Send + Sync>;

pub type DrawRecord = (u32, usize, usize, usize);

/// Cache key identifying an unchanged pickable snapshot of a [`RenderList`].
pub type PickKey = (u32, u64, u64, u64, usize, usize, [u32; 16]);

/// Pool of recycled [`RenderList`] buffers reused across DevTools captures to avoid per-frame allocations.
#[derive(Default)]
pub struct PickPool(pub Mutex<Vec<RenderList>>);

/// Pooled picking snapshot that returns its [`RenderList`] backing buffers to [`PickPool`] on drop.
pub struct PooledPick {
    pub list: Option<RenderList>,
    pub pool: Arc<PickPool>,
}

impl Drop for PooledPick {
    fn drop(&mut self) {
        if let Some(list) = self.list.take()
            && let Ok(mut guard) = self.pool.0.lock()
            && guard.len() < 8
        {
            guard.push(list);
        }
    }
}

/// Cached per-slot `Arc<Node>` entry reused across frames whenever node state is unchanged.
pub struct CachedNode {
    pub generation: u32,
    pub node_epoch: u64,
    pub parent: Option<Object>,
    pub draw: Option<(usize, usize, usize)>,
    pub node: Arc<Node>,
    pub warnings: Vec<String>,
}

/// Reusable per-probe capture scratch and `Arc<Node>` cache.
#[derive(Default)]
pub struct CaptureCache {
    pub scene_id: Option<NonZeroU32>,
    pub store_epoch: u64,
    pub cam_layers: u32,
    pub drawn: Vec<Option<DrawRecord>>,
    pub slots: Vec<Option<CachedNode>>,
    pub last_pick_key: PickKey,
    pub last_pick: Option<Arc<PooledPick>>,
}

/// The host chooses what custom component values may leave its thread.
/// Type names (even for unregistered components) are always included.
#[derive(Default)]
pub struct Probe {
    pub resources: Vec<(&'static str, ResourceWatch)>,
    pub watches: Vec<(&'static str, Watch)>,
    pub cache: Mutex<CaptureCache>,
    pub pick_pool: Arc<PickPool>,
}

impl Probe {
    /// Opt in to exposing a world resource without requiring it to implement Serialize.
    pub fn watch_resource<T: 'static>(
        &mut self,
        read: impl Fn(&T) -> Value + Send + Sync + 'static,
    ) -> &mut Self {
        self.resources.push((
            std::any::type_name::<T>(),
            Box::new(move |world| world.resources.get::<T>().map(&read)),
        ));
        self
    }

    pub fn watch<T: 'static>(
        &mut self,
        read: impl Fn(&T) -> Value + Send + Sync + 'static,
    ) -> &mut Self {
        self.watches.push((
            std::any::type_name::<T>(),
            Box::new(move |scene, id| scene.get::<T>(id).map(&read)),
        ));
        self
    }

    /// Describe a synchronized world and its matching extracted view. Does not
    /// re-extract, render, read back the GPU, or borrow any data after return.
    pub fn capture(
        &self,
        world: &World,
        camera: Object,
        view: &RenderList,
    ) -> Result<Frame, ViewError> {
        let mut frame = self.capture_scene(&world.scene, world.time, camera, view)?;
        frame.resources = self
            .resources
            .iter()
            .filter_map(|(name, read)| Some((*name, read(world)?)))
            .collect();
        Ok(frame)
    }

    /// Describe a synchronized [`Scene`], [`Time`], and matching [`RenderList`] directly,
    /// reusing unchanged `Arc<Node>` entries across frames.
    pub fn capture_scene(
        &self,
        scene: &Scene,
        time: Time,
        camera: Object,
        view: &RenderList,
    ) -> Result<Frame, ViewError> {
        let start = Instant::now();
        if scene.is_dirty() {
            return Err(ViewError::DirtyScene);
        }
        let meshes = scene.components.get::<Mesh>();
        let cameras = scene.components.get::<Camera>();
        let cam = cameras
            .and_then(|c| c.get(camera))
            .ok_or(ViewError::MissingCamera)?;

        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let num_slots = scene.graph.nodes.len();
        let store_epoch = scene.components.epoch();
        let can_reuse = self.watches.is_empty()
            && cache.scene_id == Some(scene.id)
            && cache.store_epoch == store_epoch
            && cache.cam_layers == cam.layers;
        if !can_reuse {
            cache.slots.clear();
            cache.scene_id = Some(scene.id);
            cache.store_epoch = store_epoch;
            cache.cam_layers = cam.layers;
        }
        if cache.slots.len() < num_slots {
            cache.slots.resize_with(num_slots, || None);
        }
        cache.drawn.clear();
        cache.drawn.resize(num_slots, None);

        let mut batches = Vec::with_capacity(view.batches().len());
        let view_objects = view.objects();
        for (batch_id, b) in view.batches().iter().enumerate() {
            let g = &b.geometry;
            let key = g.key();
            for index in b.instances.clone() {
                let id = view_objects[index as usize];
                if let Some(slot) = cache.drawn.get_mut(id.index()) {
                    *slot = Some((id.generation, batch_id, index as usize, key));
                }
            }
            batches.push(Draw {
                start: b.instances.start,
                count: b.instances.len() as u32,
                vertices: g.vertices().len(),
                triangles: g.indices().len() / 3,
                bytes: std::mem::size_of_val(g.vertices()) + std::mem::size_of_val(g.indices()),
            });
        }

        let mut nodes = Vec::with_capacity(scene.len());
        let mut warnings = crate::gpu::adapter::ADAPTER_WARNINGS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (slot, raw) in scene.graph.nodes.iter().enumerate() {
            if !raw.live {
                cache.slots[slot] = None;
                continue;
            }
            let id = Object {
                scene: scene.id,
                slot: slot as u32,
                generation: raw.generation,
            };
            let draw = cache
                .drawn
                .get(slot)
                .and_then(|d| *d)
                .filter(|d| d.0 == raw.generation)
                .map(|(_, b, i, k)| (b, i, k));

            if can_reuse
                && let Some(cached) = &cache.slots[slot]
                && cached.generation == raw.generation
                && cached.node_epoch == raw.epoch
                && cached.parent == raw.parent
                && cached.draw == draw
            {
                if !cached.warnings.is_empty() {
                    warnings.extend(cached.warnings.iter().cloned());
                }
                nodes.push(Arc::clone(&cached.node));
                continue;
            }

            let key = id.debug_id();
            let local = raw.local;
            let matrix = scene.graph.worlds[slot];
            let inherited = scene.graph.inherited[slot] != 0;
            let mut slot_warnings = Vec::new();
            let invalid = !matrix.is_finite() || matrix.matrix3.determinant() == 0.;
            if invalid {
                slot_warnings.push(format!("{key} · singular or non-finite transform"));
            }
            let mesh = meshes.and_then(|col| col.get(id)).map(|m| {
                let mat = m.material;
                let bounds = m.bounds().transformed(matrix);
                if !mat.color.is_finite()
                    || !mat.emissive.is_finite()
                    || !mat.roughness.is_finite()
                    || !mat.metalness.is_finite()
                {
                    slot_warnings.push(format!("{key} · non-finite material"));
                }
                Surface {
                    layers: m.layers,
                    color: mat.color.to_array(),
                    metalness: mat.metalness,
                    roughness: mat.roughness,
                    emissive: mat.emissive.to_array(),
                    vertices: m.geometry().vertices().len(),
                    triangles: m.geometry().indices().len() / 3,
                    lods: m.lods().map(|(e, g)| (e, g.indices().len() / 3)).collect(),
                    center: bounds.center.to_array(),
                    half_size: bounds.half_size.to_array(),
                    status: if draw.is_some() {
                        "drawn"
                    } else if !inherited {
                        "hidden"
                    } else if m.layers & cam.layers == 0 {
                        "layers"
                    } else if invalid {
                        "invalid"
                    } else {
                        "frustum"
                    },
                    batch: draw.map(|d| d.0),
                    instance: draw.map(|d| d.1),
                    simplified: draw.is_some_and(|d| d.2 != m.geometry().key()),
                }
            });
            let mut components: Vec<_> = scene.component_names(id).collect();
            components.sort_unstable();
            let arc_node = Arc::new(Node {
                id: key,
                name: scene.graph.meta[slot].name.to_string(),
                parent: raw.parent.map(Object::debug_id),
                components,
                data: self
                    .watches
                    .iter()
                    .filter_map(|(name, read)| Some((*name, read(scene, id)?)))
                    .collect(),
                visible: raw.visible,
                inherited,
                position: local.position.to_array(),
                rotation: local.rotation.to_array(),
                scale: local.scale.to_array(),
                world: Mat4::from(matrix).to_cols_array(),
                camera: cameras.and_then(|col| col.get(id)).map(lens),
                mesh,
            });
            if !slot_warnings.is_empty() {
                warnings.extend(slot_warnings.iter().cloned());
            }
            if self.watches.is_empty() {
                cache.slots[slot] = Some(CachedNode {
                    generation: raw.generation,
                    node_epoch: raw.epoch,
                    parent: raw.parent,
                    draw,
                    node: Arc::clone(&arc_node),
                    warnings: slot_warnings,
                });
            }
            nodes.push(arc_node);
        }
        let pick_key: PickKey = (
            view.scene_id,
            view.graph_epoch,
            view.mesh_epoch,
            view.instanced_epoch,
            view.objects().len(),
            view.cloud_count(),
            view.view_projection().to_cols_array().map(f32::to_bits),
        );
        let pooled = if cache.last_pick_key == pick_key
            && let Some(existing) = &cache.last_pick
            // Equal aspect ratios can still produce different LOD cuts after
            // resizing. Compare retained handles, not a lossy projection hash.
            && let Some(last) = &existing.list
            && last.batches().len() == view.batches().len()
            && last.batches().iter().zip(view.batches()).all(|(a,b)|
                a.geometry.key() == b.geometry.key() && a.instances == b.instances)
        {
            Arc::clone(existing)
        } else {
            // Release prior cached ref first so an unheld RenderList returns to `pick_pool`.
            cache.last_pick = None;
            let mut recycled = self
                .pick_pool
                .0
                .lock()
                .ok()
                .and_then(|mut g| g.pop())
                .unwrap_or_default();
            recycled.copy_pick_from(view);
            let next = Arc::new(PooledPick {
                list: Some(recycled),
                pool: Arc::clone(&self.pick_pool),
            });
            cache.last_pick_key = pick_key;
            cache.last_pick = Some(Arc::clone(&next));
            next
        };
        drop(cache);

        let stats = view.stats();
        let pick = Box::new(move |x, y| {
            let Some(frozen) = pooled.list.as_ref() else {
                return Value::Null;
            };
            let Some(hit) = frozen.pick(Vec2::new(x, y)) else {
                return Value::Null;
            };
            if let Some((center, radius)) = hit.cloud_sphere {
                let normal = (hit.position - center).normalize_or_zero();
                let distance = (hit.position - frozen.eye()).length();
                return json!({
                    "id": hit.object.debug_id(),
                    "sphere": hit.triangle,
                    "position": hit.position.to_array(),
                    "normal": normal.to_array(),
                    "center": center.to_array(),
                    "radius": radius,
                    "distance": distance,
                    "area": 4.0 * std::f32::consts::PI * radius * radius,
                });
            }
            // Resolve the actual submitted LOD and exact instance (including InstancedMesh).
            let index = if frozen.objects().get(hit.instance) == Some(&hit.object) {
                hit.instance
            } else {
                let Some(pos) = frozen.objects().iter().position(|id| *id == hit.object) else {
                    return Value::Null;
                };
                pos
            };
            let Some(batch) = frozen
                .batches()
                .iter()
                .find(|b| b.instances.contains(&(index as u32)))
            else {
                return Value::Null;
            };
            let geometry = &batch.geometry;
            let indices = geometry.indices().as_chunks::<3>().0[hit.raw_triangle];
            let world = frozen.instances()[index].world();
            let vertices = indices
                .map(|i| world.transform_point3(geometry.vertices()[i as usize].position.into()));
            let [a, b, c] = vertices;
            let normal = (b - a).cross(c - a) * world.matrix3.determinant().signum();
            json!({
                "id": hit.object.debug_id(),
                "triangle": hit.triangle,
                "position": hit.position.to_array(),
                "barycentric": hit.barycentric.to_array(),
                "indices": indices,
                "vertices": vertices.map(|v| v.to_array()),
                "normal": normal.normalize_or_zero().to_array(),
                "area": 0.5 * normal.length()
            })
        });
        #[cfg(feature = "gpu")]
        warnings.extend(refused_warnings(scene, view));
        Ok(Frame {
            sample: Sample {
                frame: time.frame(),
                tick: time.tick(),
                elapsed_ms: ms(time.elapsed()),
                dt_ms: ms(time.delta()),
                alpha: time.alpha(),
                objects: nodes.len(),
                considered: stats.considered,
                visible: view.objects().len(),
                culled: stats.culled,
                simplified: stats.simplified,
                triangles: stats.triangles,
                draws: batches.len(),
                stream_bytes: if !view.instances().is_empty() {
                    std::mem::size_of_val(view.instances())
                } else {
                    view.rows().len() * std::mem::size_of::<crate::view::Instance>()
                },
                geometry_bytes: batches.iter().map(|b| b.bytes).sum(),
                warnings: warnings.len(),
                extract_ms: view.extract_ms,
                capture_ms: ms(start.elapsed()),
                ..Default::default()
            },
            camera: camera.debug_id(),
            eye: view.eye().to_array(),
            clip: view.view_projection().to_cols_array(),
            nodes,
            batches,
            warnings,
            pick: Some(pick),
            ..Default::default()
        })
    }
}

pub fn lens(camera: &Camera) -> Lens {
    let (projection, fov_degrees, height) = match camera.projection {
        Projection::Perspective { fov } => ("perspective", Some(fov), None),
        Projection::Orthographic { height } => ("orthographic", None, Some(height)),
        Projection::OrthographicOffCenter { top, bottom, .. } => {
            ("orthographic", None, Some((top - bottom).abs()))
        }
    };
    Lens {
        projection,
        fov_degrees,
        height,
        near: camera.near,
        far: camera.far,
        layers: camera.layers,
        lod_pixels: camera.lod_pixels,
    }
}

/// One line for each [`crate::gpu::Refused`] of the last frame that is in the scene.
#[cfg(feature = "gpu")]
pub fn refused_warnings<'a>(
    scene: &'a Scene,
    view: &'a RenderList,
) -> impl Iterator<Item = String> + 'a {
    use crate::gpu::Refused;
    view.refused.iter().filter_map(move |refused| {
        let room = match refused {
            Refused::Mesh(room) | Refused::Clusters(room) | Refused::Cloud(room) => room,
            Refused::Instances(rows) | Refused::Clouds(rows) => {
                return Some(match rows.object {
                    Some(id) => format!("{} · {refused}", id.debug_id()),
                    None => refused.to_string(),
                });
            }
            #[cfg(feature = "baked-light")]
            Refused::BakedLight(_) => return Some(refused.to_string()),
            #[cfg(feature = "advanced-lighting")]
            Refused::UntexturedClusters(why) => {
                return Some(match why.object {
                    Some(id) => format!("{} · {refused}", id.debug_id()),
                    None => refused.to_string(),
                });
            }
        };
        let drawn_with = |mesh: &Mesh| {
            mesh.geometry.key() == room.key || mesh.lods().any(|(_, level)| level.key() == room.key)
        };
        let single = scene.iter::<Mesh>().filter(|(_, mesh)| drawn_with(mesh));
        let many = scene
            .iter::<crate::three::InstancedMesh>()
            .filter(|(_, many)| drawn_with(&many.mesh));
        let mut ids = (single.map(|(id, _)| id)).chain(many.map(|(id, _)| id));
        #[cfg(feature = "clouds")]
        let mut ids = ids.by_ref().chain(
            (scene.iter::<crate::cloud::SphereCloud>())
                .filter(|(_, cloud)| cloud.key() == room.key)
                .map(|(id, _)| id),
        );
        let first = ids.next()?.debug_id();
        Some(match ids.count() {
            0 => format!("{first} · {refused}"),
            more => format!("{first} and {more} more · {refused}"),
        })
    })
}

/// Show how many triangles full buffers left out of the picture, if any.
#[cfg(feature = "lighting")]
pub fn lost_triangle_metrics(frame: &mut Frame, lost: crate::lighting::LostTriangles) {
    for (name, count) in [
        ("Triangles lost: camera", lost.camera),
        ("Triangles lost: shadows", lost.shadows),
    ] {
        if count > 0 {
            frame.metric(name, count);
        }
    }
}

#[cfg(feature = "gpu")]
pub fn gpu_metrics(frame: &mut Frame, renderer: &crate::gpu::Renderer, color_ms: Option<f64>) {
    let stats = renderer.buffer_stats();
    frame
        .metric("GPU color ms", color_ms)
        .metric("GPU geometries", stats.geometries)
        .metric("GPU geometry bytes", stats.geometry_bytes)
        .metric("GPU instance bytes", stats.instance_bytes);
}
