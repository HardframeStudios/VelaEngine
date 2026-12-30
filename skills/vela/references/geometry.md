# Geometry, Primitives, `Mesh`, Instancing, LOD & DAG

`use vela::prelude::*;` · Base; optional `packed-vertices`, `textured-geometry`, `mesh-fade`, `textures`, `pbr`, `asset-light`, `virtual-geometry`.

## Invariants

- **Built-in GPU shaders (`LightingPipeline`, `gpu::Renderer`) ignore `with_colors` & `with_tangents`** — they read `Vertex { position, normal }` + `uvs` only (tangents come from screen-space derivatives).
- `with_light_uvs` (`asset-light`) holds the second UV set for lightmaps; `virtualized*` keeps it, `virtualized_lit` carries light by vertex.
- `with_uvs`, `with_colors`, `with_tangents`, `with_light_uvs`, `clustered`, `virtualized`, and `virtualized_lit` fail with `GeometryError::Deformable` on a deformable `Geometry` (such as `GpuSkin.geometry`) — attach UVs **before** `SkinMesh::new`/`GpuSkin::new`.
- `Mesh::new` defaults `double_sided: true` and `cast_shadows: true` (set `.with_double_sided(false)` on closed solids: it drops back faces, from shadows too, only in clusters and hierarchies, a mesh drawn whole shows both sides; `.as_static()` only on immobile casters). Linear RGB (`0xRRGGBB` converts sRGB → linear).
- `LodGroup::update_all(&mut scene, cam, h)?` fails with `ViewError::DirtyScene` if `scene.is_dirty()` (call `scene.update_world()` first) and initializes visibility even when the first evaluation is culled (`active == None`). Use `Scene::set_visible` to toggle visibility without invalidating unchanged rows.

## Structs, Defaults & Primitives

```rust
Vertex   { pub position: [f32; 3], pub normal: [f32; 3] } // #[repr(C)], 24 B, Pod; Vertex::new(Vec3, Vec3)
Bounds   { pub center: Vec3, pub half_size: Vec3 }        // from_min_max, union, transformed(Affine3A)
Material { color: ONE, roughness: 0.55, metalness: 0., emissive: ZERO } // Material::metal(c,r), Material::glow(e)
Mesh::new(g, mat)
// defaults: layers=1, cast_shadows=true, cast_contact_shadows=true, static_caster=false,
//   use_clusters=true, double_sided=true, environment=0, max_distance=0.0, min_screen_pixels=0.0,
//   lod_bias=1.0, base_map=None, material_id=None, surface_detail=Standard
// Builders: with_environment(u8) [0..MAX_ENVIRONMENTS=16], with_double_sided, as_static,
//           with_lod, with_max_distance, with_min_screen_pixels, with_lod_bias

// Primitives (Result<Geometry, GeometryError>, all include UVs):
Geometry::box_geometry(w, h, d)?;
Geometry::plane_geometry(w, h)?;                              // XY plane facing +Z
Geometry::cylinder_geometry(r_top, r_bottom, h, radial_segs)?; // Y-axis, segs >= 3
Geometry::sphere_geometry(r, width_segs, height_segs)?;       // w >= 3, h >= 2
Geometry::surface(u_segs, v_segs, |u, v| Vertex::new(p, n))?;
Geometry::surface_with_uvs(u_segs, v_segs, |u, v| (Vertex::new(p, n), [u, v]))?; // single-alloc custom UVs, keeps seam verts
Geometry::beveled_box(w, h, d, bevel)?; // watertight beveled solid (default segments=1: 96 verts, 108 tris)
Geometry::beveled_box_with_uvs(w, h, d, BeveledBoxOptions { bevel, segments }, |face: BoxFace, pos| [u, v])?;
Geometry::new(verts, indices)?.with_uvs(uvs)?;
```

## Instancing, LOD, Clusters, Virtual DAG & Packed Streams

```rust
let mut inst = InstancedMesh::new(g.clone(), Material::metal(Vec3::splat(0.8), 0.35), 64);
inst.set_matrix_at(0, Affine3A::from_translation(Vec3::X)); // returns bool (false if out of range)
inst.set_color_at(0, Vec3::ONE);                            // returns bool; renders in Canvas, gpu::Renderer, LightingPipeline, Raycaster
// Feature `instance-uv-phase`: per-instance UV offset (CPU + forward `PbrBindings`, zero SSBO when unused):
inst.set_uv_phase_at(0, Vec2::new(0.25, 0.5));              // uv_phase_at / effective_uv_phase_at keep the input. packed_uv_phase_at / quantized_uv_phase_at wrap before quantization.
inst.set_material_id_at(0, Some(1));                        // `instance-materials`: per-instance material/array slot override (or set_material_ids(&[u32])); read via material_id_at / effective_material_id_at
let mesh = Mesh::new(fine, mat).with_lod(coarse, 0.05)?.with_max_distance(120.).with_min_screen_pixels(4.).with_lod_bias(1.0); // or `mesh.add_levels([(coarse1, e1), (coarse2, e2)])?` for batch insertion
let dag = terrain.virtualized_fast(128)?; // fast QEM-only, or .virtualized(128)? (FEM+Hausdorff), or .clustered(128)?
// Node-switching LODs with distinct materials/lights/cull-out:
// LodGroup::new(r).add_level(0., vec![hi]).add_level(25., vec![lo]).with_max_distance(100.);
// LodGroup::update_all(&mut scene, cam, h)?;
// Pre-size GPU pool from baked asset: gpu.pool.reserve(&device, &queue, asset.pool_reserve_hint())?;
// Rounds up to a power of two. For a scene that does not grow: gpu.pool.reserve_exact(.., same hint)?;
```

- **Hi-Z occlusion culling:** enabled by default on GPU-cull adapters; manually opt in with `pipe.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device))` (needs HDR prepass; shares the Hi-Z depth pyramid with volumetrics).
- **Full draw buffers:** `pipe.extractor.telemetry.lost_triangles` `{ camera, shadows }` counts triangles that had no room in the draw buffers or the queues of the culling, hidden ones too: past the device's binding limit (128 MiB hold 5.6 million DAG groups in view), or with `pipe.reserve_dag_leaves = false`. Publish it with `vela::devtools::lost_triangle_metrics(frame, lost)`, which adds nothing at zero.
- **Packed streams (`packed-vertices`):** `vela::geometry::packed::{pack_positions /*Uint16x4 8B*/, pack_normals /*Snorm8x4 4B*/, pack_uvs /*Float16x2 4B*/}`. `SphereCloud`/`CloudSphere` (`prelude::Sphere`) = analytic sphere clouds.

- **Indexed shell clipping (`shell-clip`):** `IndexedSurface::{from_geometry, from_submeshes, to_geometries, to_merged_geometry}` + `IndexedSurfaceClipper::with_capacity(v, t)` → `clip_plane` / `clip_planes(&surface, geom.volume(), &planes, |ctx: CutCapContext| CutCapMaterial { material_id, uvs: ctx.planar_uvs(1.) })` (`ClipPlane::from_point_normal`).
  - Preserves inner/outer `SurfaceSubmesh` boundaries and UV seams (edge crossings cached per vertex-index pair); optional `TetraVolume` (`asset-volume`, positive `orient3d_f64 > 0` tetrahedra via `geom.with_volume(vol)?` / `geom.volume()`) emits watertight cross-section caps on concave thin-walled shells.
  - Pass normalized planes from `ClipPlane::new`. Exact duplicates use the first `CutCapContext::plane_index`. Without surface UVs the first cap creates a UV stream with `[0., 0.]` for existing vertices.
