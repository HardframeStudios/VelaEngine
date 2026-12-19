# Geometry, instancing, LOD, DAG & sphere clouds

For grid winding, continuous terrain normals, local coordinates and replacing live subtrees, see [procedural geometry](procedural.md).

Use `vela::prelude::*` (`Geometry`, `Mesh`, `Vertex`, `Material`, `SurfaceDetail`, `Bounds`, `InstancedMesh`, `Lod`, `SphereCloud`, `CloudData`, `CloudSphere`, `DagBuildConfig`). Sources: `src/geometry.rs`, `src/geometry/packed.rs`, `src/clusters.rs`, `src/dag.rs`, `src/three.rs`, `src/cloud.rs`.

Custom triangles (linear RGB colors, UV/color/tangent per vertex):
```rust
let g = Geometry::new(verts, indices)?.with_uvs(uvs)?;
let surface = Geometry::surface(64, 32, |u, v| Vertex::new(pos(u, v), n))?;
// primitives: box_geometry, plane_geometry, cylinder_geometry, sphere_geometry
```
- `Geometry::new` checks nonempty, `indices.len() % 3 == 0`, indices in range, finite positions, normalizable normals (`GeometryError::{Empty,IncompleteTriangle,IndexOutOfRange,InvalidVertex,TooLarge,InvalidDimension}`). Add `.with_colors` (linear RGBA), `.with_tangents` (xyzw), or `new_with_attributes(v, i, VertexAttributes { uvs, colors, tangents })`.
- `Geometry` is `Arc<Data>`: clones share buffers; `key()` identifies the allocation (keep it alive while cached); `bounds()`, `bounding_sphere()`, `vertices()`, `indices()`, `uvs()`, `clusters()`, `dag()`.
- `Mesh::new(g, Material::metal(Vec3::ONE, 0.3))` defaults `double_sided: true`, `cast_shadows: true`; chain `.with_shadows(false)`, `.with_contact_shadows(false)`, `.with_double_sided(false)`, `.with_surface_detail(SurfaceDetail::Foliage)` (only dielectric `metalness == 0`; needs `LightingSettings.surface_grain > 0`; see [materials](materials.md)). `.as_static()` only for immobile shadow casters; `.set_geometry(g)` refreshes `bounds/radius/sphere`.
- Material scalars: linear `color`, `emissive`, `roughness`, `metalness`; `0xff8800` is sRGB hex (`From<u32>`); `Material::glow(emissive)`. `with_base_map(layer)` (`textures`), `with_material_id(id)` (`pbr`).

Instances & LOD:
```rust
let mut gate = InstancedMesh::new(g.clone(), Material::metal(Vec3::splat(0.8), 0.35), 64);
gate.set_matrix_at(0, Affine3A::from_translation(Vec3::X));
gate.set_color_at(0, Vec3::ONE);
scene.add("gate").with(gate);
let mesh = Mesh::new(fine, mat).with_lod(coarse, 0.05)?; // error > 0 object units, not distance
```
- `InstancedMesh` (`src/three.rs`) extracts to the shared instance table and renders in `Canvas`, `gpu::Renderer`, `LightingPipeline` (including shadows/Hi-Z; see [render](render.md)) and `Raycaster`. Need separate IDs/components or shadow flags? Use separate meshes/nodes. `set_matrix_at`/`set_color_at` return `false` out of range; colors are linear.
- `Mesh::with_lod`/`add_level` sorts levels by error; `mesh.select(max_error)` picks the coarsest fitting level; `set_geometry` refreshes all bounds/radius/sphere across levels. `Camera::lod_pixels` (default `1.0`) is the screen-space error budget in pixels; `0.0` forces original geometry in view selection (`src/view.rs`), but the lighting DAG demand substitutes `0.05` when `lod_pixels <= 0` (`src/lighting.rs`). `Lod` builder (`src/three.rs`) → `into_mesh(mat)`.

Clusters / virtual DAG / occlusion:
```rust
let nav = terrain.virtualized(128)?; // flat alternative: terrain.clustered(128)?
let mesh = Mesh::new(nav, mat).as_static().with_clusters_enabled(true);
let groups = mesh.geometry.dag().map_or(0, |d| d.groups.len());
```
- `clustered(max_triangles)` reorders triangles into spatial clusters (CPU ranges of up to `max_triangles`) for flat frustum/Hi-Z culling; `max_triangles` is not capped at 128, but each GPU virtual-cluster descriptor holds at most `MAX_GPU_CLUSTER_TRIANGLES = 128` triangles (`512` local verts), so larger runs are packed into multiple descriptors. `CLUSTER_TRIANGLES = 128` is only the default/recommended size. `virtualized(max_triangles)` / `virtualized_with(DagBuildConfig { max_triangles, max_vertices, group_size, fem_normals, quantize_vertices })` builds a watertight coarse-to-fine `ClusterDag` (`src/clusters.rs`, `src/dag.rs`). Both reject deformable meshes (`GeometryError::Deformable`); `max_triangles == 0` → `InvalidDimension`. `textured-geometry` preserves UVs through DAG simplification.
- Budgeted DAG pages → [streaming](streaming.md). `pipe.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));` (`gpu` + lighting feature) enables Hi-Z culling; `pipe.supports_gpu_cull()` checks the GPU-driven path. Examples: `examples/terrain.rs`, `examples/garden.rs`, `examples/shaders.rs` (`virtualized(96)`).

Packed vertex streams (`packed-vertices`; custom shader contracts → [shaders](shaders.md)):
```rust
use vela::geometry::packed::{pack_positions, pack_normals, pack_uvs};
pack_positions(&mut p16, &positions, min, extent)?; // Uint16x4, stride 8; same box across shared seams
pack_normals(&mut n8, &normals)?;                   // Snorm8x4, stride 4; normalize in shader
pack_uvs(&mut uv16, &uvs)?;                         // Float16x2, stride 4
```
- Allocation-free, length-checked; positions clamp to `[min, min+extent]`; `pack_uv_blocks` is x86_64 AVX/F16C-only (prefer `pack_uvs`). For default meshes use `Geometry`/`Mesh`.

Sphere clouds:
```rust
let cloud = SphereCloud::from_spheres(vec![
    CloudSphere::new(Vec3::ZERO, 0.1, Material::glow(Vec3::ONE)),
]).with_lod(1, 0.5); // pinned prefix first; shuffle tail for unbiased stochastic LOD
scene.add("dust").with(cloud);
```
- `CloudData::new(spheres).with_lod(pinned, density)` is `Arc`-shared (`SphereCloud::from_data`/`set_data`, `CloudInstance::from_affine` for batches); `CloudSphere::with_orbital`/`volume` (`Orbital`, `src/cloud.rs`). Use similarity transforms (translation/rotation/uniform scale, optional mirror); `lod_counts` selects pinned/shell density by projected diameter (full detail at >= 240 px).
- `gpu::Renderer` and `LightingPipeline` lazily render scene `SphereCloud`s; manual path: `view.extract(...)`, `CloudRenderer::new(&device, format)`, `cloud.encode(&queue, &mut encoder, CloudEncode { list, light, width, height })`, `cloud.draw(&mut pass)` (`src/gpu_cloud.rs`, `examples/atom.rs`). `Raycaster` includes clouds.

Checks / symptoms: `Deformable` → finish skinning/morphs or use `GpuSkin`; missing UV samples (0,0); `InvalidDimension` → bad radius/segments or zero `max_triangles`; LOD not switching → error must be positive finite and `lod_pixels > 0`; cloud missing → verify similarity world transform and view bounds; packed stride mismatch → match shader contract in [shaders](shaders.md).
