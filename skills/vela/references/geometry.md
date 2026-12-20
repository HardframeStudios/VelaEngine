# Geometry, Primitives, `Mesh`, Instancing, LOD & DAG

`use vela::prelude::*;` · Base; optional `packed-vertices`, `textured-geometry`, `mesh-fade`, `textures`, `pbr`. Procedural grids/normals → [procedural.md](procedural.md).

## Invariants

- **Built-in GPU shaders (`LightingPipeline`, `gpu::Renderer`) IGNORE `with_colors` & `with_tangents`** — they read `Vertex { position, normal }` + `uvs` only (tangents via screen-space derivatives).
- `with_uvs`/`with_colors`/`with_tangents`/`clustered`/`virtualized` fail `GeometryError::Deformable` on `GpuSkin.geometry` — attach UVs **before** `GpuSkin::new`.
- `Mesh::new` defaults `double_sided: true` & `cast_shadows: true` (set `.with_double_sided(false)` on closed solids; `.as_static()` only on immobile casters). Linear RGB (`0xRRGGBB` converts sRGB→linear).

## Structs, Defaults & Primitives

```rust
Vertex   { pub position: [f32; 3], pub normal: [f32; 3] } // #[repr(C)], 24 B, Pod; Vertex::new(Vec3, Vec3)
Bounds   { pub center: Vec3, pub half_size: Vec3 }        // from_min_max, union, transformed(Affine3A)
Material { color: ONE, roughness: 0.55, metalness: 0., emissive: ZERO } // Material::metal(c,r), Material::glow(e)
Mesh::new(g, mat) // defaults: layers=1, cast_shadows=true, cast_contact_shadows=true, static_caster=false,
                  //           use_clusters=true, double_sided=true, base_map=None, material_id=None, surface_detail=Standard
// Primitives (Result<Geometry, GeometryError>, all include UVs):
Geometry::box_geometry(w, h, d)?;
Geometry::plane_geometry(w, h)?;                             // XY plane facing +Z
Geometry::cylinder_geometry(r_top, r_bottom, h, radial_segs)?; // Y-axis, segs >= 3
Geometry::sphere_geometry(r, width_segs, height_segs)?;      // w >= 3, h >= 2
Geometry::surface(u_segs, v_segs, |u, v| Vertex::new(p, n))?;
Geometry::new(verts, indices)?.with_uvs(uvs)?;
```

## Instancing, LOD, Clusters, Virtual DAG & Packed Streams

```rust
let mut inst = InstancedMesh::new(g.clone(), Material::metal(Vec3::splat(0.8), 0.35), 64);
inst.set_matrix_at(0, Affine3A::from_translation(Vec3::X));
inst.set_color_at(0, Vec3::ONE); // renders in Canvas, gpu::Renderer, LightingPipeline, Raycaster
let mesh = Mesh::new(fine, mat).with_lod(coarse, 0.05)?; // error > 0 in object units; Camera::lod_pixels default 1.0
let dag = terrain.virtualized(128)?; // or .clustered(128)?; .virtualized_with(DagBuildConfig{..})
```
- **Hi-Z:** `pipe.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));`.
- **Packed (`packed-vertices`):** `vela::geometry::packed::{pack_positions /*Uint16x4 8B*/, pack_normals /*Snorm8x4 4B*/, pack_uvs /*Unorm16x2 4B*/}`. `SphereCloud`/`CloudSphere` (`prelude::Sphere`) = analytic sphere clouds.
