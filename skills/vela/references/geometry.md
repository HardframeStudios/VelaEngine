# Geometry and meshes

`use vela::prelude::*;` All constructors below return `Result<Geometry, vela::geometry::GeometryError>`.

- `Geometry::box_geometry(w,h,d)`, `plane_geometry(w,h)`, `cylinder_geometry(r_top,r_bottom,h,segments)` (Y axis, ≥3 segments), `sphere_geometry(r,width_segments,height_segments)` (≥3 × 2), `beveled_box(w,h,d,bevel)` include UVs.
- `Geometry::new(vertices, indices)?.with_uvs(uvs)?` takes `Vec<Vertex>`, `Vec<u32>` triangle indices and `Vec<[f32; 2]>`. Split vertices at hard normals and seams. Built-in GPU materials do not use `with_colors` or `with_tangents`. `with_light_uvs` (`asset-light`) supplies lightmap coordinates.
- Supply attributes before creating a deformable mesh. Adding streams, clustering or virtualizing deformable geometry returns `GeometryError::Deformable`.

## Procedural terrain

`Geometry::surface(u,v,sample)` generates `(u+1)(v+1)` vertices, normalized UVs and `2uv` triangles. Use `surface_with_uvs` and return `(Vertex, [u,v])` for custom UVs. Winding is `du × dv`: advance along +X and −Z for an upward normal.

```rust
use vela::prelude::*;

fn patch(origin: Vec3) -> Result<Geometry, vela::geometry::GeometryError> {
    Geometry::surface(32, 32, |u, v| {
        let (x, z) = (16. * u, -16. * v);
        let (sx, cx) = ((origin.x + x) * 0.5).sin_cos();
        let (sz, cz) = ((origin.z + z) * 0.5).sin_cos();
        let normal = Vec3::new(-0.5 * cx * cz, 1., 0.5 * sx * sz).normalize();
        Vertex::new(Vec3::new(x, sx * cz, z), normal)
    })
}
```

Sample height and derivatives in world XZ across patch boundaries, store local positions and place the root at `origin`. Move the root for rigid changes. `mesh.set_geometry(patch(origin)?)` updates bounds; keep LODs consistent. A hidden replacement subtree does not preload GPU buffers.

## Sharing, instancing and LOD

- `Mesh::new(geometry, 0x719451_u32)` converts sRGB to linear; `Vec3` colors are already linear. Meshes default to double-sided shadow casters. Use `.with_double_sided(false)` on closed solids and `.as_static()` only on immobile casters.
- Clone `Geometry` to share buffers across independently pickable objects. For one object use `InstancedMesh::new(geometry, material, count)`; `set_matrix_at(i, affine)` and `set_color_at(i, rgb)` return `false` out of range. `set_uv_phase_at(i, offset)` (`instance-uv-phase`) wraps offsets to `[0,1)`.
- `Mesh::new(fine, mat).with_lod(coarse, 0.05)?.with_lod_bias(1.0)` uses geometric error and a pixel budget multiplier (`<1` finer). `with_max_distance` measures from the bounding sphere surface, `with_min_screen_pixels` tests projected diameter. Zero disables either cutoff.
- For distinct objects use `LodGroup::new(radius).add_level(0., vec![hi]).add_level(25., vec![lo])`. Sync transforms before `LodGroup::update_all(&mut scene, camera, height)?`.
- `virtual-geometry`: `geometry.clustered(128)?` creates flat clusters; `virtualized(128)?` builds a multiresolution DAG, `virtualized_fast(128)?` uses a cheaper error estimate. The argument limits triangles per cluster.
