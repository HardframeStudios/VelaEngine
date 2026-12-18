# Geometry, LOD & culling

- Custom triangles → `Geometry::new(vertices, indices)?.with_uvs(uvs)?`; indices in bounds, count ≡ 0 mod 3; one UV/color/tangent per vertex. Share `Geometry` clones (Arc); swap via `mesh.set_geometry(g)` to refresh bounds.
- N copies → `InstancedMesh::new(g, material, n)` → `set_matrix_at(i, local)` / `set_color_at(i, rgb)` → `scene.add("grove").with(batch)`. Need separate IDs/components? Clone the mesh onto N nodes instead. `as_static()` only for immobile shadow casters.
- Coarser mesh → `Mesh::new(g, mat).with_lod(coarse, error)?`; error > 0 in object units ≠ distance. `Camera::lod_pixels` = screen budget; 0 → original.
- Large continuous surface → build once: `g.clustered(max_triangles)?` for flat culling **or** `g.virtualized(max_triangles)?` for hierarchical LOD. Thin leaves → instances. Hi-Z → `pipe.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));`. Pinned coarse pages can exceed budget; GPU cuts ≠ CPU triangle counts.
- Dense spheres/orbitals → `SphereCloud::from_spheres(spheres).with_lod(pinned, density)`; put essentials first, shuffle tail for prefix sampling. Clone template; uniform scale.
