# Coordinates

## Camera and depth

Right-handed, +Y up, camera forward local −Z. Vectors are columns; `world = parent * local`, `clip = projection * inverse(camera_world) * position`. For visibility test `−w ≤ x,y ≤ w` and `0 ≤ z ≤ w` before dividing by positive `w`.

`Camera::perspective(vertical_fov_degrees, n, f)` takes `0 < fov < 180`, `0 < n < f`. Orthographic cameras allow `n = 0`; `orthographic(height, n, f)` uses world units. Use finite planes and positive finite width/height ratio.

- Main depth is finite reverse-Z: near `1`, far `0`. For `d = −view.z`, perspective depth `n * (f/d − 1) / (f − n)`; orthographic `(f − d) / (f − n)`. Clear to `0`, compare `Greater` or `GreaterEqual`. Do not reuse the camera projection for shadow maps.
- `let vp = list.view_projection();` then `vp.project_point3(world)` → NDC and `vp.inverse().project_point3(ndc)` → world. Screen pixels start top-left. At integer pixel `(x,y)`, `u=(x+0.5)/width`, `v=(y+0.5)/height`. Picking uses Y-up NDC `(2u−1, 1−2v)` and spans near to far, not eye to far.

## UVs and normals

- `Geometry::with_uvs` expects one finite `[u,v]` per vertex. Neither it nor texture upload flips rows. The +Z plane has `(0,0)` at bottom left. For top-first images on that plane flip V once, not globally: baked glTF uses V down. HUD `uv` is `[u0,v0,du,dv]`, not two corners.
- Normal maps are linear tangent space. The lit path derives tangents from world/UV gradients, signs the bitangent against `dP/dv` and skips degenerate UVs. `normal_scale` multiplies both XY components; it is not a green-channel switch. Two-channel maps reconstruct positive Z.
- Panoramas use `u=atan2(x,−z)/(2π)+0.5`, `v=acos(y)/π` for a unit direction, U wrapping, V clamped. Probe faces per mip: `+X,−X,+Y,−Y,+Z,−Z`. For face coordinates `(a,b)` in `[−1,1]` increasing right/down, normalize `(1,−b,−a)`, `(−1,−b,a)`, `(a,1,b)`, `(a,−1,−b)`, `(a,−b,1)`, `(−a,−b,−1)` respectively.
