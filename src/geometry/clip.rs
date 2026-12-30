//! Indexed surface clipper and conforming tetrahedral volume slicer (`surface-clip`).
//!
//! Preserves inner/outer material boundaries, UV seams, and all vertex attributes while
//! generating watertight planar cut caps via Marching Tetrahedra + an interior material callback.
//! Zero physics dependencies; offline tetrahedralization lives in `vela-bake`.

pub use super::volume::{
    ClipPlane, VolumeMesh, eval_position_plane_distances, eval_vertex_plane_distances,
    split_prism_conforming, tet_signed_det,
};
use super::{Geometry, GeometryError, Vertex, VertexAttributes};
use glam::Vec3;
use std::{collections::HashMap, sync::Arc};

/// Input surface mesh part tagged with a caller material ID (e.g. outer glaze vs inner bowl).
#[derive(Clone, Copy)]
pub struct SurfacePart<'a> {
    pub geometry: &'a Geometry,
    pub material_id: u32,
}

/// Clipped output surface part tagged with its preserved or interior-callback material ID.
#[derive(Clone)]
pub struct ClippedPart {
    pub geometry: Geometry,
    pub material_id: u32,
}

/// Metadata supplied to the interior-cut material callback for each generated cut-cap face.
#[derive(Clone, Copy, Debug)]
pub struct CutFaceInfo {
    pub plane_index: usize,
    pub centroid: Vec3,
    pub normal: Vec3,
    pub area: f32,
    pub tet_index: u32,
}

/// Interior cut-cap material and UV mapping returned by the caller's callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutFaceStyle {
    pub material_id: u32,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
    pub color: [f32; 4],
}

impl Default for CutFaceStyle {
    fn default() -> Self {
        Self {
            material_id: 0,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Output of [`clip_surface_with_volume`]: clipped exterior/interior surface parts + cut caps
/// and optionally the remaining clipped conforming [`VolumeMesh`] (self-contained in `extra_positions`).
#[derive(Clone)]
pub struct SurfaceClipResult {
    pub parts: Vec<ClippedPart>,
    pub volume: Option<VolumeMesh>,
}

/// Mutable builder holding output streams while clipping one indexed [`Geometry`].
pub struct ClipBuffers<'a> {
    pub src_v: &'a [Vertex],
    pub src_uv: Option<&'a [[f32; 2]]>,
    pub src_col: Option<&'a [[f32; 4]]>,
    pub src_tan: Option<&'a [[f32; 4]]>,
    #[cfg(feature = "asset-light")]
    pub src_luv: Option<&'a [[u16; 2]]>,
    pub dists: Vec<f32>,
    pub remap: Vec<u32>,
    pub edge_cache: HashMap<(u32, u32), u32>,
    pub out_v: Vec<Vertex>,
    pub out_i: Vec<u32>,
    pub out_uv: Option<Vec<[f32; 2]>>,
    pub out_col: Option<Vec<[f32; 4]>>,
    pub out_tan: Option<Vec<[f32; 4]>>,
    #[cfg(feature = "asset-light")]
    pub out_luv: Option<Vec<[u16; 2]>>,
}

impl<'a> ClipBuffers<'a> {
    pub fn copy_vert(&mut self, idx: u32) -> u32 {
        let i = idx as usize;
        if self.remap[i] != u32::MAX {
            return self.remap[i];
        }
        let next = self.out_v.len() as u32;
        self.remap[i] = next;
        self.out_v.push(self.src_v[i]);
        if let (Some(dst), Some(src)) = (self.out_uv.as_mut(), self.src_uv) {
            dst.push(src[i]);
        }
        if let (Some(dst), Some(src)) = (self.out_col.as_mut(), self.src_col) {
            dst.push(src[i]);
        }
        if let (Some(dst), Some(src)) = (self.out_tan.as_mut(), self.src_tan) {
            dst.push(src[i]);
        }
        #[cfg(feature = "asset-light")]
        if let (Some(dst), Some(src)) = (self.out_luv.as_mut(), self.src_luv) {
            dst.push(src[i]);
        }
        next
    }

    pub fn lerp_edge(&mut self, a: u32, b: u32) -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&cached) = self.edge_cache.get(&key) {
            return cached;
        }
        let (ia, ib) = (key.0 as usize, key.1 as usize);
        let da = self.dists[ia];
        let db = self.dists[ib];
        let denom = da - db;
        let t = if denom.abs() > 1e-12 {
            (da / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let pa = Vec3::from(self.src_v[ia].position);
        let pb = Vec3::from(self.src_v[ib].position);
        let na = Vec3::from(self.src_v[ia].normal);
        let nb = Vec3::from(self.src_v[ib].normal);
        let next = self.out_v.len() as u32;
        self.out_v.push(Vertex::new(
            pa.lerp(pb, t),
            na.lerp(nb, t).try_normalize().unwrap_or(na),
        ));
        if let (Some(dst), Some(src)) = (self.out_uv.as_mut(), self.src_uv) {
            let (ua, ub) = (src[ia], src[ib]);
            dst.push([ua[0] + (ub[0] - ua[0]) * t, ua[1] + (ub[1] - ua[1]) * t]);
        }
        if let (Some(dst), Some(src)) = (self.out_col.as_mut(), self.src_col) {
            let (ca, cb) = (src[ia], src[ib]);
            dst.push([
                ca[0] + (cb[0] - ca[0]) * t,
                ca[1] + (cb[1] - ca[1]) * t,
                ca[2] + (cb[2] - ca[2]) * t,
                ca[3] + (cb[3] - ca[3]) * t,
            ]);
        }
        if let (Some(dst), Some(src)) = (self.out_tan.as_mut(), self.src_tan) {
            let ta = Vec3::new(src[ia][0], src[ia][1], src[ia][2]);
            let tb = Vec3::new(src[ib][0], src[ib][1], src[ib][2]);
            let tv = ta.lerp(tb, t).try_normalize().unwrap_or(ta);
            dst.push([tv.x, tv.y, tv.z, src[ia][3]]);
        }
        #[cfg(feature = "asset-light")]
        if let (Some(dst), Some(src)) = (self.out_luv.as_mut(), self.src_luv) {
            let (la, lb) = (src[ia], src[ib]);
            let u0 = f32::from(la[0]) + (f32::from(lb[0]) - f32::from(la[0])) * t;
            let u1 = f32::from(la[1]) + (f32::from(lb[1]) - f32::from(la[1])) * t;
            dst.push([
                u0.clamp(0.0, 65535.0).round() as u16,
                u1.clamp(0.0, 65535.0).round() as u16,
            ]);
        }
        self.edge_cache.insert(key, next);
        next
    }
}

/// Clip a single indexed [`Geometry`] against `plane` (keeping `d <= 0.0`), preserving all
/// vertex attributes (`uvs`, `colors`, `tangents`, `light_uvs`) and UV seams identically.
pub fn clip_geometry(
    geometry: &Geometry,
    plane: ClipPlane,
) -> Result<Option<Geometry>, GeometryError> {
    const EPS: f32 = 1e-6;
    let src_v = geometry.vertices();
    let src_i = geometry.indices();
    let mut dists = Vec::with_capacity(src_v.len());
    eval_vertex_plane_distances(src_v, plane, &mut dists);

    let mut buf = ClipBuffers {
        src_v,
        src_uv: geometry.uvs(),
        src_col: geometry.colors(),
        src_tan: geometry.tangents(),
        #[cfg(feature = "asset-light")]
        src_luv: geometry.light_uvs(),
        dists,
        remap: vec![u32::MAX; src_v.len()],
        edge_cache: HashMap::with_capacity(src_v.len() / 2),
        out_v: Vec::with_capacity(src_v.len()),
        out_i: Vec::with_capacity(src_i.len()),
        out_uv: geometry.uvs().map(|u| Vec::with_capacity(u.len())),
        out_col: geometry.colors().map(|c| Vec::with_capacity(c.len())),
        out_tan: geometry.tangents().map(|t| Vec::with_capacity(t.len())),
        #[cfg(feature = "asset-light")]
        out_luv: geometry.light_uvs().map(|l| Vec::with_capacity(l.len())),
    };

    for tri in src_i.as_chunks::<3>().0 {
        let idx = [tri[0], tri[1], tri[2]];
        let ins = [
            buf.dists[idx[0] as usize] <= EPS,
            buf.dists[idx[1] as usize] <= EPS,
            buf.dists[idx[2] as usize] <= EPS,
        ];
        match usize::from(ins[0]) + usize::from(ins[1]) + usize::from(ins[2]) {
            0 => continue,
            3 => {
                let a = buf.copy_vert(idx[0]);
                let b = buf.copy_vert(idx[1]);
                let c = buf.copy_vert(idx[2]);
                buf.out_i.extend_from_slice(&[a, b, c]);
            }
            1 => {
                let k = if ins[0] {
                    0
                } else if ins[1] {
                    1
                } else {
                    2
                };
                let (v0, v1, v2) = (idx[k], idx[(k + 1) % 3], idx[(k + 2) % 3]);
                let a = buf.copy_vert(v0);
                let e01 = buf.lerp_edge(v0, v1);
                let e20 = buf.lerp_edge(v2, v0);
                buf.out_i.extend_from_slice(&[a, e01, e20]);
            }
            2 => {
                let k = if !ins[0] {
                    0
                } else if !ins[1] {
                    1
                } else {
                    2
                };
                let (v_out, v1, v2) = (idx[k], idx[(k + 1) % 3], idx[(k + 2) % 3]);
                let a = buf.copy_vert(v1);
                let b = buf.copy_vert(v2);
                let e2o = buf.lerp_edge(v2, v_out);
                let eo1 = buf.lerp_edge(v_out, v1);
                buf.out_i.extend_from_slice(&[a, b, e2o, a, e2o, eo1]);
            }
            _ => {}
        }
    }

    if buf.out_i.is_empty() {
        return Ok(None);
    }
    let attrs = VertexAttributes {
        uvs: buf.out_uv.map(Arc::from),
        colors: buf.out_col.map(Arc::from),
        tangents: buf.out_tan.map(Arc::from),
        #[cfg(feature = "asset-light")]
        light_uvs: buf.out_luv.map(Arc::from),
    };
    Ok(Some(Geometry::new_with_attributes(
        buf.out_v, buf.out_i, attrs,
    )?))
}

#[derive(Default)]
pub struct CapMeshBuilder {
    pub vertices: Vec<Vertex>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub vert_map: HashMap<(u32, u32, u32, u32), u32>,
}

impl CapMeshBuilder {
    pub fn push_tri(
        &mut self,
        pts: [Vec3; 3],
        keys: [u32; 3],
        plane: ClipPlane,
        style: CutFaceStyle,
    ) {
        let e1 = pts[1] - pts[0];
        let e2 = pts[2] - pts[0];
        let cross = e1.cross(e2);
        let area2 = cross.length();
        if !area2.is_finite() || area2 <= 1e-10 {
            return;
        }
        let flip = cross.dot(plane.normal) < 0.0;
        let order = if flip { [0, 2, 1] } else { [0, 1, 2] };
        let (u_axis, v_axis) = plane.tangent_basis();
        let style_key = (
            style.uv_scale[0].to_bits(),
            style.uv_scale[1].to_bits(),
            style.uv_offset[0].to_bits() ^ style.uv_offset[1].to_bits().rotate_left(16),
        );
        for &k in &order {
            let vkey = (keys[k], style_key.0, style_key.1, style_key.2);
            let idx = *self.vert_map.entry(vkey).or_insert_with(|| {
                let next = self.vertices.len() as u32;
                let p = pts[k];
                self.vertices.push(Vertex::new(p, plane.normal));
                self.uvs.push([
                    p.dot(u_axis) * style.uv_scale[0] + style.uv_offset[0],
                    p.dot(v_axis) * style.uv_scale[1] + style.uv_offset[1],
                ]);
                self.colors.push(style.color);
                next
            });
            self.indices.push(idx);
        }
    }

    pub fn build(self) -> Result<Option<Geometry>, GeometryError> {
        if self.indices.is_empty() {
            return Ok(None);
        }
        let attrs = VertexAttributes {
            uvs: Some(Arc::from(self.uvs)),
            colors: Some(Arc::from(self.colors)),
            tangents: None,
            #[cfg(feature = "asset-light")]
            light_uvs: None,
        };
        Ok(Some(Geometry::new_with_attributes(
            self.vertices,
            self.indices,
            attrs,
        )?))
    }
}

/// Slice a self-contained tetrahedral volume `(positions, tets)` by `plane`:
/// returns `(remaining_tets, cap_tris_by_material)`.
pub fn slice_volume_plane(
    positions: &mut Vec<[f32; 3]>,
    tets: &[[u32; 4]],
    plane: ClipPlane,
    plane_index: usize,
    interior_material: &mut impl FnMut(CutFaceInfo) -> CutFaceStyle,
) -> (Vec<[u32; 4]>, HashMap<u32, CapMeshBuilder>) {
    const EPS: f32 = 1e-6;
    let mut dists = Vec::with_capacity(positions.len());
    eval_position_plane_distances(positions, plane, &mut dists);

    let mut edge_vert: HashMap<(u32, u32), u32> = HashMap::with_capacity(tets.len());
    let mut kept_tets = Vec::with_capacity(tets.len());
    let mut caps: HashMap<u32, CapMeshBuilder> = HashMap::new();

    let mut edge_pt = |a: u32, b: u32, positions: &mut Vec<[f32; 3]>| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&idx) = edge_vert.get(&key) {
            return idx;
        }
        let (ia, ib) = (key.0 as usize, key.1 as usize);
        let da = dists[ia];
        let db = dists[ib];
        let denom = da - db;
        let t = if denom.abs() > 1e-12 {
            (da / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let pa = positions[ia];
        let pb = positions[ib];
        let p = [
            pa[0] + (pb[0] - pa[0]) * t,
            pa[1] + (pb[1] - pa[1]) * t,
            pa[2] + (pb[2] - pa[2]) * t,
        ];
        let idx = positions.len() as u32;
        positions.push(p);
        edge_vert.insert(key, idx);
        idx
    };

    let push_positive_tet = |out: &mut Vec<[u32; 4]>, tet: [u32; 4], pos: &[[f32; 3]]| {
        let det = tet_signed_det(
            pos[tet[0] as usize],
            pos[tet[1] as usize],
            pos[tet[2] as usize],
            pos[tet[3] as usize],
        );
        if det > 1e-12 {
            out.push(tet);
        } else if det < -1e-12 {
            out.push([tet[0], tet[2], tet[1], tet[3]]);
        }
    };

    for (tet_i, &tet) in tets.iter().enumerate() {
        let mut inside = [0u32; 4];
        let mut outside = [0u32; 4];
        let mut n_in = 0usize;
        let mut n_out = 0usize;
        for v in tet {
            if dists[v as usize] <= EPS {
                inside[n_in] = v;
                n_in += 1;
            } else {
                outside[n_out] = v;
                n_out += 1;
            }
        }
        match n_in {
            0 => continue,
            4 => kept_tets.push(tet),
            1 => {
                let i0 = inside[0];
                let (o0, o1, o2) = (outside[0], outside[1], outside[2]);
                let e0 = edge_pt(i0, o0, positions);
                let e1 = edge_pt(i0, o1, positions);
                let e2 = edge_pt(i0, o2, positions);
                push_positive_tet(&mut kept_tets, [i0, e0, e1, e2], positions);
                let pts = [
                    Vec3::from(positions[e0 as usize]),
                    Vec3::from(positions[e1 as usize]),
                    Vec3::from(positions[e2 as usize]),
                ];
                let area = 0.5 * (pts[1] - pts[0]).cross(pts[2] - pts[0]).length();
                if area > 1e-10 {
                    let style = interior_material(CutFaceInfo {
                        plane_index,
                        centroid: (pts[0] + pts[1] + pts[2]) / 3.0,
                        normal: plane.normal,
                        area,
                        tet_index: tet_i as u32,
                    });
                    caps.entry(style.material_id).or_default().push_tri(
                        pts,
                        [e0, e1, e2],
                        plane,
                        style,
                    );
                }
            }
            3 => {
                let (i0, i1, i2) = (inside[0], inside[1], inside[2]);
                let o0 = outside[0];
                let e0 = edge_pt(i0, o0, positions);
                let e1 = edge_pt(i1, o0, positions);
                let e2 = edge_pt(i2, o0, positions);
                // Kept region is triangular prism with base (i0, i1, i2) and cut top (e0, e1, e2).
                let det_p = tet_signed_det(
                    positions[i0 as usize],
                    positions[i1 as usize],
                    positions[i2 as usize],
                    positions[e0 as usize],
                );
                let (bp, tp) = if det_p > 0.0 {
                    ([i0, i1, i2], [e0, e1, e2])
                } else {
                    ([i0, i2, i1], [e0, e2, e1])
                };
                if let Some(split) = split_prism_conforming(bp, tp, |idx| positions[idx as usize]) {
                    kept_tets.extend_from_slice(&split);
                } else {
                    push_positive_tet(&mut kept_tets, [bp[0], bp[1], bp[2], tp[0]], positions);
                    push_positive_tet(&mut kept_tets, [bp[1], bp[2], tp[1], tp[0]], positions);
                    push_positive_tet(&mut kept_tets, [bp[2], tp[2], tp[1], tp[0]], positions);
                }
                let pts = [
                    Vec3::from(positions[e0 as usize]),
                    Vec3::from(positions[e1 as usize]),
                    Vec3::from(positions[e2 as usize]),
                ];
                let area = 0.5 * (pts[1] - pts[0]).cross(pts[2] - pts[0]).length();
                if area > 1e-10 {
                    let style = interior_material(CutFaceInfo {
                        plane_index,
                        centroid: (pts[0] + pts[1] + pts[2]) / 3.0,
                        normal: plane.normal,
                        area,
                        tet_index: tet_i as u32,
                    });
                    caps.entry(style.material_id).or_default().push_tri(
                        pts,
                        [e0, e1, e2],
                        plane,
                        style,
                    );
                }
            }
            2 => {
                let (i0, i1) = (inside[0], inside[1]);
                let (o0, o1) = (outside[0], outside[1]);
                let e00 = edge_pt(i0, o0, positions);
                let e01 = edge_pt(i0, o1, positions);
                let e10 = edge_pt(i1, o0, positions);
                let e11 = edge_pt(i1, o1, positions);
                // Kept region is triangular prism between triangle (i0, e00, e01) and (i1, e10, e11).
                let det_p = tet_signed_det(
                    positions[i0 as usize],
                    positions[e00 as usize],
                    positions[e01 as usize],
                    positions[i1 as usize],
                );
                let (bp, tp) = if det_p > 0.0 {
                    ([i0, e00, e01], [i1, e10, e11])
                } else {
                    ([i0, e01, e00], [i1, e11, e10])
                };
                if let Some(split) = split_prism_conforming(bp, tp, |idx| positions[idx as usize]) {
                    kept_tets.extend_from_slice(&split);
                } else {
                    push_positive_tet(&mut kept_tets, [bp[0], bp[1], bp[2], tp[0]], positions);
                    push_positive_tet(&mut kept_tets, [bp[1], bp[2], tp[1], tp[0]], positions);
                    push_positive_tet(&mut kept_tets, [bp[2], tp[2], tp[1], tp[0]], positions);
                }
                // Cut quad cycle is e00 -> e10 -> e11 -> e01 -> e00.
                let q = [
                    Vec3::from(positions[e00 as usize]),
                    Vec3::from(positions[e10 as usize]),
                    Vec3::from(positions[e11 as usize]),
                    Vec3::from(positions[e01 as usize]),
                ];
                let a0 = 0.5 * (q[1] - q[0]).cross(q[2] - q[0]).length();
                let a1 = 0.5 * (q[2] - q[0]).cross(q[3] - q[0]).length();
                let total_area = a0 + a1;
                if total_area > 1e-10 {
                    let style = interior_material(CutFaceInfo {
                        plane_index,
                        centroid: 0.25 * (q[0] + q[1] + q[2] + q[3]),
                        normal: plane.normal,
                        area: total_area,
                        tet_index: tet_i as u32,
                    });
                    let builder = caps.entry(style.material_id).or_default();
                    builder.push_tri([q[0], q[1], q[2]], [e00, e10, e11], plane, style);
                    builder.push_tri([q[0], q[2], q[3]], [e00, e11, e01], plane, style);
                }
            }
            _ => {}
        }
    }
    (kept_tets, caps)
}

/// Clip multi-material surface parts against `planes`, preserving each part's material boundaries
/// and UV seams, and generating watertight interior cut caps from an optional conforming
/// [`VolumeMesh`] via `interior_material`.
pub fn clip_surface_with_volume(
    parts: &[SurfacePart<'_>],
    volume_positions: &[[f32; 3]],
    volume: Option<&VolumeMesh>,
    planes: &[ClipPlane],
    mut interior_material: impl FnMut(CutFaceInfo) -> CutFaceStyle,
) -> Result<SurfaceClipResult, GeometryError> {
    let mut active_parts: Vec<ClippedPart> = parts
        .iter()
        .map(|p| ClippedPart {
            geometry: p.geometry.clone(),
            material_id: p.material_id,
        })
        .collect();

    let mut vol_state = if let Some(vol) = volume {
        vol.validate(volume_positions)?;
        let mut all_pos = Vec::with_capacity(volume_positions.len() + vol.extra_positions.len());
        all_pos.extend_from_slice(volume_positions);
        all_pos.extend_from_slice(&vol.extra_positions);
        Some((all_pos, vol.tetrahedra.clone()))
    } else {
        None
    };

    for (plane_idx, &plane) in planes.iter().enumerate() {
        let mut next_parts = Vec::with_capacity(active_parts.len() + 2);
        for part in &active_parts {
            if let Some(clipped) = clip_geometry(&part.geometry, plane)? {
                next_parts.push(ClippedPart {
                    geometry: clipped,
                    material_id: part.material_id,
                });
            }
        }
        if let Some((positions, tets)) = &mut vol_state {
            let (remaining, caps) =
                slice_volume_plane(positions, tets, plane, plane_idx, &mut interior_material);
            *tets = remaining;
            let mut cap_entries: Vec<(u32, CapMeshBuilder)> = caps.into_iter().collect();
            cap_entries.sort_unstable_by_key(|(mat, _)| *mat);
            for (material_id, builder) in cap_entries {
                if let Some(cap_geom) = builder.build()? {
                    next_parts.push(ClippedPart {
                        geometry: cap_geom,
                        material_id,
                    });
                }
            }
        }
        active_parts = next_parts;
    }

    let out_volume = vol_state.and_then(|(positions, tets)| {
        if tets.is_empty() {
            return None;
        }
        // Compact surviving positions into self-contained VolumeMesh::extra_positions.
        let mut remap = vec![u32::MAX; positions.len()];
        let mut compact_pos = Vec::with_capacity(positions.len());
        let mut compact_tets = Vec::with_capacity(tets.len());
        for tet in tets {
            let mut out_t = [0u32; 4];
            for (k, v) in tet.into_iter().enumerate() {
                let r = &mut remap[v as usize];
                if *r == u32::MAX {
                    *r = compact_pos.len() as u32;
                    compact_pos.push(positions[v as usize]);
                }
                out_t[k] = *r;
            }
            compact_tets.push(out_t);
        }
        Some(VolumeMesh {
            extra_positions: compact_pos,
            tetrahedra: compact_tets,
        })
    });

    Ok(SurfaceClipResult {
        parts: active_parts,
        volume: out_volume,
    })
}
