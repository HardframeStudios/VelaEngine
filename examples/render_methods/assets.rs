//! Procedural geometry builders (foliage canopy clusters, ferns, grass tufts, boulders)
//! and procedural 4-layer PBR `MaterialTable` synthesis for `examples/render_methods/`.

use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::prelude::*;
#[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
use vela::{gpu::wgpu as w, lighting::LightingPipeline};

/// Build an indexed `Geometry` with UV attributes attached.
pub fn uv_geometry(
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    uvs: Vec<[f32; 2]>,
) -> Result<Geometry> {
    Ok(Geometry::new_with_attributes(
        vertices,
        indices,
        VertexAttributes {
            uvs: Some(uvs.into()),
            ..Default::default()
        },
    )?)
}

/// Multi-blade arched foliage cluster used for overlapping tree canopy layers.
pub fn build_canopy_cluster_geometry() -> Result<Geometry> {
    const BLADES: usize = 12;
    let mut vertices = Vec::with_capacity(BLADES * 4);
    let mut uvs = Vec::with_capacity(BLADES * 4);
    let mut indices = Vec::with_capacity(BLADES * 6);
    for b in 0..BLADES {
        let (sa, ca) = ((b as f32 / BLADES as f32) * TAU).sin_cos();
        let dir = Vec3::new(ca, if b % 2 == 0 { 0.35 } else { 0.68 }, sa).normalize();
        let side = Vec3::new(-sa, 0.0, ca);
        let root = Vec3::new(ca * 0.18, ((b % 3) as f32 - 1.0) * 0.42, sa * 0.18);
        let len = 1.85 + (b % 4) as f32 * 0.28;
        let wid = 0.72 + (b % 3) as f32 * 0.14;
        let mid = root + dir * (len * 0.55) + Vec3::Y * 0.18;
        let tip = root + dir * len - Vec3::Y * 0.22;
        let n = (side.cross(dir).normalize() + Vec3::Y * 0.65).normalize();
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&[
            Vertex::new(root, n),
            Vertex::new(mid - side * wid, (n - side * 0.25).normalize()),
            Vertex::new(mid + side * wid, (n + side * 0.25).normalize()),
            Vertex::new(tip, (n + dir * 0.2).normalize()),
        ]);
        uvs.extend_from_slice(&[[0.5, 0.0], [0.0, 0.5], [1.0, 0.5], [0.5, 1.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }
    uv_geometry(vertices, indices, uvs)
}

/// Radial 6-frond arched fern rosette geometry.
pub fn build_fern_geometry() -> Result<Geometry> {
    const FRONDS: usize = 6;
    let mut vertices = Vec::with_capacity(FRONDS * 5);
    let mut uvs = Vec::with_capacity(FRONDS * 5);
    let mut indices = Vec::with_capacity(FRONDS * 9);
    for f in 0..FRONDS {
        let (sa, ca) = ((f as f32 / FRONDS as f32) * TAU + 0.2).sin_cos();
        let fwd = Vec3::new(ca, 0.0, sa);
        let side = Vec3::new(-sa, 0.0, ca);
        let base = vertices.len() as u32;
        let n = (Vec3::Y + fwd * 0.2).normalize();
        vertices.extend_from_slice(&[
            Vertex::new(Vec3::new(0.0, 0.02, 0.0), n),
            Vertex::new(fwd * 0.35 + Vec3::Y * 0.34 - side * 0.16, n),
            Vertex::new(fwd * 0.35 + Vec3::Y * 0.34 + side * 0.16, n),
            Vertex::new(fwd * 0.78 + Vec3::Y * 0.36, n),
            Vertex::new(fwd * 1.15 + Vec3::Y * 0.14, n),
        ]);
        uvs.extend_from_slice(&[[0.5, 0.0], [0.0, 0.4], [1.0, 0.4], [0.5, 0.7], [0.5, 1.0]]);
        indices.extend_from_slice(&[
            base,
            base + 1,
            base + 2,
            base + 1,
            base + 3,
            base + 2,
            base + 1,
            base + 4,
            base + 3,
        ]);
    }
    uv_geometry(vertices, indices, uvs)
}

/// 5-blade crossed arched grass tuft geometry for dense foreground/midground overdraw.
pub fn build_grass_tuft_geometry() -> Result<Geometry> {
    const BLADES: usize = 5;
    let mut vertices = Vec::with_capacity(BLADES * 4);
    let mut uvs = Vec::with_capacity(BLADES * 4);
    let mut indices = Vec::with_capacity(BLADES * 6);
    for b in 0..BLADES {
        let (sa, ca) = ((b as f32 / BLADES as f32) * TAU + b as f32 * 0.41).sin_cos();
        let fwd = Vec3::new(ca, 0.0, sa);
        let side = Vec3::new(-sa, 0.0, ca);
        let off = fwd * 0.08;
        let h = 0.55 + (b % 3) as f32 * 0.16;
        let base = vertices.len() as u32;
        let n = (Vec3::Y * 0.8 + side * 0.35).normalize();
        vertices.extend_from_slice(&[
            Vertex::new(off - side * 0.065, n),
            Vertex::new(off + side * 0.065, n),
            Vertex::new(off + fwd * 0.16 + Vec3::Y * (h * 0.62) + side * 0.03, n),
            Vertex::new(off + fwd * 0.34 + Vec3::Y * h, Vec3::Y),
        ]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.8, 0.6], [0.5, 1.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    uv_geometry(vertices, indices, uvs)
}

/// Faceted mossy boulder built by displacing a low-poly sphere deterministically.
pub fn build_rock_geometry() -> Result<Geometry> {
    Ok(Geometry::surface(10, 6, |u, v| {
        let ((sp, cp), (st, ct)) = ((v * PI).sin_cos(), (u * TAU).sin_cos());
        let dir = Vec3::new(sp * ct, cp, sp * st);
        let w = 1.0
            + 0.18 * (dir.x * 3.1 + dir.z * 2.7).sin()
            + 0.11 * (dir.y * 4.3 - dir.x * 2.2).cos();
        Vertex::new(
            Vec3::new(dir.x * 1.15, dir.y * 0.72, dir.z * 1.05) * w,
            dir.normalize_or(Vec3::Y),
        )
    })?)
}

/// Assign `material_id` only when `advanced-lighting` + `texture-rgba8` are enabled.
pub fn tag_pbr_material(mesh: Mesh, material_id: u32) -> Mesh {
    #[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
    {
        mesh.with_material_id(material_id)
    }
    #[cfg(not(all(feature = "advanced-lighting", feature = "texture-rgba8")))]
    {
        let _ = material_id;
        mesh
    }
}

/// Encode linear float RGBA texture array with full mipmap chain and upload via `vela::texture`.
#[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
pub fn upload_rgba_array(
    device: &w::Device,
    queue: &w::Queue,
    mut cur: Vec<[f32; 4]>,
    side: usize,
    layers: usize,
    format: w::TextureFormat,
) -> Result<vela::texture::Texture> {
    use vela::texture::{Texture, TextureLayout};
    let is_srgb = format.is_srgb();
    let mip_count = side.ilog2() + 1;
    let mut levels = Vec::with_capacity(mip_count as usize);
    for mip in 0..mip_count {
        let w_mip = (side >> mip).max(1);
        let mut bytes = Vec::with_capacity(cur.len() * 4);
        for px in &cur {
            for &c in px {
                let cl = c.clamp(0.0, 1.0);
                let enc = if is_srgb {
                    if cl <= 0.0031308 {
                        cl * 12.92
                    } else {
                        1.055 * cl.powf(1.0 / 2.4) - 0.055
                    }
                } else {
                    cl
                };
                bytes.push((enc * 255.0).round() as u8);
            }
        }
        levels.push(bytes);
        if mip + 1 < mip_count {
            let nw = (w_mip / 2).max(1);
            let mut next = Vec::with_capacity(nw * nw * layers);
            for layer in 0..layers {
                let loff = layer * w_mip * w_mip;
                for ny in 0..nw {
                    for nx in 0..nw {
                        let [a, b, c, d] = [
                            cur[loff + (ny * 2) * w_mip + nx * 2],
                            cur[loff + (ny * 2) * w_mip + nx * 2 + 1],
                            cur[loff + (ny * 2 + 1) * w_mip + nx * 2],
                            cur[loff + (ny * 2 + 1) * w_mip + nx * 2 + 1],
                        ];
                        next.push([
                            (a[0] + b[0] + c[0] + d[0]) * 0.25,
                            (a[1] + b[1] + c[1] + d[1]) * 0.25,
                            (a[2] + b[2] + c[2] + d[2]) * 0.25,
                            (a[3] + b[3] + c[3] + d[3]) * 0.25,
                        ]);
                    }
                }
            }
            cur = next;
        }
    }
    Ok(Texture::upload(
        device,
        queue,
        TextureLayout {
            size: w::Extent3d {
                width: side as u32,
                height: side as u32,
                depth_or_array_layers: layers as u32,
            },
            format,
            mip_count,
        },
        &levels,
    )?)
}

/// Install 4-layer procedural albedo + normal + ORM + emissive PBR textures on `pipe`.
#[cfg(all(feature = "advanced-lighting", feature = "texture-rgba8"))]
pub fn install_pbr_material_table(
    pipe: &mut LightingPipeline,
    queue: &w::Queue,
    size: usize,
) -> Result<()> {
    use vela::texture::{MaterialTable, PbrMaterial};

    let side = size.next_power_of_two().clamp(64, 512);
    let (layers, area) = (4usize, side * side);
    let mut base_px = vec![[0.0_f32; 4]; area * layers];
    let mut height_px = vec![0.0_f32; area * layers];
    let mut orm_px = vec![[1.0_f32; 4]; area * layers];
    let mut emissive_px = vec![[0.0_f32; 4]; area * layers];

    for layer in 0..layers {
        let off = layer * area;
        for y in 0..side {
            let v = (y as f32 + 0.5) / side as f32;
            for x in 0..side {
                let u = (x as f32 + 0.5) / side as f32;
                let idx = off + y * side + x;
                match layer {
                    0 => {
                        let s = 0.5
                            + 0.25 * (v * TAU * 48.0).sin()
                            + 0.15 * (v * TAU * 112.0 + u * TAU * 2.0).cos()
                            + 0.10 * (u * TAU * 6.0).sin();
                        let t = 0.86 + 0.14 * s;
                        base_px[idx] = [t, t, t, 1.0];
                        height_px[idx] = s * 0.45;
                        orm_px[idx] = [0.92 + 0.08 * s, 0.86 + 0.14 * s, 1.0, 1.0];
                    }
                    1 => {
                        let (du, dv) = ((u * 16.0).fract() - 0.5, (v * 16.0).fract() - 0.5);
                        let cell = ((u * 16.0).floor() as i32 + (v * 16.0).floor() as i32) & 1;
                        let bevel = (1.0 - (du.abs() + dv.abs()) * 1.4).clamp(0.0, 1.0);
                        let c = if cell == 0 { 0.84 } else { 0.96 };
                        base_px[idx] = [c, c, c, 1.0];
                        height_px[idx] = bevel * 0.75;
                        orm_px[idx] = [0.78 + 0.22 * bevel, 0.88 + 0.12 * (1.0 - bevel), 1.0, 1.0];
                    }
                    2 => {
                        let row = (v * 6.0).floor() as i32;
                        let fu = (u * 6.0 + if row & 1 != 0 { 0.5 } else { 0.0 }).fract();
                        let fv = (v * 6.0).fract();
                        let mortar = fu < 0.055 || fu > 0.945 || fv < 0.065 || fv > 0.935;
                        let g = 0.5
                            + 0.28 * (u * TAU * 18.0).sin() * (v * TAU * 18.0).cos()
                            + 0.22 * (u * TAU * 37.0 + v * TAU * 29.0).sin();
                        let c = if mortar { 0.54 } else { 0.80 + 0.18 * g };
                        base_px[idx] = [c, c * 0.98, c * 0.95, 1.0];
                        height_px[idx] = if mortar { 0.0 } else { 0.65 + 0.35 * g };
                        orm_px[idx] = [
                            if mortar { 0.45 } else { 0.82 + 0.18 * g },
                            if mortar { 1.0 } else { 0.88 + 0.12 * (1.0 - g) },
                            1.0,
                            1.0,
                        ];
                    }
                    _ => {
                        let (cu, cv) = ((u * 8.0).fract(), (v * 8.0).fract());
                        let line = cu < 0.035 || cv < 0.035;
                        let c = if ((u * 8.0).floor() as i32 + (v * 8.0).floor() as i32) & 1 == 0 {
                            0.72
                        } else {
                            0.95
                        };
                        base_px[idx] = [c, c, c, 1.0];
                        height_px[idx] = if line { 0.9 } else { 0.35 };
                        orm_px[idx] = [0.90, if line { 0.45 } else { 0.92 }, 1.0, 1.0];
                        if line {
                            emissive_px[idx] = if cu < 0.035 {
                                [0.18, 0.78, 1.0, 1.0]
                            } else {
                                [1.0, 0.62, 0.22, 1.0]
                            };
                        }
                    }
                }
            }
        }
    }

    let mut normal_px = vec![[0.5_f32, 0.5, 1.0, 1.0]; area * layers];
    for layer in 0..layers {
        let off = layer * area;
        for y in 0..side {
            let (ym, yp) = ((y + side - 1) % side, (y + 1) % side);
            for x in 0..side {
                let (xm, xp) = ((x + side - 1) % side, (x + 1) % side);
                let dx = height_px[off + y * side + xp] - height_px[off + y * side + xm];
                let dy = height_px[off + yp * side + x] - height_px[off + ym * side + x];
                let n = Vec3::new(-dx * 2.2, -dy * 2.2, 1.0).normalize();
                normal_px[off + y * side + x] =
                    [n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, n.z * 0.5 + 0.5, 1.0];
            }
        }
    }

    let dev = &pipe.renderer.device;
    let base_tex = upload_rgba_array(
        dev,
        queue,
        base_px,
        side,
        layers,
        w::TextureFormat::Rgba8UnormSrgb,
    )?;
    let normal_tex = upload_rgba_array(
        dev,
        queue,
        normal_px,
        side,
        layers,
        w::TextureFormat::Rgba8Unorm,
    )?;
    let orm_tex = upload_rgba_array(
        dev,
        queue,
        orm_px,
        side,
        layers,
        w::TextureFormat::Rgba8Unorm,
    )?;
    let emissive_tex = upload_rgba_array(
        dev,
        queue,
        emissive_px,
        side,
        layers,
        w::TextureFormat::Rgba8UnormSrgb,
    )?;

    let entry = |id: u32, normal_scale: f32, emissive: bool| PbrMaterial {
        base_map: Some(id),
        normal_map: Some(id),
        orm_map: Some(id),
        emissive_map: emissive.then_some(id),
        normal_scale,
        ..Default::default()
    };
    let mut table = MaterialTable::new(
        base_tex,
        [
            entry(0, 0.75, false),
            entry(1, 0.85, false),
            entry(2, 1.0, false),
            entry(3, 0.9, true),
        ],
    );
    table.normal = Some(normal_tex);
    table.orm = Some(orm_tex);
    table.emissive = Some(emissive_tex);
    pipe.set_materials(table)?;
    Ok(())
}
