//! Offline conforming tetrahedral volume builder & `.vela` `VOLUME` stream roundtrip tests.

use anyhow::Result;
use vela::{
    asset::Asset,
    geometry::{Geometry, Vertex, orient3d_f64},
    glam::Vec3,
};
use vela_bake::{
    Bake,
    volume::{VolumeBuildOptions, build_closed_mesh_volume, build_paired_shell_volume},
};

#[test]
fn paired_shell_bowl_volume_roundtrips_through_vela_and_compressed_vela() -> Result<()> {
    // Thin-walled concave spherical bowl (outer R=1.0, inner R=0.85, open rim at y=0, UV seam at u=0/1).
    let cols = 12usize;
    let rows = 6usize;
    let stride = (cols + 1) * (rows + 1);
    let mut vertices = Vec::with_capacity(stride * 2);
    let mut uvs = Vec::with_capacity(stride * 2);
    for (shell, radius) in [(0usize, 1.0f32), (1usize, 0.85f32)] {
        let sign = if shell == 0 { 1.0f32 } else { -1.0f32 };
        for r in 0..=rows {
            let v = r as f32 / rows as f32;
            let phi = 0.2 + v * (std::f32::consts::FRAC_PI_2 - 0.2);
            for c in 0..=cols {
                let u = c as f32 / cols as f32;
                let th = u * std::f32::consts::TAU;
                let dir = Vec3::new(phi.sin() * th.cos(), -phi.cos(), phi.sin() * th.sin());
                vertices.push(Vertex::new(dir * radius, dir * sign));
                uvs.push([u, v]);
            }
        }
    }
    let mut indices = Vec::with_capacity(cols * rows * 12);
    let mut outer_tris = Vec::with_capacity(cols * rows * 2);
    for r in 0..rows {
        for c in 0..cols {
            let o00 = (r * (cols + 1) + c) as u32;
            let o10 = o00 + 1;
            let o01 = o00 + (cols + 1) as u32;
            let o11 = o01 + 1;
            outer_tris.push([o00, o10, o11]);
            outer_tris.push([o00, o11, o01]);
            indices.extend_from_slice(&[o00, o10, o11, o00, o11, o01]);
            let i00 = o00 + stride as u32;
            let i10 = o10 + stride as u32;
            let i01 = o01 + stride as u32;
            let i11 = o11 + stride as u32;
            indices.extend_from_slice(&[i00, i11, i10, i00, i01, i11]);
        }
    }
    let mut inner_of_outer = vec![0u32; vertices.len()];
    for i in 0..stride {
        inner_of_outer[i] = (i + stride) as u32;
        inner_of_outer[i + stride] = i as u32;
    }

    let geom = Geometry::new(vertices, indices)?.with_uvs(uvs)?;
    let (vol, report) = build_paired_shell_volume(
        &geom,
        &outer_tris,
        &inner_of_outer,
        VolumeBuildOptions::default(),
    )?;
    assert_eq!(report.extra_vertices, 0);
    assert_eq!(report.tetrahedra, outer_tris.len() * 3);
    assert!(report.min_volume > 0.0);
    assert!(report.total_volume > 0.5);

    let geom_with_vol = geom.with_volume(vol)?;
    for compress in [false, true] {
        #[cfg(not(feature = "compress-geometry"))]
        if compress {
            continue;
        }
        let mut bake = Bake {
            compress_geometry: compress,
            ..Default::default()
        };
        bake.geometries.push(geom_with_vol.clone());
        let mut bytes = Vec::new();
        let _ = bake.write(&mut bytes)?;

        let loaded = Asset::read(&bytes)?;
        let loaded_geom = &loaded.geometries[0];
        let loaded_vol = loaded_geom.volume().ok_or_else(|| {
            anyhow::anyhow!("missing roundtripped VOLUME stream (compress={compress})")
        })?;
        assert_eq!(loaded_vol.tetrahedra.len(), report.tetrahedra);
        assert_eq!(loaded_vol.extra_positions.len(), 0);
        loaded_vol.validate(loaded_geom.vertices())?;
        let rt_vol = loaded_vol.total_volume(loaded_geom.vertices());
        assert!(
            (rt_vol - report.total_volume).abs() < 1e-4,
            "roundtrip volume drift (compress={compress}): expected {} got {rt_vol}",
            report.total_volume
        );
        // Every tetrahedron strictly positive after meshlet vertex reordering!
        for &tet in &loaded_vol.tetrahedra {
            let p0 = loaded_geom.vertices()[tet[0] as usize].position;
            let p1 = loaded_geom.vertices()[tet[1] as usize].position;
            let p2 = loaded_geom.vertices()[tet[2] as usize].position;
            let p3 = loaded_geom.vertices()[tet[3] as usize].position;
            assert!(orient3d_f64(p0, p1, p2, p3) > 0.0);
        }
    }
    Ok(())
}

#[test]
fn closed_mesh_tetrahedralizer_handles_convex_star_and_concave_l_shape() -> Result<()> {
    // 1. Convex box (2x3x4 = volume 24.0) -> star-shaped fast path!
    let box_geom = Geometry::box_geometry(2.0, 3.0, 4.0)?;
    let (box_vol, box_rep) = build_closed_mesh_volume(&box_geom, VolumeBuildOptions::default())?;
    box_vol.validate(box_geom.vertices())?;
    assert!(
        (box_rep.total_volume - 24.0).abs() < 1e-3,
        "box volume expected 24.0, got {}",
        box_rep.total_volume
    );

    // 2. Concave L-prism (non-convex, star-shaped or ear-clipped):
    // 2D L polygon in XY: (0,0)-(2,0)-(2,1)-(1,1)-(1,2)-(0,2), area = 3.0, extruded Z in [0, 1] -> volume 3.0.
    // Make centroid (0.83, 0.83) outside? Let's make an even sharper concave L with arms 0.25 wide so
    // the average centroid (0.85, 0.85) lies strictly OUTSIDE the L (guaranteeing 3D ear-clipping runs!):
    // (0,0)-(2,0)-(2,0.25)-(0.25,0.25)-(0.25,2)-(0,2) -> area = 2*0.25 + 1.75*0.25 = 0.9375, depth = 1.0.
    let poly: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 0.25],
        [0.25, 0.25],
        [0.25, 2.0],
        [0.0, 2.0],
    ];
    let mut verts = Vec::with_capacity(12);
    for z in [0.0f32, 1.0] {
        for &[x, y] in &poly {
            verts.push(Vertex::new(Vec3::new(x, y, z), Vec3::Z));
        }
    }
    // Outward-wound triangles:
    // Front (+Z, verts 6..12): split L into 3 CCW triangles: (0,1,2), (0,2,3), (0,3,4), (0,4,5) -> +6
    // Back (-Z, verts 0..6): CW from +Z (outward -Z)
    // Sides: 6 quads around perimeter
    let mut idx = Vec::new();
    let cap_tris = [[0u32, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    for [a, b, c] in cap_tris {
        idx.extend_from_slice(&[a + 6, b + 6, c + 6]); // +Z outward
        idx.extend_from_slice(&[a, c, b]); // -Z outward
    }
    for e in 0..6u32 {
        let a = e;
        let b = (e + 1) % 6;
        let a1 = a + 6;
        let b1 = b + 6;
        idx.extend_from_slice(&[a, b, b1, a, b1, a1]);
    }
    let l_geom = Geometry::new(verts, idx)?;
    let (l_vol, l_rep) = build_closed_mesh_volume(&l_geom, VolumeBuildOptions::default())?;
    l_vol.validate(l_geom.vertices())?;
    assert!(
        (l_rep.total_volume - 0.9375).abs() < 1e-3,
        "concave L-prism volume expected 0.9375, got {}",
        l_rep.total_volume
    );
    Ok(())
}

fn skew_prism() -> Result<Geometry> {
    let vertices = [
        [0., 0., 0.1],
        [1., 0., 0.1],
        [0., 1., 0.1],
        [0., 0., 0.],
        [1., 0.12, 0.],
        [0., 1., 0.],
    ]
    .map(|p| Vertex::new(Vec3::from(p), Vec3::Z));
    let indices = vec![
        0, 1, 2, 3, 5, 4, 2, 1, 5, 1, 4, 5, 0, 2, 5, 0, 5, 3, 1, 0, 3, 1, 3, 4,
    ];
    Ok(Geometry::new(vertices.into(), indices)?)
}

#[test]
fn paired_shell_follows_skew_side() -> Result<()> {
    let mesh = skew_prism()?;
    let (volume, report) =
        build_paired_shell_volume(&mesh, &[[0, 1, 2]], &[3, 4, 5, 0, 1, 2], Default::default())?;
    assert!((report.total_volume - 0.05).abs() < 1e-8, "{report:?}");
    for face in mesh.indices().as_chunks::<3>().0 {
        let owners = volume
            .tetrahedra
            .iter()
            .filter(|tet| face.iter().all(|v| tet.contains(v)))
            .count();
        assert_eq!(owners, 1, "boundary face {face:?}");
    }
    Ok(())
}

#[test]
fn paired_shell_rejects_missing_partner() -> Result<()> {
    let mesh = skew_prism()?;
    let map = [u32::MAX, 4, 5, 0, 1, 2];
    assert!(build_paired_shell_volume(&mesh, &[[0, 1, 2]], &map, Default::default()).is_err());
    Ok(())
}

#[test]
fn paired_shell_rejects_cyclic_side_diagonals() -> Result<()> {
    let mesh = skew_prism()?;
    let mut indices = mesh.indices().to_vec();
    // The three sides require 0 before 1, 1 before 2 and 2 before 0.
    indices[12..].copy_from_slice(&[0, 2, 3, 2, 5, 3, 1, 0, 4, 0, 3, 4]);
    let mesh = Geometry::new(mesh.vertices().to_vec(), indices)?;
    let map = [3, 4, 5, 0, 1, 2];
    assert!(build_paired_shell_volume(&mesh, &[[0, 1, 2]], &map, Default::default()).is_err());
    Ok(())
}
