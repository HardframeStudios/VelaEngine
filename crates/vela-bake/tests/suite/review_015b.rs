//! Review probes for ed7fd4cbb: the offline volume builder.
use anyhow::Result;
use vela::{
    geometry::{
        Geometry, Vertex,
        clip::{ClipPlane, CutFaceStyle, SurfacePart, clip_surface_with_volume},
        volume::{VolumeMesh, tet_signed_det},
    },
    glam::{DVec3, Vec3},
};
use vela_bake::volume::{signed_mesh_volume, tetrahedralize_indexed, try_thin_shell_prisms};

pub fn tet_volume(points: &[[f32; 3]], v: &VolumeMesh) -> f64 {
    let p = |i: u32| v.position(points, i).unwrap_or_default();
    v.tetrahedra
        .iter()
        .map(|&[a, b, c, d]| tet_signed_det(p(a), p(b), p(c), p(d)) / 6.)
        .sum()
}

/// Sum of area vectors of everything left after the cut. Zero for a closed surface.
pub fn open_area(points: &[[f32; 3]], tris: &[[u32; 3]], v: &VolumeMesh, plane: ClipPlane) -> Result<f64> {
    let g = Geometry::new(
        points.iter().map(|&p| Vertex::new(Vec3::from(p), Vec3::Y)).collect(),
        tris.as_flattened().to_vec(),
    )?;
    let part = SurfacePart { geometry: &g, material_id: 0 };
    let cut = clip_surface_with_volume(&[part], points, Some(v), &[plane], |_| CutFaceStyle {
        material_id: 1,
        ..Default::default()
    })?;
    let mut sum = DVec3::ZERO;
    for part in &cut.parts {
        let v = part.geometry.vertices();
        for &t in part.geometry.indices().as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| Vec3::from(v[i as usize].position).as_dvec3());
            sum += (b - a).cross(c - a) * 0.5;
        }
    }
    Ok(sum.length())
}

pub const PRISM: [[f32; 3]; 6] = [
    [0., 0., 0.1],
    [1., 0., 0.1],
    [0., 1., 0.1],
    [0., 0., 0.],
    [1., 0.12, 0.],
    [0., 1., 0.],
];
pub const PRISM_TRIS: [[u32; 3]; 8] = [
    [0, 1, 2],
    [3, 5, 4],
    [2, 1, 5],
    [1, 4, 5],
    [0, 2, 5],
    [0, 5, 3],
    [1, 0, 3],
    [1, 3, 4],
];

#[test]
fn old02_nonplanar_side_diagonal() -> Result<()> {
    let surface = signed_mesh_volume(&PRISM, &PRISM_TRIS);
    let plane = ClipPlane { normal: Vec3::Z, offset: 0.05 };
    let whole = tetrahedralize_indexed(&PRISM, PRISM_TRIS.as_flattened())?;
    let mut all = vec![("tetrahedralize", whole)];
    all.extend(try_thin_shell_prisms(&PRISM, &PRISM_TRIS).map(|v| ("shell stage", v)));
    for (name, v) in &all {
        let tets = tet_volume(&PRISM, v);
        let open = open_area(&PRISM, &PRISM_TRIS, v, plane)?;
        println!("{name}: surface {surface:.6} tets {tets:.6} open area after the cut {open:.6}");
        assert!((tets - surface).abs() < 1e-6, "{name}: {tets} of {surface}");
        assert!(open < 1e-5, "{name}: open {open}");
    }
    Ok(())
}

/// A curved shell of 128 prisms. `bump` raises the middle of one outer triangle.
pub fn dome(bump: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    const N: u32 = 8;
    let side = N + 1;
    let mut points = Vec::with_capacity(200);
    for radius in [1f32, 0.95] {
        for r in 0..side {
            for c in 0..side {
                let a = |i: u32| (i as f32 / N as f32 * 2. - 1.) * 1.2;
                let d = Vec3::new(a(c), 1., a(r)).normalize();
                points.push((d * radius).to_array());
            }
        }
    }
    let inner = side * side;
    let mut tris = Vec::with_capacity(400);
    for r in 0..N {
        for c in 0..N {
            let i = r * side + c;
            for t in [[i, i + side, i + 1], [i + 1, i + side, i + side + 1]] {
                if bump && r == 4 && c == 4 && t[0] == i {
                    let mid: Vec3 = t.iter().map(|&k| Vec3::from(points[k as usize])).sum::<Vec3>() / 3.;
                    let top = points.len() as u32;
                    points.push((mid * 1.03).to_array());
                    tris.extend([[t[0], t[1], top], [t[1], t[2], top], [t[2], t[0], top]]);
                } else {
                    tris.push(t);
                }
                tris.push([t[0] + inner, t[2] + inner, t[1] + inner]);
            }
        }
    }
    let mut rim = |a: u32, b: u32| {
        tris.push([a, b, b + inner]);
        tris.push([a, b + inner, a + inner]);
    };
    for i in 0..N {
        rim(i, i + 1);
        rim(N * side + i + 1, N * side + i);
        rim((i + 1) * side, i * side);
        rim(i * side + N, (i + 1) * side + N);
    }
    (points, tris)
}

/// Directed edges without their opposite: 0 for a closed, consistently wound surface.
pub fn open_edges(tris: &[[u32; 3]]) -> usize {
    let edges: std::collections::HashSet<[u32; 2]> = tris
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .collect();
    edges.iter().filter(|[a, b]| !edges.contains(&[*b, *a])).count()
}

/// Surface triangles that no tetrahedron has as a face.
pub fn uncovered(tris: &[[u32; 3]], v: &VolumeMesh) -> usize {
    let key = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let faces: std::collections::HashSet<[u32; 3]> = v
        .tetrahedra
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [a, b, d], [a, c, d], [b, c, d]].map(key))
        .collect();
    tris.iter().filter(|t| !faces.contains(&key(**t))).count()
}

#[test]
fn new_curved_shell_keeps_its_volume() -> Result<()> {
    let mut bad = Vec::with_capacity(2);
    for bump in [false, true] {
        let (points, tris) = dome(bump);
        assert_eq!(open_edges(&tris), 0, "the probe surface is closed");
        let surface = signed_mesh_volume(&points, &tris);
        let v = match tetrahedralize_indexed(&points, tris.as_flattened()) {
            Ok(v) => v,
            Err(e) => {
                println!("bump {bump}: refused: {e}");
                continue;
            }
        };
        let tets = tet_volume(&points, &v);
        let holes = uncovered(&tris, &v);
        let normal = Vec3::new(1., 0., 1.).normalize();
        let mut worst = (0f64, 0f32);
        for step in -50..=50 {
            let offset = step as f32 * 0.02 + 0.003;
            let open = open_area(&points, &tris, &v, ClipPlane { normal, offset })?;
            if open > worst.0 {
                worst = (open, offset);
            }
        }
        println!(
            "bump {bump}: volume {tets:.6} of {surface:.6}, {holes} of {} triangles uncovered, open area {:.6} at {}",
            tris.len(), worst.0, worst.1
        );
        if holes > 0 {
            bad.push((bump, holes, tets / surface, worst));
        }
    }
    assert!(bad.is_empty(), "(bump, uncovered, volume share, (open area, offset)): {bad:?}");
    Ok(())
}

#[test]
fn new_small_solids_bake() -> Result<()> {
    let mut refused = Vec::with_capacity(4);
    for (name, g) in [
        ("cube 0.4 mm", Geometry::box_geometry(0.0004, 0.0004, 0.0004)?),
        ("ball r = 1 mm, 64x48", Geometry::sphere_geometry(0.001, 64, 48)?),
        ("ball r = 5 mm, 128x96", Geometry::sphere_geometry(0.005, 128, 96)?),
        ("ball r = 1 m, 64x48", Geometry::sphere_geometry(1., 64, 48)?),
    ] {
        if let Err(e) = vela_bake::volume::tetrahedralize_geometry(&g) {
            refused.push(format!("{name}: {e}"));
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
    Ok(())
}
