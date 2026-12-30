//! Review probes for ed7fd4cbb. Each test states the expected value; a failure is a finding.
use anyhow::Result;
use vela::prelude::*;

#[cfg(feature = "devtools")]
pub mod commands {
    use super::*;
    use std::{sync::atomic::Ordering, time::Instant};
    use vela::devtools::{Action, Command, Recorder};

    #[test]
    fn old11_pending_counter_after_race() -> Result<()> {
        let mut stuck = 0;
        for _ in 0..200 {
            let recorder = Recorder::new(1);
            let hub = recorder.hub.clone();
            let sender = std::thread::spawn(move || {
                let mut sent = 0;
                while sent < 2000 {
                    if hub.submit(Command::Control(Action::Pause)).is_ok() {
                        sent += 1;
                    } else {
                        std::hint::spin_loop();
                    }
                }
            });
            let mut got = 0;
            while got < 2000 {
                got += usize::from(recorder.pending().is_some());
            }
            assert!(sender.join().is_ok());
            assert!(recorder.pending().is_none());
            stuck += usize::from(recorder.hub.pending_commands.load(Ordering::Acquire) != 0);
        }
        assert_eq!(stuck, 0, "runs of 200 with a counter above 0 on an empty queue");
        Ok(())
    }

    #[test]
    fn old11_pending_counter_lifetime() -> Result<()> {
        let recorder = Recorder::new(1);
        let hub = recorder.hub.clone();
        let count = || hub.pending_commands.load(Ordering::Acquire);
        for _ in 0..16 {
            hub.submit(Command::Control(Action::Pause))?;
        }
        assert!(hub.submit(Command::Control(Action::Pause)).is_err());
        assert_eq!(count(), 16, "after a refused 17th command");
        for _ in 0..16 {
            assert!(recorder.pending().is_some());
        }
        assert_eq!(count(), 0);
        hub.submit(Command::Control(Action::Pause))?;
        let mut expired = recorder.commands.try_recv()?;
        expired.deadline = Instant::now();
        hub.commands.try_send(expired)?;
        assert!(recorder.pending().is_none());
        assert_eq!(count(), 0, "after an expired command");
        hub.submit(Command::Control(Action::Pause))?;
        drop(recorder);
        assert_eq!(count(), 0, "after the recorder is gone with one command queued");
        Ok(())
    }
}

#[test]
fn minor_dag_subtracts_before_clamping() {
    use vela::dag::{ClusterDag, CutEvent};
    let dag = ClusterDag {
        leaf_clusters: 40_000_000,
        leaf_triangles: 3_000_000_000,
        cut_events: vec![CutEvent {
            error: 1.,
            stored: [30_000_000, 2_500_000_000],
            generated: [18_000_000, 1_500_000_000],
        }],
        ..ClusterDag::default()
    };
    assert_eq!(dag.orthographic_cut_bound(1., 1., true).1, 2_000_000_000);
}

#[test]
fn minor_dag_saturated_storage_prefix() {
    use vela::dag::{ClusterDag, CutEvent, DagGroup};
    let dag = ClusterDag {
        leaf_triangles: 3_000_000_000,
        groups: vec![
            DagGroup {
                error: 1.,
                tri_count: 2_250_000_000,
                ..Default::default()
            };
            2
        ],
        cut_events: vec![CutEvent {
            error: 1.,
            stored: [0, u32::MAX],
            generated: [0, 2_000_000_000],
        }],
        ..ClusterDag::default()
    };
    assert_eq!(dag.orthographic_cut_bound(1., 1., true).1, 500_000_000);
}

#[cfg(feature = "gpu")]
#[test]
fn old10_renderer_paths() {
    use vela::gpu::renderer::{begin_pass, pipeline};
    let _ = (begin_pass, pipeline);
}

#[test]
fn old13_triangle_filter_grazing() {
    use vela::view::pick::{TriPacket4, filter_triangles_x4};
    let o = Vec3::new(-38.26171, 3.2513547, 40.409386);
    let d = Vec3::new(0.71861374, -0.065100186, -0.6923556);
    let a = Vec3::new(-2.4, -0.00036024034, 5.8);
    let b = Vec3::new(-2.3500001, -0.0059101935, 5.8);
    let c = Vec3::new(-2.3500001, 0.00010504783, 5.85);
    let packet = TriPacket4 {
        ax: [a.x; 4],
        ay: [a.y; 4],
        az: [a.z; 4],
        e1x: [b.x - a.x; 4],
        e1y: [b.y - a.y; 4],
        e1z: [b.z - a.z; 4],
        e2x: [c.x - a.x; 4],
        e2y: [c.y - a.y; 4],
        e2z: [c.z - a.z; 4],
    };
    assert_eq!(filter_triangles_x4(o, d, 1e4, &packet), 15);
}

/// `layers = 0` hides a mesh from every camera. On 31f7636c2 it still casts its shadow.
#[test]
fn new_layer_zero_mesh_casts() -> Result<()> {
    use vela::view::RenderList;
    let mut scene = Scene::new();
    let cam = scene
        .add("cam")
        .at(0., 0., 5.)
        .with(Camera::orthographic(4., 0.1, 20.))
        .id();
    let mut mesh = Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE);
    mesh.layers = 0;
    scene.add("shadow only").with(mesh);
    let mut list = RenderList::new();
    list.capture(&mut scene, cam, 64, 64)?;
    let camera = Camera::orthographic(4., 0.1, 20.);
    let mut casters = RenderList::new();
    casters.extract_casters_from_table(
        &scene,
        &list.table,
        vela::glam::Affine3A::from_translation(Vec3::Z * 5.),
        camera.projection_matrix(1.)?,
        (0.1, 20.),
    )?;
    let drawn: usize = casters.batches().iter().map(|b| b.instances.len()).sum();
    assert_eq!(drawn, 1, "casters with layers = 0");
    Ok(())
}

#[cfg(feature = "asset")]
#[test]
fn new_strict_lod_error_leaves_scene_clean() -> Result<()> {
    use vela::asset::{
        AssetData, Node, Surface,
        lod::{LodInstantiateOptions, LodTierThreshold},
    };
    let node = |geometry: u32| Node {
        geometry,
        material: 1,
        ..Node::default()
    };
    let cube = Geometry::box_geometry(2., 2., 2.)?;
    let data: AssetData<String, ()> = AssetData {
        geometries: vec![cube; 3],
        #[cfg(feature = "asset-volume")]
        volumes: vec![None; 3],
        materials: vec![Surface {
            base: [1.; 4],
            emissive: [0.; 3],
            roughness: 0.5,
            metallic: 0.,
            normal_scale: 1.,
            occlusion_strength: 1.,
            maps: [0; 4],
            alpha: 0,
            cutoff: 0.5,
            double_sided: 0,
            wrap: [0; 2],
        }],
        nodes: vec![
            (node(1), "pillar_LOD0".to_string()),
            (node(2), "pillar_LOD1".to_string()),
            (node(3), "pillar_LOD2".to_string()),
        ],
        #[cfg(feature = "asset-scene")]
        components: Vec::new(),
        images: [const { None }; vela::asset::IMAGE_SLOTS],
        #[cfg(feature = "asset-light")]
        light: vela::asset::light::AssetLight::default(),
        diffuse: None,
    };
    let mut scene = Scene::new();
    let bad = data.instantiate_with_lod_options_strict(
        &mut scene,
        LodInstantiateOptions {
            thresholds: &[LodTierThreshold::Absolute(-0.1)],
            ..Default::default()
        },
    );
    assert!(bad.is_err());
    assert_eq!(scene.iter::<Mesh>().count(), 0, "meshes left after Err");
    Ok(())
}

/// The culled instance query against every instance tested on its own.
#[test]
fn new_instanced_raycast_parity() -> Result<()> {
    use vela::{
        glam::{Affine3A, Quat},
        three::{InstancedMesh, Raycaster, raycast_geometry},
    };
    let mut seed = 0x9E37_79B9_u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2. - 1.
    };
    let mut lost = [0usize; 3];
    let mut total = [0usize; 3];
    for (case, far) in [1f32, 100., 2000.].into_iter().enumerate() {
        for round in 0..200 {
            let geometry = if round % 2 == 0 {
                Geometry::plane_geometry(1., 1.)?
            } else {
                Geometry::box_geometry(1., 1., 1.)?
            };
            let mut im = InstancedMesh::new(geometry.clone(), Material::default(), 9);
            for i in 0..9 {
                let turn = if round % 3 == 0 {
                    Quat::IDENTITY
                } else {
                    Quat::from_euler(vela::glam::EulerRot::XYZ, rnd() * 3., rnd() * 3., rnd() * 3.)
                };
                let at = Vec3::new(rnd(), rnd(), rnd()) * 3.;
                im.set_matrix_at(i, Affine3A::from_rotation_translation(turn, at));
            }
            let locals = im.transforms.clone();
            let mut scene = Scene::new();
            let parent = Vec3::new(rnd(), rnd(), rnd()) * 5.;
            let id = scene
                .add("many")
                .at(parent.x, parent.y, parent.z)
                .with(im)
                .id();
            scene.update_world();
            let world = scene.world_matrix(id).ok_or_else(|| anyhow::anyhow!("no world"))?;
            for _ in 0..200 {
                let out = Vec3::new(rnd(), rnd(), rnd()).normalize_or(Vec3::Z);
                let origin = parent + out * far * 4.;
                let aim = parent + Vec3::new(rnd(), rnd(), rnd()) * 3.;
                let ray = Raycaster::new(origin, aim - origin);
                let hits = ray.intersect_scene(&scene).len();
                let dir = (aim - origin).normalize();
                let expected = locals
                    .iter()
                    .filter(|&&local| {
                        let mut best = f32::MAX;
                        let mut hit = None;
                        raycast_geometry(
                            &geometry, world * local, (id, 0), origin, dir, &mut best, &mut hit,
                        );
                        hit.is_some()
                    })
                    .count();
                total[case] += expected;
                lost[case] += expected.saturating_sub(hits);
            }
        }
    }
    println!("raycast hits {total:?} lost {lost:?} at 4, 400, 8000 units");
    assert_eq!(lost, [0; 3], "lost of {total:?}");
    Ok(())
}

#[cfg(feature = "surface-clip")]
pub mod clip {
    use super::*;
    use vela::geometry::clip::{
        ClipPlane, CutFaceStyle, SurfaceClipResult, SurfacePart, clip_surface_with_volume,
    };
    use vela::geometry::volume::{VolumeMesh, tet_signed_det};

    pub fn positions(g: &Geometry) -> Vec<[f32; 3]> {
        g.vertices().iter().map(|v| v.position).collect()
    }

    pub fn cut(
        g: &Geometry,
        planes: &[ClipPlane],
        style: impl FnMut(vela::geometry::clip::CutFaceInfo) -> CutFaceStyle,
    ) -> Result<SurfaceClipResult> {
        let volume = VolumeMesh::from_convex_geometry(g)?;
        let part = SurfacePart {
            geometry: g,
            material_id: 0,
        };
        Ok(clip_surface_with_volume(
            &[part],
            &positions(g),
            Some(&volume),
            planes,
            style,
        )?)
    }

    pub fn cap(_: vela::geometry::clip::CutFaceInfo) -> CutFaceStyle {
        CutFaceStyle {
            material_id: 7,
            ..Default::default()
        }
    }

    pub fn area(g: &Geometry) -> f64 {
        let v = g.vertices();
        g.indices()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[a, b, c]| {
                let [a, b, c] =
                    [a, b, c].map(|i| Vec3::from(v[i as usize].position).as_dvec3());
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    pub fn cap_area(r: &SurfaceClipResult) -> f64 {
        r.parts
            .iter()
            .filter(|p| p.material_id == 7)
            .map(|p| area(&p.geometry))
            .sum()
    }

    /// Volume by the divergence theorem over all parts, and by the tetrahedra left.
    pub fn volumes(r: &SurfaceClipResult) -> [f64; 2] {
        let surface = r
            .parts
            .iter()
            .flat_map(|p| {
                let v = p.geometry.vertices();
                p.geometry.indices().as_chunks::<3>().0.iter().map(|&t| {
                    let [a, b, c] = t.map(|i| Vec3::from(v[i as usize].position).as_dvec3());
                    a.cross(b).dot(c) / 6.
                })
            })
            .sum();
        let tets = r.volume.as_ref().map_or(0., |v| {
            let p = |i: u32| v.extra_positions[i as usize];
            v.tetrahedra
                .iter()
                .map(|&[a, b, c, d]| tet_signed_det(p(a), p(b), p(c), p(d)) / 6.)
                .sum()
        });
        [surface, tets]
    }

    #[test]
    fn old08_cap_scale() -> Result<()> {
        for side in [1f32, 0.0004, 0.00004] {
            let g = Geometry::box_geometry(side, side, side)?;
            let x = ClipPlane {
                normal: Vec3::X,
                offset: 0.,
            };
            let y = ClipPlane {
                normal: Vec3::Y,
                offset: 0.,
            };
            let unit = f64::from(side * side);
            let one = cap_area(&cut(&g, &[x], cap)?) / unit;
            let two = cap_area(&cut(&g, &[x, y], cap)?) / unit;
            println!("side {side}: caps {one} (1 plane), {two} (2 planes), expected 1, 1");
            assert!((one - 1.).abs() < 1e-3, "side {side}: {one}");
            assert!((two - 1.).abs() < 1e-3, "side {side}, two planes: {two}");
        }
        Ok(())
    }

    #[test]
    fn old08_cap_repeated_plane() -> Result<()> {
        let mut bad = Vec::with_capacity(4);
        for at in [0f32, 10., 100., 1000.] {
            for normal in [Vec3::X, Vec3::new(1., 0.3, 0.2)] {
                let g = Geometry::box_geometry(1., 1., 1.)?;
                let moved = g
                    .vertices()
                    .iter()
                    .map(|v| {
                        let p = Vec3::from(v.position) + Vec3::splat(at);
                        vela::geometry::Vertex::new(p, Vec3::from(v.normal))
                    })
                    .collect();
                let g = g.with_vertices(moved)?;
                let plane = ClipPlane::from_point_normal(Vec3::splat(at + 0.03), normal)?;
                let once = cap_area(&cut(&g, &[plane], cap)?);
                let twice = cap_area(&cut(&g, &[plane; 2], cap)?);
                println!("at {at} {normal}: once {once}, twice {twice}");
                if (once - twice).abs() > 0.01 * once {
                    bad.push((at, once, twice));
                }
            }
        }
        assert!(bad.is_empty(), "(offset, once, twice): {bad:?}");
        Ok(())
    }

    #[test]
    fn old08_cap_uvs_without_surface_uvs() -> Result<()> {
        let g = Geometry::box_geometry(1., 1., 1.)?;
        let plane = ClipPlane {
            normal: Vec3::X,
            offset: 0.,
        };
        let r = cut(&g, &[plane], cap)?;
        let part = r.parts.iter().find(|p| p.material_id == 7);
        assert!(part.is_some_and(|p| p.geometry.uvs().is_some_and(|u| u
            .iter()
            .any(|uv| *uv != [0.; 2]))));
        Ok(())
    }

    /// One color per cut tetrahedron, as the callback asked for it.
    #[test]
    fn new_cap_color_per_face() -> Result<()> {
        let g = Geometry::box_geometry(1., 1., 1.)?;
        let plane = ClipPlane {
            normal: Vec3::X,
            offset: 0.1,
        };
        let color = |z: f32| {
            if z > 0. {
                [1., 0., 0., 1.]
            } else {
                [0., 0., 1., 1.]
            }
        };
        let r = cut(&g, &[plane], |f| CutFaceStyle {
            material_id: 7,
            color: color(f.centroid.z),
            ..Default::default()
        })?;
        let (mut mixed, mut all) = (0, 0);
        for p in r.parts.iter().filter(|p| p.material_id == 7) {
            let colors = p.geometry.colors().unwrap_or_default();
            for t in p.geometry.indices().as_chunks::<3>().0 {
                all += 1;
                let c = t.map(|i| colors[i as usize]);
                mixed += usize::from(c[0] != c[1] || c[1] != c[2]);
            }
        }
        assert_eq!(mixed, 0, "cap triangles of {all} with corners of two colors");
        Ok(())
    }

    #[test]
    fn new_random_cuts_stay_closed() -> Result<()> {
        let mut seed = 0x1234_5678_u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2. - 1.
        };
        let shapes = [
            Geometry::box_geometry(1., 1., 1.)?,
            Geometry::sphere_geometry(0.5, 24, 16)?,
            Geometry::sphere_geometry(0.02, 48, 32)?,
        ];
        for (shape, g) in shapes.iter().enumerate() {
            let size = g.bounds().half_size.x;
            let mut worst = [0f64; 4];
            for _ in 0..300 {
                let mut planes = Vec::with_capacity(3);
                for count in 1..=3 {
                    let n = Vec3::new(rnd(), rnd(), rnd()).normalize_or(Vec3::X);
                    planes.push(ClipPlane {
                        normal: n,
                        offset: rnd() * 0.5 * size,
                    });
                    let r = cut(g, &planes, cap)?;
                    let [surface, tets] = volumes(&r);
                    let whole = f64::from(size).powi(3) * 8.;
                    worst[count] = worst[count].max((surface - tets).abs() / whole);
                }
            }
            println!("shape {shape}: worst gap by planes {:?}", &worst[1..]);
            assert!(worst.iter().all(|w| *w < 1e-3), "shape {shape}: {worst:?}");
        }
        Ok(())
    }
}
