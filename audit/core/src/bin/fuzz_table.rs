//! Differential fuzz: retained, incrementally synced views against a fresh view of the same scene.
//! Several views sync at different rates, with one or more world updates per frame.
use audit_core::{Res, Rng};
use vela::{prelude::*, view::Instance};

type Row = (Object, [u32; 20], usize);
fn rows(list: &RenderList) -> Vec<Row> {
    let mut out = Vec::with_capacity(list.objects.len());
    for b in &list.batches {
        for i in b.instances.clone() {
            let inst = list.instance_at(i as usize).copied().unwrap_or_default();
            let Instance {
                rows: r,
                color_metallic: c,
                emission_roughness: e,
            } = inst;
            let mut bits = [0u32; 20];
            for (d, s) in bits.iter_mut().zip(r.iter().flatten().chain(&c).chain(&e)) {
                *d = s.to_bits();
            }
            out.push((list.objects[i as usize], bits, b.geometry.key()));
        }
    }
    out.sort_by_key(|(id, bits, key)| (id.slot, id.generation, *bits, *key));
    out
}

fn main() -> Res {
    let seeds: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let geo = [
        Geometry::box_geometry(1., 1., 1.)?,
        Geometry::sphere_geometry(0.7, 8, 6)?,
        Geometry::sphere_geometry(2., 48, 32)?.clustered(32)?,
        Geometry::plane_geometry(2., 2.)?,
    ];
    let (mut bad, mut checks, mut incremental, mut rebuilds) = (0u64, 0u64, 0u64, 0u64);
    for seed in 0..seeds {
        let mut r = Rng(seed * 7919 + 1);
        let mut scene = Scene::new();
        let cam = scene
            .add("cam")
            .at(0., 0., 30.)
            .with(Camera::perspective(50., 0.1, 80.))
            .id();
        let mut ids: Vec<Object> = Vec::with_capacity(4096);
        let instanced = seed % 3 == 0;
        let mut views: Vec<RenderList> = (0..3).map(|_| RenderList::new()).collect();
        for frame in 0..60usize {
            let structural = frame < 6 || r.below(6) == 0;
            for _ in 0..1 + usize::from(r.below(4) == 0) {
                for _ in 0..r.below(40) {
                    match if structural {
                        r.below(14)
                    } else {
                        [5, 6, 7, 8, 10, 11, 13][r.below(7)]
                    } {
                        0..=3 => {
                            let at = Vec3::new(
                                r.range(-25., 25.),
                                r.range(-20., 20.),
                                r.range(-40., 20.),
                            );
                            let parent = (!ids.is_empty() && r.below(3) == 0)
                                .then(|| ids[r.below(ids.len())])
                                .filter(|&p| scene.contains(p));
                            let b = match parent {
                                Some(p) => scene.child(p, "n")?,
                                None => scene.add("n"),
                            };
                            let b = b.at(at.x, at.y, at.z);
                            let g = geo[r.below(4)].clone();
                            let id = match r.below(10) {
                                0 => b.id(),
                                1 if instanced => {
                                    let mut im = InstancedMesh::new(g, 0x80ff20_u32, r.below(6));
                                    for i in 0..im.len() {
                                        im.set_matrix_at(
                                            i,
                                            Affine3A::from_translation(Vec3::X * i as f32),
                                        );
                                    }
                                    b.with(im).id()
                                }
                                _ => {
                                    let mut m =
                                        Mesh::new(g, Vec3::new(r.unit(), r.unit(), r.unit()));
                                    if r.below(3) == 0 {
                                        m = m.with_lod(geo[0].clone(), 0.05)?;
                                    }
                                    b.with(m).id()
                                }
                            };
                            ids.push(id);
                        }
                        4 if !ids.is_empty() => {
                            let i = r.below(ids.len());
                            let id = ids.swap_remove(i);
                            if scene.contains(id) {
                                scene.remove(id)?;
                            }
                        }
                        5..=7 if !ids.is_empty() => {
                            let id = ids[r.below(ids.len())];
                            if let Ok(t) = scene.transform_mut(id) {
                                t.position.x += r.range(-3., 3.);
                                t.scale = Vec3::splat(match r.below(12) {
                                    0 => 0.,
                                    1 => f32::NAN,
                                    _ => r.range(0.5, 2.),
                                });
                            }
                        }
                        8 if !ids.is_empty() => {
                            let id = ids[r.below(ids.len())];
                            let on = r.below(2) == 0;
                            let _ = scene.set_visible(id, on);
                        }
                        9 if !ids.is_empty() => {
                            let (a, b) = (ids[r.below(ids.len())], ids[r.below(ids.len())]);
                            let _ = scene.set_parent(a, (r.below(3) > 0).then_some(b));
                        }
                        10 | 11 if !ids.is_empty() => {
                            let id = ids[r.below(ids.len())];
                            let g = geo[r.below(4)].clone();
                            if let Some(m) = scene.get_mut::<Mesh>(id) {
                                m.material.color.x = r.unit();
                                if r.below(2) == 0 {
                                    m.set_geometry(g);
                                }
                                m.layers = 1 + r.below(2) as u32;
                            }
                        }
                        12 if !ids.is_empty() => {
                            let id = ids[r.below(ids.len())];
                            scene.take::<Mesh>(id);
                        }
                        13 => scene.transform_mut(cam)?.position.x += 0.1,
                        _ => {}
                    }
                }
                if r.below(40) == 0 {
                    // Overflow the 8192-entry change log.
                    if let Some(&id) = ids.first() {
                        for k in 0..9000u32 {
                            if let Some(m) = scene.get_mut::<Mesh>(id) {
                                m.material.color.y = k as f32 / 9000.;
                            }
                        }
                    }
                }
                if r.below(30) == 0 {
                    for (_, m) in scene.iter_mut::<Mesh>() {
                        m.material.roughness = 0.3;
                    }
                }
                scene.update_world();
            }
            let mut fresh = RenderList::new();
            fresh.extract(&scene, cam, 320, 200)?;
            let want = rows(&fresh);
            for (k, view) in views.iter_mut().enumerate() {
                if frame % (k + 1) != 0 {
                    continue;
                }
                let before = view.table.rebuilds;
                view.extract(&scene, cam, 320, 200)?;
                if view.table.rebuilds == before {
                    incremental += 1
                } else {
                    rebuilds += 1
                }
                checks += 1;
                let (a, b) = (fresh.stats, view.stats);
                if rows(view) != want
                    || a.triangles != b.triangles
                    || a.culled != b.culled
                    || fresh.clusters.len() != view.clusters.len()
                {
                    bad += 1;
                    if bad < 5 {
                        println!(
                            "seed {seed} frame {frame} view {k}: {} rows vs {}",
                            view.objects.len(),
                            want.len()
                        );
                    }
                }
            }
        }
    }
    println!(
        "{checks} comparisons ({incremental} incremental or no-op, {rebuilds} rebuilds): {bad} differ"
    );
    Ok(())
}
