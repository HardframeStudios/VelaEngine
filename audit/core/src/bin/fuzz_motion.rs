//! Motion history that follows row changes against one that walks every row, bit by bit.
use vela::{lighting::motion::MotionHistory, post::PostFrame, prelude::*, view::InstanceTable};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = Geometry::box_geometry(1., 1., 1.)?;
    let (mut frames, mut moved, mut fresh, mut bad, mut inc) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for seed in 0..60u64 {
        let mut state = seed * 7907 + 3;
        let mut rnd = move |n: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n.max(1)
        };
        let mut s = Scene::new();
        let mut ids: Vec<Object> = Vec::new();
        for i in 0..[0, 5, 700, 2600][seed as usize % 4] {
            ids.push(
                s.add("n")
                    .at(i as f32 * 0.31, 0.7, -3.)
                    .with(Mesh::new(g.clone(), 0x77))
                    .id(),
            );
        }
        let mut table = InstanceTable::default();
        let mut h = [MotionHistory::default(), MotionHistory::default()];
        let mut prev = None;
        for f in 0..70 {
            let burst = if rnd(9) == 0 { 300 } else { 7 };
            for _ in 0..rnd(burst) {
                match rnd(7) {
                    0..=1 => ids.push(
                        s.add("n")
                            .at(rnd(99) as f32 * 0.13, 1.1, -9.)
                            .with(Mesh::new(g.clone(), 0x99))
                            .id(),
                    ),
                    2..=3 if !ids.is_empty() => {
                        let i = rnd(ids.len());
                        let id = ids.swap_remove(i);
                        s.remove(id)?;
                    }
                    4 if !ids.is_empty() => {
                        let id = ids[rnd(ids.len())];
                        s.set_visible(id, rnd(2) == 0)?;
                    }
                    _ if !ids.is_empty() => {
                        let id = ids[rnd(ids.len())];
                        let t = s.transform_mut(id)?;
                        t.position.y += 0.17;
                        if rnd(2) == 0 {
                            t.rotation = Quat::from_rotation_x(rnd(60) as f32 * 0.1);
                        }
                    }
                    _ => {}
                }
            }
            if rnd(50) == 0 {
                for (_, m) in s.iter_mut::<Mesh>() {
                    m.layers = 1;
                }
            }
            s.update_world();
            let r = table.rebuilds;
            table.sync(&s);
            inc += u64::from(r == table.rebuilds);
            let now = PostFrame {
                projection: Mat4::from_cols_array(&[
                    1.1, 0., 0., 0., 0., 1.8, 0., 0., 0., 0., 0.001, -1., 0., 0., 0.1, 0.,
                ]),
                view: Mat4::from_rotation_y(f as f32 * 0.013),
                ..Default::default()
            };
            h[1].rebuilds = u64::MAX; // Take the full walk.
            for h in &mut h {
                h.capture(&s, &table, now, prev);
            }
            prev = Some(now);
            frames += 1;
            let [a, b] = [&h[0], &h[1]].map(|h| {
                let mut v: Vec<_> = h
                    .transforms
                    .iter()
                    .map(|t| {
                        (
                            t.row,
                            t.previous_from_current.to_cols_array().map(f32::to_bits),
                        )
                    })
                    .collect();
                v.sort_unstable();
                v
            });
            moved += b.iter().filter(|t| t.1 != [0; 16]).count() as u64;
            fresh += b.iter().filter(|t| t.1 == [0; 16]).count() as u64;
            let poses = |h: &MotionHistory| {
                h.poses
                    .iter()
                    .map(|p| (p.object, p.rows.map(|r| r.map(f32::to_bits))))
                    .collect::<Vec<_>>()
            };
            if a != b || poses(&h[0]) != poses(&h[1]) {
                bad += 1;
                if bad < 6 {
                    println!("seed {seed} frame {f}: {} vs {}", a.len(), b.len());
                }
            }
        }
    }
    println!(
        "{frames} frames ({inc} incremental), {moved} moved, {fresh} without history: {bad} faults"
    );
    Ok(())
}
