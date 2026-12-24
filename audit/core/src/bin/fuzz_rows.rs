//! Every stream of an incrementally synced table against a fresh one, row by row and bit by bit,
//! plus the order and lookup invariants of the column. Several columns sizes around the limits.
use audit_core::{Res, Rng};
use vela::{prelude::*, view::InstanceTable};
fn bits(t: &InstanceTable, row: usize) -> ([u32; 27], usize, u32) {
    let i = &t.instances[row];
    let mut b = [0u32; 27];
    let extra = [
        t.cx[row],
        t.cy[row],
        t.cz[row],
        t.hx[row],
        t.hy[row],
        t.hz[row],
        t.lod_scale[row],
    ];
    for (d, s) in b.iter_mut().zip(
        i.rows
            .iter()
            .flatten()
            .chain(&i.color_metallic)
            .chain(&i.emission_roughness)
            .chain(&extra),
    ) {
        *d = if s.is_nan() { u32::MAX } else { s.to_bits() };
    }
    let k = t.kind_of(row);
    (
        b,
        k.key.geometry,
        k.layers | u32::from(t.double_sided[row]) << 31,
    )
}
fn main() -> Res {
    let mut args = std::env::args()
        .skip(1)
        .filter_map(|s| s.parse::<u64>().ok());
    let (from, to) = (args.next().unwrap_or(0), args.next().unwrap_or(40));
    let geo = [
        Geometry::box_geometry(1., 1., 1.)?,
        Geometry::sphere_geometry(0.7, 8, 6)?,
        Geometry::plane_geometry(2., 2.)?,
    ];
    let (mut checks, mut inc, mut bad, mut kept, mut unsorted) = (0u64, 0u64, 0u64, 0usize, 0u64);
    for seed in from..to {
        let mut r = Rng(seed * 104729 + 7);
        let mut s = Scene::new();
        let start = [0usize, 3, 900, 1100, 3000, 9000][r.below(6)];
        let mut ids: Vec<Object> = Vec::with_capacity(16384);
        let add = |s: &mut Scene, r: &mut Rng| {
            let b = s
                .add("n")
                .at(r.range(-9., 9.), r.range(-9., 9.), r.range(-9., 9.));
            let id = if r.below(12) == 0 {
                b.id()
            } else {
                b.with(Mesh::new(
                    geo[r.below(3)].clone(),
                    Vec3::new(r.unit(), r.unit(), r.unit()),
                ))
                .id()
            };
            id
        };
        for _ in 0..start {
            let id = add(&mut s, &mut r);
            ids.push(id);
        }
        let mut tables: [InstanceTable; 3] = Default::default();
        for frame in 0..80usize {
            let burst = match r.below(12) {
                0 => 700,
                1 => 90,
                2 => 0,
                _ => 6,
            };
            for _ in 0..r.below(burst + 1) {
                match r.below(9) {
                    0..=2 => {
                        let id = add(&mut s, &mut r);
                        ids.push(id);
                    }
                    3..=4 if !ids.is_empty() => {
                        let i = r.below(ids.len());
                        let id = ids.swap_remove(i);
                        if s.contains(id) {
                            s.remove(id)?;
                        }
                    }
                    5 if !ids.is_empty() => {
                        let id = ids[r.below(ids.len())];
                        if s.contains(id) {
                            s.take::<Mesh>(id);
                        }
                    }
                    6 if !ids.is_empty() => {
                        let id = ids[r.below(ids.len())];
                        if s.contains(id) {
                            s.insert(id, Mesh::new(geo[r.below(3)].clone(), 0x336699))?;
                        }
                    }
                    7 if !ids.is_empty() => {
                        let id = ids[r.below(ids.len())];
                        if let Ok(t) = s.transform_mut(id) {
                            t.position.x += 0.37;
                        }
                    }
                    8 if !ids.is_empty() => {
                        let id = ids[r.below(ids.len())];
                        if let Some(m) = s.get_mut::<Mesh>(id) {
                            m.layers ^= 2;
                            m.material.roughness = r.unit();
                        }
                    }
                    _ => {}
                }
            }
            if r.below(60) == 0 {
                for (_, m) in s.iter_mut::<Mesh>() {
                    m.double_sided ^= true;
                }
            }
            if r.below(50) == 0 {
                ids.clear();
                let all: Vec<Object> = s.objects().collect();
                for id in all {
                    s.remove(id)?;
                }
            }
            s.update_world();
            if let Some(c) = s.components.get::<Mesh>() {
                let mut last = -1i64;
                kept = kept.max(c.displaced.len());
                unsorted += u64::from(!c.displaced.is_empty());
                for (row, id) in c.ids.iter().enumerate() {
                    if c.sparse[id.index()] as usize != row {
                        bad += 1;
                        println!("seed {seed} frame {frame}: lookup of row {row}");
                    }
                    if c.displaced.binary_search(&(row as u32)).is_err() {
                        if i64::from(id.slot) <= last {
                            bad += 1;
                            println!("seed {seed} frame {frame}: row {row} out of order");
                        }
                        last = i64::from(id.slot);
                    }
                }
                if c.sparse.iter().filter(|&&r| r != u32::MAX).count() != c.ids.len()
                    || c.displaced.len() > c.displaced_limit()
                {
                    bad += 1;
                    println!("seed {seed} frame {frame}: counts");
                }
            }
            let mut fresh = InstanceTable::default();
            fresh.sync(&s);
            for (k, t) in tables.iter_mut().enumerate() {
                if frame % (k + 1) != 0 {
                    continue;
                }
                let before = t.rebuilds;
                t.sync(&s);
                inc += u64::from(t.rebuilds == before);
                checks += 1;
                let count = |t: &InstanceTable| {
                    let mut v: Vec<_> = t
                        .kinds
                        .kinds
                        .iter()
                        .filter(|k| k.rows > 0)
                        .map(|k| (k.key.geometry, k.layers, k.rows))
                        .collect();
                    v.sort_unstable();
                    v
                };
                if t.len() != fresh.len()
                    || !t.is_current(&s)
                    || (0..t.len()).any(|i| bits(t, i) != bits(&fresh, i))
                    || count(t) != count(&fresh)
                {
                    bad += 1;
                    if bad < 9 {
                        println!(
                            "seed {seed} frame {frame} table {k}: {} rows vs {}",
                            t.len(),
                            fresh.len()
                        );
                    }
                }
            }
        }
    }
    println!(
        "{checks} tables ({inc} incremental), {unsorted} frames with displaced rows (at most {kept}): {bad} faults"
    );
    if bad > 0 {
        return Err("differs".into());
    }
    Ok(())
}
