//! CPU conversion from float attribute planes. Time only the pack into reused storage.
use std::{hint::black_box, time::Instant};
use vela::cloud::f32_to_f16;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[path = "packing_neon.rs"]
pub mod neon;

pub const COUNT: usize = 256 * 1024;
pub const MIN: [f32; 3] = [-12., -5., -3.];
pub const EXTENT: [f32; 3] = [24., 10., 6.];

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Interleaved {
    pub position: [u16; 4],
    pub normal: [i8; 4],
    pub uv: [u16; 2],
}

pub fn median_ms(mut pack: impl FnMut()) -> f64 {
    let mut times = [0.; 51];
    pack();
    for sample in &mut times {
        let start = Instant::now();
        pack();
        *sample = start.elapsed().as_secs_f64() * 1e3;
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

pub fn benchmark() -> anyhow::Result<vela::devtools::Value> {
    let mut positions = Vec::with_capacity(COUNT);
    let mut normals = Vec::with_capacity(COUNT);
    let mut uvs = Vec::with_capacity(COUNT);
    for i in 0..COUNT {
        let u = (i % 512) as f32 / 511.;
        let v = (i / 512) as f32 / 511.;
        let (x, z) = (u * std::f32::consts::TAU).sin_cos();
        let (y, r) = ((v - 0.5) * std::f32::consts::PI).sin_cos();
        positions.push([12. * r * x, 5. * y, 3. * r * z]);
        normals.push([r * x, y, r * z]);
        uvs.push([u * 8. - 4., v]);
    }
    let mut vertices = vec![Interleaved::default(); COUNT];
    let mut p = vec![[0; 4]; COUNT];
    let mut n = vec![[0; 4]; COUNT];
    let mut t = vec![[0; 2]; COUNT];
    let scale = EXTENT.map(|e| 65535. / e);
    let position = |v: [f32; 3]| {
        let [x, y, z]: [_; 3] =
            std::array::from_fn(|i| ((v[i] - MIN[i]) * scale[i]).round() as u16);
        [x, y, z, 0]
    };
    let normal = |v: [f32; 3]| {
        let [x, y, z] = v.map(|c| (c.clamp(-1., 1.) * 127.).round() as i8);
        [x, y, z, 0]
    };
    let interleaved = median_ms(|| {
        for (((dst, &xyz), &dir), &uv) in
            vertices.iter_mut().zip(&positions).zip(&normals).zip(&uvs)
        {
            *dst = Interleaved {
                position: position(xyz),
                normal: normal(dir),
                uv: uv.map(f32_to_f16),
            };
        }
        black_box(&vertices);
    });
    let streams = median_ms(|| {
        for (dst, &v) in p.iter_mut().zip(&positions) {
            *dst = position(v);
        }
        for (dst, &v) in n.iter_mut().zip(&normals) {
            *dst = normal(v);
        }
        for (dst, &v) in t.iter_mut().zip(&uvs) {
            *dst = v.map(f32_to_f16);
        }
        black_box((&p, &n, &t));
    });
    for (i, v) in vertices.iter().enumerate() {
        anyhow::ensure!(
            (p[i], n[i], t[i]) == (v.position, v.normal, v.uv),
            "vertex {i} differs"
        );
    }
    println!(
        "   {COUNT} vertices CPU p50: interleaved {interleaved:.4} ms, streams {streams:.4} ms"
    );
    let result = vela::devtools::json!({"count": COUNT, "interleaved_ms": interleaved, "streams_ms": streams});
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    let result = {
        // SAFETY: the target_feature gate above guarantees NEON support.
        let [a, b] = unsafe { neon::compare(&positions, &normals, &uvs, &vertices)? };
        println!("   {COUNT} vertices NEON p50: interleaved {a:.4} ms, streams {b:.4} ms");
        let mut data = result;
        data["neon_interleaved_ms"] = vela::devtools::json!(a);
        data["neon_streams_ms"] = vela::devtools::json!(b);
        data
    };
    Ok(result)
}
