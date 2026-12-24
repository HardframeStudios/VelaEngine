//! What a mip keeps of the level it replaces: the light of visible texels, the
//! direction of normals and the share of texels that pass an alpha test.
#![cfg(feature = "mips")]
use vela_texture::{
    AlphaMode, TextureError,
    lanes::{self, scalar},
    mips::{self, MapKind, generate_mips},
};

pub type Px = [u8; 4];

pub struct Rng(pub u64);
impl Rng {
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / 16_777_215.
    }
    pub fn byte(&mut self) -> u8 {
        (self.unit() * 255.) as u8
    }
    pub fn texels(&mut self, n: usize) -> Vec<Px> {
        (0..n)
            .map(|_| std::array::from_fn(|_| self.byte()))
            .collect()
    }
}

pub const SIZES: [(usize, usize); 7] = [
    (64, 64),
    (37, 23),
    (128, 20),
    (1, 31),
    (62, 1),
    (3, 3),
    (96, 33),
];

pub fn color(alpha: AlphaMode) -> MapKind {
    MapKind::Color { srgb: true, alpha }
}

pub fn chain(w: usize, h: usize, px: &[Px], kind: MapKind) -> Result<Vec<Vec<Px>>, TextureError> {
    Ok(generate_mips(w as u32, h as u32, px.as_flattened(), kind)?
        .into_iter()
        .map(|level| level.as_chunks::<4>().0.to_vec())
        .collect())
}

/// Source texels under every texel of level 1, by the area they share with it.
pub fn footprints(w: usize, h: usize) -> impl Iterator<Item = Vec<(usize, f64)>> {
    let taps = |size: usize, i: usize| {
        let span = size as f64 / (size / 2).max(1) as f64;
        let (from, to) = (i as f64 * span, (i + 1) as f64 * span);
        (0..size)
            .map(move |k| (k, (to.min(k as f64 + 1.) - from.max(k as f64)) / span))
            .filter(|&(_, share)| share > 1e-9)
    };
    let (dw, dh) = ((w / 2).max(1), (h / 2).max(1));
    (0..dw * dh).map(move |i| {
        taps(h, i / dw)
            .flat_map(|(y, v)| taps(w, i % dw).map(move |(x, u)| (y * w + x, u * v)))
            .collect()
    })
}

pub fn linear(v: u8) -> f64 {
    let x = f64::from(v) / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

pub fn srgb(x: f64) -> f64 {
    255. * if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}

/// The displayed light of a blended texel is c * a, so its mip needs
/// sum(c a) / sum(a). Hidden texels only count where nothing is visible.
#[test]
fn hidden_texels_do_not_tint_visible_ones() -> Result<(), TextureError> {
    let mut rng = Rng(0x51DE);
    for (w, h) in SIZES {
        let px: Vec<Px> = (0..w * h)
            .map(|i| match rng.unit() {
                // A fully hidden region on the left, noise elsewhere.
                _ if i % w < w / 3 => [rng.byte(), rng.byte(), rng.byte(), 0],
                u if u < 0.4 => [rng.byte(), 255, 0, 0],
                u if u < 0.7 => [rng.byte(), 20, rng.byte(), 255],
                _ => [rng.byte(), 60, rng.byte(), rng.byte()],
            })
            .collect();
        for alpha in [AlphaMode::Blend, AlphaMode::Mask(0.37)] {
            let mips = chain(w, h, &px, color(alpha))?;
            for (got, taps) in mips[1].iter().zip(footprints(w, h)) {
                let a = |i: usize| f64::from(px[i][3]) / 255.;
                let visible: f64 = taps.iter().map(|&(i, w)| w * a(i)).sum();
                for c in 0..3 {
                    let sum: f64 = taps
                        .iter()
                        .map(|&(i, w)| w * linear(px[i][c]) * if visible > 0. { a(i) } else { 1. })
                        .sum();
                    let want = srgb(sum / if visible > 0. { visible } else { 1. });
                    assert!(
                        (f64::from(got[c]) - want).abs() < 1.6,
                        "{w}x{h} {alpha:?}: {got:?}, channel {c} should be {want:.1}"
                    );
                }
                if alpha == AlphaMode::Blend {
                    assert!((f64::from(got[3]) - 255. * visible).abs() <= 0.51);
                }
            }
        }
    }
    Ok(())
}

/// An opaque material never reads alpha, so unrelated data there must not show.
#[test]
fn alpha_of_opaque_colour_and_of_height_is_only_data() -> Result<(), TextureError> {
    let mut rng = Rng(77);
    for (w, h) in SIZES {
        let junk = rng.texels(w * h);
        let clean: Vec<Px> = junk.iter().map(|&[r, g, b, _]| [r, g, b, 255]).collect();
        for kind in [color(AlphaMode::Opaque), MapKind::Orm { energy: false }] {
            let (a, b) = (chain(w, h, &junk, kind)?, chain(w, h, &clean, kind)?);
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert_eq!(a[..3], b[..3], "{w}x{h} {kind:?}");
            }
        }
        // Without a hole in it, the alpha mode of a map does not matter.
        assert_eq!(
            chain(w, h, &clean, color(AlphaMode::Opaque))?,
            chain(w, h, &clean, color(AlphaMode::Mask(0.5)))?
        );
    }
    Ok(())
}

pub fn unit([x, y, z]: [f64; 3]) -> [f64; 3] {
    let l = (x * x + y * y + z * z).sqrt();
    [x / l, y / l, z / l]
}

pub fn direction(p: Px, stored_z: bool) -> [f64; 3] {
    let [x, y, z] = [p[0], p[1], p[2]].map(|v| f64::from(v) / 127.5 - 1.);
    if stored_z {
        unit([x, y, z])
    } else {
        [x, y, (1. - x * x - y * y).max(0.).sqrt()]
    }
}

/// Every level points where the source normals under it point on average.
#[test]
fn normal_mips_keep_the_mean_direction() -> Result<(), TextureError> {
    let mut rng = Rng(3);
    let (w, h) = (128usize, 32usize);
    let source: Vec<Px> = (0..w * h)
        .map(|i| {
            // One half leans, bevels alternate with flat texels in the other.
            let lean = if i % w < w / 2 {
                0.9
            } else {
                f32::from(i % 2 == 0) * 2.1
            };
            let v = [
                lean + 1.4 * (rng.unit() - 0.5),
                1.4 * (rng.unit() - 0.5),
                1.,
            ];
            let n = mips::normalize(v).map(|v| ((v * 0.5 + 0.5) * 255. + 0.5) as u8);
            [n[0], n[1], n[2], 255]
        })
        .collect();
    // B of a two-channel input: missing, saturated and noise.
    let mut two_channel = [source.clone(), source.clone(), source.clone()];
    two_channel[0].iter_mut().for_each(|p| p[2] = 0);
    two_channel[1].iter_mut().for_each(|p| p[2] = 255);
    two_channel[2].iter_mut().for_each(|p| p[2] = rng.byte());
    let full = chain(w, h, &source, MapKind::Normal { stored_z: true })?;
    let two = chain(w, h, &source, MapKind::Normal { stored_z: false })?;
    for px in &two_channel {
        let mips = chain(w, h, px, MapKind::Normal { stored_z: false })?;
        assert_eq!(mips[1..], two[1..], "B of a two-channel normal was read");
    }
    for (mips, stored_z) in [(&full, true), (&two, false)] {
        for (level, texels) in mips.iter().enumerate().skip(1) {
            let (lw, lh) = ((w >> level).max(1), (h >> level).max(1));
            for (i, &got) in texels.iter().enumerate() {
                let (bw, bh) = (w / lw, h / lh);
                let mut sum = [0.; 3];
                for y in 0..bh {
                    for x in 0..bw {
                        let at = (i / lw * bh + y) * w + i % lw * bw + x;
                        for (s, v) in sum.iter_mut().zip(direction(source[at], stored_z)) {
                            *s += v;
                        }
                    }
                }
                let (want, got) = (unit(sum), direction(got, stored_z));
                let dot: f64 = want.iter().zip(got).map(|(a, b)| a * b).sum();
                let off = dot.min(1.).acos().to_degrees();
                assert!(off < 0.8, "level {level}, texel {i}: {off:.2} degrees off");
            }
        }
    }
    Ok(())
}

/// Sparse foliage does not thin out, dense foliage does not close into a card.
#[test]
fn cutout_mips_keep_their_coverage() -> Result<(), TextureError> {
    let size = 256usize;
    for (cutoff, share) in [
        (0.5, 0.03),
        (0.5, 0.11),
        (0.5, 0.3),
        (0.5, 0.6),
        (0.5, 0.93),
        (0.2, 0.3),
        (0.1, 0.2),
        (0.85, 0.4),
    ] {
        let mut rng = Rng(21);
        let px: Vec<Px> = (0..size * size)
            .map(|_| [90, 140, 40, if rng.unit() < share { 255 } else { 0 }])
            .collect();
        let source = mips::coverage(px.as_flattened(), cutoff);
        let mips = chain(size, size, &px, color(AlphaMode::Mask(cutoff)))?;
        for (level, texels) in mips.iter().enumerate().take(6) {
            let mut kept: Vec<u8> = texels
                .iter()
                .map(|p| p[3])
                .filter(|&a| f32::from(a) >= cutoff * 255.)
                .collect();
            kept.sort_unstable();
            let target = (source * texels.len() as f64).round() as usize;
            let at = format!(
                "cutoff {cutoff}, coverage {source:.3}: level {level} keeps {} of {}, not {target}",
                kept.len(),
                texels.len()
            );
            assert!(kept.len() >= target, "{at}");
            // Texels of equal alpha pass together. Without that last group the
            // level would keep too few, so none of the rest is surplus.
            let surplus = kept.iter().filter(|&&a| a > kept[0]).count();
            assert!(target == 0 || surplus < target, "{at}");
        }
    }
    Ok(())
}

/// Solid texels must stay clear of the cutoff: a scale that only just passes
/// them leaves holes after block compression.
#[test]
fn solid_cutout_texels_keep_a_margin() -> Result<(), TextureError> {
    let size = 64usize;
    let px: Vec<Px> = (0..size * size)
        .map(|i| {
            [
                200,
                90,
                30,
                if (i % size / 16).is_multiple_of(2) {
                    255
                } else {
                    0
                },
            ]
        })
        .collect();
    let mips = chain(size, size, &px, color(AlphaMode::Mask(0.5)))?;
    for texels in &mips[1..4] {
        assert!(texels.iter().all(|p| p[3] == 0 || p[3] == 255));
    }
    let half_kept = [1., 1., 0.9, 0.7, 0.4, 0.].into_iter();
    let scale = mips::coverage_scale(half_kept, 0.5, 0.5);
    // Three of six pass; the test level sits just above the best rejected alpha.
    assert!(0.7 * scale < 0.5 && 0.9 * scale > 0.6, "scale {scale}");
    Ok(())
}

/// The SIMD kernels are the scalar rules, bit for bit, at every width.
#[test]
fn simd_kernels_match_the_scalar_rules() {
    let mut rng = Rng(0xACE5);
    let luts = mips::srgb_luts();
    let kinds = [
        color(AlphaMode::Opaque),
        color(AlphaMode::Blend),
        MapKind::Color {
            srgb: false,
            alpha: AlphaMode::Mask(0.4),
        },
        MapKind::Normal { stored_z: true },
        MapKind::Normal { stored_z: false },
        MapKind::Orm { energy: true },
    ];
    let bits =
        |v: &[[f32; 4]]| -> Vec<u32> { v.as_flattened().iter().map(|x| x.to_bits()).collect() };
    for n in 1..=67 {
        let mut px = rng.texels(n);
        px[n / 2] = [0; 4];
        for kind in kinds {
            let mut fast = vec![[0.; 4]; n];
            let mut slow = fast.clone();
            mips::decode_row(kind, px.as_flattened(), &mut fast);
            mips::decode_row_scalar(kind, &px, &mut slow, luts);
            assert_eq!(bits(&fast), bits(&slow), "decode {kind:?} at width {n}");
            // Out of range on both sides, and a vector without a direction.
            fast.iter_mut().flatten().for_each(|v| *v = *v * 1.3 - 0.1);
            fast[n / 3] = [0.; 4];
            let (mut a, mut b) = (vec![[0; 4]; n], vec![[0; 4]; n]);
            mips::encode_row(kind, &fast, 1.7, a.as_flattened_mut());
            mips::encode_row_scalar(kind, &fast, 1.7, &mut b, luts);
            assert_eq!(a, b, "encode {kind:?} at width {n}");
        }
        let (r0, r1) = (rng.texels(2 * n), rng.texels(2 * n));
        let two = [r0.clone(), r1.clone()].concat();
        let fast = mips::downsample_rgba8_linear(two.as_flattened(), 2 * n, 2, n, 1);
        let mut slow = vec![0; n * 4];
        mips::halve_bytes_scalar(r0.as_flattened(), r1.as_flattened(), &mut slow, 0);
        assert_eq!(fast, slow, "linear bytes at width {n}");
    }
}

/// Each lane operation against the array form of the same name.
#[test]
fn lane_operations_match_the_array_form() {
    use lanes::Lanes as V;
    use scalar::Lanes as S;
    let mut rng = Rng(9);
    let out = |v: V| {
        let mut x = [0.; 4];
        v.store(&mut x);
        x.map(f32::to_bits)
    };
    let bits = |v: S| v.0.map(f32::to_bits);
    for _ in 0..500 {
        let m: [[f32; 4]; 4] =
            std::array::from_fn(|_| std::array::from_fn(|_| rng.unit() * 9. - 3.));
        let (v, s) = (m.each_ref().map(V::load), m.each_ref().map(S::load));
        let ([a, b, ..], [x, y, ..]) = (v, s);
        assert_eq!(out(a.plus(b)), bits(x.plus(y)));
        assert_eq!(out(a.minus(b)), bits(x.minus(y)));
        assert_eq!(out(a.times(b)), bits(x.times(y)));
        assert_eq!(out(a.over(b)), bits(x.over(y)));
        assert_eq!(out(a.min(b)), bits(x.min(y)));
        assert_eq!(out(a.max(b)), bits(x.max(y)));
        assert_eq!(out(a.times(a).sqrt()), bits(x.times(x).sqrt()));
        assert_eq!(a.times(a).index(), x.times(x).index());
        assert_eq!(V::transpose(v).map(out), S::transpose(s).map(bits));
        for inv in [[0., f32::INFINITY, 1e-30, -2.], [3., f32::MAX, 0., 1.]] {
            assert_eq!(
                out(a.where_finite(V::load(&inv), b)),
                bits(x.where_finite(S::load(&inv), y))
            );
        }
        let px: [Px; 4] = std::array::from_fn(|_| std::array::from_fn(|_| rng.byte()));
        assert_eq!(out(V::bytes::<0>(&px)), bits(S::bytes::<0>(&px)));
        assert_eq!(out(V::bytes::<1>(&px)), bits(S::bytes::<1>(&px)));
        assert_eq!(out(V::bytes::<2>(&px)), bits(S::bytes::<2>(&px)));
        assert_eq!(out(V::bytes::<3>(&px)), bits(S::bytes::<3>(&px)));
    }
}
