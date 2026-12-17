//! Temporal resolve against an analytic, supersampled reference.
use crate::rig::*;
use anyhow::Result;
use vela::{post::*, prelude::*};

const SIZE: [u32; 2] = [192, 192];

fn taa() -> PostSettings {
    let mut s = PostSettings::linear();
    s.temporal.feedback = 0.9;
    s
}

pub struct Case {
    pub render: [u32; 2],
    pub phases: u32,
    pub frames: u32,
    pub step: Vec3,
    pub copy: bool,
    pub near: f32,
    pub far: f32,
    pub exposure: f32,
}
impl Default for Case {
    fn default() -> Self {
        Self {
            render: SIZE,
            phases: 0,
            frames: 96,
            step: Vec3::ZERO,
            copy: true,
            near: 0.1,
            far: 1000.,
            exposure: 1.,
        }
    }
}

pub struct Outcome {
    pub last: Vec<Vec3>,
    pub mean: Vec<Vec3>,
    /// Per-pixel standard deviation of luma over the last 32 frames.
    pub flicker: Vec<f32>,
    pub reference: Vec<Vec3>,
}

/// phases == 0 uses the engine's own jitter sequence.
pub fn run(
    rig: &Rig,
    world: &impl Field,
    case: &Case,
    edits: Option<&[(&str, &str)]>,
) -> Result<Outcome> {
    let projection = projection(case.near, case.far)?;
    let mut view = View::new(rig, case.render, SIZE, taa());
    if case.copy {
        view.post.pipelines.composite = rig.copy_composite(&view.post)?;
    }
    if let Some(edits) = edits {
        view.post.pipelines.temporal = rig.resolve_variant(&view.post, edits)?;
    }
    let mut camera = Camera2 {
        projection,
        eye: Vec3::ZERO,
    };
    let n = (SIZE[0] * SIZE[1]) as usize;
    let mut last = Vec::new();
    let mut mean = vec![Vec3::ZERO; n];
    let mut square = vec![0f32; n];
    let window = 32.min(case.frames / 2);
    for i in 0..case.frames {
        camera.eye = case.step * i as f32;
        let jitter = if case.phases == 0 {
            view.post.jitter_uv(case.render)
        } else {
            let k = i % case.phases + 1;
            (Vec2::new(halton(k, 2), halton(k, 3)) - 0.5)
                / Vec2::new(case.render[0] as f32, case.render[1] as f32)
        };
        let (color, depth) = camera.raster(world, case.render, jitter);
        view.upload(&color, &depth);
        view.encode(PostFrame {
            projection,
            view: camera.view(),
            jitter_uv: jitter,
            exposure: case.exposure,
            ..Default::default()
        });
        if i + window >= case.frames {
            last = rgb(&view.read()?);
            for ((m, s), c) in mean.iter_mut().zip(&mut square).zip(&last) {
                *m += *c / window as f32;
                *s += c.y * c.y / window as f32;
            }
        }
    }
    let mut flicker = Vec::with_capacity(n);
    flicker.extend(
        mean.iter()
            .zip(&square)
            .map(|(m, s)| (s - m.y * m.y).max(0.).sqrt()),
    );
    Ok(Outcome {
        last,
        mean,
        flicker,
        reference: camera.reference(world, SIZE, 16),
    })
}

fn average(v: &[f32], mask: impl Fn(usize) -> bool) -> f32 {
    let (s, n) = v
        .iter()
        .enumerate()
        .filter(|(i, _)| mask(*i))
        .fold((0., 0), |(s, n), (_, v)| (s + v, n + 1));
    s / n.max(1) as f32
}

/// A slanted card at 4 m. Behind it: another opaque surface at `back` metres, or sky.
fn card(back: f32) -> impl Field {
    move |eye: Vec3, ray: Vec3| {
        let p = eye + ray * 4.;
        let q = Vec2::from_angle(0.21).rotate(Vec2::new(p.x, p.y));
        if q.abs().max_element() < 1.37 {
            (Vec3::splat(0.9), 4.)
        } else {
            (Vec3::splat(0.05), back)
        }
    }
}

/// Partially covered display pixels of the reference.
fn edges(o: &Outcome) -> impl Fn(usize) -> bool + use<> {
    let mut hit = Vec::with_capacity(o.reference.len());
    hit.extend(o.reference.iter().map(|c| c.x > 0.06 && c.x < 0.89));
    move |i| hit[i]
}

// Accept history when any texel of the 3x3 history neighbourhood holds the expected surface.
pub const ANY_OF_NINE: (&str, &str) = (
    "    bool consistent = depth_match(nearest.a,prev.z,f.prior.zw);",
    "    bool consistent = depth_match(nearest.a,prev.z,f.prior.zw);
    bool near_edge = false;
    for (int k=0; k<9 && !consistent; ++k) {
        ivec2 q = clamp(old_pixel+ivec2(k%3-1,k/3-1),ivec2(0),ivec2(f.size.xy)-1);
        consistent = depth_match(texelFetch(aux_tex,q,0).a,prev.z,f.prior.zw);
        near_edge = consistent;
    }",
);
pub const KEEP_FILTERED: (&str, &str) = (
    "    } else if (!depth_match(hist.a,prev.z,f.prior.zw)) {",
    "    } else if (!near_edge && motion >= 0.5 && !depth_match(hist.a,prev.z,f.prior.zw)) {",
);

// Standard dilation: reproject with the closest surface of the current 3x3 neighbourhood.
pub const DILATE: (&str, &str) = (
    "    ivec2 pixel = r.pixel;
    vec3 center = texelFetch(source_tex,pixel,0).rgb;",
    "    ivec2 pixel = r.pixel;
    vec3 center = texelFetch(source_tex,pixel,0).rgb;
    ivec2 best = pixel;
    float closest = z;
    for (int k=0; k<9; ++k) {
        ivec2 q = clamp(pixel+ivec2(k%3-1,k/3-1),ivec2(0),ivec2(r.size)-1);
        float d = texelFetch(depth_tex,q,0).r;
        if (d > closest*1.06) { closest = d; best = q; }
    }
    if (any(notEqual(best,pixel))) {
        Raster s = r;
        s.pixel = best;
        s.uv = (vec2(best)+0.5)/r.size;
        prev = reproject(uv,closest,s);
    }",
);
pub const FIX: &[(&str, &str)] = &[DILATE, ANY_OF_NINE, KEEP_FILTERED];

/// Wall time of 8 resolves at 2560x1440, engine and fixed shader interleaved.
pub fn resolve_cost(rig: &Rig) -> Result<()> {
    let size = [2560u32, 1440];
    let n = (size[0] * size[1]) as usize;
    let color = vec![Vec3::splat(0.5); n];
    let mut depth = vec![0.025f32; n];
    for (i, d) in depth.iter_mut().enumerate() {
        *d = if (i % 2560 / 40 + i / 2560 / 40) % 2 == 0 {
            0.025
        } else {
            0.01
        };
    }
    let mut views = [
        View::new(rig, size, size, taa()),
        View::new(rig, size, size, taa()),
    ];
    views[1].post.pipelines.temporal = rig.resolve_variant(&views[1].post, FIX)?;
    let projection = projection(0.1, 1000.)?;
    let mut ms = [Vec::with_capacity(128), Vec::with_capacity(128)];
    for v in &views {
        v.upload(&color, &depth);
    }
    for i in 0..120 {
        for (v, ms) in views.iter_mut().zip(&mut ms) {
            rig.device
                .poll(vela::gpu::wgpu::PollType::wait_indefinitely())?;
            let t = std::time::Instant::now();
            for _ in 0..8 {
                let jitter_uv = v.post.jitter_uv(size);
                v.encode(PostFrame {
                    projection,
                    jitter_uv,
                    ..Default::default()
                });
            }
            rig.device
                .poll(vela::gpu::wgpu::PollType::wait_indefinitely())?;
            if i >= 20 {
                ms.push(t.elapsed().as_secs_f64() * 1e3 / 8.);
            }
        }
    }
    for (label, v) in ["engine", "fixed"].into_iter().zip(&mut ms) {
        v.sort_by(f64::total_cmp);
        println!(
            "{label}: TAA + composite median {:.3} ms (p10 {:.3}, p90 {:.3}), n={}",
            v[50],
            v[10],
            v[90],
            v.len()
        );
    }
    Ok(())
}

/// AUDIT_PPM=<path>: nearest-neighbour crops of engine | fixed | reference.
fn crops(path: &str, images: [&[Vec3]; 3]) -> Result<()> {
    let (crop, zoom, gap) = (56usize, 8usize, 8usize);
    let width = 3 * crop * zoom + 2 * gap;
    let mut out = format!("P6\n{width} {}\n255\n", crop * zoom).into_bytes();
    for y in 0..crop * zoom {
        for x in 0..width {
            let (panel, local) = (x / (crop * zoom + gap), x % (crop * zoom + gap));
            let value = if local >= crop * zoom {
                1.
            } else {
                let i = (y / zoom + 20) * SIZE[0] as usize + local / zoom + 20;
                images[panel][i].y.clamp(0., 1.).powf(1. / 2.2)
            };
            out.extend([(value * 255.) as u8; 3]);
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

pub fn silhouette(rig: &Rig) -> Result<()> {
    if let Ok(path) = std::env::var("AUDIT_PPM") {
        let engine = run(rig, &card(6.), &Case::default(), None)?;
        let fixed = run(rig, &card(6.), &Case::default(), Some(FIX))?;
        crops(&path, [&engine.last, &fixed.last, &engine.reference])?;
    }
    println!(
        "background | variant | edge PSNR last | edge PSNR 32-frame mean | edge flicker sd | px"
    );
    for (label, back) in [
        ("sky", f32::INFINITY),
        ("4.1 m", 4.1),
        ("6 m", 6.),
        ("20 m", 20.),
    ] {
        for (variant, edits) in [
            ("engine", None),
            ("3x3 depth", Some(&[ANY_OF_NINE, KEEP_FILTERED][..])),
            ("dilated", Some(FIX)),
        ] {
            let o = run(rig, &card(back), &Case::default(), edits)?;
            let mask = edges(&o);
            println!(
                "{label:>6} | {variant:>9} | {:6.2} | {:6.2} | {:.4} | {}",
                psnr(&o.last, &o.reference, &mask),
                psnr(&o.mean, &o.reference, &mask),
                average(&o.flicker, &mask),
                (0..o.reference.len()).filter(|&i| mask(i)).count(),
            );
        }
    }
    Ok(())
}

/// Siemens-like star and stripes on one plane: pure reconstruction, no depth edges.
fn star(eye: Vec3, ray: Vec3) -> (Vec3, f32) {
    let p = eye + ray * 4.;
    let a = p.y.atan2(p.x);
    let v = 0.5 + 0.5 * (a * 36.).sin().signum();
    (Vec3::splat(0.05 + 0.85 * v), 4.)
}

// Karis 2014 / UE TAAU: weight the incoming sample by its distance to the display pixel.
const SAMPLE_WEIGHT: (&str, &str) = (
    "    if (!consistent) { feedback *= 0.8*(1.0-motion); }",
    "    if (!consistent) { feedback *= 0.8*(1.0-motion); }
    if (r.scaled) {
        vec2 d = (uv-r.uv+f.temporal.xy)*f.size.xy;
        float conf = exp(-2.29*dot(d,d));
        feedback = 1.0-(1.0-feedback)*conf;
        current = center;
    }",
);

/// Does the wider acceptance reintroduce ghosts? Parallax uncovers a striped background.
pub fn disocclusion(rig: &Rig) -> Result<()> {
    println!(
        "parallax px/frame | variant | PSNR all | PSNR uncovered in the last 4 frames | edge PSNR"
    );
    let metre = projection(0.1, 1000.)?.x_axis.x / 4. * SIZE[0] as f32 * 0.5;
    let world = |eye: Vec3, ray: Vec3| {
        let p = eye + ray * 4.;
        if p.x.abs() < 1.2 && p.y.abs() < 1.2 {
            return (Vec3::splat(0.9), 4.);
        }
        let p = eye + ray * 20.;
        (
            Vec3::splat(if (p.x * 0.8).sin() > 0. { 0.5 } else { 0.05 }),
            20.,
        )
    };
    for speed in [0.3f32, 1.3, 4.3] {
        for (variant, edits) in [
            ("engine", None),
            ("3x3 depth", Some(&[ANY_OF_NINE, KEEP_FILTERED][..])),
            ("dilated", Some(FIX)),
        ] {
            // Foreground and background differ by 80 % of the foreground speed.
            let step = Vec3::X * speed / (0.8 * metre);
            let case = Case {
                step,
                frames: 64,
                ..Default::default()
            };
            let o = run(rig, &world, &case, edits)?;
            let camera = |i: f32| Camera2 {
                projection: projection(0.1, 1000.).unwrap_or_default(),
                eye: step * i,
            };
            let solid = |c: Camera2, i: usize| {
                let uv = Vec2::new(i as f32 % 192., (i / 192) as f32) / 192. + 0.5 / 192.;
                c.sample(&world, uv).0.x > 0.8
            };
            let mut trail = Vec::with_capacity(o.last.len());
            trail
                .extend((0..o.last.len()).map(|i| !solid(camera(63.), i) && solid(camera(59.), i)));
            let edge = |i: usize| {
                let c = o.reference[i].x;
                c > 0.51 && c < 0.89
            };
            println!(
                "{speed:.1} | {variant:>9} | {:6.2} | {:6.2} | {:6.2}",
                psnr(&o.last, &o.reference, |_| true),
                psnr(&o.last, &o.reference, |i| trail[i]),
                psnr(&o.last, &o.reference, edge),
            );
        }
    }
    Ok(())
}

pub fn upscale(rig: &Rig) -> Result<()> {
    println!("scale | phases | variant | PSNR last | PSNR mean | flicker sd");
    let ring = |i: usize| {
        let (x, y) = (i % SIZE[0] as usize, i / SIZE[0] as usize);
        let r = Vec2::new(x as f32 - 95.5, y as f32 - 95.5).length();
        (20.0..90.).contains(&r)
    };
    for scale in [1., 0.75, 0.6667, 0.5] {
        let render = scaled_extent(SIZE, scale);
        let wanted = (8. / (scale * scale)).round() as u32;
        for (phases, variant, edits) in [
            (0, "engine", None),
            (wanted, "engine", None),
            (0, "sample weight", Some(&[SAMPLE_WEIGHT][..])),
            (wanted, "sample weight", Some(&[SAMPLE_WEIGHT][..])),
        ] {
            let case = Case {
                render,
                phases,
                frames: 192,
                ..Default::default()
            };
            let o = run(rig, &star, &case, edits)?;
            println!(
                "{scale:.3} | {:>2} | {variant:>13} | {:6.2} | {:6.2} | {:.4}",
                if phases == 0 { 8 } else { phases },
                psnr(&o.last, &o.reference, ring),
                psnr(&o.mean, &o.reference, ring),
                average(&o.flicker, ring),
            );
        }
    }
    Ok(())
}

const CATMULL: &[(&str, &str)] = &[
    (
        "vec4 temporal_resolve(vec2 uv, float z, vec4 prev, Raster r) {",
        "vec3 history_cubic(vec2 uv) {
    vec2 p = uv*f.size.xy;
    vec2 c = floor(p-0.5)+0.5;
    vec2 t = p-c;
    vec2 w0 = t*(-0.5+t*(1.0-0.5*t));
    vec2 w1 = 1.0+t*t*(-2.5+1.5*t);
    vec2 w2 = t*(0.5+t*(2.0-1.5*t));
    vec2 w3 = t*t*(-0.5+0.5*t);
    vec2 w12 = w1+w2;
    vec2 a = (c-1.0)*f.size.zw;
    vec2 b = (c+w2/w12)*f.size.zw;
    vec2 d = (c+2.0)*f.size.zw;
    vec4 s = vec4(0.0);
    s += vec4(textureLod(sampler2D(aux_tex,bilinear),vec2(b.x,a.y),0.0).rgb,1.0)*(w12.x*w0.y);
    s += vec4(textureLod(sampler2D(aux_tex,bilinear),vec2(a.x,b.y),0.0).rgb,1.0)*(w0.x*w12.y);
    s += vec4(textureLod(sampler2D(aux_tex,bilinear),b,0.0).rgb,1.0)*(w12.x*w12.y);
    s += vec4(textureLod(sampler2D(aux_tex,bilinear),vec2(d.x,b.y),0.0).rgb,1.0)*(w3.x*w12.y);
    s += vec4(textureLod(sampler2D(aux_tex,bilinear),vec2(b.x,d.y),0.0).rgb,1.0)*(w12.x*w3.y);
    return max(s.rgb/s.a,vec3(0.0));
}
vec4 temporal_resolve(vec2 uv, float z, vec4 prev, Raster r) {",
    ),
    (
        "    float motion = length((prev.xy-uv)*f.size.xy);",
        "    hist.rgb = history_cubic(prev.xy);
    float motion = length((prev.xy-uv)*f.size.xy);",
    ),
];

pub fn pan(rig: &Rig) -> Result<()> {
    println!("px/frame | variant | PSNR last | contrast kept vs reference");
    // Smooth sinusoid at 4 px period: representable on the display grid, so blur is the only loss.
    let projection = projection(0.1, 1000.)?;
    let metre = projection.x_axis.x / 4. * SIZE[0] as f32 * 0.5;
    let k = std::f32::consts::TAU / 4. * metre;
    let world = move |eye: Vec3, ray: Vec3| {
        let p = eye + ray * 4.;
        (Vec3::splat(0.45 + 0.4 * (p.x * k).sin()), 4.)
    };
    let contrast = |v: &[Vec3]| {
        let inner = |i: usize| {
            (40..152).contains(&(i % SIZE[0] as usize))
                && (40..152).contains(&(i / SIZE[0] as usize))
        };
        let (s, q, n) = v
            .iter()
            .enumerate()
            .filter(|(i, _)| inner(*i))
            .fold((0., 0., 0.), |(s, q, n), (_, c)| {
                (s + c.y, q + c.y * c.y, n + 1.)
            });
        (q / n - (s / n) * (s / n)).max(0.).sqrt()
    };
    for speed in [0f32, 0.25, 0.5, 1., 1.5] {
        for (variant, edits) in [("engine", None), ("catmull-rom", Some(CATMULL))] {
            let case = Case {
                step: Vec3::X * speed / metre,
                ..Default::default()
            };
            let o = run(rig, &world, &case, edits)?;
            println!(
                "{speed:.2} | {variant:>11} | {:6.2} | {:.3}",
                psnr(&o.last, &o.reference, |_| true),
                contrast(&o.last) / contrast(&o.reference),
            );
        }
    }
    Ok(())
}

pub fn poison(rig: &Rig) -> Result<()> {
    println!("value | frames after | non-finite px | px off by >0.01 | worst");
    let projection = projection(0.1, 1000.)?;
    for (label, bad) in [
        ("NaN", f32::NAN),
        ("+Inf", f32::INFINITY),
        ("65504", 65504.),
        ("-5", -5.),
    ] {
        let mut view = View::new(rig, SIZE, SIZE, taa());
        view.post.pipelines.composite = rig.copy_composite(&view.post)?;
        let n = (SIZE[0] * SIZE[1]) as usize;
        let depth = vec![0.025f32; n];
        let mut color = vec![Vec3::splat(0.5); n];
        for i in 0..80u32 {
            color[n / 2 + 96] = Vec3::splat(if i == 8 { bad } else { 0.5 });
            view.upload(&color, &depth);
            let jitter_uv = view.post.jitter_uv(SIZE);
            view.encode(PostFrame {
                projection,
                jitter_uv,
                ..Default::default()
            });
            if [8, 9, 12, 24, 72, 79].contains(&i) {
                let out = rgb(&view.read()?);
                let worst = out.iter().map(|c| (c.x - 0.5).abs()).fold(0f32, |a, b| {
                    if b.is_nan() { f32::INFINITY } else { a.max(b) }
                });
                println!(
                    "{label:>6} | {:>2} | {:>3} | {:>3} | {worst:.3}",
                    i - 8,
                    out.iter().filter(|c| !c.is_finite()).count(),
                    out.iter()
                        .filter(|c| (c.x - 0.5).abs() > 0.01 || !c.is_finite())
                        .count(),
                );
            }
        }
    }
    Ok(())
}

pub fn exposure_scale(rig: &Rig) -> Result<()> {
    println!(
        "radiance scale (exposure = 1/scale) | variant | edge PSNR vs reference | mean edge level / reference"
    );
    const EXPOSED: &[(&str, &str)] = &[(
        "    float old_weight = feedback*(1.0+max(0.0,luma(current)));
    float new_weight = (1.0-feedback)*(1.0+luma(clipped));",
        "    float old_weight = feedback*(1.0+f.meter.w*max(0.0,luma(current)));
    float new_weight = (1.0-feedback)*(1.0+f.meter.w*luma(clipped));",
    )];
    for (scale, edits) in [0.01, 1., 100., 10000.]
        .into_iter()
        .flat_map(|s| [(s, None), (s, Some(EXPOSED))])
    {
        let base = card(4.1);
        let world = |eye: Vec3, ray: Vec3| {
            let (c, d) = base(eye, ray);
            (c * scale, d)
        };
        let case = Case {
            exposure: 1. / scale,
            ..Default::default()
        };
        let mut o = run(rig, &world, &case, edits)?;
        for v in [&mut o.last, &mut o.reference] {
            for c in v.iter_mut() {
                *c /= scale;
            }
        }
        let mask = edges(&o);
        let level = |v: &[Vec3]| {
            v.iter()
                .enumerate()
                .filter(|(i, _)| mask(*i))
                .map(|(_, c)| c.y)
                .sum::<f32>()
        };
        println!(
            "{scale:>7} | {:>12} | {:6.2} | {:.3}",
            if edits.is_some() {
                "exposed luma"
            } else {
                "engine"
            },
            psnr(&o.last, &o.reference, &mask),
            level(&o.last) / level(&o.reference)
        );
    }
    Ok(())
}

pub fn far_depth(rig: &Rig) -> Result<()> {
    println!("near | distance m | device z | half(z) rel.err | PSNR last | flicker sd");
    for near in [0.1, 0.01] {
        for distance in [1e2f32, 1e4, 3e4, 1e5, 3e5, 1e6] {
            let world = move |_: Vec3, ray: Vec3| {
                let a = ray.y.atan2(ray.x);
                (
                    Vec3::splat(0.05 + 0.85 * (0.5 + 0.5 * (a * 36.).sin().signum())),
                    distance,
                )
            };
            let case = Case {
                near,
                far: 1e9,
                ..Default::default()
            };
            let o = run(rig, &world, &case, None)?;
            let z = near / distance;
            let half = f32::from(half_bits(z)) / 16_777_216.;
            println!(
                "{near} | {distance:>8} | {z:.2e} | {:+.3} | {:6.2} | {:.4}",
                if z < 6.1e-5 { half / z - 1. } else { 0. },
                psnr(&o.last, &o.reference, |_| true),
                average(&o.flicker, |_| true),
            );
        }
    }
    Ok(())
}

pub fn jitter_mean() {
    let mean = JITTER.iter().copied().sum::<Vec2>() / JITTER.len() as f32;
    println!("mean jitter = {mean:?} px (doc: zero mean over a cycle)");
}
