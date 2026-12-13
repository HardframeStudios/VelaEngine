//! Headless reference path. Reuses vertex, depth and color storage. No window,
//! file encoder dependency, readback or GPU adapter needed.
#[path = "software_cloud.rs"]
pub mod cloud;
use crate::view::{Instance, Light, RenderList};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::{
    fmt,
    io::{self, Write},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasError {
    /// A width or height of zero.
    Empty,
    /// The pixel count does not fit in memory.
    TooLarge,
}
impl fmt::Display for CanvasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid canvas: {self:?}")
    }
}
impl std::error::Error for CanvasError {}

/// `pixels` holds three bytes for every entry of `depth.values`.
pub struct Canvas {
    pub depth: Depth,
    pub pixels: Vec<u8>,
    pub cloud_scratch: cloud::CloudScratch,
}
impl Canvas {
    pub fn new(width: u32, height: u32) -> Result<Self, CanvasError> {
        let depth = Depth::new(width, height)?;
        let bytes = depth
            .values
            .len()
            .checked_mul(3)
            .ok_or(CanvasError::TooLarge)?;
        Ok(Self {
            depth,
            pixels: vec![0; bytes],
            cloud_scratch: cloud::CloudScratch::default(),
        })
    }
    pub fn width(&self) -> u32 {
        self.depth.width
    }
    pub fn height(&self) -> u32 {
        self.depth.height
    }
    /// Top-down packed sRGB, three bytes per pixel.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
    pub fn write_ppm(&self, mut out: impl Write) -> io::Result<()> {
        write!(out, "P6\n{} {}\n255\n", self.width(), self.height())?;
        out.write_all(&self.pixels)
    }
    /// `clear` is display-linear like a wgpu clear color.
    pub fn render(&mut self, list: &RenderList, light: Light, clear: Vec3) {
        self.render_lit(list, light, clear, None)
    }
    pub fn render_lit(
        &mut self,
        list: &RenderList,
        light: Light,
        clear: Vec3,
        shadow: Option<&ShadowMap>,
    ) {
        self.render_lit_at(list, light, clear, shadow, 0.0);
    }
    pub fn render_lit_at(
        &mut self,
        list: &RenderList,
        mut light: Light,
        clear: Vec3,
        shadow: Option<&ShadowMap>,
        time_seconds: f32,
    ) {
        let bg = srgb(clear);
        self.pixels.as_chunks_mut::<3>().0.fill(bg);
        light.direction = light.direction.normalize_or_zero();
        self.depth.draw(list, |i, instance, p, n| {
            let v = list
                .parallel()
                .unwrap_or_else(|| (list.eye() - p).normalize_or_zero());
            // Two-sided: shade the side that is actually seen.
            let n = if n.dot(v) < 0. { -n } else { n };
            let visibility = shadow.map_or(1., |s| s.visibility(p, n.dot(light.direction)));
            let rgb = shade(instance, n, v, light, visibility);
            self.pixels[i * 3..i * 3 + 3].copy_from_slice(&srgb(rgb));
        });
        if list.has_clouds() {
            cloud::render_spheres(self, list, light, shadow, time_seconds);
        }
    }
}

/// Independent light-camera view: offscreen objects can still cast shadows.
pub struct ShadowMap {
    pub clip: Mat4,
    pub depth: Depth,
    pub bias: f32,
}
impl ShadowMap {
    pub fn new(size: u32) -> Result<Self, CanvasError> {
        Ok(Self {
            clip: Mat4::IDENTITY,
            depth: Depth::new(size, size)?,
            bias: 0.0008,
        })
    }
    pub fn update(&mut self, light_view: &RenderList) {
        self.clip = light_view.view_projection();
        self.depth.draw(light_view, |_, _, _, _| {});
    }
    /// Fraction of a 3×3 neighbourhood that is lit at a world position.
    pub fn visibility(&self, position: Vec3, cosine: f32) -> f32 {
        let ndc = self.clip.project_point3(position);
        if ndc.x.abs() > 1. || ndc.y.abs() > 1. || !(0. ..=1.).contains(&ndc.z) {
            return 1.;
        }
        let size = self.depth.width as i32;
        let x = ((ndc.x * 0.5 + 0.5) * size as f32) as i32;
        let y = ((0.5 - ndc.y * 0.5) * size as f32) as i32;
        let reference = ndc.z + self.bias * (2. - cosine.clamp(0., 1.));
        let mut lit = 0;
        for j in y - 1..=y + 1 {
            for i in x - 1..=x + 1 {
                let idx =
                    j.clamp(0, size - 1) as usize * size as usize + i.clamp(0, size - 1) as usize;
                lit += (reference >= self.depth.values[idx]) as i32;
            }
        }
        lit as f32 / 9.
    }
}

pub fn srgb(c: Vec3) -> [u8; 3] {
    c.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| {
        let v = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        };
        (v * 255. + 0.5) as u8
    })
}
// GGX distribution, Schlick Fresnel, height-correlated Smith visibility.
// Keep in sync with scene.wgsl. A hemisphere stands in for a diffuse probe.
pub fn shade(i: &Instance, n: Vec3, v: Vec3, light: Light, visibility: f32) -> Vec3 {
    let [r, g, b, metal] = i.color_metallic;
    let base = Vec3::new(r, g, b);
    let [r, g, b, rough] = i.emission_roughness;
    let emission = Vec3::new(r, g, b);
    let l = light.direction;
    let h = (v + l).normalize_or_zero();
    let nl = n.dot(l).max(0.);
    let nv = n.dot(v).max(0.001);
    let nh = n.dot(h).max(0.);
    let a2 = rough.powi(4);
    let denom = nh * nh * (a2 - 1.) + 1.;
    let d = a2 / (std::f32::consts::PI * denom * denom);
    let smith = 0.5
        / (nl * (nv * nv * (1. - a2) + a2).sqrt() + nv * (nl * nl * (1. - a2) + a2).sqrt())
            .max(0.00001);
    let f0 = Vec3::splat(0.04).lerp(base, metal);
    let f = f0.lerp(Vec3::ONE, (1. - v.dot(h).clamp(0., 1.)).powi(5));
    let albedo = base * (1. - metal);
    let diffuse = albedo * (Vec3::ONE - f);
    let direct = (diffuse * std::f32::consts::FRAC_1_PI + f * d * smith)
        * light.radiance
        * (nl * visibility);
    let hemi = light.ground.lerp(light.sky, n.y * 0.5 + 0.5);
    // Ambient is independent of the sun: its own energy split, not the sun's Fresnel.
    let ambient = hemi * (albedo * (Vec3::ONE - f0) + f0 * (1. - 0.5 * rough));
    let c = (emission + ambient + direct).max(Vec3::ZERO);
    (c * (c * 2.51 + Vec3::splat(0.03))) / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14))
}

#[derive(Clone, Copy, Default)]
pub struct Varying {
    pub clip: Vec4,
    pub p: Vec3,
    pub n: Vec3,
}
impl Varying {
    pub fn lerp(self, b: Self, t: f32) -> Self {
        Self {
            clip: self.clip.lerp(b.clip, t),
            p: self.p.lerp(b.p, t),
            n: self.n.lerp(b.n, t),
        }
    }
}
/// Reverse-Z depth target. `values` has exactly `width * height` entries and
/// `vertices` is per-instance scratch space.
pub struct Depth {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
    pub vertices: Vec<Varying>,
}
impl Depth {
    pub fn new(width: u32, height: u32) -> Result<Self, CanvasError> {
        if width == 0 || height == 0 {
            return Err(CanvasError::Empty);
        }
        let count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(CanvasError::TooLarge)?;
        Ok(Self {
            width,
            height,
            values: vec![0.; count],
            vertices: vec![],
        })
    }
    /// Rasterise a list and call `fragment(pixel index, instance, world position,
    /// world normal)` for every fragment that passes the depth test.
    pub fn draw(
        &mut self,
        list: &RenderList,
        mut fragment: impl FnMut(usize, &Instance, Vec3, Vec3),
    ) {
        self.values.fill(0.);
        let size = Vec2::new(self.width as f32, self.height as f32);
        for batch in list.batches() {
            for instance in
                &list.instances()[batch.instances.start as usize..batch.instances.end as usize]
            {
                let m = instance.world();
                let normal = m.matrix3.inverse().transpose();
                self.vertices.clear();
                self.vertices
                    .extend(batch.geometry.vertices().iter().map(|v| {
                        let p = m.transform_point3(v.position.into());
                        Varying {
                            p,
                            clip: list.view_projection() * p.extend(1.),
                            n: normal.mul_vec3(v.normal.into()).normalize_or_zero(),
                        }
                    }));
                for t in batch.geometry.indices().as_chunks::<3>().0 {
                    let tri = t.map(|i| self.vertices[i as usize]);
                    clipped(tri, |t| {
                        rasterize(t, size, &mut self.values, |index, p, n| {
                            fragment(index, instance, p, n)
                        })
                    });
                }
            }
        }
    }
}

/// Sutherland-Hodgman in homogeneous space, before division by W. Clipping
/// a convex triangle by six half spaces generates at most nine vertices.
pub fn clipped(tri: [Varying; 3], mut emit: impl FnMut([Varying; 3])) {
    let outside = |v: &Varying| {
        let p = v.clip;
        p.x.abs() > p.w || p.y.abs() > p.w || p.z < 0. || p.z > p.w
    };
    if !tri.iter().any(outside) {
        emit(tri);
        return;
    }
    let mut a = [Varying::default(); 10];
    let mut b = a;
    a[..3].copy_from_slice(&tri);
    let mut len = 3;
    for plane in [
        Vec4::Z,
        Vec4::W - Vec4::Z,
        Vec4::W + Vec4::X,
        Vec4::W - Vec4::X,
        Vec4::W + Vec4::Y,
        Vec4::W - Vec4::Y,
    ] {
        let mut count = 0;
        let mut last = a[len - 1];
        let mut d = plane.dot(last.clip);
        for &next in &a[..len] {
            let e = plane.dot(next.clip);
            if (d < 0.) != (e < 0.) {
                b[count] = last.lerp(next, d / (d - e));
                count += 1;
            }
            if e >= 0. {
                b[count] = next;
                count += 1;
            }
            last = next;
            d = e;
        }
        if count < 3 {
            return;
        }
        len = count;
        std::mem::swap(&mut a, &mut b);
    }
    for i in 2..len {
        emit([a[0], a[i - 1], a[i]])
    }
}
/// `depth` holds `size.x * size.y` reverse-Z values in row order.
pub fn rasterize(
    t: [Varying; 3],
    size: Vec2,
    depth: &mut [f32],
    mut fragment: impl FnMut(usize, Vec3, Vec3),
) {
    let inv_w = Vec3::from_array(t.map(|v| v.clip.w.recip()));
    let [a, b, c] = t.map(|v| {
        let q = v.clip.truncate() / v.clip.w;
        let xy = (q.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5)) * size;
        xy.extend(q.z)
    });
    let lo = a.min(b).min(c).truncate().floor().max(Vec2::ZERO);
    let hi = a.max(b).max(c).truncate().ceil().min(size);
    let area = (b - a).truncate().perp_dot((c - a).truncate());
    if !area.is_finite() || area.abs() < 1e-7 {
        return;
    }
    let dx = Vec3::new(b.y - c.y, c.y - a.y, a.y - b.y) / area;
    let dy = Vec3::new(c.x - b.x, a.x - c.x, b.x - a.x) / area;
    let z = Vec3::new(a.z, b.z, c.z);
    for y in lo.y as usize..hi.y as usize {
        let row = Vec3::X + dy * (y as f32 + 0.5 - a.y);
        for x in lo.x as usize..hi.x as usize {
            let w = row + dx * (x as f32 + 0.5 - a.x);
            if w.min_element() < -1e-6 {
                continue;
            }
            let index = y * size.x as usize + x;
            let d = z.dot(w);
            if d <= depth[index] {
                continue;
            }
            depth[index] = d;
            let q = w * inv_w;
            let q = q / q.element_sum();
            let p = t[0].p * q.x + t[1].p * q.y + t[2].p * q.z;
            let n = t[0].n * q.x + t[1].n * q.y + t[2].n * q.z;
            fragment(index, p, n.normalize_or_zero());
        }
    }
}
