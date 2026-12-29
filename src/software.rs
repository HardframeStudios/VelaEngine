//! Headless reference path. Reuses vertex, depth and color storage. No window,
//! file encoder dependency, readback or GPU adapter needed.
#[cfg(feature = "clouds")]
#[path = "software_cloud.rs"]
pub mod cloud;
use crate::{
    scene::{Object, Scene},
    view::{Instance, Light, RenderList, ViewError},
};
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
    #[cfg(feature = "clouds")]
    pub cloud_scratch: cloud::CloudScratch,
    /// The view of the last [`Canvas::render`], retained between frames.
    pub list: RenderList,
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
            #[cfg(feature = "clouds")]
            cloud_scratch: cloud::CloudScratch::default(),
            list: RenderList::new(),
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
    /// Draw the scene as `camera` sees it, like three.js `renderer.render(scene, camera)`:
    /// world matrices are updated, lights are the scene's [`crate::lights`] objects
    /// and the clear color is `scene.background`.
    pub fn render(&mut self, scene: &mut Scene, camera: Object) -> Result<(), ViewError> {
        let mut list = std::mem::take(&mut self.list);
        let captured = list.capture(scene, camera, self.width(), self.height());
        if captured.is_ok() {
            self.render_list(&list, Light::from_scene(scene), scene.background);
        }
        self.list = list;
        captured
    }
    /// Draw an extracted view. `clear` is display-linear like a wgpu clear color.
    pub fn render_list(&mut self, list: &RenderList, light: Light, clear: Vec3) {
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
        self.depth.draw_with_geo(list, |i, instance, p, n, raw_ng| {
            let v = list
                .parallel()
                .unwrap_or_else(|| (list.eye() - p).normalize_or_zero());
            let n = orient_normal(n, raw_ng, v);
            let visibility = shadow.map_or(1., |s| s.visibility_oriented(p, n, light.direction));
            let rgb = shade(instance, n, v, light, visibility);
            self.pixels[i * 3..i * 3 + 3].copy_from_slice(&srgb(rgb));
        });
        #[cfg(feature = "clouds")]
        if list.has_clouds() {
            cloud::render_spheres(self, list, light, shadow, time_seconds);
        }
        #[cfg(not(feature = "clouds"))]
        let _ = time_seconds;
    }

    /// Render the scene and composite Vela's SIMD volumetric & fog pipeline over 16x16 tiles.
    #[cfg(any(
        feature = "volumetric-fog",
        feature = "mip-blur",
        feature = "sunset-clouds",
        feature = "aerial-perspective"
    ))]
    pub fn render_volumetric(
        &mut self,
        scene: &mut Scene,
        camera: Object,
        settings: &crate::lighting::LightingSettings,
        shadow: Option<&ShadowMap>,
        scratch: &mut crate::simd_volumetric::SoftwareVolumetricScratch,
    ) -> Result<(), ViewError> {
        let mut list = std::mem::take(&mut self.list);
        let captured = list.capture(scene, camera, self.width(), self.height());
        if captured.is_ok() {
            let light = Light::from_scene(scene);
            scratch.prepare(scene, &list, settings, self.width(), self.height());
            scratch.render_hdr(self, &list, light, scene.background, shadow);
            crate::simd_volumetric::resolve_volumetric_hdr(
                self, &list, light, settings, shadow, scratch,
            );
        }
        self.list = list;
        captured
    }
}

/// Independent light-camera view: offscreen objects can still cast shadows.
pub struct ShadowMap {
    pub clip: Mat4,
    pub depth: Depth,
    pub bias: f32,
    pub texel_per_w: f32,
}
impl ShadowMap {
    pub fn new(size: u32) -> Result<Self, CanvasError> {
        Ok(Self {
            clip: Mat4::IDENTITY,
            depth: Depth::new(size, size)?,
            bias: crate::view::SHADOW_BIAS,
            texel_per_w: 2.0 / size.max(1) as f32,
        })
    }
    pub fn update(&mut self, light_view: &RenderList) {
        self.clip = light_view.view_projection();
        let proj = light_view.projection_matrix();
        let scale = proj.x_axis.x.abs().min(proj.y_axis.y.abs()).max(1e-6);
        self.texel_per_w = 2.0 / (scale * self.depth.width.max(1) as f32);
        self.depth.draw(light_view, |_, _, _, _| {});
    }
    /// [`Self::bias`] in the depth of the map at clip position `q`. Depth is `a / w + b` under a
    /// light with perspective, so a fixed step of it would grow with the square of the distance:
    /// there the default bias is one texel.
    pub fn depth_bias(&self, q: Vec4) -> f32 {
        let toward = self.clip.row(3).truncate();
        if toward == Vec3::ZERO {
            return self.bias;
        }
        let b = self.clip.row(2).truncate().dot(toward) / toward.length_squared();
        (q.z / q.w - b) * self.texel_per_w * (self.bias / crate::view::SHADOW_BIAS)
    }
    /// Fraction of a 3×3 neighbourhood that is lit at a world position using
    /// tangential normal offset and per-texel receiver-plane depth.
    pub fn visibility_oriented(&self, position: Vec3, normal: Vec3, light_dir: Vec3) -> f32 {
        let l = light_dir.normalize_or_zero();
        let nl = normal.dot(l).clamp(0., 1.);
        let perp = normal - l * normal.dot(l);
        let perp_len = perp.length();
        let n_perp = if perp_len > 1e-4 {
            perp / perp_len
        } else {
            normal
        };
        let q0 = self.clip * position.extend(1.);
        let texel_world = self.texel_per_w * q0.w.abs().max(1e-5);
        let offset = (texel_world * 1.35).max(0.0002) * (1. - nl * nl).max(0.).sqrt();
        let biased = position + n_perp * offset;
        let q = self.clip * biased.extend(1.);
        if q.w.abs() <= 1e-7 {
            return 1.;
        }
        let ndc = q.truncate() / q.w;
        if ndc.x.abs() > 1. || ndc.y.abs() > 1. || !(0. ..=1.).contains(&ndc.z) {
            return 1.;
        }
        let size = self.depth.width as i32;
        let center = (ndc.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5)) * size as f32;
        let (x, y) = (center.x as i32, center.y as i32);
        // Cofactors of d(NDC)/d(world), dropping the common 1/w. This
        // transforms normals by the inverse transpose for perspective too.
        let rw = self.clip.row(3).truncate();
        let rx = self.clip.row(0).truncate() - rw * ndc.x;
        let ry = self.clip.row(1).truncate() - rw * ndc.y;
        let rz = self.clip.row(2).truncate() - rw * ndc.z;
        let nz = normal.dot(rx.cross(ry));
        let slope = if nz.abs() > 1e-12 {
            Vec2::new(-normal.dot(ry.cross(rz)), normal.dot(rz.cross(rx)))
                * (2. / (nz * size as f32))
        } else {
            Vec2::ZERO
        };
        let bias = self.depth_bias(q) * 0.5;
        let mut lit = 0;
        for j in y - 1..=y + 1 {
            let row = j.clamp(0, size - 1);
            let reference = ndc.z + bias + slope.y * (row as f32 + 0.5 - center.y);
            for i in x - 1..=x + 1 {
                let col = i.clamp(0, size - 1);
                let idx = row as usize * size as usize + col as usize;
                let depth = reference + slope.x * (col as f32 + 0.5 - center.x);
                lit += (depth.max(0.) >= self.depth.values[idx]) as i32;
            }
        }
        lit as f32 / 9.
    }
    /// Fraction of a 3×3 neighbourhood that is lit at a world position.
    pub fn visibility(&self, position: Vec3, cosine: f32) -> f32 {
        let q = self.clip * position.extend(1.);
        let ndc = q.truncate() / q.w;
        if ndc.x.abs() > 1. || ndc.y.abs() > 1. || !(0. ..=1.).contains(&ndc.z) {
            return 1.;
        }
        let size = self.depth.width as i32;
        let x = ((ndc.x * 0.5 + 0.5) * size as f32) as i32;
        let y = ((0.5 - ndc.y * 0.5) * size as f32) as i32;
        let reference = ndc.z + self.depth_bias(q) * (2. - cosine.clamp(0., 1.));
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

pub use vela_shader::ggx::specular_sky_weight;

/// Correlated Smith GGX directional albedo: `F0 * A + B`.
#[inline]
pub fn env_brdf_approx(nv: f32, rough: f32) -> Vec2 {
    Vec2::from(vela_shader::ggx::env_brdf_approx(nv, rough))
}

#[inline]
pub fn orient_normal(n: Vec3, raw_ng: Vec3, v: Vec3) -> Vec3 {
    // Two-sided orientation against the triangle's geometric face normal avoids
    // inverting smooth silhouette vertex normals on front-facing triangles.
    let ng = if raw_ng.dot(v) < 0. { -raw_ng } else { raw_ng };
    let flip = if ng.length_squared() > 1e-20 {
        n.dot(ng) < 0.
    } else {
        n.dot(v) < 0.
    };
    if flip { -n } else { n }
}

#[inline]
pub fn tonemap(c: Vec3) -> Vec3 {
    let c = c.max(Vec3::ZERO);
    (c * (c * 2.51 + Vec3::splat(0.03))) / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14))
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
// Keep in sync with scene.glsl. A hemisphere stands in for a diffuse probe.
pub fn shade(i: &Instance, n: Vec3, v: Vec3, light: Light, visibility: f32) -> Vec3 {
    tonemap(shade_hdr(i, n, v, light, visibility))
}

pub fn shade_hdr(i: &Instance, n: Vec3, v: Vec3, light: Light, visibility: f32) -> Vec3 {
    let [r, g, b, metal] = i.color_metallic;
    let metal = metal.max(0.);
    let base = Vec3::new(r, g, b);
    let [r, g, b, _] = i.emission_roughness;
    let rough = i.roughness();
    let emission = Vec3::new(r, g, b);
    let l = light.direction;
    let h = (v + l).normalize_or_zero();
    let nl = n.dot(l).max(0.);
    let nv = n.dot(v).max(0.001);
    let nh = n.dot(h).clamp(0., 1.);
    let a2 = rough.powi(4);
    let denom = (1. - nh * nh) + nh * nh * a2;
    let d = a2 / (std::f32::consts::PI * denom * denom);
    let smith = 0.5
        / (nl * (nv * nv * (1. - a2) + a2).sqrt() + nv * (nl * nl * (1. - a2) + a2).sqrt())
            .max(0.00001);
    let f0 = Vec3::splat(0.04).lerp(base, metal);
    let f = f0.lerp(Vec3::ONE, (1. - v.dot(h).clamp(0., 1.)).powi(5));
    let albedo = base * (1. - metal);
    let ab = env_brdf_approx(nv, rough);
    let gain = Vec3::ONE + f0 * ((ab.x + ab.y).recip() - 1.0);
    let f_env = ((f0 * ab.x + Vec3::splat(ab.y)) * gain).min(Vec3::ONE);
    let diffuse = albedo * (Vec3::ONE - f_env);
    let direct = (diffuse * std::f32::consts::FRAC_1_PI + f * gain * d * smith)
        * light.radiance
        * (nl * visibility);
    let r_dir = (-v).reflect(n);
    let hemi_diff = light.ground.lerp(light.sky, n.y * 0.5 + 0.5);
    let hemi_spec = light
        .ground
        .lerp(light.sky, specular_sky_weight(n.y, r_dir.y, rough));
    // Ambient is independent of the sun: split-sum Fresnel directional albedo.
    let ambient = hemi_diff * diffuse + hemi_spec * f_env;
    (emission + ambient + direct).max(Vec3::ZERO)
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
        self.draw_with_geo(list, |index, instance, p, n, _| {
            fragment(index, instance, p, n)
        });
    }
    /// Like [`Depth::draw`], also passing the unnormalized world geometric triangle normal.
    pub fn draw_with_geo(
        &mut self,
        list: &RenderList,
        mut fragment: impl FnMut(usize, &Instance, Vec3, Vec3, Vec3),
    ) {
        self.values.fill(0.);
        let size = Vec2::new(self.width as f32, self.height as f32);
        let vp = list.view_projection();
        let has_cpu_clusters = !list.clusters.is_empty();
        for batch in list.batches() {
            let whole_end = if has_cpu_clusters {
                batch.instances.end.saturating_sub(batch.clustered)
            } else {
                batch.instances.end
            };
            let tris = batch.geometry.indices().as_chunks::<3>().0;
            for draw_idx in batch.instances.start as usize..whole_end as usize {
                let Some(instance) = list.instance_at(draw_idx) else {
                    continue;
                };
                transform_vertices(&mut self.vertices, &batch.geometry, instance.world(), vp);
                for t in tris {
                    let tri = t.map(|i| self.vertices[i as usize]);
                    let raw_ng = (tri[1].p - tri[0].p).cross(tri[2].p - tri[0].p);
                    clipped(tri, |t| {
                        rasterize(t, size, &mut self.values, |index, p, n| {
                            fragment(index, instance, p, n, raw_ng)
                        })
                    });
                }
            }
        }
        if has_cpu_clusters {
            let batches = list.batches();
            let mut cached = (u32::MAX, u32::MAX);
            for run in &list.clusters {
                let (Some(batch), Some(instance)) = (
                    batches.get(run.batch as usize),
                    list.instance_at(run.instance as usize),
                ) else {
                    continue;
                };
                if cached != (run.batch, run.instance) {
                    transform_vertices(&mut self.vertices, &batch.geometry, instance.world(), vp);
                    cached = (run.batch, run.instance);
                }
                let start = run.first_index as usize;
                let end = start.saturating_add(run.index_count as usize);
                let Some(slice) = batch.geometry.indices().get(start..end) else {
                    continue;
                };
                for t in slice.as_chunks::<3>().0 {
                    let tri = t.map(|i| self.vertices[i as usize]);
                    let raw_ng = (tri[1].p - tri[0].p).cross(tri[2].p - tri[0].p);
                    clipped(tri, |t| {
                        rasterize(t, size, &mut self.values, |index, p, n| {
                            fragment(index, instance, p, n, raw_ng)
                        })
                    });
                }
            }
        }
    }
}

/// Transform all vertices of `geom` into world & clip space using signed cofactors for normals
/// (zero matrix inversion, matching `scene.glsl` / `lighting.glsl`).
pub fn transform_vertices(
    out: &mut Vec<Varying>,
    geom: &crate::geometry::Geometry,
    m: glam::Affine3A,
    vp: Mat4,
) {
    let (c0, c1, c2) = (m.matrix3.x_axis, m.matrix3.y_axis, m.matrix3.z_axis);
    let cof0 = c1.cross(c2);
    let cof1 = c2.cross(c0);
    let cof2 = c0.cross(c1);
    let det_sign = if c0.dot(cof0) < 0.0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let normal = glam::Mat3A::from_cols(cof0 * det_sign, cof1 * det_sign, cof2 * det_sign);
    out.clear();
    let verts = geom.vertices();
    out.reserve(verts.len());
    for v in verts {
        let p = m.transform_point3(v.position.into());
        out.push(Varying {
            p,
            clip: vp * p.extend(1.),
            n: normal.mul_vec3(v.normal.into()).normalize_or_zero(),
        });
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
            if ((d < 0. && e > 0.) || (d > 0. && e < 0.)) && count < b.len() {
                b[count] = last.lerp(next, d / (d - e));
                count += 1;
            }
            if e >= 0. && count < b.len() {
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
/// Exact 8-bit subpixel top-left fill rule rasterizer.
/// `depth` holds `size.x * size.y` reverse-Z values in row order.
pub fn rasterize(
    t: [Varying; 3],
    size: Vec2,
    depth: &mut [f32],
    mut fragment: impl FnMut(usize, Vec3, Vec3),
) {
    const SUB: f32 = 256.0;
    let inv_w = Vec3::from_array(t.map(|v| v.clip.w.recip()));
    let [a, b, c] = t.map(|v| {
        let q = v.clip.truncate() / v.clip.w;
        let xy = (q.truncate() * Vec2::new(0.5, -0.5) + Vec2::splat(0.5)) * size;
        xy.extend(q.z)
    });
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return;
    }
    let ax = (a.x * SUB).round() as i64;
    let ay = (a.y * SUB).round() as i64;
    let bx = (b.x * SUB).round() as i64;
    let by = (b.y * SUB).round() as i64;
    let cx = (c.x * SUB).round() as i64;
    let cy = (c.y * SUB).round() as i64;
    let area_fp = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if area_fp == 0 {
        return;
    }
    let sign = if area_fp > 0 { 1i64 } else { -1i64 };
    let area_pos = area_fp * sign;
    let inv_area = 1.0 / area_pos as f32;

    // Oriented edge deltas (dx, dy) for positive-area (CW in Y-down) top-left rule:
    // edge 0 opposite a (b->c if sign>0 else c->b), edge 1 opposite b, edge 2 opposite c.
    let (d0x, d0y) = ((cx - bx) * sign, (cy - by) * sign);
    let (d1x, d1y) = ((ax - cx) * sign, (ay - cy) * sign);
    let (d2x, d2y) = ((bx - ax) * sign, (by - ay) * sign);
    let top_left_bias =
        |dx: i64, dy: i64| -> i64 { if dy < 0 || (dy == 0 && dx > 0) { 0 } else { -1 } };
    let bias0 = top_left_bias(d0x, d0y);
    let bias1 = top_left_bias(d1x, d1y);
    let bias2 = top_left_bias(d2x, d2y);

    let min_x = ax.min(bx).min(cx);
    let max_x = ax.max(bx).max(cx);
    let min_y = ay.min(by).min(cy);
    let max_y = ay.max(by).max(cy);
    let x_lo = ((min_x - 128).div_euclid(256).max(0)) as usize;
    let y_lo = ((min_y - 128).div_euclid(256).max(0)) as usize;
    let x_hi = (((max_x + 128).div_euclid(256) + 1)
        .min(size.x as i64)
        .max(0)) as usize;
    let y_hi = (((max_y + 128).div_euclid(256) + 1)
        .min(size.y as i64)
        .max(0)) as usize;
    if x_lo >= x_hi || y_lo >= y_hi {
        return;
    }

    let z = Vec3::new(a.z, b.z, c.z);
    let width = size.x as usize;
    let px0 = x_lo as i64 * 256 + 128;
    let py0 = y_lo as i64 * 256 + 128;
    let mut row0 = ((cx - bx) * (py0 - by) - (cy - by) * (px0 - bx)) * sign;
    let mut row1 = ((ax - cx) * (py0 - cy) - (ay - cy) * (px0 - cx)) * sign;
    let mut row2 = ((bx - ax) * (py0 - ay) - (by - ay) * (px0 - ax)) * sign;
    let step_x0 = -d0y * 256;
    let step_x1 = -d1y * 256;
    let step_x2 = -d2y * 256;
    let step_y0 = d0x * 256;
    let step_y1 = d1x * 256;
    let step_y2 = d2x * 256;
    let max_dx0 = (3 * step_x0).max(0) + bias0;
    let max_dx1 = (3 * step_x1).max(0) + bias1;
    let max_dx2 = (3 * step_x2).max(0) + bias2;

    for y in y_lo..y_hi {
        let mut e0 = row0;
        let mut e1 = row1;
        let mut e2 = row2;
        let row_idx = y * width;
        let mut x = x_lo;
        while x + 4 <= x_hi {
            if (e0 + max_dx0) < 0 || (e1 + max_dx1) < 0 || (e2 + max_dx2) < 0 {
                e0 += step_x0 * 4;
                e1 += step_x1 * 4;
                e2 += step_x2 * 4;
                x += 4;
                continue;
            }
            let e0_4 = [e0, e0 + step_x0, e0 + step_x0 * 2, e0 + step_x0 * 3];
            let e1_4 = [e1, e1 + step_x1, e1 + step_x1 * 2, e1 + step_x1 * 3];
            let e2_4 = [e2, e2 + step_x2, e2 + step_x2 * 2, e2 + step_x2 * 3];
            let mut cov_mask = 0u8;
            for lane in 0..4 {
                if ((e0_4[lane] + bias0) | (e1_4[lane] + bias1) | (e2_4[lane] + bias2)) >= 0 {
                    cov_mask |= 1u8 << lane;
                }
            }
            if cov_mask != 0 {
                let idx0 = row_idx + x;
                let old_d = [
                    depth[idx0],
                    depth[idx0 + 1],
                    depth[idx0 + 2],
                    depth[idx0 + 3],
                ];
                let (w0, w1, w2, d4, gt_mask) = raster_depth_x4(
                    [
                        e0_4[0] as f32,
                        e0_4[1] as f32,
                        e0_4[2] as f32,
                        e0_4[3] as f32,
                    ],
                    [
                        e1_4[0] as f32,
                        e1_4[1] as f32,
                        e1_4[2] as f32,
                        e1_4[3] as f32,
                    ],
                    [
                        e2_4[0] as f32,
                        e2_4[1] as f32,
                        e2_4[2] as f32,
                        e2_4[3] as f32,
                    ],
                    inv_area,
                    z,
                    &old_d,
                );
                let mut pass = cov_mask & gt_mask;
                while pass != 0 {
                    let lane = pass.trailing_zeros() as usize;
                    pass &= pass - 1;
                    let index = idx0 + lane;
                    depth[index] = d4[lane];
                    let w = Vec3::new(w0[lane], w1[lane], w2[lane]);
                    let q = w * inv_w;
                    let q = q / q.element_sum();
                    let p = t[0].p * q.x + t[1].p * q.y + t[2].p * q.z;
                    let n = t[0].n * q.x + t[1].n * q.y + t[2].n * q.z;
                    fragment(index, p, n.normalize_or_zero());
                }
            }
            e0 += step_x0 * 4;
            e1 += step_x1 * 4;
            e2 += step_x2 * 4;
            x += 4;
        }
        while x < x_hi {
            if ((e0 + bias0) | (e1 + bias1) | (e2 + bias2)) >= 0 {
                let w = Vec3::new(e0 as f32, e1 as f32, e2 as f32) * inv_area;
                let index = row_idx + x;
                let d = z.dot(w);
                if d > depth[index] {
                    depth[index] = d;
                    let q = w * inv_w;
                    let q = q / q.element_sum();
                    let p = t[0].p * q.x + t[1].p * q.y + t[2].p * q.z;
                    let n = t[0].n * q.x + t[1].n * q.y + t[2].n * q.z;
                    fragment(index, p, n.normalize_or_zero());
                }
            }
            e0 += step_x0;
            e1 += step_x1;
            e2 += step_x2;
            x += 1;
        }
        row0 += step_y0;
        row1 += step_y1;
        row2 += step_y2;
    }
}

/// 4-wide SIMD barycentric interpolation and Reverse-Z early-Z depth compare (`d > old_d`).
#[inline]
pub fn raster_depth_x4(
    e0: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
    inv_area: f32,
    z: Vec3,
    old_d: &[f32; 4],
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4], u8) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on all AArch64 targets; all pointers come from 4-element arrays.
        unsafe {
            let ia = vdupq_n_f32(inv_area);
            let vw0 = vmulq_f32(vld1q_f32(e0.as_ptr()), ia);
            let vw1 = vmulq_f32(vld1q_f32(e1.as_ptr()), ia);
            let vw2 = vmulq_f32(vld1q_f32(e2.as_ptr()), ia);
            let vd = vfmaq_f32(
                vfmaq_f32(vmulq_f32(vw0, vdupq_n_f32(z.x)), vw1, vdupq_n_f32(z.y)),
                vw2,
                vdupq_n_f32(z.z),
            );
            let vold = vld1q_f32(old_d.as_ptr());
            let cmp = vcgtq_f32(vd, vold);
            let bits = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let mask = vaddvq_u32(vandq_u32(cmp, bits)) as u8;
            let (mut ow0, mut ow1, mut ow2, mut od) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            vst1q_f32(ow0.as_mut_ptr(), vw0);
            vst1q_f32(ow1.as_mut_ptr(), vw1);
            vst1q_f32(ow2.as_mut_ptr(), vw2);
            vst1q_f32(od.as_mut_ptr(), vd);
            (ow0, ow1, ow2, od, mask)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on all x86_64 targets; `_mm_loadu_ps`/`_mm_storeu_ps` accept any alignment.
        unsafe {
            let ia = _mm_set1_ps(inv_area);
            let vw0 = _mm_mul_ps(_mm_loadu_ps(e0.as_ptr()), ia);
            let vw1 = _mm_mul_ps(_mm_loadu_ps(e1.as_ptr()), ia);
            let vw2 = _mm_mul_ps(_mm_loadu_ps(e2.as_ptr()), ia);
            let vd = _mm_add_ps(
                _mm_add_ps(
                    _mm_mul_ps(vw0, _mm_set1_ps(z.x)),
                    _mm_mul_ps(vw1, _mm_set1_ps(z.y)),
                ),
                _mm_mul_ps(vw2, _mm_set1_ps(z.z)),
            );
            let vold = _mm_loadu_ps(old_d.as_ptr());
            let mask = _mm_movemask_ps(_mm_cmpgt_ps(vd, vold)) as u8;
            let (mut ow0, mut ow1, mut ow2, mut od) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            _mm_storeu_ps(ow0.as_mut_ptr(), vw0);
            _mm_storeu_ps(ow1.as_mut_ptr(), vw1);
            _mm_storeu_ps(ow2.as_mut_ptr(), vw2);
            _mm_storeu_ps(od.as_mut_ptr(), vd);
            (ow0, ow1, ow2, od, mask)
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        // SAFETY: `simd128` target feature is enabled by cfg; arrays are 16 bytes.
        unsafe {
            let ia = f32x4_splat(inv_area);
            let vw0 = f32x4_mul(v128_load(e0.as_ptr().cast()), ia);
            let vw1 = f32x4_mul(v128_load(e1.as_ptr().cast()), ia);
            let vw2 = f32x4_mul(v128_load(e2.as_ptr().cast()), ia);
            let vd = f32x4_add(
                f32x4_add(
                    f32x4_mul(vw0, f32x4_splat(z.x)),
                    f32x4_mul(vw1, f32x4_splat(z.y)),
                ),
                f32x4_mul(vw2, f32x4_splat(z.z)),
            );
            let vold = v128_load(old_d.as_ptr().cast());
            let mask = i32x4_bitmask(f32x4_gt(vd, vold)) as u8;
            let (mut ow0, mut ow1, mut ow2, mut od) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            v128_store(ow0.as_mut_ptr().cast(), vw0);
            v128_store(ow1.as_mut_ptr().cast(), vw1);
            v128_store(ow2.as_mut_ptr().cast(), vw2);
            v128_store(od.as_mut_ptr().cast(), vd);
            (ow0, ow1, ow2, od, mask)
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut ow0 = [0.0f32; 4];
        let mut ow1 = [0.0f32; 4];
        let mut ow2 = [0.0f32; 4];
        let mut od = [0.0f32; 4];
        let mut mask = 0u8;
        for lane in 0..4 {
            ow0[lane] = e0[lane] * inv_area;
            ow1[lane] = e1[lane] * inv_area;
            ow2[lane] = e2[lane] * inv_area;
            od[lane] = z.x * ow0[lane] + z.y * ow1[lane] + z.z * ow2[lane];
            if od[lane] > old_d[lane] {
                mask |= 1u8 << lane;
            }
        }
        (ow0, ow1, ow2, od, mask)
    }
}
