//! Which mip level of a spotlight's cookie each pixel reads.
#![cfg(all(
    feature = "advanced-lighting",
    feature = "clustered-lights",
    feature = "spot-cookies",
    feature = "texture-rgba8",
    not(target_arch = "wasm32")
))]
use crate::support;
#[cfg(feature = "temporal-upscaling")]
use anyhow::Context;
use anyhow::{Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR},
    prelude::*,
    simd::f16_to_f32,
    texture::{Texture, TextureLayout},
};

const SIZE: u32 = 64;
const COOKIE: u32 = 256;
const LEVELS: u32 = COOKIE.ilog2() + 1;
/// The view is as many units high.
const HEIGHT: f32 = 4.;
const CAMERA_Z: f32 = 6.;
const LIGHT_Z: f32 = 3.;
const HALF_ANGLE: f32 = 0.6;

/// White light whose cookie turns from green to red with the level.
pub fn cookie(device: &w::Device, queue: &w::Queue) -> Result<Texture> {
    let levels: Vec<Vec<u8>> = (0..LEVELS)
        .map(|level| {
            let red = (level * 255 / (LEVELS - 1)) as u8;
            [red, 255 - red, 0, 255].repeat(((COOKIE >> level) * (COOKIE >> level)) as usize)
        })
        .collect();
    let levels: Vec<&[u8]> = levels.iter().map(Vec::as_slice).collect();
    let layout = TextureLayout {
        size: w::Extent3d {
            width: COOKIE,
            height: COOKIE,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: LEVELS,
    };
    Ok(Texture::upload(device, queue, layout, &levels)?)
}

/// The level at each pixel, `None` where no light of the lamp arrives.
pub fn levels(device: &w::Device, queue: &w::Queue, hdr: &w::Texture) -> Result<Vec<Option<f32>>> {
    let texels = support::read_pixels(device, queue, hdr)?;
    Ok(texels
        .as_chunks::<8>()
        .0
        .iter()
        .map(|texel| {
            let [red, green] =
                [0, 2].map(|i| f16_to_f32(u16::from_le_bytes([texel[i], texel[i + 1]])));
            let light = red + green;
            (light > 1e-3).then(|| red / light * (LEVELS - 1) as f32)
        })
        .collect())
}

/// A panel in an empty sky, turned by `turn` around the horizontal axis, and the lamp.
pub fn scene(camera: Camera, turn: f32, size: f32) -> Result<(Scene, Object)> {
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    let camera = scene.add("camera").at(0., 0., CAMERA_Z).with(camera).id();
    let white = Material {
        color: Vec3::ONE,
        roughness: 1.,
        ..Default::default()
    };
    let panel = scene
        .add("panel")
        .with(Mesh::new(Geometry::plane_geometry(size, size)?, white))
        .id();
    scene.transform_mut(panel)?.rotation = Quat::from_rotation_x(turn);
    scene.add("lamp").at(0., 0., LIGHT_Z).with(
        SpotLight::new(Vec3::ONE, 40., 12., HALF_ANGLE, 0.1)
            .with_target(Vec3::ZERO)
            .with_cookie_map(0),
    );
    Ok((scene, camera))
}

/// Where the lamp projects its cookie, up to a rotation, for the point of the plane through
/// the origin that the camera sees at `at`, in pixels from the middle.
pub fn cookie_at(at: Vec2, pixel: f32, normal: Vec3, perspective: bool) -> Vec2 {
    let eye = Vec3::new(0., 0., CAMERA_Z);
    let (from, ray) = if perspective {
        (eye, Vec3::new(at.x * pixel, at.y * pixel, -1.))
    } else {
        (eye + (at * pixel).extend(0.), -Vec3::Z)
    };
    let p = from - ray * (from.dot(normal) / ray.dot(normal));
    p.truncate() / ((LIGHT_Z - p.z) * HALF_ANGLE.tan() * 2.) * COOKIE as f32
}

/// The level follows from the plane of the surface. What the neighbours of a pixel show, the
/// sky or another surface, does not change it, and neither does a lower resolution.
#[test]
fn an_edge_reads_the_level_of_its_surface() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [SIZE; 2]).create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE, SIZE, 32);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    pipe.settings.hdr.linear_output = true;
    let cookie = cookie(&device, &queue)?;
    pipe.set_spot_cookies(Some(cookie.view.clone()));
    // With an odd number of pixels on both sides of the middle an edge splits a quad.
    let across = HEIGHT / SIZE as f32;
    let tan = HEIGHT / 2. / CAMERA_Z;
    let lens = Camera::perspective(2. * tan.atan().to_degrees(), 0.1, 20.);
    let flat = Camera::orthographic(HEIGHT, 0.1, 20.);
    for (camera, perspective, turn) in [(flat, false, 0.), (flat, false, 0.7), (lens, true, -0.7)] {
        let (mut scene, camera) = scene(camera, turn, across * 22.)?;
        pipe.render(&queue, &mut scene, camera, &target)?;
        let seen = levels(&device, &queue, &pipe.renderer.screen.hdr_texture)?;
        let normal = Quat::from_rotation_x(turn) * Vec3::Z;
        let pixel = if perspective {
            across / CAMERA_Z
        } else {
            across
        };
        let (mut lit, mut worst) = (0, (0_f32, 0., 0.));
        for (index, level) in (0..).zip(seen) {
            let Some(level) = level else { continue };
            lit += 1;
            let middle = Vec2::splat(SIZE as f32 / 2. - 0.5);
            let at = Vec2::new((index % SIZE) as f32, (index / SIZE) as f32) - middle;
            let at = Vec2::new(at.x, -at.y);
            let place = |step: Vec2| cookie_at(at + step, pixel, normal, perspective);
            let [right, down] =
                [Vec2::X, Vec2::Y].map(|step| (place(step / 2.) - place(step / -2.)).length());
            let want = right.max(down).log2();
            if (level - want).abs() > worst.0 {
                worst = ((level - want).abs(), level, want);
            }
        }
        println!("perspective {perspective}, turned {turn}: {lit} pixels, worst {worst:?}");
        ensure!(lit > 250, "only {lit} pixels are lit");
        ensure!(
            worst.0 < 0.15,
            "off by {}: {} for {}",
            worst.0,
            worst.1,
            worst.2
        );
    }
    Ok(())
}

/// Rendering at a part of the resolution and scaling up must not blur a cookie: a level is
/// chosen for the pixels of the screen, as for the maps of a material.
#[cfg(feature = "temporal-upscaling")]
#[test]
fn a_lower_resolution_keeps_the_level() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = support::target(&device, format, [SIZE; 2]).create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE, SIZE, 32);
    pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
    let cookie = cookie(&device, &queue)?;
    pipe.set_spot_cookies(Some(cookie.view.clone()));
    let mut post = vela::post::PostSettings::default();
    post.temporal.feedback = 0.9;
    pipe.enable_post(post);
    let across = HEIGHT / SIZE as f32;
    let flat = Camera::orthographic(HEIGHT, 0.1, 20.);
    let (mut scene, camera) = scene(flat, 0., across * 22.)?;
    let texel = 2. * LIGHT_Z * HALF_ANGLE.tan() / COOKIE as f32;
    let want = (across / texel).log2();
    for scale in [1., 0.75, 0.5] {
        pipe.post.as_mut().context("post")?.settings.render_scale = scale;
        pipe.render(&queue, &mut scene, camera, &target)?;
        let hdr = &pipe.renderer.screen.hdr_texture;
        ensure!(
            hdr.width() == (SIZE as f32 * scale) as u32,
            "drawn at {}",
            hdr.width()
        );
        let seen = levels(&device, &queue, hdr)?;
        ensure!(seen.iter().flatten().count() > 100, "no panel");
        let worst = seen
            .iter()
            .flatten()
            .map(|l| (l - want).abs())
            .fold(0., f32::max);
        println!("scale {scale}: off by {worst}");
        ensure!(worst < 0.1, "scale {scale}: off by {worst} from {want}");
    }
    Ok(())
}
