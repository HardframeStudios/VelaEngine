//! Two copies of the same template send opposite colors to the same Z17 pixel.
//! Separate templates run sequentially and can hide a split color/owner election.
use crate::support;
use anyhow::{Context, Result};
use vela::{
    cloud::{CloudSphere, SphereCloud},
    gpu::{self, wgpu as w},
    lighting::{LightingPipeline, STAGE_HDR},
    post::{PostProcessor, PostSettings},
    prelude::*,
    view::Light,
};

pub const SIDE: u32 = 64;
pub const SIZE: [u32; 2] = [SIDE; 2];
pub const DENSITIES: [f32; 2] = [0., 0.05];

pub struct Crossing {
    pub scene: Scene,
    pub camera: Object,
    pub left: Object,
    pub right: Object,
    pub red_first: bool,
}

impl Crossing {
    pub fn new(red_first: bool, count: usize) -> Self {
        let mut scene = Scene::new();
        let camera = scene
            .add("camera")
            .at(0., 0., 5.)
            .with(Camera::perspective(60., 0.1, 100.))
            .id();
        let balls = [(Vec3::X, 1.), (Vec3::Z, -1.)].map(|(color, x)| {
            CloudSphere::new(
                Vec3::new(x, 0., 0.),
                0.07,
                Material {
                    color,
                    emissive: color,
                    ..Default::default()
                },
            )
        });
        let shared = SphereCloud::from_spheres(balls.to_vec());
        // Keep the other instances visible but outside the central test region.
        for _ in 2..count {
            scene.add("extra").at(0., 1., 0.).with(shared.clone());
        }
        let [first, second] =
            ["first", "second"].map(|name| scene.add(name).with(shared.clone()).id());
        let [left, right] = if red_first {
            [first, second]
        } else {
            [second, first]
        };
        Self {
            scene,
            camera,
            left,
            right,
            red_first,
        }
    }

    pub fn move_to(&mut self, offset: f32) -> Result<()> {
        self.scene.transform_mut(self.left)?.position.x = -1. + offset;
        self.scene.transform_mut(self.right)?.position.x = 1. - offset;
        Ok(())
    }
}

/// Ignore the outer spheres. Red moves right and blue moves left.
/// The two nonnegative half-floats can be compared by their bit patterns.
pub fn center_colors(bytes: &[u8]) -> impl Iterator<Item = (usize, bool)> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            if !(24..40).contains(&(i % 64)) || !(24..40).contains(&(i / 64)) {
                return None;
            }
            let red = u16::from_le_bytes([c[0], c[1]]);
            let blue = u16::from_le_bytes([c[4], c[5]]);
            (red != blue).then_some((i, red > blue))
        })
}

#[test]
pub fn equal_z17_one_dispatch() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (d, q, _p) = lease.open()?;
    let format = w::TextureFormat::Rgba16Float;
    let mut r = gpu::CloudRenderer::with_output(&d, format, true);
    r.micro_owners = true;
    for count in [2, 3, 6, 7] {
        for density in DENSITIES {
            r.fog.distance[3] = density;
            for red_first in [true, false] {
                let mut crossing = Crossing::new(red_first, count);
                let mut list = RenderList::new();
                for offset in [-0.25, 0., 0.25] {
                    crossing.move_to(offset)?;
                    list.capture(&mut crossing.scene, crossing.camera, SIDE, SIDE)?;
                    assert_eq!(list.cloud_instances.len(), count);
                    let mut e = d.create_command_encoder(&Default::default());
                    let out = support::target(&d, format, SIZE);
                    let depth = support::target(&d, gpu::DEPTH_FORMAT, SIZE);
                    let vis = support::target(&d, w::TextureFormat::Rg32Uint, SIZE);
                    r.encode(
                        &q,
                        &mut e,
                        gpu::CloudEncode {
                            list: &list,
                            light: Light::from_scene(&crossing.scene),
                            width: SIDE,
                            height: SIDE,
                        },
                    )?;
                    assert_eq!(r.dispatches.len(), 1);
                    assert_eq!(r.micro_owner_mode(count), 2.);
                    let words = if count <= 3 { 1 } else { 2 };
                    assert_eq!(r.micro_vis.size(), words * r.micro_bytes());
                    assert_eq!(r.active_fog, density > 0.);
                    r.composite(
                        &mut e,
                        &out.create_view(&Default::default()),
                        &depth.create_view(&Default::default()),
                        Some(&vis.create_view(&Default::default())),
                    );
                    q.submit([e.finish()]);
                    let ids = support::read_rect(&d, &q, vis.as_image_copy(), SIZE)?;
                    let colors = support::read_rect(&d, &q, out.as_image_copy(), SIZE)?;
                    let mut seen = [false; 2];
                    for (i, red) in center_colors(&colors) {
                        let id = ids.as_chunks::<8>().0[i];
                        let owner = u32::from_le_bytes([id[0], id[1], id[2], id[3]]);
                        let expected = usize::from(red != crossing.red_first);
                        assert_eq!(
                            owner,
                            0x40000001 + (count - 2 + expected) as u32,
                            "pixel {i}, {count} clouds, fog {density}, red first {red_first}"
                        );
                        seen[expected] = true;
                    }
                    assert!(seen.contains(&true));
                    if offset != 0. {
                        assert_eq!(seen, [true, true]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
pub fn taa_one_dispatch() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (d, q, _p) = lease.open()?;
    let fmt = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&d, fmt, SIZE).create_view(&Default::default());
    let mut pipe = LightingPipeline::new(&d, &q, fmt, SIDE, SIDE, SIDE);
    pipe.settings.stages = STAGE_HDR;
    for count in [2, 3, 6, 7] {
        for density in DENSITIES {
            pipe.settings.fog_density = density;
            for red_first in [true, false] {
                let mut post = PostSettings::linear();
                post.temporal.feedback = 0.9;
                post.temporal.motion_vectors = true;
                pipe.enable_post(post);
                let mut crossing = Crossing::new(red_first, count);
                for (step, offset) in [-0.25, 0., 0.25, 0.25].into_iter().enumerate() {
                    crossing.move_to(offset)?;
                    pipe.render(&q, &mut crossing.scene, crossing.camera, &target)?;
                    let cloud = pipe.cloud.as_ref().context("missing cloud pass")?;
                    assert_eq!(cloud.active_fog, density > 0.);
                    assert_eq!(cloud.dispatches.len(), 1);
                    if step == 0 {
                        continue;
                    }
                    assert_eq!(cloud.micro_owners, step != 3);
                    let velocity = pipe
                        .post
                        .as_ref()
                        .and_then(PostProcessor::motion_vectors)
                        .context("missing motion vectors")?
                        .texture();
                    let mv = support::read_rect(&d, &q, velocity.as_image_copy(), SIZE)?;
                    // Compare against the current HDR color, before TAA blends in history.
                    let hdr = support::read_rect(
                        &d,
                        &q,
                        pipe.renderer.screen.hdr_texture.as_image_copy(),
                        SIZE,
                    )?;
                    let mut seen = [false; 2];
                    for (i, red) in center_colors(&hdr) {
                        let m = mv.as_chunks::<8>().0[i];
                        let vx = u16::from_le_bytes([m[0], m[1]]);
                        if step == 3 {
                            assert!(vx & 0x7fff <= 1);
                        } else {
                            assert!(vx & 0x7fff >= 0x2000);
                            assert_eq!(
                                vx >> 15 == 0,
                                red,
                                "pixel {i}, {count} clouds, fog {density}, red first {red_first}"
                            );
                        }
                        seen[usize::from(red)] = true;
                    }
                    assert!(seen.contains(&true));
                    if step == 2 {
                        assert_eq!(seen, [true, true]);
                    }
                }
            }
        }
    }
    Ok(())
}
