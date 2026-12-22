//! Rendered shadows after frames the renderer never saw.
#![cfg(all(
    feature = "shadow-cache",
    feature = "local-shadows",
    not(target_arch = "wasm32")
))]

use super::support;
use anyhow::Result;
use vela::{
    gpu::{BufferTooLarge, wgpu as w},
    lighting::{DebugView, LightingPipeline},
    prelude::*,
    three::InstancedMesh,
};

pub const SIZE: [u32; 2] = [640, 360];
/// A caster in a static page and one in the live layer use different texel grids:
/// some 20 edge pixels differ. A misplaced shadow covers more than a thousand.
pub const EDGE_PIXELS: usize = 100;

pub struct Rig {
    pub device: w::Device,
    pub queue: w::Queue,
    pub view: w::TextureView,
}

impl Rig {
    pub fn pipeline(&self) -> LightingPipeline {
        let mut pipe = LightingPipeline::new(
            &self.device,
            &self.queue,
            w::TextureFormat::Rgba16Float,
            SIZE[0],
            SIZE[1],
            2048,
        );
        pipe.settings.hdr.linear_output = true;
        pipe.settings.csm.shadow_size = 2048;
        pipe.settings.debug_view = DebugView::DirectOnly;
        pipe
    }
    /// Compare the next two frames of `pipe` with a renderer that starts from this scene.
    pub fn check(
        &self,
        pipe: &mut LightingPipeline,
        scene: &mut Scene,
        cam: Object,
        what: &str,
    ) -> Result<()> {
        let mut fresh = self.pipeline();
        for _ in 0..3 {
            self.frame(&mut fresh, scene, cam)?;
        }
        let want = self.pixels(&fresh)?;
        for frame in 1..=2 {
            self.frame(pipe, scene, cam)?;
            let off = wrong(&self.pixels(pipe)?, &want);
            assert!(
                off < EDGE_PIXELS,
                "{what}, frame {frame}: {off} wrong pixels"
            );
        }
        Ok(())
    }
    /// A renderer whose pages already hold the resting casters of `scene`.
    pub fn settled(&self, scene: &mut Scene, cam: Object) -> Result<LightingPipeline> {
        let mut pipe = self.pipeline();
        for _ in 0..4 {
            self.frame(&mut pipe, scene, cam)?;
        }
        Ok(pipe)
    }
    pub fn frame(&self, pipe: &mut LightingPipeline, scene: &mut Scene, cam: Object) -> Result<()> {
        pipe.render(&self.queue, scene, cam, &self.view)?;
        self.device.poll(w::PollType::wait_indefinitely())?;
        Ok(())
    }
    pub fn pixels(&self, pipe: &LightingPipeline) -> Result<Vec<f32>> {
        let bytes =
            support::read_pixels(&self.device, &self.queue, &pipe.renderer.screen.hdr_texture)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|p| half(u16::from_le_bytes([p[0], p[1]])))
            .collect())
    }
}

pub fn half(h: u16) -> f32 {
    let m = f32::from(h & 1023);
    match (h >> 10) & 31 {
        0 => m * 2f32.powi(-24),
        e => (1. + m / 1024.) * 2f32.powi(i32::from(e) - 15),
    }
}

/// Pixels off by more than a tenth of the brightest one.
pub fn wrong(a: &[f32], b: &[f32]) -> usize {
    let top = b.iter().copied().fold(0., f32::max);
    a.iter()
        .zip(b)
        .filter(|(a, b)| (*a - *b).abs() > 0.1 * top)
        .count()
}

pub fn stage(lamp: bool) -> Result<(Scene, Object, Object)> {
    let mut scene = Scene::new();
    let cam = scene
        .add("camera")
        .at(0., 7., 6.)
        .look_at(Vec3::new(0., 0., -6.))
        .with(Camera::perspective(60., 0.1, 300.))
        .id();
    if lamp {
        scene.add("lamp").at(0.4, 11.3, -5.7).with(
            SpotLight::new(Vec3::ONE, 900., 40., 1., 0.2)
                .with_shadows(true)
                .with_target(Vec3::new(0., 0., -6.)),
        );
        scene
            .add("sun")
            .at(0.3, 1., 0.2)
            .with(DirectionalLight::new(Vec3::ONE, 0.));
    } else {
        scene
            .add("sun")
            .at(0.3, 1., 0.2)
            .with(DirectionalLight::new(Vec3::ONE, 3.));
    }
    scene
        .add("ground")
        .rotate(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2))
        .with(Mesh::new(Geometry::plane_geometry(80., 80.)?, Vec3::splat(0.6)).as_static());
    let cube = Mesh::new(Geometry::box_geometry(2., 2., 2.)?, Vec3::splat(0.5));
    let blocker = scene.add("blocker").at(-3.7, 2.5, -6.1).with(cube).id();
    Ok((scene, cam, blocker))
}

#[test]
fn a_refused_frame_leaves_no_stale_local_shadow() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let view = support::target(&device, w::TextureFormat::Rgba16Float, SIZE)
        .create_view(&Default::default());
    let rig = Rig {
        device,
        queue,
        view,
    };
    let (mut scene, cam, blocker) = stage(true)?;
    let mut pipe = rig.settled(&mut scene, cam)?;
    scene.transform_mut(blocker)?.position.x = 1.9;
    pipe.capture_extent(&mut scene, cam, SIZE)?;
    let refused = pipe.render_captured_with(
        &rig.queue,
        &mut scene,
        cam,
        &rig.view,
        |_, _| {
            Err(BufferTooLarge {
                required: 1,
                limit: 0,
            }
            .into())
        },
        |_| {},
    );
    assert!(refused.is_err());
    assert_eq!(pipe.extractor.local_shadows.active_count, 1);
    rig.check(&mut pipe, &mut scene, cam, "after a refused frame")
}

#[test]
fn skipped_frames_leave_no_old_shadow() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let view = support::target(&device, w::TextureFormat::Rgba16Float, SIZE)
        .create_view(&Default::default());
    let rig = Rig {
        device,
        queue,
        view,
    };
    for skips in [1, 2] {
        let (mut scene, cam, blocker) = stage(false)?;
        let mut pipe = rig.settled(&mut scene, cam)?;
        for x in [3.5, 3.9].into_iter().skip(2 - skips) {
            scene.transform_mut(blocker)?.position.x = x;
            pipe.capture_extent(&mut scene, cam, SIZE)?;
        }
        rig.check(&mut pipe, &mut scene, cam, &format!("{skips} skipped"))?;
    }
    Ok(())
}

#[test]
fn the_first_instanced_mesh_leaves_no_old_shadow() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let view = support::target(&device, w::TextureFormat::Rgba16Float, SIZE)
        .create_view(&Default::default());
    let rig = Rig {
        device,
        queue,
        view,
    };
    let (mut scene, cam, blocker) = stage(false)?;
    let mut pipe = rig.settled(&mut scene, cam)?;
    scene.transform_mut(blocker)?.position.x = 3.9;
    let speck = Geometry::box_geometry(0.1, 0.1, 0.1)?;
    scene
        .add("crowd")
        .at(0., -50., 0.)
        .with(InstancedMesh::new(speck, Vec3::ONE, 1));
    rig.check(&mut pipe, &mut scene, cam, "first instanced mesh")
}
