//! Review probes for ed7fd4cbb. Each test states the expected value; a failure is a finding.
#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
use crate::support;
use anyhow::{Context, Result};
use vela::{
    gpu::{self, Renderer, wgpu as w},
    prelude::*,
};

pub const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;

pub fn changed(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| p != q)
        .count()
}

pub struct Stage {
    pub scene: Scene,
    pub cam: vela::scene::Object,
    pub floor: vela::scene::Object,
    pub post: vela::scene::Object,
}

pub fn stage() -> Result<Stage> {
    let mut scene = Scene::new();
    scene.background = Vec3::ZERO;
    scene
        .add("amb")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 0.2));
    scene
        .add("sun")
        .at(3., 6., 3.)
        .with(DirectionalLight::new(Vec3::ONE, 2.).with_shadows(true));
    let cam = scene
        .add("cam")
        .at(0., 6., 7.)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(45., 0.1, 60.))
        .id();
    let mut floor = Mesh::new(Geometry::box_geometry(6., 0.2, 6.)?, Vec3::splat(0.8));
    floor.cast_shadows = false;
    let floor = scene.add("floor").at(0., -0.5, 0.).with(floor).id();
    let post = scene
        .add("post")
        .at(0., 0.5, 0.)
        .with(Mesh::new(Geometry::box_geometry(0.8, 1.8, 0.8)?, Vec3::splat(0.8)))
        .id();
    Ok(Stage { scene, cam, floor, post })
}

pub struct Shot {
    pub device: w::Device,
    pub queue: w::Queue,
    pub color: w::Texture,
}

impl Shot {
    pub fn new(device: &w::Device, queue: &w::Queue, size: [u32; 2]) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            color: support::target(device, FORMAT, size),
        }
    }
    pub fn take(&self, r: &mut Renderer, s: &mut Scene, cam: vela::scene::Object) -> Result<Vec<u8>> {
        r.render(&self.queue, s, cam, &self.color.create_view(&Default::default()))?;
        support::read_pixels(&self.device, &self.queue, &self.color)
    }
}

/// Shadow cache left off: only the default path of `render`.
#[test]
fn new_receiver_moves_with_cache_off() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [128, 128]);
    let Stage { mut scene, cam, floor, .. } = stage()?;
    let mut kept = Renderer::new(&device, FORMAT, 256);
    // The floor starts far off, so the first light box is fitted around both.
    scene.transform_mut(floor)?.position = Vec3::new(0., -0.5, 0.);
    let mut sizes = Vec::with_capacity(3);
    for at in [Vec3::new(0., -0.5, 0.), Vec3::new(-2., -3.5, -2.), Vec3::new(-8., -12., -8.)] {
        scene.transform_mut(floor)?.position = at;
        let old = shot.take(&mut kept, &mut scene, cam)?;
        let mut fresh = Renderer::new(&device, FORMAT, 256);
        let new = shot.take(&mut fresh, &mut scene, cam)?;
        let same = kept.shadow_list.view_projection() == fresh.shadow_list.view_projection();
        println!("floor at {at}: {} pixels differ, same light box: {same}", changed(&old, &new));
        sizes.push(changed(&old, &new));
    }
    assert_eq!(sizes, [0; 3], "pixels against a fresh renderer, shadow cache off");
    Ok(())
}

pub fn against_fresh(
    shot: &Shot,
    kept: &mut Renderer,
    scene: &mut Scene,
    cam: vela::scene::Object,
) -> Result<usize> {
    let cached = shot.take(kept, scene, cam)?;
    kept.invalidate_shadow_cache();
    Ok(changed(&cached, &shot.take(kept, scene, cam)?))
}

#[test]
fn old04_shadow_cache_edits() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [128, 128]);
    let Stage { mut scene, cam, floor, post } = stage()?;
    let mut kept = Renderer::new(&device, FORMAT, 256);
    kept.set_shadow_cache(true);
    let first = shot.take(&mut kept, &mut scene, cam)?;
    let second = shot.take(&mut kept, &mut scene, cam)?;
    let mut out = vec![("still scene", changed(&first, &second))];
    assert_eq!(kept.shadow_cache.hits, 1);
    scene.transform_mut(post)?.position = Vec3::new(1., 0.5, 0.);
    out.push(("post moved", against_fresh(&shot, &mut kept, &mut scene, cam)?));
    scene.transform_mut(floor)?.position = Vec3::new(-1., -2.5, -1.);
    out.push(("receiver moved", against_fresh(&shot, &mut kept, &mut scene, cam)?));
    scene.set_visible(post, false)?;
    out.push(("post hidden", against_fresh(&shot, &mut kept, &mut scene, cam)?));
    scene.set_visible(post, true)?;
    out.push(("post shown", against_fresh(&shot, &mut kept, &mut scene, cam)?));
    if let Some(m) = scene.get_mut::<Mesh>(post) {
        m.shadow_geometry = Some(Geometry::box_geometry(2., 1.8, 0.2)?);
    }
    out.push(("shadow proxy", against_fresh(&shot, &mut kept, &mut scene, cam)?));
    println!("{out:?}");
    assert!(out.iter().all(|(_, n)| *n == 0), "{out:?}");
    Ok(())
}

/// `render` fails after the cache was marked valid: the pass was never submitted.
#[cfg(feature = "clouds")]
#[test]
fn new_failed_frame_keeps_cache_invalid() -> Result<()> {
    use vela::cloud::{CloudSphere, SphereCloud};
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [128, 128]);
    let Stage { mut scene, cam, post, .. } = stage()?;
    let ball = CloudSphere::new(Vec3::ZERO, 0.2, Material::default());
    scene
        .add("cloud")
        .at(2., 1., 0.)
        .with(SphereCloud::from_spheres(vec![ball]));
    let mut kept = Renderer::new(&device, FORMAT, 256);
    kept.set_shadow_cache(true);
    shot.take(&mut kept, &mut scene, cam)?;
    scene.transform_mut(post)?.position = Vec3::new(1.5, 0.5, 0.);
    let limit = kept.cloud.as_ref().context("no cloud")?.max_tiles;
    if let Some(cloud) = &mut kept.cloud {
        cloud.max_tiles = u32::MAX;
    }
    assert!(shot.take(&mut kept, &mut scene, cam).is_err());
    if let Some(cloud) = &mut kept.cloud {
        cloud.max_tiles = limit;
    }
    let hits = kept.shadow_cache.hits;
    let wrong = against_fresh(&shot, &mut kept, &mut scene, cam)?;
    println!("hits {} -> {}, {wrong} pixels wrong", hits, kept.shadow_cache.hits);
    assert_eq!(wrong, 0, "pixels of the frame after a failed one");
    Ok(())
}

/// The public `prepare` + `draw_shadows` pair writes the same map.
#[test]
fn new_manual_shadow_pass_between_renders() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [128, 128]);
    let Stage { mut scene, cam, .. } = stage()?;
    let mut kept = Renderer::new(&device, FORMAT, 256);
    kept.set_shadow_cache(true);
    shot.take(&mut kept, &mut scene, cam)?;
    let mut list = RenderList::new();
    list.capture(&mut scene, cam, 128, 128)?;
    let mut casters = RenderList::new();
    let other = Vec3::new(-4., 3., 1.).normalize();
    assert!(gpu::build_auto_shadow_view(&mut casters, &scene, &list, other, 0., 256));
    let light = vela::view::Light::from_scene(&scene);
    kept.prepare(&queue, &list, light, Some(&casters))?;
    let mut encoder = device.create_command_encoder(&Default::default());
    kept.draw_shadows(&mut encoder);
    queue.submit([encoder.finish()]);
    let wrong = against_fresh(&shot, &mut kept, &mut scene, cam)?;
    assert_eq!(wrong, 0, "pixels after a manual shadow pass");
    Ok(())
}

/// Which bind group an Equal pipeline can use inside the opaque hook.
#[cfg(feature = "texture-rgba8")]
#[test]
fn old01_equal_hook_shares_the_frame_group() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [64, 64]);
    let view = shot.color.create_view(&Default::default());
    let shader = vela::shader::create_checked_shader_module(&device, None, gpu::SHADER);
    let mut bad = Vec::with_capacity(4);
    for textured in [false, true] {
        let Stage { mut scene, cam, .. } = stage()?;
        let mut r = if textured {
            Renderer::with_textures(&device, FORMAT, 256, white(&device, &queue)?)
        } else {
            Renderer::new(&device, FORMAT, 256)
        };
        for shared in [false, true] {
            let scope = device.push_error_scope(w::ErrorFilter::Validation);
            let frame = r.main.get_bind_group_layout(0);
            let layout = shared.then(|| {
                device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[Some(&frame)],
                    immediate_size: 0,
                })
            });
            let equal = gpu::scene_pipeline_with(
                &device,
                &shader,
                gpu::ScenePipelineSpec {
                    format: Some(FORMAT),
                    layout: layout.as_ref(),
                    depth_compare: Some(w::CompareFunction::Equal),
                    depth_write: Some(false),
                    ..Default::default()
                },
            );
            r.render_with_opaque_hook(&queue, &mut scene, cam, &view, |pass, ctx| {
                pass.set_pipeline(&equal);
                pass.set_bind_group(0, ctx.group, &[]);
                let gpu = gpu::lock_scene(ctx.scene_gpu);
                ctx.color.draw(pass, &gpu.pool);
            })?;
            if let Some(e) = pollster::block_on(scope.pop()) {
                bad.push(format!("textured {textured}, layout of main {shared}: {e}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
    Ok(())
}

#[cfg(feature = "texture-rgba8")]
pub fn maps(device: &w::Device, queue: &w::Queue, bytes: &[u8]) -> Result<vela::texture::Texture> {
    use vela::texture::{SamplerConfig, Texture, TextureLayout};
    let nearest = SamplerConfig {
        mag_filter: w::FilterMode::Nearest,
        min_filter: w::FilterMode::Nearest,
        ..Default::default()
    };
    let layout = TextureLayout {
        size: w::Extent3d { width: 2, height: 4, depth_or_array_layers: 1 },
        format: FORMAT,
        mip_count: 1,
    };
    Ok(Texture::upload_with_sampler(device, queue, layout, &[bytes], nearest.create(device))?)
}

#[cfg(feature = "texture-rgba8")]
pub fn white(device: &w::Device, queue: &w::Queue) -> Result<vela::texture::Texture> {
    maps(device, queue, &[255; 32])
}

#[cfg(feature = "texture-rgba8")]
#[test]
fn old03_public_textured_module() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shader = vela::shader::create_checked_shader_module(&device, None, gpu::textures::SHADER);
    let scope = device.push_error_scope(w::ErrorFilter::Validation);
    Renderer::with_textured_shader(
        &device,
        FORMAT,
        1,
        white(&device, &queue)?,
        gpu::GpuScene::shared(&device),
        &shader,
    );
    let error = pollster::block_on(scope.pop()).map(|e| e.to_string());
    assert!(error.is_none(), "{error:?}");
    Ok(())
}

#[cfg(feature = "forward-ao")]
#[test]
fn old06_ao_with_hooks_and_two_encodes() -> Result<()> {
    use gpu::forward_ao::{ForwardAoDraw, ForwardAoOptions, ForwardAoPass};
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [64, 64]);
    let view = shot.color.create_view(&Default::default());
    let Stage { mut scene, cam, .. } = stage()?;
    let mut r = Renderer::new(&device, FORMAT, 1);
    let plain = shot.take(&mut r, &mut scene, cam)?;
    let options = ForwardAoOptions { radius: 0.6, ..Default::default() };
    r.set_forward_ao(Some(options));
    let ao = shot.take(&mut r, &mut scene, cam)?;
    println!("AO changes {} pixels", changed(&plain, &ao));
    r.render_with_opaque_hook(&queue, &mut scene, cam, &view, |_, _| {})?;
    let hooked = support::read_pixels(&device, &queue, &shot.color)?;
    assert_eq!(changed(&ao, &hooked), 0, "AO with an empty opaque hook");
    r.set_forward_ao(None);
    let pass = ForwardAoPass::new(&device, FORMAT);
    r.render_with_post_opaque_hook(&queue, &mut scene, cam, &view, |encoder, ctx| {
        for strength in [1., 0.] {
            pass.encode(ForwardAoDraw {
                device: ctx.device,
                queue: ctx.queue,
                encoder: &mut *encoder,
                target: ctx.target,
                depth: ctx.depth,
                size: ctx.target_size,
                view: ctx.list.view,
                projection: ctx.list.projection,
                sun_dir: ctx.light.direction,
                options: ForwardAoOptions {
                    strength: options.strength * strength,
                    contact_strength: options.contact_strength * strength,
                    ..options
                },
            });
        }
    })?;
    let twice = support::read_pixels(&device, &queue, &shot.color)?;
    println!(
        "two encodes: {} pixels off the AO frame, {} off the plain one",
        changed(&ao, &twice),
        changed(&plain, &twice)
    );
    assert_eq!(changed(&ao, &twice), 0, "a neutral second encode");
    Ok(())
}

/// An empty flat floor has nothing to occlude it.
#[cfg(feature = "forward-ao")]
#[test]
fn new_ao_leaves_a_flat_floor() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let shot = Shot::new(&device, &queue, [128, 128]);
    let Stage { mut scene, cam, post, .. } = stage()?;
    scene.remove(post)?;
    let mut worst = Vec::with_capacity(3);
    for (from, sun) in [(Vec3::new(0., 6., 7.), 6.), (Vec3::new(0., 0.2, 6.), 6.), (Vec3::new(0., 1., 6.), 0.4)] {
        scene.transform_mut(cam)?.position = from;
        scene.transform_mut(cam)?.look_at(Vec3::new(0., -0.4, 0.), Vec3::Y);
        scene.add("sun2").at(3., sun, 3.);
        let mut r = Renderer::new(&device, FORMAT, 1);
        let plain = shot.take(&mut r, &mut scene, cam)?;
        r.set_forward_ao(Some(Default::default()));
        let ao = shot.take(&mut r, &mut scene, cam)?;
        let drop = plain.iter().zip(&ao).map(|(a, b)| a.abs_diff(*b)).max();
        worst.push((from, changed(&plain, &ao), drop));
    }
    println!("{worst:?}");
    assert!(worst.iter().all(|(_, _, d)| d.is_some_and(|d| d <= 2)), "{worst:?}");
    Ok(())
}

#[test]
fn oldp2_render_into_a_mip() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let texture = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: w::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
        mip_level_count: 2,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: FORMAT,
        usage: w::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = texture.create_view(&w::TextureViewDescriptor {
        base_mip_level: 1,
        mip_level_count: Some(1),
        ..Default::default()
    });
    let Stage { mut scene, cam, .. } = stage()?;
    let mut r = Renderer::new(&device, FORMAT, 1);
    let mut errors = Vec::with_capacity(2);
    for hook in [false, true] {
        let scope = device.push_error_scope(w::ErrorFilter::Validation);
        if hook {
            r.render_with_opaque_hook(&queue, &mut scene, cam, &view, |_, _| {})?;
        } else {
            r.render(&queue, &mut scene, cam, &view)?;
        }
        if let Some(e) = pollster::block_on(scope.pop()) {
            errors.push(format!("hook {hook}: {e}"));
        }
    }
    assert!(errors.is_empty(), "{errors:#?}");
    Ok(())
}

/// Three points in a line: the joint must be as bright as the middle of a segment.
#[cfg(feature = "hud")]
#[test]
fn new_translucent_polyline_joint() -> Result<()> {
    let Some(lease) = support::lease() else { return Ok(()) };
    let (device, queue, _pipelines) = lease.open()?;
    let format = w::TextureFormat::Rgba8Unorm;
    let target = support::target(&device, format, [64, 64]);
    let view = target.create_view(&Default::default());
    let mut hud = vela::hud::Hud::with_depth_format(&device, format, None);
    hud.begin(64, 64);
    hud.polyline(&[[8., 32.], [32., 32.], [56., 32.]], 10., [255, 255, 255, 128]);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        hud.draw_without_depth(&device, &queue, &mut pass);
    }
    queue.submit([encoder.finish()]);
    let px = support::read_pixels(&device, &queue, &target)?;
    let at = |x: usize| px[(32 * 64 + x) * 4];
    assert_eq!(at(32), at(20), "joint against the middle of a segment, alpha 128");
    Ok(())
}

#[cfg(all(feature = "pbr-hooks", feature = "pbr-glass", feature = "texture-rgba8"))]
pub mod hooks {
    use super::*;
    use gpu::pbr::{ForwardPbrHookSpec, PbrPipelines, compile_forward_pbr_hooks};
    use vela::texture::{AlphaMode, MaterialTable, PbrMaterial, Wrap};

    pub fn front() -> Result<(Scene, vela::scene::Object, vela::scene::Object)> {
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        scene
            .add("hemi")
            .with(HemisphereLight::new(Vec3::ONE, Vec3::ONE, 0.6));
        scene
            .add("sun")
            .at(0., 0., 10.)
            .with(DirectionalLight::new(Vec3::ONE, 1.).with_shadows(false));
        let cam = scene
            .add("cam")
            .at(0., 0., 5.)
            .with(Camera::orthographic(2., 0.1, 20.))
            .id();
        let pane = Geometry::plane_geometry(1.5, 1.5)?.with_uvs(vec![
            [0., 0.],
            [1., 0.],
            [1., 1.],
            [0., 1.],
        ])?;
        let pane = scene
            .add("pane")
            .with(Mesh::new(pane, Vec3::ONE).with_material_id(0))
            .id();
        Ok((scene, cam, pane))
    }

    pub fn center(
        device: &w::Device,
        queue: &w::Queue,
        body: &str,
        entry: PbrMaterial,
    ) -> Result<[u8; 4]> {
        let glsl = format!("void app_forward_surface(inout ForwardSurface s) {{ {body} }}");
        let compiled = compile_forward_pbr_hooks(ForwardPbrHookSpec {
            glsl: &glsl,
            surface_hook: true,
            transmittance_hook: false,
            app_bindings: &[],
        })?;
        let (pipes, _) = PbrPipelines::with_hooks(device, FORMAT, false, &compiled);
        let table = MaterialTable::new(white(device, queue)?, vec![entry]);
        let mut r = Renderer::with_materials_and_pipelines(
            device,
            1,
            table,
            &pipes,
            gpu::GpuScene::shared(device),
        )?;
        let (mut scene, cam, _) = front()?;
        let shot = Shot::new(device, queue, [64, 64]);
        let px = shot.take(&mut r, &mut scene, cam)?;
        let at = (32 * 64 + 32) * 4;
        Ok([px[at], px[at + 1], px[at + 2], px[at + 3]])
    }

    pub const GREEN: &str = "s.base_color = vec3(0.0, 1.0, 0.0); s.metallic = 0.0;";

    /// The mapped sampler wraps by default. A table with `Clamp` needs the other pipelines.
    #[test]
    fn new_wrapping_table_keeps_the_hooks() -> Result<()> {
        let Some(lease) = support::lease() else { return Ok(()) };
        let (device, queue, _pipelines) = lease.open()?;
        let repeat = PbrMaterial { base_map: Some(0), ..Default::default() };
        let clamp = PbrMaterial { wrap: [Wrap::Clamp; 2], ..repeat };
        let a = center(&device, &queue, GREEN, repeat)?;
        let b = center(&device, &queue, GREEN, clamp)?;
        assert_eq!(a, b, "a green surface hook with Repeat and with Clamp");
        Ok(())
    }

    /// Old 7 under the new API: what a hook can change on glass.
    #[test]
    fn old07_surface_hook_on_glass() -> Result<()> {
        let Some(lease) = support::lease() else { return Ok(()) };
        let (device, queue, _pipelines) = lease.open()?;
        let of = |alpha, opacity| PbrMaterial {
            base_map: Some(0),
            alpha,
            opacity,
            ..Default::default()
        };
        let mut bad = Vec::with_capacity(4);
        for (name, body) in [
            ("base color", GREEN),
            ("emission", "s.emission = vec3(0.0, 12.0, 0.0);"),
            ("opacity", "s.opacity = 1.0;"),
        ] {
            for (kind, alpha) in [("glass", AlphaMode::Glass), ("blend", AlphaMode::Blend)] {
                let before = center(&device, &queue, "", of(alpha, 0.2))?;
                let after = center(&device, &queue, body, of(alpha, 0.2))?;
                println!("{name} on {kind}: {before:?} -> {after:?}");
                if before == after {
                    bad.push(format!("{name} on {kind}: stays {after:?}"));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
        Ok(())
    }

    /// Old 5: phases with hook pipelines, from the first frame and when they appear later.
    #[cfg(feature = "instance-uv-phase")]
    #[test]
    fn old05_phase_with_hooks() -> Result<()> {
        use vela::{glam::{Affine3A, Vec2}, three::InstancedMesh};
        let Some(lease) = support::lease() else { return Ok(()) };
        let (device, queue, _pipelines) = lease.open()?;
        let mut bytes = [[20u8, 240, 20, 255]; 8];
        bytes[..4].fill([240, 20, 20, 255]);
        let mut seen = Vec::with_capacity(4);
        for hooked in [false, true] {
            for late in [false, true] {
                let table = MaterialTable::new(
                    maps(&device, &queue, bytes.as_flattened())?,
                    vec![PbrMaterial { base_map: Some(0), ..Default::default() }],
                );
                let mut r = if hooked {
                    let compiled = compile_forward_pbr_hooks(ForwardPbrHookSpec {
                        glsl: "void app_forward_surface(inout ForwardSurface s) {}",
                        surface_hook: true,
                        transmittance_hook: false,
                        app_bindings: &[],
                    })?;
                    let (pipes, _) = PbrPipelines::with_hooks(&device, FORMAT, false, &compiled);
                    let shared = gpu::GpuScene::shared(&device);
                    Renderer::with_materials_and_pipelines(&device, 1, table, &pipes, shared)?
                } else {
                    Renderer::with_materials(&device, FORMAT, 1, table)?
                };
                let (mut scene, cam, pane) = front()?;
                scene.remove(pane)?;
                let quad = Geometry::plane_geometry(0.9, 0.9)?.with_uvs(vec![
                    [0., 0.],
                    [0.5, 0.],
                    [0.5, 0.25],
                    [0., 0.25],
                ])?;
                let mut im = InstancedMesh::new(quad, Material::default(), 2);
                im.mesh = im.mesh.with_material_id(0);
                im.set_matrix_at(0, Affine3A::from_translation(Vec3::new(-0.5, 0., 0.)));
                im.set_matrix_at(1, Affine3A::from_translation(Vec3::new(0.5, 0., 0.)));
                if !late {
                    im.set_uv_phase_at(1, Vec2::new(0., 0.5));
                }
                let many = scene.add("many").with(im).id();
                let shot = Shot::new(&device, &queue, [64, 64]);
                shot.take(&mut r, &mut scene, cam)?;
                if late && let Some(im) = scene.get_mut::<InstancedMesh>(many) {
                    im.set_uv_phase_at(1, Vec2::new(0., 0.5));
                }
                shot.take(&mut r, &mut scene, cam)?;
                let px = support::read_texel::<4>(&device, &queue, &shot.color, [48, 32])?;
                seen.push((hooked, late, px));
            }
        }
        println!("{seen:?}");
        assert!(seen.iter().all(|(_, _, p)| p[1] > p[0]), "(hooks, late, pixel): {seen:?}");
        Ok(())
    }
}

/// Old 1 without `instance-uv-phase`: this file is built with every other feature.
#[cfg(all(feature = "texture-rgba8", not(feature = "instance-uv-phase")))]
#[test]
fn old01_without_uv_phase_is_covered() {
    assert!(!cfg!(feature = "instance-uv-phase"));
}
