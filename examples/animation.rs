//! cargo run --release --example animation --features animation-demo
//! LUNA: a fictional Soviet cosmonaut expedition to Mare Imbrium.
//! Drag to orbit, scroll to zoom, 1/2/3 idle/walk/run, Space jump, A auto, P pause, H HUD.
//! --output luna.png captures the live scene. --reef selects the skin-sharing demo.
//! With the additional `animation-asset` feature, --asset FILE.vanim previews
//! the first primitive and transitions between the first two clips.
//! --benchmark --save measures the live scene headlessly plus spatial queries.
//! Use --reef --benchmark --save for full-rate, throttled and hidden playback.
//! Use --taa to include lit rendering and deformation-aware temporal AA.
#[cfg(feature = "animation-demo")]
#[path = "shared/feedback.rs"]
pub mod feedback;
#[cfg(feature = "animation-demo")]
#[path = "animation/live.rs"]
mod live;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "animation/skin_errors.rs"]
pub mod skin_errors;
use anyhow::{Context, Result};
use std::{f32::consts::TAU, sync::Arc, time::Instant};
use vela::{
    animation::{
        AnimationLod, BonePalette, Channel, Influence, Interpolation, Joint, Local, SurfacePoint,
    },
    collision::{Aabb, Sphere as Collider},
    devtools::{self, json},
    gpu::{self, skinning::*, wgpu as w},
    prelude::*,
};

pub const JOINTS: u32 = 12;
pub const SIZE: [u32; 2] = [960, 540];

pub fn wave(strength: f32) -> Result<Arc<AnimationClip>> {
    let times: [f32; 17] = std::array::from_fn(|i| i as f32 / 8.);
    let mut tracks = Vec::with_capacity(JOINTS as usize + 1);
    for joint in 0..JOINTS {
        let keys = times.map(|t| {
            let angle = strength * (t * TAU * 0.5 - joint as f32 * 0.41).sin();
            Vec4::from_array(Quat::from_rotation_z(angle).to_array())
        });
        tracks.push(AnimationTrack::compress(
            Channel::Rotation,
            joint,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
    }
    tracks.push(AnimationTrack::compress(
        Channel::Weight,
        0,
        Interpolation::Linear,
        &[0., 1., 2.],
        &[Vec4::ZERO, Vec4::X, Vec4::ZERO],
    )?);
    Ok(Arc::new(AnimationClip::new("sway", tracks)))
}

pub fn measure(
    mixer: &mut AnimationMixer,
    skin: &Skin,
    palette: &mut BonePalette,
    lod: AnimationLod,
) -> Result<f64> {
    let mut times = [0.; 9];
    for ns in &mut times {
        let start = Instant::now();
        for _ in 0..10000 {
            let due = mixer.update(1. / 60., lod)?;
            if lod.visible {
                palette.update(skin, due.then_some(&mixer.pose), Mat4::IDENTITY)?;
            }
            std::hint::black_box((&mixer.pose, &palette.current));
        }
        *ns = start.elapsed().as_secs_f64() * 1e5;
    }
    times.sort_by(f64::total_cmp);
    Ok(times[4])
}

pub struct Rig {
    pub mixer: AnimationMixer,
    pub surge: Arc<AnimationClip>,
    pub skin: Skin,
    pub g: Geometry,
    pub influences: Vec<Influence>,
    pub morphs: MorphTargets,
    pub offset: usize,
    pub center: Vec3,
    pub scale: f32,
    pub bounds: Bounds,
}

pub fn reef() -> Result<Rig> {
    let mut skeleton = Skeleton::new(
        (0..JOINTS)
            .map(|i| Joint {
                name: format!("segment {i}"),
                parent: i.checked_sub(1),
                rest: Local {
                    translation: if i == 0 { Vec3::ZERO } else { Vec3::Y * 0.25 },
                    ..Default::default()
                },
            })
            .collect(),
    )?;
    skeleton.weights = vec![0.];
    let skeleton = Arc::new(skeleton);
    let skin = Skin::bind(
        &Pose::new(skeleton.clone()),
        (0..JOINTS).collect(),
        Mat4::IDENTITY,
    )?;
    let mixer = AnimationMixer::new(skeleton, wave(0.06)?)?;
    let surge = wave(0.22)?;
    let g = Geometry::surface(48, 96, |u, v| {
        let (s, c) = (TAU * u).sin_cos();
        let normal = Vec3::new(s, 0., c);
        let radius = 0.055 + 0.15 * (1. - v) + 0.13 * (-((v - 0.9) * 17.).powi(2)).exp();
        let cap = ((1. - v) * 25.).min(1.);
        let n = (normal + Vec3::Y * (1. - cap)).normalize();
        Vertex::new(normal * radius * cap + Vec3::Y * (v * 2.75), n)
    })?;
    let n = g.vertices().len();
    let influences: Vec<_> = g
        .vertices()
        .iter()
        .map(|v| {
            let h = v.position[1] * 4.;
            let i = (h as u16).min(JOINTS as u16 - 2);
            let t = h - i as f32;
            Influence {
                joints: [i, i + 1, 0, 0],
                weights: [1. - t, t, 0., 0.],
            }
        })
        .collect();
    let morphs = MorphTargets {
        vertices: n,
        deltas: g
            .vertices()
            .iter()
            .map(|v| SurfacePoint {
                position: Vec3::new(v.position[0], 0., v.position[2])
                    * 0.9
                    * (v.position[1] / 2.75).powi(4),
                normal: Vec3::ZERO,
            })
            .collect(),
    };
    Ok(Rig {
        mixer,
        surge,
        skin,
        g,
        influences,
        morphs,
        offset: 0,
        center: Vec3::Y * 1.375,
        bounds: Bounds {
            center: Vec3::Y * 1.375,
            half_size: Vec3::splat(3.),
        },
        scale: 1.,
    })
}

#[cfg(feature = "animation-asset")]
pub fn preview(path: &str) -> Result<Rig> {
    use vela::animation::archive::AnimationAsset;
    let asset = AnimationAsset::read(&std::fs::read(path)?)?;
    let mut mesh = asset.meshes.into_iter().next().context("no mesh")?;
    let g = Geometry::try_from(&mesh)?;
    let mut clips = asset.clips.into_iter();
    let first = clips.next().context("no animation")?;
    let surge = clips.next().unwrap_or_else(|| first.clone());
    let mixer = AnimationMixer::new(asset.skeleton, first)?;
    // Bake directly into scene space. Rigid animated nodes are one-joint skins.
    let skin = if let Some(index) = mesh.skin {
        asset
            .skins
            .into_iter()
            .nth(index as usize)
            .context("missing skin")?
    } else {
        mesh.influences = vec![
            Influence {
                joints: [0; 4],
                weights: [1., 0., 0., 0.]
            };
            mesh.vertices.len()
        ];
        Skin {
            joints: vec![mesh.node],
            inverse_bind: vec![Mat4::IDENTITY],
        }
    };
    let mut palette = BonePalette::new(skin.joints.len());
    palette.update(&skin, Some(&mixer.pose), Mat4::IDENTITY)?;
    let mut points = mesh.vertices.clone();
    mesh.morphs
        .apply(mesh.weights(&mixer.pose), &mesh.vertices, &mut points)?;
    let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for (p, influence) in points.into_iter().zip(&mesh.influences) {
        let v = influence.deform(p, &palette.current)?.position;
        min = min.min(v);
        max = max.max(v);
    }
    let center = (min + max) * 0.5;
    let scale = 1.6 / (max - min).max_element().max(1e-5);
    Ok(Rig {
        mixer,
        surge,
        skin,
        bounds: if mesh.envelope.is_some() {
            g.bounds()
        } else {
            // Legacy bundles lack an envelope. Re-bake for accurate culling.
            Bounds {
                center,
                half_size: Vec3::splat(3. / scale),
            }
        },
        g,
        influences: mesh.influences,
        morphs: mesh.morphs,
        offset: mesh.weight_offset as usize,
        center,
        scale,
    })
}

pub fn main() -> Result<()> {
    #[cfg(feature = "animation-demo")]
    if !std::env::args().any(|arg| matches!(arg.as_str(), "--asset" | "--reef" | "--taa")) {
        return live::run();
    }
    #[cfg(not(feature = "animation-demo"))]
    eprintln!(
        "Headless reef mode. Launch the lunar EVA window with: cargo run --release --example animation --features animation-demo"
    );
    let mut args = std::env::args().skip(1);
    let (mut benchmark, mut save) = (false, false);
    let mut output = None;
    #[cfg(feature = "taa")]
    let mut taa = false;
    #[cfg(not(feature = "taa"))]
    let taa = false;
    #[cfg(feature = "animation-asset")]
    let mut asset = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            #[cfg(feature = "animation-asset")]
            "--asset" => asset = Some(args.next().context("expected .vanim path")?),
            #[cfg(feature = "taa")]
            "--taa" => taa = true,
            "--reef" => {}
            "--benchmark" => benchmark = true,
            "--save" => save = true,
            "--output" => output = Some(args.next().context("expected PNG path")?),
            _ => anyhow::bail!("expected --output FILE.png or --benchmark --save"),
        }
    }
    #[cfg(feature = "animation-asset")]
    let rig = if let Some(path) = asset {
        preview(&path)?
    } else {
        reef()?
    };
    #[cfg(not(feature = "animation-asset"))]
    let rig = reef()?;
    let adapter = pollster::block_on(gpu::request_adapter(
        &w::Instance::default(),
        &Default::default(),
    ))?;
    let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
    let [width, height] = SIZE;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("animation"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut basic = (!taa).then(|| {
        (
            gpu::Renderer::new(&device, format, 1),
            gpu::depth_texture(&device, width, height),
        )
    });
    #[cfg(feature = "taa")]
    let mut temporal = taa.then(|| {
        use vela::{
            lighting::{LightingPipeline, STAGE_HDR},
            post::PostSettings,
        };
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 64);
        pipe.settings.stages = STAGE_HDR;
        let mut settings = PostSettings::linear();
        settings.temporal.feedback = 0.9;
        pipe.enable_post(settings);
        pipe
    });
    let Rig {
        skin,
        mut mixer,
        surge,
        g,
        influences,
        morphs,
        offset,
        center,
        scale,
        bounds,
    } = rig;
    let mut palette = BonePalette::new(skin.joints.len());
    let joints = mixer.pose.local.len();
    let n = g.vertices().len();
    let weights = offset..offset + morphs.deltas.len() / n;
    let mut followers = Vec::with_capacity(3);
    let mut errors = skin_errors::SkinErrors::default();
    let mut gpu_skin = GpuSkin::new(
        &device,
        Arc::new(SkinningPipeline::new(&device)),
        SkinSource {
            geometry: &g,
            bounds,
            influences: &influences,
            bones: skin.joints.len(),
            morphs: Some(&morphs),
        },
    )?;
    let mut scene = Scene::new();
    scene.background = Vec3::new(0.01, 0.022, 0.055);
    for (i, tint) in [0x30d9b5u32, 0xff8562, 0x74baff].into_iter().enumerate() {
        let x = i as f32 - 1.;
        let rotation = Quat::from_rotation_y(x * 0.77);
        let p = Vec3::new(x * 1.86, 1.375, -x.abs() * 0.5) - rotation * center * scale;
        followers.push(
            scene
                .add("follower")
                .at(p.x, p.y, p.z)
                .scale(Vec3::splat(scale))
                .rotate(rotation)
                .with(Mesh::new(gpu_skin.geometry.clone(), tint))
                .id(),
        );
    }
    scene
        .add("key")
        .at(2., 4., 4.)
        .with(DirectionalLight::new(Vec3::ONE, 3.));
    scene
        .add("fill")
        .with(HemisphereLight::new(Vec3::ONE, Vec3::splat(0.25), 0.55));
    let camera = scene
        .add("camera")
        .at(0., 2., 5.4)
        .look_at(Vec3::Y * 1.32)
        .with(Camera::perspective(37., 0.1, 50.))
        .id();
    let mut list = RenderList::new();
    let marker = Collider {
        center: Vec3::new(0., 2.55, 0.),
        radius: 0.4,
    };
    let tip = Aabb {
        center: Vec3::ZERO,
        half: Vec3::splat(0.15),
    };
    let model = Mat4::from_scale_rotation_translation(
        Vec3::splat(scale),
        Quat::IDENTITY,
        Vec3::Y * 1.375 - center * scale,
    );
    let mut contacts = 0;
    let frames = if benchmark { 120 } else { 60 };
    let mut start = Instant::now();
    for i in 0..=frames {
        if i == 20 {
            mixer.play(surge.clone(), 0.35);
        }
        mixer.update(1. / 60., AnimationLod::default())?;
        let posed = palette.update(&skin, Some(&mixer.pose), Mat4::IDENTITY);
        if tip
            .attached(&mixer.pose, joints - 1, model)
            .and_then(|b| marker.contact_box(b))
            .is_some()
        {
            contacts += 1;
        }
        let current = &mixer.pose.weights[weights.clone()];
        let posed = posed.and_then(|_| gpu_skin.prepare(&mut scene, &followers, &palette, current));
        errors.note("the reef", posed.map(|_| ()));
        let mut dispatch = |shared: &gpu::SharedGpuScene, encoder: &mut w::CommandEncoder| {
            let sent = gpu_skin.dispatch(
                &device,
                &queue,
                &mut encoder.begin_compute_pass(&Default::default()),
                &gpu::lock_scene(shared).pool,
            );
            errors.note("the reef", sent);
        };
        if let Some((renderer, depth)) = &mut basic {
            list.capture(&mut scene, camera, width, height)?;
            renderer.prepare(&queue, &list, Light::from_scene(&scene), None)?;
            let mut encoder = device.create_command_encoder(&Default::default());
            dispatch(&renderer.scene_gpu, &mut encoder);
            renderer.draw(&mut gpu::begin_pass(
                &mut encoder,
                &view,
                depth,
                scene.background,
            ));
            queue.submit([encoder.finish()]);
        }
        #[cfg(feature = "taa")]
        if let Some(pipe) = &mut temporal {
            pipe.capture_view(&mut scene, camera, &view)?;
            pipe.render_captured_with(
                &queue,
                &mut scene,
                camera,
                &view,
                |pipe, encoder| {
                    dispatch(&pipe.scene_gpu, encoder);
                    Ok(())
                },
                |_| {},
            )?;
            for refused in pipe.take_refused() {
                eprintln!("{refused}");
            }
        }

        if i == 0 {
            device.poll(w::PollType::wait_indefinitely())?;
            start = Instant::now();
        } else if i % 30 == 0 {
            println!(
                "frame {i}: {n} vertices, 3 followers, {contacts} contacts, morph {:.2}",
                current.first().copied().unwrap_or_default()
            );
        }
    }
    device.poll(w::PollType::wait_indefinitely())?;
    errors.finish()?;
    let wall_ms = start.elapsed().as_secs_f64() * 1000. / frames as f64;
    #[cfg(feature = "taa")]
    if let Some(pipe) = temporal {
        list = pipe.list;
    }
    let mut frame =
        devtools::Probe::default().capture_scene(&scene, Time::default(), camera, &list)?;
    frame
        .metric("contacts", contacts)
        .metric("animation_ms", wall_ms);
    if output.is_some() || !benchmark {
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        vela::devtools::readback::read_rgb(&device, &queue, &target, &mut rgb)?;
        frame.pixels(devtools::Image::new(width, height, rgb)?);
        std::fs::write(
            output.as_deref().unwrap_or("animation.png"),
            frame.image.as_ref().context("capture")?.encode()?,
        )?;
    }
    if benchmark {
        let full = measure(&mut mixer, &skin, &mut palette, Default::default())?;
        let lod = measure(
            &mut mixer,
            &skin,
            &mut palette,
            AnimationLod::for_screen_height(24., 0),
        )?;
        let hidden = measure(
            &mut mixer,
            &skin,
            &mut palette,
            AnimationLod::for_screen_height(0., 0),
        )?;
        println!(
            "{full:.1} ns full, {lod:.1} ns quarter rate, {hidden:.1} ns hidden, {wall_ms:.3} ms/frame"
        );
        report::save_section(report::SaveRequest {
            info: &adapter.get_info(),
            resolution: SIZE,
            key: if taa { "animation_taa" } else { "animation" },
            payload: json!({"resolution":SIZE,"frames":frames,"wall_ms":wall_ms,"full_ns":full,"lod_ns":lod,"hidden_ns":hidden,"joints":joints,"vertices":n}),
            explicit_path: None,
            save_auto: save,
        })?;
    }
    Ok(())
}
