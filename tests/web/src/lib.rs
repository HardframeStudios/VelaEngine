//! The page of the Chrome check: draws a lit scene through [`LightingPipeline`] with
//! DevTools attached, reads the pixels back and says what is wrong with them.
#![cfg(target_arch = "wasm32")]
mod baked;
use std::{
    sync::{Arc, Mutex, PoisonError, mpsc},
    time::Duration,
};
use vela::{
    asset::light::{
        AssetLight, BakedSurface, LightContent, LightEncoding, LightGroup, LightLayer, LightMap,
        LightStream, pack_rgb9e5,
    },
    devtools::Inspector,
    gpu::{self, wgpu as w},
    lighting::{
        LightingPipeline, STAGE_HDR,
        baked::{BakedGroup, BakedLight},
    },
    prelude::*,
    shader::gpu_bridge::stalls,
    texture::TextureLayout,
};
use wasm_bindgen::prelude::*;

#[cfg(feature = "costs")]
pub mod costs;
pub mod cutouts;
pub mod effects;
pub mod environments;
pub mod mirrored;
pub mod transparent;

pub const SIZE: u32 = 64;
pub const FRAMES: u32 = 4;
pub const FRAME_GAP_MS: i32 = 5;
/// Headless Chrome answers `None` while its GPU process still starts.
const ADAPTER_TRIES: u32 = 20;
const ADAPTER_RETRY_MS: i32 = 100;
/// The first read-back waits for the driver to compile every pipeline.
const READ_BACK_MS: u32 = 50_000;
const POLL_MS: i32 = 2;
/// Brightest and darkest a channel may be to count as off and as lit.
const DARK: u8 = 8;
pub const LIT: u8 = 150;

/// Counts the pipelines the browser is told to create at once, and returns the counter.
/// It wraps the methods of the prototype, below what the engine replaces on a device.
const COUNT_BUILDS: &str = "
    let built = 0;
    for (const name of ['createRenderPipeline', 'createComputePipeline']) {
        const create = GPUDevice.prototype[name];
        GPUDevice.prototype[name] = function (descriptor) {
            built += 1;
            return create.call(this, descriptor);
        };
    }
    return () => built;
";

type Checked<T> = Result<T, String>;

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

async fn sleep(ms: i32) -> Checked<()> {
    let window = web_sys::window().ok_or("no window")?;
    let promise = js_sys::Promise::new(&mut |resolve, reject| {
        if window
            .set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, ms)
            .is_err()
        {
            let _ = reject.call0(&JsValue::NULL);
        }
    });
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map(drop)
        .map_err(|_| "setTimeout failed".into())
}

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|panic| {
        web_sys::console::error_1(&panic.to_string().into());
    }));
}

/// Resolves to a description of what was drawn, rejects with what is wrong.
#[wasm_bindgen]
pub async fn check() -> Result<String, JsValue> {
    draw().await.map_err(JsValue::from)
}

pub async fn adapter() -> Checked<w::Adapter> {
    let mut descriptor = w::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = w::Backends::BROWSER_WEBGPU;
    let instance = w::Instance::new(descriptor);
    let options = w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    };
    let mut last = String::new();
    for _ in 0..ADAPTER_TRIES {
        match instance.request_adapter(&options).await {
            Ok(adapter) => return Ok(adapter),
            Err(error) => last = text(error),
        }
        sleep(ADAPTER_RETRY_MS).await?;
    }
    Err(format!("no WebGPU adapter: {last}"))
}

pub async fn read_back(
    device: &w::Device,
    queue: &w::Queue,
    texture: &w::Texture,
) -> Checked<Vec<u8>> {
    let stride = (SIZE * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("read-back"),
        size: u64::from(stride) * u64::from(SIZE),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    let (send, mapped) = mpsc::channel();
    buffer.slice(..).map_async(w::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    let asked = vela_time::Instant::now();
    loop {
        match mapped.try_recv() {
            Ok(result) => break result.map_err(text)?,
            Err(_) if asked.elapsed() > Duration::from_millis(READ_BACK_MS.into()) => {
                return Err("the GPU did not finish the frame".into());
            }
            Err(_) => sleep(POLL_MS).await?,
        }
    }
    let rows = buffer.slice(..).get_mapped_range().map_err(text)?;
    Ok(rows
        .chunks_exact(stride as usize)
        .flat_map(|row| &row[..SIZE as usize * 4])
        .copied()
        .collect())
}

/// Two white panels in the upper half that the sun does not light: the left one takes green
/// from a light map, the right one blue by vertex. Returns the panels.
pub fn bake(
    scene: &mut Scene,
    pipe: &mut LightingPipeline,
    device: &w::Device,
    queue: &w::Queue,
) -> Checked<[Object; 2]> {
    let panel = Geometry::plane_geometry(1., 1.).map_err(text)?;
    let count = panel.vertices().len();
    let panel = panel
        .with_light_uvs(vec![[u16::MAX / 2; 2]; count])
        .map_err(text)?;
    let mut light = AssetLight::default();
    light.layers.push(LightLayer {
        contains: LightContent(LightContent::SUN.0 | LightContent::SKY.0),
        map: Some(LightMap {
            file: "green".into(),
            size: 1,
            encoding: LightEncoding::Linear,
        }),
        ..Default::default()
    });
    light.streams.push(LightStream {
        geometry: 1,
        planes: vec![Some(vec![pack_rgb9e5([0., 0., 4.]); count].into())],
    });
    let light = Arc::new(light);
    let layout = TextureLayout {
        size: w::Extent3d::default(),
        format: w::TextureFormat::Rgba16Float,
        mip_count: 1,
    };
    let green = [0., 4., 0., 1.].map(|c| vela::simd::f32_to_f16(c).to_le_bytes());
    pipe.baked
        .load_map(device, queue, (&light, 1), layout, &[green.as_flattened()])
        .map_err(text)?;
    let active = LightGroup::new(&[(1, 1.)]).ok_or("no group")?;
    let group = scene.add("baked").with(BakedGroup { light, active }).id();
    let map = BakedSurface::Maps {
        rect: [0., 0., 1., 1.],
        texels_per_metre: 1.,
    };
    Ok(
        [(-1., map), (1., BakedSurface::Vertices { stream: 1 })].map(|(x, surface)| {
            let white = Material {
                roughness: 1.,
                ..Default::default()
            };
            scene
                .add("lit by a bake")
                .at(x, 1.2, 0.)
                .with(Mesh::new(panel.clone(), white))
                .with(BakedLight::new(group, surface))
                .id()
        }),
    )
}

pub async fn draw() -> Checked<String> {
    let built: js_sys::Function = js_sys::Function::new_no_args(COUNT_BUILDS)
        .call0(&JsValue::NULL)
        .ok()
        .and_then(|counter| counter.dyn_into().ok())
        .ok_or("cannot count pipelines")?;
    let adapter = adapter().await?;
    // What WebGPU promises on every device, not what this one offers.
    let promised = w::Limits::default();
    let mut descriptor = gpu::device_descriptor(&adapter);
    descriptor
        .required_limits
        .max_sampled_textures_per_shader_stage = promised.max_sampled_textures_per_shader_stage;
    descriptor
        .required_limits
        .max_storage_buffers_per_shader_stage = promised.max_storage_buffers_per_shader_stage;
    let (device, queue) = adapter.request_device(&descriptor).await.map_err(text)?;
    let errors = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&errors);
    device.on_uncaptured_error(Arc::new(move |error| {
        sink.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(error.to_string());
    }));

    let format = w::TextureFormat::Rgba8Unorm;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("frame"),
        size: w::Extent3d {
            width: SIZE,
            height: SIZE,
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
    let mut pipe = LightingPipeline::new(&device, &queue, format, SIZE, SIZE, 64);

    // A panel glowing red on the left, a plain one on the right that only the sun lights,
    // black above both.
    let mut app = App::new();
    let scene = &mut app.world.scene;
    scene.background = Vec3::ZERO;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::orthographic(4., 0.1, 10.))
        .id();
    let panel = Geometry::plane_geometry(1.5, 2.).map_err(text)?;
    scene
        .add("glow")
        .at(-1., -0.5, 0.)
        .with(Mesh::new(panel.clone(), Material::glow(Vec3::X * 4.)));
    scene
        .add("lit")
        .at(1., -0.5, 0.)
        .with(Mesh::new(panel, Material::default()));
    scene
        .add("sun")
        .at(0., 0., 5.)
        .with(DirectionalLight::new(Vec3::ONE, 6.));
    let baked = bake(scene, &mut pipe, &device, &queue)?;
    app.add_system(Stage::Update, |_| {});

    // Only what the frame needs is compiled, and the frames compile nothing themselves.
    pipe.frame_pipelines(&app.world.scene).compile().await;
    if pipe.pipelines().pending() == 0 {
        return Err("the first frame waited for every pipeline".into());
    }

    let mut inspector = Inspector::new(FRAMES as usize);
    let mut clock = vela_time::Clock::new();
    clock.start();
    for _ in 0..FRAMES {
        let dt = Duration::from_secs_f32(clock.get_delta());
        inspector
            .update(&mut app, dt, |app, probe| {
                probe.capture(&app.world, camera, &pipe.list)
            })
            .map_err(text)?;
        pipe.render(&queue, &mut app.world.scene, camera, &view)
            .map_err(text)?;
        sleep(FRAME_GAP_MS).await?;
    }
    let ran = clock.get_elapsed_time();
    let slept = (FRAMES * FRAME_GAP_MS as u32) as f32 / 1000.;
    if ran < slept * 0.9 {
        return Err(format!("the clock counted {ran} s over {slept} s"));
    }

    let pixels = read_back(&device, &queue, &target).await?;
    let drawn = judge(&pixels, true).map_err(|wrong| {
        let errors = errors.lock().unwrap_or_else(PoisonError::into_inner);
        format!("{wrong}. WebGPU errors: {}", errors.join("; "))
    })?;

    // The rest compiles behind the frames. Then another path needs no build either.
    pipe.pipelines().compile_each().await;
    if pipe.pipelines().pending() != 0 {
        return Err("a pipeline is still missing".into());
    }
    let raw: &JsValue = device.as_webgpu().ok_or("not WebGPU")?.as_ref();
    let own = js_sys::Object::keys(raw.unchecked_ref::<js_sys::Object>());
    if own.length() != 0 {
        return Err(format!("the device object keeps {own:?}"));
    }
    let environments = environments::check(&mut pipe, &device, &queue, &target).await?;
    // Baked light needs the stage that goes now.
    for panel in baked {
        app.world.scene.take::<BakedLight>(panel);
    }
    pipe.settings.set_stage(STAGE_HDR, false);
    pipe.render(&queue, &mut app.world.scene, camera, &view)
        .map_err(text)?;
    judge(&read_back(&device, &queue, &target).await?, false)
        .map_err(|error| format!("without HDR: {error}"))?;
    let baked = baked::baked(&device, &queue, &target).await;
    if stalls() != 0 {
        return Err(format!(
            "the frames stopped to build {} pipelines",
            stalls()
        ));
    }

    effects::check(&device, &queue, &target).await?;
    if stalls() != 0 {
        return Err(format!(
            "a frame with post, glass and a HUD stopped to build {} pipelines",
            stalls()
        ));
    }

    let [mirrors, plain] = transparent::check(&device, &queue, &target).await?;
    if stalls() != 0 {
        return Err(format!(
            "a transparent surface stopped the frame to build {} pipelines",
            stalls()
        ));
    }

    let copy = mirrored::check(&device, &queue, &target).await?;
    if stalls() != 0 {
        return Err(format!(
            "a mirrored map stopped the frame to build {} pipelines",
            stalls()
        ));
    }

    let apart = cutouts::check(&device, &queue, &target).await?;
    if stalls() != 0 {
        return Err(format!(
            "a cutout stopped the frame to build {} pipelines",
            stalls()
        ));
    }

    let errors = errors.lock().unwrap_or_else(PoisonError::into_inner);
    if !errors.is_empty() {
        return Err(format!("WebGPU errors: {}", errors.join("; ")));
    }
    let baked = baked?;
    let built = built.call0(&JsValue::NULL).ok().and_then(|n| n.as_f64());
    if built != Some(0.) {
        return Err(format!("the browser built {built:?} pipelines at once"));
    }

    let software = adapter.get_info().device_type == w::DeviceType::Cpu;
    let renderer = if software { "software" } else { "GPU" };
    Ok(format!(
        "{drawn}, {environments}, puddle with SSR {mirrors:?}, without {plain:?}, mirrored map {copy:?}, solid apart from cutouts after {apart} frames on {renderer}"
    ))
}

/// Says what is in the picture, or that it is not the scene. `baked`: with the light of [`bake`].
pub fn judge(pixels: &[u8], baked: bool) -> Checked<String> {
    let pixel = |x: u32, y: u32| {
        let at = (y * SIZE + x) as usize * 4;
        [pixels[at], pixels[at + 1], pixels[at + 2]]
    };
    let (glow, lit, empty) = (pixel(16, 40), pixel(48, 40), pixel(32, 2));
    let (map, vertices) = (pixel(16, 13), pixel(48, 13));
    let drawn = format!(
        "glow {glow:?}, lit {lit:?}, empty {empty:?}, light map {map:?}, by vertex {vertices:?}"
    );
    let only = |[r, g, b]: [u8; 3]| g > LIT && r.max(b) < g / 2;
    let right = glow[0] > LIT
        && glow[1..].iter().all(|c| *c < glow[0] / 2)
        && lit.iter().all(|c| *c > LIT)
        && empty.iter().all(|c| *c < DARK)
        && (!baked || only(map) && only([vertices[0], vertices[2], vertices[1]]));
    if !right {
        return Err(format!("wrong pixels: {drawn}"));
    }
    Ok(drawn)
}
