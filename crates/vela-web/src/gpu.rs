//! The WebGPU device of a canvas.
use crate::{Options, Result, WebError, dom};
use js_sys::Reflect;
use std::{rc::Rc, sync::Arc};
use vela::gpu::{device_descriptor, warn_adapter, wgpu as w};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::HtmlCanvasElement;

/// What a device reported by itself.
#[derive(Debug, Default)]
pub struct Signals {
    /// Errors since the last frame. What the adapter lacks is there from the start.
    pub errors: Vec<String>,
    /// Why the device is gone: the driver was reset, the GPU process died, the card left.
    pub lost: Option<String>,
}

/// `wgpu` asks for a handler that could move to another thread. A browser calls it on the
/// one thread there is, so the lock is never contended.
pub type Reports = Arc<std::sync::Mutex<Signals>>;

pub struct Gpu {
    pub canvas: HtmlCanvasElement,
    pub instance: w::Instance,
    pub surface: w::Surface<'static>,
    pub adapter: w::Adapter,
    pub device: w::Device,
    pub queue: w::Queue,
    pub config: w::SurfaceConfiguration,
    /// What pipelines draw into. The engine writes linear colour and a canvas has no sRGB
    /// format, so frames go through an sRGB view of its texture.
    pub format: w::TextureFormat,
    pub reports: Reports,
    pub closed: bool,
}

/// Say why there is no WebGPU before `wgpu` meets a browser without it.
pub fn check_webgpu() -> Result<()> {
    let window = dom::window()?;
    let gpu = Reflect::get(&window, &"navigator".into())
        .and_then(|navigator| Reflect::get(&navigator, &"gpu".into()));
    if gpu.is_ok_and(|gpu| gpu.is_truthy()) {
        return Ok(());
    }
    Err(WebError::NoWebGpu {
        secure: window.is_secure_context(),
    })
}

/// Chrome answers "no adapter" while its GPU process starts, and again after it restarts,
/// so one refusal does not settle it.
pub async fn request_adapter(
    instance: &w::Instance,
    surface: &w::Surface<'_>,
    options: &Options,
) -> Result<w::Adapter> {
    let request = w::RequestAdapterOptions {
        power_preference: options.power,
        compatible_surface: Some(surface),
        ..Default::default()
    };
    let mut last = String::new();
    for attempt in 0..options.adapter_tries.max(1) {
        if attempt > 0 {
            dom::sleep(options.adapter_retry).await?;
        }
        match instance.request_adapter(&request).await {
            Ok(adapter) => return Ok(adapter),
            Err(error) => last = error.to_string(),
        }
    }
    Err(WebError::NoAdapter(last))
}

impl Gpu {
    pub async fn open(
        canvas: &HtmlCanvasElement,
        size: [u32; 2],
        options: &Options,
    ) -> Result<Self> {
        check_webgpu()?;
        let mut descriptor = w::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = w::Backends::BROWSER_WEBGPU;
        let instance = w::Instance::new(descriptor);
        let surface = instance
            .create_surface(w::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|error| WebError::Canvas(error.to_string()))?;
        let adapter = request_adapter(&instance, &surface, options).await?;
        let mut descriptor = device_descriptor(&adapter);
        if let Some(adjust) = &options.device {
            adjust(&adapter, &mut descriptor);
        }
        let (device, queue) = adapter
            .request_device(&descriptor)
            .await
            .map_err(|error| WebError::NoDevice(error.to_string()))?;
        let reports = Reports::new(std::sync::Mutex::new(Signals {
            errors: warn_adapter(&adapter),
            lost: None,
        }));
        let sink = Arc::clone(&reports);
        device.on_uncaptured_error(Arc::new(move |error: w::Error| {
            if let Ok(mut reports) = sink.lock() {
                reports.errors.push(error.to_string());
            }
            crate::rest::look_all();
        }));
        let sink = Arc::clone(&reports);
        device.set_device_lost_callback(move |reason, message| {
            if let Ok(mut reports) = sink.lock() {
                reports.lost = Some(if message.is_empty() {
                    format!("{reason:?}")
                } else {
                    message
                });
            }
            crate::rest::look_all();
        });
        let [width, height] = size.map(|side| side.max(1));
        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| WebError::Canvas("it offers no format".into()))?;
        // The first one is what the browser composes without a copy.
        let format = config.format.add_srgb_suffix();
        config.view_formats = vec![format];
        surface.configure(&device, &config);
        // Cannot fail: a canvas takes any property.
        let _ = Reflect::set(canvas, &OWNER.into(), &js_device(&device));
        Ok(Self {
            canvas: canvas.clone(),
            instance,
            surface,
            adapter,
            device,
            queue,
            config,
            format,
            reports,
            closed: false,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    pub fn resize(&mut self, [width, height]: [u32; 2]) {
        [self.config.width, self.config.height] = [width, height];
        self.surface.configure(&self.device, &self.config);
    }

    /// The texture the canvas shows after this animation frame.
    pub fn frame(&mut self) -> Result<(w::SurfaceTexture, w::TextureView)> {
        use w::CurrentSurfaceTexture::{Lost, Outdated, Suboptimal, Success};
        let mut current = self.surface.get_current_texture();
        if matches!(current, Lost | Outdated) {
            self.surface.configure(&self.device, &self.config);
            current = self.surface.get_current_texture();
        }
        let (Success(texture) | Suboptimal(texture)) = current else {
            return Err(WebError::Canvas("it gives no texture to draw into".into()));
        };
        let view = texture.texture.create_view(&w::TextureViewDescriptor {
            format: Some(self.format),
            ..Default::default()
        });
        Ok((texture, view))
    }

    /// Take the errors reported since the last call.
    pub fn take_errors(&self) -> Vec<String> {
        self.reports
            .lock()
            .map(|mut reports| std::mem::take(&mut reports.errors))
            .unwrap_or_default()
    }

    /// Why the device is gone, if it is.
    pub fn lost(&self) -> Option<String> {
        self.reports.lock().ok()?.lost.clone()
    }

    /// Give the memory back now. Otherwise it waits for the garbage collector, which sees
    /// only the few bytes of the JavaScript objects. The canvas is free for another device.
    pub fn close(&mut self) {
        if std::mem::replace(&mut self.closed, true) {
            return;
        }
        // Another host may have the canvas by now.
        let owner = Reflect::get(&self.canvas, &OWNER.into());
        if owner.is_ok_and(|owner| owner == js_device(&self.device)) {
            let _ = Reflect::set(&self.canvas, &OWNER.into(), &JsValue::NULL);
            let context = self.canvas.get_context("webgpu").ok().flatten();
            if let Some(context) = context
                && let Ok(unconfigure) = Reflect::get(&context, &"unconfigure".into())
                && let Some(unconfigure) = unconfigure.dyn_ref::<js_sys::Function>()
            {
                // Throws only without a context, and this one has it.
                let _ = unconfigure.call0(&context);
            }
        }
        self.device.destroy();
    }

    /// The compressed textures of this device, to pick the file baked for it. BC comes
    /// first: it is what desktop cards decode in hardware, and Apple's offer both.
    #[cfg(feature = "asset")]
    pub fn texture_profile(&self) -> Option<vela::asset::Profile> {
        use vela::asset::Profile;
        let has = |feature| self.device.features().contains(feature);
        [
            (w::Features::TEXTURE_COMPRESSION_BC, Profile::Bc),
            (w::Features::TEXTURE_COMPRESSION_ASTC, Profile::Astc),
            (w::Features::TEXTURE_COMPRESSION_ETC2, Profile::Etc2),
        ]
        .into_iter()
        .find_map(|(feature, profile)| has(feature).then_some(profile))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.close();
    }
}

/// The property of a canvas that holds the device it shows.
pub const OWNER: &str = "velaDevice";

/// See [`Options::device`].
pub type AdjustDevice = Rc<dyn Fn(&w::Adapter, &mut w::DeviceDescriptor<'static>)>;

/// The device object of the page, for code that talks to WebGPU directly.
pub fn js_device(device: &w::Device) -> JsValue {
    device
        .as_webgpu()
        .map_or(JsValue::NULL, |device| device.clone().into())
}
