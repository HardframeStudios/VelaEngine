//! What can go wrong between a page and its application.
use vela::{gpu::RenderError, scene::SceneError, view::ViewError};
use wasm_bindgen::JsValue;

pub type Result<T, E = WebError> = std::result::Result<T, E>;

#[derive(Debug, Clone)]
pub enum WebError {
    /// The browser has no WebGPU. It hides it on pages that are not `secure`: neither
    /// `https:` nor `localhost`.
    NoWebGpu {
        secure: bool,
    },
    /// WebGPU is there, but offers no graphics card.
    NoAdapter(String),
    /// The card cannot do what the enabled features of the engine need.
    NoDevice(String),
    /// The canvas does not accept a WebGPU context, usually because it already has another.
    Canvas(String),
    /// No complete answer arrived: no connection, a refused origin, a broken transfer.
    Network {
        url: String,
        message: String,
    },
    /// The server answered with an error.
    Http {
        url: String,
        status: u16,
    },
    /// The file arrived, but it is not what was asked for.
    #[cfg(feature = "asset")]
    Asset {
        url: String,
        error: vela::asset::AssetError,
    },
    /// The browser rejected a GPU command. The picture may be wrong from here on.
    Gpu(String),
    /// The picture is drawn without this mesh or cloud, for which the card has no room, or
    /// without this wrong baked light.
    Refused(vela::gpu::Refused),
    /// The device is gone. The host is opening another one.
    Lost(String),
    /// The host gave up on that: nothing is drawn any more.
    Gone(String),
    Render(String),
    Js(String),
    /// Anything the application itself reports.
    App(String),
    /// The host is in the middle of a frame or is not running.
    Busy,
}

impl WebError {
    /// Wrap an error of the application: `.map_err(WebError::app)`.
    pub fn app(error: impl std::fmt::Display) -> Self {
        Self::App(error.to_string())
    }

    pub fn js(error: impl AsRef<JsValue>) -> Self {
        Self::Js(js_text(error.as_ref()))
    }

    /// A stable name, for a page that shows its own words.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NoWebGpu { .. } => "no-webgpu",
            Self::NoAdapter(_) => "no-adapter",
            Self::NoDevice(_) => "no-device",
            Self::Canvas(_) => "canvas",
            Self::Network { .. } => "network",
            Self::Http { .. } => "http",
            #[cfg(feature = "asset")]
            Self::Asset { .. } => "asset",
            Self::Gpu(_) => "gpu",
            Self::Refused(_) => "refused",
            Self::Lost(_) => "lost",
            Self::Gone(_) => "gone",
            Self::Render(_) => "render",
            Self::Js(_) => "js",
            Self::App(_) => "app",
            Self::Busy => "busy",
        }
    }

    /// The file it is about.
    pub fn url(&self) -> Option<&str> {
        match self {
            Self::Network { url, .. } | Self::Http { url, .. } => Some(url),
            #[cfg(feature = "asset")]
            Self::Asset { url, .. } => Some(url),
            _ => None,
        }
    }

    pub fn log(&self) {
        web_sys::console::error_1(&format!("Vela: {self}").into());
    }
}

/// The text of whatever JavaScript threw.
pub fn js_text(value: &JsValue) -> String {
    js_sys::Reflect::get(value, &"message".into())
        .ok()
        .and_then(|message| message.as_string())
        .or_else(|| value.as_string())
        .unwrap_or_else(|| format!("{value:?}"))
}

impl std::fmt::Display for WebError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoWebGpu { secure: true } => f.write_str("this browser has no WebGPU"),
            Self::NoWebGpu { secure: false } => {
                f.write_str("WebGPU needs a page served over https or from localhost")
            }
            Self::NoAdapter(why) => write!(f, "WebGPU found no graphics card: {why}"),
            Self::NoDevice(why) => write!(f, "the graphics card is not enough: {why}"),
            Self::Canvas(why) => write!(f, "the canvas does not take WebGPU: {why}"),
            Self::Network { url, message } => write!(f, "{url} did not load: {message}"),
            Self::Http { url, status } => write!(f, "{url} did not load: HTTP {status}"),
            #[cfg(feature = "asset")]
            Self::Asset { url, error } => write!(f, "{url}: {error}"),
            Self::Gpu(why) => write!(f, "WebGPU: {why}"),
            Self::Refused(refused) => refused.fmt(f),
            Self::Gone(why) => write!(f, "the graphics card did not come back: {why}"),
            Self::Lost(why) => write!(f, "the graphics card was lost: {why}"),
            Self::Render(why) => write!(f, "cannot draw: {why}"),
            Self::Js(why) | Self::App(why) => f.write_str(why),
            Self::Busy => f.write_str("the host is in the middle of a frame or is not running"),
        }
    }
}
impl std::error::Error for WebError {}

impl From<RenderError> for WebError {
    fn from(error: RenderError) -> Self {
        Self::Render(error.to_string())
    }
}
impl From<ViewError> for WebError {
    fn from(error: ViewError) -> Self {
        Self::Render(error.to_string())
    }
}
impl From<SceneError> for WebError {
    fn from(error: SceneError) -> Self {
        Self::app(error)
    }
}

/// An `Error` with `code`, and `url` and `status` where there are any.
impl From<WebError> for JsValue {
    fn from(error: WebError) -> Self {
        let js: JsValue = js_sys::Error::new(&error.to_string()).into();
        let status = match &error {
            WebError::Http { status, .. } => JsValue::from(*status),
            _ => JsValue::UNDEFINED,
        };
        let fields = [
            ("code", error.code().into()),
            ("url", error.url().map_or(JsValue::UNDEFINED, JsValue::from)),
            ("status", status),
        ];
        for (name, value) in fields {
            if !value.is_undefined() {
                // Cannot fail: the object is ours and extensible.
                let _ = js_sys::Reflect::set(&js, &name.into(), &value);
            }
        }
        js
    }
}
