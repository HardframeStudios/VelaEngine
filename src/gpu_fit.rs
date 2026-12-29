//! Which adapter Vela can draw with.
//!
//! `wgpu` offers whatever a driver gives. Without a Vulkan driver that is often an OpenGL context
//! of version 3.3, where every pipeline of the engine fails, and without a handler of errors that
//! is a panic. [`request_adapter`] passes such an adapter over, and says why if there is no other.

use super::{adapter::say_once, device_limits, w};

/// The OpenGL version whose shaders have storage buffers and compute.
pub const BASE_OPENGL: [u32; 2] = [4, 2];

/// The OpenGL version that the enabled Cargo features need: the passes of `csm` and `hdr` also ask
/// for the size of an image. On an older context whose driver has such parts as extensions, `wgpu`
/// promises them and then cannot write the shaders.
pub const LEAST_OPENGL: [u32; 2] = if cfg!(any(feature = "csm", feature = "hdr")) {
    [4, 3]
} else {
    BASE_OPENGL
};

/// An adapter that Vela cannot draw with, and what it lacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnfitAdapter {
    pub info: Box<w::AdapterInfo>,
    pub lacks: Vec<String>,
}

impl std::fmt::Display for UnfitAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w::AdapterInfo {
            name,
            backend,
            driver_info,
            ..
        } = &*self.info;
        write!(f, "`{name}` ({backend}, driver `{driver_info}`) lacks ")?;
        f.write_str(&self.lacks.join(", "))
    }
}

impl std::error::Error for UnfitAdapter {}

/// Why [`request_adapter`] has none to give.
#[derive(Debug, Clone, PartialEq)]
pub enum NoAdapter {
    /// `wgpu` found nothing for these options.
    NotFound(w::RequestAdapterError),
    /// Vela can draw with none of those it found.
    Unfit(Vec<UnfitAdapter>),
}

impl std::fmt::Display for NoAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(error) => write!(f, "no graphics card found: {error}"),
            Self::Unfit(found) => {
                f.write_str("Vela can draw with none of the graphics cards found: ")?;
                for (i, unfit) in found.iter().enumerate() {
                    write!(f, "{}{unfit}", if i == 0 { "" } else { "; " })?;
                }
                if found.iter().any(|u| u.info.backend == w::Backend::Gl) {
                    f.write_str(". Is the Vulkan driver of the card installed?")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for NoAdapter {}

/// The version at the start of what a desktop OpenGL driver tells, such as `3.3.0 NVIDIA 580.95`.
/// `None` for OpenGL ES, whose version `wgpu` judges right.
pub fn opengl_version(driver_info: &str) -> Option<[u32; 2]> {
    let mut parts = driver_info.split_whitespace().next()?.split('.');
    let mut part = || parts.next()?.parse().ok();
    Some([part()?, part()?])
}

/// Whether the pipelines of the enabled Cargo features can be created on a device of `adapter`.
/// Opens no device. What only some passes need is in [`check_adapter`](super::check_adapter), and limits are checked by
/// the request of the device.
pub fn check_fit(adapter: &w::Adapter) -> Result<(), UnfitAdapter> {
    let info = Box::new(adapter.get_info());
    let given = adapter.get_downlevel_capabilities().flags;
    let mut lacks = Vec::new();
    if !given.contains(w::DownlevelFlags::VERTEX_STORAGE) {
        lacks.push("storage buffers in vertex shaders".into());
    }
    if !given.contains(w::DownlevelFlags::COMPUTE_SHADERS) {
        lacks.push("compute shaders".into());
    }
    if info.backend == w::Backend::Gl
        && let Some(version) = opengl_version(&info.driver_info)
        && version < LEAST_OPENGL
    {
        let ([major, minor], [has_major, has_minor]) = (LEAST_OPENGL, version);
        let why = if version < BASE_OPENGL {
            ""
        } else {
            " for the Cargo features `csm` and `hdr`"
        };
        lacks.push(format!(
            "OpenGL {major}.{minor}{why} (it has {has_major}.{has_minor})"
        ));
    }
    if lacks.is_empty() {
        Ok(())
    } else {
        Err(UnfitAdapter { info, lacks })
    }
}

/// [`check_fit`], and the limits that [`request_device`](super::request_device) asks for.
pub fn check_fit_with_limits(adapter: &w::Adapter) -> Result<(), UnfitAdapter> {
    let mut lacks = check_fit(adapter).map_or_else(|unfit| unfit.lacks, |()| Vec::new());
    let offered = adapter.limits();
    device_limits(&offered).check_limits_with_fail_fn(&offered, false, |name, need, has| {
        lacks.push(format!("`{name}` of {need} (it has {has})"));
    });
    if lacks.is_empty() {
        Ok(())
    } else {
        let info = Box::new(adapter.get_info());
        Err(UnfitAdapter { info, lacks })
    }
}

/// The order in which `wgpu` prefers kinds of adapters.
pub fn preference(kind: w::DeviceType, power: w::PowerPreference) -> u8 {
    match (power, kind) {
        (w::PowerPreference::None, _) => 0,
        (w::PowerPreference::LowPower, w::DeviceType::IntegratedGpu)
        | (w::PowerPreference::HighPerformance, w::DeviceType::DiscreteGpu) => 1,
        (_, w::DeviceType::DiscreteGpu | w::DeviceType::IntegratedGpu) => 2,
        (_, w::DeviceType::Other) => 3,
        (_, w::DeviceType::VirtualGpu) => 4,
        (_, w::DeviceType::Cpu) => 5,
    }
}

/// `instance.request_adapter(options)`, for a device of [`request_device`](super::request_device).
/// If Vela cannot draw with what `wgpu` prefers, this takes the next adapter that it can draw
/// with, and says so once to the standard error output. `apply_limit_buckets` has no effect on
/// that one.
pub async fn request_adapter(
    instance: &w::Instance,
    options: &w::RequestAdapterOptions<'_, '_>,
) -> Result<w::Adapter, NoAdapter> {
    let first = instance
        .request_adapter(options)
        .await
        .map_err(NoAdapter::NotFound)?;
    let Err(unfit) = check_fit_with_limits(&first) else {
        return Ok(first);
    };
    let mut adapters = instance.enumerate_adapters(w::Backends::all()).await;
    adapters.retain(|adapter| {
        let kind = adapter.get_info().device_type;
        (!options.force_fallback_adapter || kind == w::DeviceType::Cpu)
            && (options.compatible_surface).is_none_or(|s| adapter.is_surface_supported(s))
    });
    adapters.sort_by_key(|a| preference(a.get_info().device_type, options.power_preference));
    let mut found = Vec::with_capacity(adapters.len().max(1));
    for adapter in adapters {
        match check_fit_with_limits(&adapter) {
            Ok(()) => {
                let w::AdapterInfo { name, backend, .. } = adapter.get_info();
                say_once(&[format!("{unfit}. Drawing with `{name}` ({backend})")]);
                return Ok(adapter);
            }
            Err(unfit) => found.push(unfit),
        }
    }
    if found.is_empty() {
        found.push(unfit);
    }
    Err(NoAdapter::Unfit(found))
}
