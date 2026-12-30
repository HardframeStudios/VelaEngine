//! GPU render targets, shadow map texture arrays, and 1x1 neutral fallback resources.

use crate::{
    gpu_fog_targets::FogTargets,
    gpu_pyramid::{DepthPyramid, PyramidPipeline},
};
use std::sync::atomic::{AtomicU64, Ordering};
use vela_shader::Retired;
use wgpu as w;

pub static NEXT_SHADOW_GEN: AtomicU64 = AtomicU64::new(1);
pub static NEXT_SCREEN_GEN: AtomicU64 = AtomicU64::new(1);
#[cfg(feature = "hdr")]
pub static NEXT_HDR_GEN: AtomicU64 = AtomicU64::new(1);

pub const DEPTH_FORMAT: w::TextureFormat = w::TextureFormat::Depth32Float;
/// Default number of idle frames to retain transient stage targets before freeing them,
/// avoiding per-frame reallocation when an application toggles a stage frequently.
pub const IDLE_KEEP_FRAMES: u32 = 60;
#[cfg(feature = "materials")]
pub const SURFACE_FORMAT: w::TextureFormat = w::TextureFormat::Rgba32Uint;
/// Baked light of a pixel as RGB9E5: a format every device renders to, unlike `Rgb9e5Ufloat`.
pub const BAKED_FORMAT: w::TextureFormat = w::TextureFormat::R32Uint;
pub const VIS_FORMAT: w::TextureFormat = w::TextureFormat::Rg32Uint;
pub const HDR_FORMAT: w::TextureFormat = w::TextureFormat::Rgba16Float;
pub const AO_FORMAT: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
pub const SHADOW_ARRAY_LAYERS: u32 = if cfg!(feature = "shadow-cache") { 8 } else { 4 };

/// First layer of the static cache in the array of [`ShadowTargets`].
pub const STATIC_SHADOW_LAYER: u32 = 4;

/// The shadow maps of the sun: one array, so that a shader spends one binding on both kinds.
/// Layers `0..4` hold the cascades drawn every frame, layers `4..8` their static cache.
pub struct ShadowTargets {
    pub size: u32,
    /// Monotonic generation token bumped on every creation/resize so [`crate::cache::ShadowCache`]
    /// invalidates automatically if targets are recreated independently.
    pub generation: u64,
    pub texture: w::Texture,
    pub array_view: w::TextureView,
    pub active_layer_views: [w::TextureView; 4],
    #[cfg(feature = "shadow-cache")]
    pub static_layer_views: [w::TextureView; 4],
}

impl ShadowTargets {
    pub fn new(device: &w::Device, size: u32) -> Self {
        let size = size.max(1);
        let texture = create_shadow_array(
            device,
            "vela-lighting shadows",
            size,
            w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
        );
        let array_view = texture.create_view(&w::TextureViewDescriptor {
            label: Some("vela-lighting shadow array"),
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self {
            size,
            generation: NEXT_SHADOW_GEN.fetch_add(1, Ordering::Relaxed),
            active_layer_views: std::array::from_fn(|i| layer_view(&texture, i as u32)),
            #[cfg(feature = "shadow-cache")]
            static_layer_views: std::array::from_fn(|i| {
                layer_view(&texture, STATIC_SHADOW_LAYER + i as u32)
            }),
            array_view,
            texture,
        }
    }
}

/// Screen-sized targets for depth and visibility prepass, HDR color, GTAO, and Contact Shadows.
/// Read-only snapshot of active [`ScreenTargets`] views and both generation
/// counters (`generation` for depth/vis/surface, `hdr_generation` for `hdr_view`
/// and `hdr_pyramid_view`). Key custom effect bind groups on the matching counter.
#[derive(Clone, Copy)]
pub struct ScreenViews<'a> {
    pub depth_view: &'a w::TextureView,
    #[cfg(feature = "hdr")]
    pub vis_view: &'a w::TextureView,
    #[cfg(feature = "materials")]
    pub surface_view: &'a w::TextureView,
    #[cfg(feature = "hdr")]
    pub hdr_view: &'a w::TextureView,
    #[cfg(feature = "hdr")]
    pub hdr_pyramid_view: &'a w::TextureView,
    /// Disjoint blur-mip view covering levels `1..hdr_mip_count` (`None` when `hdr_mip_count <= 1`).
    /// Safe to sample inside a render pass targeting `hdr_view` (mip 0) with zero wgpu subresource hazard.
    #[cfg(feature = "hdr")]
    pub hdr_blur_view: Option<&'a w::TextureView>,
    #[cfg(feature = "hdr")]
    pub hdr_mip_count: u32,
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    #[cfg(feature = "hdr")]
    pub hdr_generation: u64,
}

impl ScreenViews<'_> {
    /// Maximum valid `textureLod` level for [`Self::hdr_blur_view`] (mips `1..hdr_mip_count`,
    /// where LOD `0.0` is half-res mip 1). Returns `0.0` when fewer than 2 mips exist.
    #[cfg(feature = "hdr")]
    #[inline]
    pub fn max_blur_lod(&self) -> f32 {
        self.hdr_mip_count.saturating_sub(2) as f32
    }
}

/// Hardware PCF comparison sampler matching Vela's reverse-Z depth convention
/// (`near = 1.0`, `far = 0.0`, `Clear(0.0)`, `CompareFunction::GreaterEqual`).
pub fn reverse_z_shadow_sampler(device: &w::Device) -> w::Sampler {
    device.create_sampler(&w::SamplerDescriptor {
        label: Some("vela-lighting shadow cmp"),
        compare: Some(w::CompareFunction::GreaterEqual),
        min_filter: w::FilterMode::Linear,
        mag_filter: w::FilterMode::Linear,
        #[cfg(feature = "ibl")]
        mipmap_filter: w::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

pub struct ScreenTargets {
    pub width: u32,
    pub height: u32,
    /// Monotonic generation token bumped on every creation/resize for depth-pyramid bind-group caching.
    pub generation: u64,
    pub depth_texture: w::Texture,
    pub depth_view: w::TextureView,
    #[cfg(feature = "hdr")]
    pub vis_texture: w::Texture,
    #[cfg(feature = "hdr")]
    pub vis_view: w::TextureView,
    #[cfg(all(feature = "baked-light", not(feature = "baked-light-packed")))]
    pub baked_view: w::TextureView,
    #[cfg(feature = "materials")]
    pub surface_view: w::TextureView,
    #[cfg(feature = "hdr")]
    /// Full-size only for filtered resolves or explicit forward HDR draws.
    pub hdr_texture: w::Texture,
    #[cfg(feature = "hdr")]
    pub hdr_view: w::TextureView,
    /// Full mip-chain view of `hdr_texture` (`0..mip_level_count`) for shared HDR blur-mip sampling.
    #[cfg(feature = "hdr")]
    pub hdr_pyramid_view: w::TextureView,
    /// Disjoint view of `hdr_texture` levels `1..mip_level_count` (`None` when `mip_level_count <= 1`).
    #[cfg(feature = "hdr")]
    pub hdr_blur_view: Option<w::TextureView>,
    /// Monotonic generation token bumped whenever `hdr_texture`/`hdr_view` is allocated or resized.
    #[cfg(feature = "hdr")]
    pub hdr_generation: u64,
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub hdr_snapshot: Option<(w::Texture, w::TextureView)>,
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub hdr_snapshot_generation: u64,
    #[cfg(feature = "gtao")]
    pub gtao_width: u32,
    #[cfg(feature = "gtao")]
    pub gtao_height: u32,
    #[cfg(feature = "gtao")]
    pub gtao_raw_texture: w::Texture,
    #[cfg(feature = "gtao")]
    pub gtao_raw_view: w::TextureView,
    #[cfg(feature = "gtao")]
    pub gtao_filtered_texture: w::Texture,
    #[cfg(feature = "gtao")]
    pub gtao_filtered_view: w::TextureView,
    #[cfg(feature = "contact-shadows")]
    pub contact_texture: w::Texture,
    #[cfg(feature = "contact-shadows")]
    pub contact_view: w::TextureView,
    /// Third colour of the prepass, made by the first frame with baked light.
    #[cfg(feature = "baked-light")]
    pub baked_view: Option<w::TextureView>,
    /// Farthest depths for occlusion culling and fog, see [`Self::depth_pyramid`].
    pub pyramid: Option<DepthPyramid>,
    /// Shafts and froxels with their history. Empty until a frame with fog.
    pub fog: FogTargets,
    /// Takes what others replace, see [`LitRenderer::free_replaced`].
    pub retired: Retired,
}

/// See [`ScreenTargets::prepass_colors`].
#[cfg(feature = "hdr")]
pub struct PrepassColors<'a> {
    pub all: [Option<w::RenderPassColorAttachment<'a>>; 2 + cfg!(feature = "materials") as usize],
    /// How many of them exist: a pass lists no others.
    pub count: usize,
}

#[cfg(feature = "hdr")]
impl<'a> std::ops::Deref for PrepassColors<'a> {
    type Target = [Option<w::RenderPassColorAttachment<'a>>];
    fn deref(&self) -> &Self::Target {
        &self.all[..self.count]
    }
}

impl ScreenTargets {
    /// Hand all textures over to [`Self::retired`].
    pub fn retire(&self) {
        let textures = [
            &self.depth_texture,
            #[cfg(feature = "hdr")]
            &self.vis_texture,
            #[cfg(feature = "materials")]
            self.surface_view.texture(),
            #[cfg(feature = "hdr")]
            &self.hdr_texture,
            #[cfg(feature = "gtao")]
            &self.gtao_raw_texture,
            #[cfg(feature = "gtao")]
            &self.gtao_filtered_texture,
            #[cfg(feature = "contact-shadows")]
            &self.contact_texture,
        ];
        for texture in textures {
            self.retired.retire_after_next(texture);
        }
        #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
        if let Some((texture, _)) = &self.hdr_snapshot {
            self.retired.retire_after_next(texture);
        }
        #[cfg(feature = "baked-light")]
        if let Some(view) = &self.baked_view {
            self.retired.retire_after_next(view);
        }
        if let Some(pyramid) = &self.pyramid {
            pyramid.retire();
        }
        self.fog.retire(&self.retired);
    }

    /// The pyramid of this screen, with its levels. The first call makes it.
    pub fn depth_pyramid(
        &mut self,
        device: &w::Device,
        pipeline: &PyramidPipeline,
    ) -> &mut DepthPyramid {
        let size = [self.width, self.height];
        let pyramid = self
            .pyramid
            .get_or_insert_with(|| DepthPyramid::with_pipeline(pipeline.clone()));
        if pyramid.source != size || pyramid.texture.is_none() {
            pyramid.retired = self.retired.clone();
            pyramid.resize(device, size);
        }
        pyramid
    }

    #[cfg(feature = "hdr")]
    pub fn hdr_color(device: &w::Device, width: u32, height: u32) -> w::Texture {
        create_2d(
            device,
            "vela-lighting hdr color",
            width,
            height,
            HDR_FORMAT,
            w::TextureUsages::RENDER_ATTACHMENT
                | w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_SRC,
        )
    }

    /// What the prepass writes besides depth, and `more` behind it.
    #[cfg(feature = "hdr")]
    pub fn prepass_colors<'a>(
        &'a self,
        load: w::LoadOp<w::Color>,
        more: Option<&'a w::TextureView>,
    ) -> PrepassColors<'a> {
        let views = [
            Some(&self.vis_view),
            #[cfg(feature = "materials")]
            Some(&self.surface_view),
            more,
        ];
        PrepassColors {
            count: views.iter().flatten().count(),
            all: views.map(|view| {
                Some(w::RenderPassColorAttachment {
                    view: view?,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load,
                        store: w::StoreOp::Store,
                    },
                })
            }),
        }
    }

    /// Returns true if the resolve bind group needs a new view.
    #[cfg(feature = "hdr")]
    pub fn set_hdr_scratch(&mut self, device: &w::Device, enabled: bool) -> bool {
        let (w, h) = if enabled {
            (self.width, self.height)
        } else {
            (1, 1)
        };
        if self.hdr_texture.width() == w
            && self.hdr_texture.height() == h
            && self.hdr_texture.mip_level_count() == 1
        {
            return false;
        }
        self.retired.retire_after_next(&self.hdr_texture);
        self.hdr_texture = Self::hdr_color(device, w, h);
        self.hdr_view = self.hdr_texture.create_view(&w::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        self.hdr_pyramid_view = self.hdr_texture.create_view(&Default::default());
        self.hdr_blur_view = None;
        self.hdr_generation = NEXT_HDR_GEN.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Resize only `gtao_raw_texture` for `downsample` (`1` or `2`), keeping depth,
    /// visibility, HDR, filtered GTAO, and contact targets intact.
    #[cfg(feature = "gtao")]
    pub fn set_gtao_downsample(&mut self, device: &w::Device, downsample: u32) -> bool {
        let ds = downsample.clamp(1, 2);
        let gw = self.width.div_ceil(ds).max(1);
        let gh = self.height.div_ceil(ds).max(1);
        if self.gtao_width == gw && self.gtao_height == gh {
            return false;
        }
        let usage = w::TextureUsages::STORAGE_BINDING | w::TextureUsages::TEXTURE_BINDING;
        let raw = create_2d(device, "vela-lighting gtao raw", gw, gh, AO_FORMAT, usage);
        let raw_v = raw.create_view(&Default::default());
        self.gtao_width = gw;
        self.gtao_height = gh;
        self.gtao_raw_texture = raw;
        self.gtao_raw_view = raw_v;
        true
    }

    /// Lazily allocate/resize `hdr_snapshot` to match `hdr_texture` and copy mip 0 into it.
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub fn snapshot_hdr(&mut self, device: &w::Device, encoder: &mut w::CommandEncoder) -> u64 {
        let w_hdr = self.hdr_texture.width().max(1);
        let h_hdr = self.hdr_texture.height().max(1);
        let needs_alloc = self
            .hdr_snapshot
            .as_ref()
            .is_none_or(|(t, _)| t.width() != w_hdr || t.height() != h_hdr);
        if needs_alloc {
            let tex = create_2d(
                device,
                "vela-lighting hdr snapshot",
                w_hdr,
                h_hdr,
                HDR_FORMAT,
                w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            );
            let view = tex.create_view(&Default::default());
            if let Some((old, _)) = self.hdr_snapshot.replace((tex, view)) {
                self.retired.retire_after_next(&old);
            }
            self.hdr_snapshot_generation = NEXT_HDR_GEN.fetch_add(1, Ordering::Relaxed);
        }
        if let Some((tex, _)) = &self.hdr_snapshot {
            encoder.copy_texture_to_texture(
                self.hdr_texture.as_image_copy(),
                tex.as_image_copy(),
                w::Extent3d {
                    width: w_hdr,
                    height: h_hdr,
                    depth_or_array_layers: 1,
                },
            );
        }
        self.hdr_snapshot_generation
    }

    /// Borrow all active screen-target views alongside both `generation` and `hdr_generation`.
    pub fn views(&self) -> ScreenViews<'_> {
        ScreenViews {
            depth_view: &self.depth_view,
            #[cfg(feature = "hdr")]
            vis_view: &self.vis_view,
            #[cfg(feature = "materials")]
            surface_view: &self.surface_view,
            #[cfg(feature = "hdr")]
            hdr_view: &self.hdr_view,
            #[cfg(feature = "hdr")]
            hdr_pyramid_view: &self.hdr_pyramid_view,
            #[cfg(feature = "hdr")]
            hdr_blur_view: self.hdr_blur_view.as_ref(),
            #[cfg(feature = "hdr")]
            hdr_mip_count: self.hdr_texture.mip_level_count(),
            width: self.width,
            height: self.height,
            generation: self.generation,
            #[cfg(feature = "hdr")]
            hdr_generation: self.hdr_generation,
        }
    }

    /// Give the textures of ambient occlusion their size, one texel where the stage is off.
    /// Returns true if the bind groups need the new views.
    #[cfg(feature = "gtao")]
    pub fn set_gtao(&mut self, device: &w::Device, enabled: bool, downsample: u32) -> bool {
        let (raw, full) = if enabled {
            let ds = downsample.clamp(1, 2);
            let raw = [self.width.div_ceil(ds), self.height.div_ceil(ds)];
            (raw, [self.width, self.height])
        } else {
            ([1, 1], [1, 1])
        };
        let filtered = &self.gtao_filtered_texture;
        if [self.gtao_width, self.gtao_height] == raw
            && [filtered.width(), filtered.height()] == full
        {
            return false;
        }
        [self.gtao_width, self.gtao_height] = raw;
        (self.gtao_raw_texture, self.gtao_raw_view) =
            occlusion_target(device, "vela-lighting gtao raw", raw);
        (self.gtao_filtered_texture, self.gtao_filtered_view) =
            occlusion_target(device, "vela-lighting gtao filtered", full);
        true
    }

    /// [`Self::set_gtao`] for contact shadows.
    #[cfg(feature = "contact-shadows")]
    pub fn set_contact(&mut self, device: &w::Device, enabled: bool) -> bool {
        let size = if enabled {
            [self.width, self.height]
        } else {
            [1, 1]
        };
        if [self.contact_texture.width(), self.contact_texture.height()] == size {
            return false;
        }
        (self.contact_texture, self.contact_view) =
            occlusion_target(device, "vela-lighting contact shadows", size);
        true
    }

    pub fn new(device: &w::Device, width: u32, height: u32, _gtao_downsample: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);

        let depth_texture = create_2d(
            device,
            "vela-lighting depth",
            width,
            height,
            DEPTH_FORMAT,
            w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
        );
        let depth_view = depth_texture.create_view(&Default::default());

        #[cfg(feature = "hdr")]
        let (vis_texture, vis_view, hdr_texture, hdr_view, hdr_pyramid_view) = {
            let vt = create_2d(
                device,
                "vela-lighting vis buffer",
                width,
                height,
                VIS_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            );
            let vv = vt.create_view(&Default::default());
            // The common visibility resolve writes directly to the target.
            let ht = Self::hdr_color(device, 1, 1);
            let hv = ht.create_view(&w::TextureViewDescriptor {
                mip_level_count: Some(1),
                ..Default::default()
            });
            let hpv = ht.create_view(&Default::default());
            (vt, vv, ht, hv, hpv)
        };

        // Their first frame gives the two their size, see `set_gtao` and `set_contact`.
        #[cfg(feature = "gtao")]
        let [
            (gtao_raw_texture, gtao_raw_view),
            (gtao_filtered_texture, gtao_filtered_view),
        ] = [
            occlusion_target(device, "vela-lighting gtao raw", [1, 1]),
            occlusion_target(device, "vela-lighting gtao filtered", [1, 1]),
        ];
        #[cfg(feature = "contact-shadows")]
        let (contact_texture, contact_view) =
            occlusion_target(device, "vela-lighting contact shadows", [1, 1]);

        Self {
            width,
            height,
            generation: NEXT_SCREEN_GEN.fetch_add(1, Ordering::Relaxed),
            depth_texture,
            depth_view,
            #[cfg(feature = "hdr")]
            vis_texture,
            #[cfg(feature = "hdr")]
            vis_view,
            #[cfg(all(feature = "baked-light", not(feature = "baked-light-packed")))]
            baked_view: create_2d(
                device,
                "vela-lighting baked light",
                width,
                height,
                BAKED_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default()),
            #[cfg(feature = "materials")]
            surface_view: create_2d(
                device,
                "vela surface factors",
                width,
                height,
                SURFACE_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            )
            .create_view(&Default::default()),
            #[cfg(feature = "hdr")]
            hdr_texture,
            #[cfg(feature = "hdr")]
            hdr_view,
            #[cfg(feature = "hdr")]
            hdr_pyramid_view,
            #[cfg(feature = "hdr")]
            hdr_blur_view: None,
            #[cfg(feature = "hdr")]
            hdr_generation: NEXT_HDR_GEN.fetch_add(1, Ordering::Relaxed),
            #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
            hdr_snapshot: None,
            #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
            hdr_snapshot_generation: 0,
            #[cfg(feature = "gtao")]
            gtao_width: 1,
            #[cfg(feature = "gtao")]
            gtao_height: 1,
            #[cfg(feature = "gtao")]
            gtao_raw_texture,
            #[cfg(feature = "gtao")]
            gtao_raw_view,
            #[cfg(feature = "gtao")]
            gtao_filtered_texture,
            #[cfg(feature = "gtao")]
            gtao_filtered_view,
            #[cfg(feature = "contact-shadows")]
            contact_texture,
            #[cfg(feature = "contact-shadows")]
            contact_view,
            #[cfg(feature = "baked-light")]
            baked_view: None,
            pyramid: None,
            fog: FogTargets::default(),
            retired: Retired::default(),
        }
    }
}

/// A texture that ambient occlusion or contact shadows compute.
#[cfg(any(feature = "gtao", feature = "contact-shadows"))]
pub fn occlusion_target(
    device: &w::Device,
    label: &str,
    [width, height]: [u32; 2],
) -> (w::Texture, w::TextureView) {
    let usage = w::TextureUsages::STORAGE_BINDING | w::TextureUsages::TEXTURE_BINDING;
    let texture = create_2d(device, label, width, height, AO_FORMAT, usage);
    let view = texture.create_view(&Default::default());
    (texture, view)
}

/// Neutral 1x1 fallback textures & minimal dummy buffers for disabled stages.
pub struct FallbackResources {
    pub gtao_texture: w::Texture,
    pub gtao_view: w::TextureView,
    pub white_texture: w::Texture,
    pub white_view: w::TextureView,
    #[cfg(feature = "spot-cookies")]
    pub white_array_view: w::TextureView,
    pub dummy_lights: w::Buffer,
    pub dummy_headers: w::Buffer,
    pub dummy_indices: w::Buffer,
}

impl FallbackResources {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Self {
        let gtao_texture = create_1x1_rgba8(
            device,
            queue,
            "vela-lighting fallback gtao",
            [128, 255, 128, 255],
        );
        let gtao_view = gtao_texture.create_view(&Default::default());
        let white_texture = create_1x1_rgba8(
            device,
            queue,
            "vela-lighting fallback white",
            [255, 255, 255, 255],
        );
        let white_view = white_texture.create_view(&Default::default());
        #[cfg(feature = "spot-cookies")]
        let white_array_view = white_texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let make_dummy = |label, size| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            gtao_texture,
            gtao_view,
            white_texture,
            white_view,
            #[cfg(feature = "spot-cookies")]
            white_array_view,
            dummy_lights: make_dummy("vela-lighting dummy lights", 64),
            dummy_headers: make_dummy("vela-lighting dummy headers", 16),
            dummy_indices: make_dummy("vela-lighting dummy indices", 16),
        }
    }
}

pub fn create_shadow_array(
    device: &w::Device,
    label: &str,
    size: u32,
    usage: w::TextureUsages,
) -> w::Texture {
    device.create_texture(&w::TextureDescriptor {
        label: Some(label),
        size: w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: SHADOW_ARRAY_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage,
        view_formats: &[],
    })
}

pub fn layer_view(texture: &w::Texture, layer: u32) -> w::TextureView {
    texture.create_view(&w::TextureViewDescriptor {
        label: Some("vela-lighting shadow layer"),
        dimension: Some(w::TextureViewDimension::D2),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

pub fn create_2d(
    device: &w::Device,
    label: &str,
    width: u32,
    height: u32,
    format: w::TextureFormat,
    usage: w::TextureUsages,
) -> w::Texture {
    device.create_texture(&w::TextureDescriptor {
        label: Some(label),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

pub fn create_1x1_rgba8(
    device: &w::Device,
    queue: &w::Queue,
    label: &str,
    pixel: [u8; 4],
) -> w::Texture {
    let tex = create_2d(
        device,
        label,
        1,
        1,
        AO_FORMAT,
        w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
    );
    queue.write_texture(
        w::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: w::Origin3d::ZERO,
            aspect: w::TextureAspect::All,
        },
        &pixel,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        w::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex
}
