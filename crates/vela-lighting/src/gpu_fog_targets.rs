//! What fog keeps for the size of a screen.
use crate::gpu_volumetric::{FroxelHistoryKey, create_froxel_tex};
use glam::Mat4;
use vela_shader::{Journal, Retired};
use wgpu as w;

/// What fog keeps for one screen, in [`crate::gpu_targets::ScreenTargets::fog`]. Each part is
/// made by the first frame that needs it.
#[derive(Default)]
pub struct FogTargets {
    pub god_rays: Option<GodRayTarget>,
    pub froxels: Option<FroxelTargets>,
}

/// Shafts at half the size of the screen.
pub struct GodRayTarget {
    pub texture: w::Texture,
    pub view: w::TextureView,
    pub size: [u32; 2],
}

/// The froxel grid of a screen, and its history.
pub struct FroxelTargets {
    pub size: [u32; 3],
    pub current: w::TextureView,
    pub history: [w::Texture; 2],
    pub history_views: [w::TextureView; 2],
    pub integrated: w::Texture,
    pub integrated_view: w::TextureView,
    /// The half of `history` that the next frame writes.
    pub ping: usize,
    /// View-projection of the last frame.
    pub prev_clip: Mat4,
    pub history_key: Option<FroxelHistoryKey>,
    pub history_valid: bool,
    /// `prev_clip`, `history_key` and `history_valid` before the prepared frame.
    pub before: FroxelPast,
    /// Frames on their way that wrote the history, and what was before each.
    pub frames: Journal<FroxelPast>,
}

/// The history that a frame finds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FroxelPast {
    pub clip: Mat4,
    pub key: Option<FroxelHistoryKey>,
    pub valid: bool,
}

impl FroxelTargets {
    pub fn new(device: &w::Device, size: [u32; 3]) -> Self {
        let make = |label| create_froxel_tex(device, label, size);
        let (_, current) = make("vela-lighting current scatter");
        let (h0, v0) = make("vela-lighting froxel hist 0");
        let (h1, v1) = make("vela-lighting froxel hist 1");
        let (integrated, integrated_view) = make("vela-lighting froxel integrated");
        Self {
            size,
            current,
            history: [h0, h1],
            history_views: [v0, v1],
            integrated,
            integrated_view,
            ping: 0,
            prev_clip: Mat4::IDENTITY,
            history_key: None,
            history_valid: false,
            before: FroxelPast::default(),
            frames: Journal::default(),
        }
    }

    /// Go back to the history before the frames that were dropped.
    pub fn undo_dropped(&mut self) {
        while let Some(past) = self.frames.take_last_dropped() {
            self.ping ^= 1;
            self.prev_clip = past.clip;
            self.history_key = past.key;
            self.history_valid = past.valid;
        }
        // Others were recorded after this one, and read what it never wrote.
        while self.frames.take_dropped().is_some() {
            self.history_valid = false;
        }
    }

    pub fn retire(&self, retired: &Retired) {
        let views = (self.history_views.iter()).chain([&self.current, &self.integrated_view]);
        views.for_each(|view| retired.retire_after_next(view));
    }
}

impl FogTargets {
    pub fn is_empty(&self) -> bool {
        self.god_rays.is_none() && self.froxels.is_none()
    }

    /// Hand all textures over to `retired`.
    pub fn retire(&self, retired: &Retired) {
        if let Some(rays) = &self.god_rays {
            retired.retire_after_next(&rays.texture);
        }
        if let Some(froxels) = &self.froxels {
            froxels.retire(retired);
        }
    }

    /// The next frame of froxels starts a history of its own.
    pub fn forget_history(&mut self) {
        if let Some(froxels) = &mut self.froxels {
            froxels.history_valid = false;
            froxels.frames.0.clear();
        }
    }
}
