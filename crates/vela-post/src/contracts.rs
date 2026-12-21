use vela_shader::{ShaderContract, StageMask, StorageFormat, StorageTextureAccess};

pub const FRAME_BYTES: u64 = 32 * 16;

/// Shared read-only frame inputs. Only the meter writes a storage texture.
pub fn post_contract() -> ShaderContract {
    let both = StageMask::COMPUTE | StageMask::FRAGMENT;
    let contract = ShaderContract::new("post")
        .uniform(0, 0, "f", both, Some(FRAME_BYTES))
        .sampler(0, 1, "bilinear", both)
        .texture_2d(0, 2, "source_tex", both, true)
        .texture_2d(0, 3, "depth_tex", both, false)
        .texture_2d(0, 4, "aux_tex", StageMask::FRAGMENT, true)
        .texture_2d(0, 5, "meter_tex", both, false)
        .texture_2d(0, 6, "velocity_tex", StageMask::FRAGMENT, false)
        .utexture_2d(0, 7, "visibility_tex", StageMask::FRAGMENT)
        .storage_ro(0, 8, "motion_words", StageMask::FRAGMENT, Some(16))
        .storage_texture_2d(
            1,
            0,
            "meter_out",
            StageMask::COMPUTE,
            StorageFormat::Rgba16Float,
            StorageTextureAccess::WriteOnly,
        )
        .compute_entry("meter_cs", [16, 16, 1])
        .vertex_entry("fullscreen_vs")
        .fragment_entry("shutter_fs")
        .fragment_entry("prefilter_fs")
        .fragment_entry("reduce_fs")
        .fragment_entry("expand_fs")
        .fragment_entry("composite_fs");
    #[cfg(feature = "taa")]
    let contract = contract.fragment_entry("taa_fs");
    #[cfg(feature = "motion-vectors")]
    let contract = contract.fragment_entry("velocity_fs");
    #[cfg(all(feature = "taa", feature = "motion-vectors"))]
    let contract = contract.fragment_entry("taa_velocity_fs");
    contract
}

/// Contract for a pre-tonemap hook shader (`fullscreen_vs` + `custom_fs`) compatible with
/// [`crate::gpu::PostProcessor::set_pre_tonemap_wgsl`].
pub fn pre_tonemap_contract() -> ShaderContract {
    let mut contract = post_contract();
    contract.entry_points.clear();
    contract
        .vertex_entry("fullscreen_vs")
        .fragment_entry("custom_fs")
}

/// Contract for a display-transform hook shader (`fullscreen_vs` + `composite_fs`) compatible
/// with [`crate::gpu::PostProcessor::set_display_transform_wgsl`].
pub fn display_transform_contract() -> ShaderContract {
    let mut contract = post_contract();
    contract.entry_points.clear();
    contract
        .vertex_entry("fullscreen_vs")
        .fragment_entry("composite_fs")
}
