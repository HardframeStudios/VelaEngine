use vela_shader::{ShaderContract, StageMask};

pub fn optics() -> ShaderContract {
    let stride = 112
        + 16 * u64::from(cfg!(feature = "scattering"))
        + 16 * u64::from(cfg!(feature = "iridescence"));
    let contract = ShaderContract::new("optics")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(208))
        .storage_ro(0, 1, "lenses", StageMask::VERTEX_FRAGMENT, Some(stride))
        .texture_2d(0, 2, "panorama", StageMask::FRAGMENT, true)
        .sampler(0, 3, "linear_sampler", StageMask::FRAGMENT)
        .texture_2d(0, 4, "scene_tex", StageMask::FRAGMENT, true)
        .vertex_entry("sky_vs")
        .fragment_entry("sky_fs")
        .vertex_entry("lens_vs")
        .fragment_entry("lens_fs");
    #[cfg(feature = "motion")]
    let contract = contract.fragment_entry("lens_motion_fs");
    contract
}

#[cfg(feature = "caustics")]
pub fn photons() -> ShaderContract {
    ShaderContract::new("photons")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(208))
        .storage_ro(0, 1, "photons", StageMask::VERTEX, Some(32))
        .texture_2d(0, 2, "depth_tex", StageMask::FRAGMENT, false)
        .vertex_entry("photon_vs")
        .fragment_entry("photon_fs")
}
