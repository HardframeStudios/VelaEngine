//! A client written against 31f7636c2. `--features literals` adds full struct literals.
pub use vela::gpu::renderer::{begin_pass, pipeline};
pub use vela_bake::volume::tetrahedralize_geometry;

#[cfg(feature = "literals")]
pub fn material() -> vela::texture::PbrMaterial {
    vela::texture::PbrMaterial {
        base_map: None,
        normal_map: None,
        orm_map: None,
        emissive_map: None,
        normal_scale: 1.,
        occlusion_strength: 1.,
        opacity: 1.,
        alpha: vela::texture::AlphaMode::Opaque,
        parallax_scale: 0.,
        wrap: Default::default(),
    }
}

#[cfg(feature = "literals")]
pub fn spec() -> vela::gpu::ScenePipelineSpec<'static> {
    vela::gpu::ScenePipelineSpec {
        format: None,
        textured: false,
        layout: None,
        blend: None,
        vertex_options: vela::shader::FAST_PIPELINE_OPTIONS,
        fragment_options: vela::shader::FAST_PIPELINE_OPTIONS,
    }
}
