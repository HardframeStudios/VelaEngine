use vela::shader::{CompiledShader, ShaderContract, ShaderError, StageMask, compile_glsl_str};

pub fn compile() -> Result<CompiledShader, ShaderError> {
    let fs = StageMask::FRAGMENT;
    let contract = ShaderContract::new("horizon")
        .uniform(0, 0, "frame", fs, Some(112))
        .texture_2d(0, 1, "cosmos", fs, true)
        .texture_2d(0, 2, "rays", fs, true)
        .texture_2d(0, 3, "plasma", fs, true)
        .sampler(0, 4, "linear_sampler", fs)
        .vertex_entry("sky_vs")
        .fragment_entry("sky_fs");
    compile_glsl_str(include_str!("horizon.glsl"), &[], contract)
}
