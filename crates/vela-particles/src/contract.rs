use vela_shader::{AttrFormat, ShaderContract, StageMask, VertexAttrSpec, VertexStep};
pub fn particles() -> ShaderContract {
    ShaderContract::new("particles")
        .uniform(
            0,
            0,
            "frame",
            StageMask::COMPUTE | StageMask::VERTEX,
            Some(144),
        )
        .storage_rw(0, 1, "states", StageMask::COMPUTE, Some(32))
        .vertex_stream(
            0,
            32,
            VertexStep::Instance,
            &[VertexAttrSpec {
                location: 0,
                offset: 0,
                format: AttrFormat::Float32x4,
            }],
        )
        .compute_entry("simulate", [64, 1, 1])
        .vertex_entry("billboard")
        .vertex_entry("billboard_lit")
        .fragment_entry("spark")
        .fragment_entry("alpha_lit")
}
