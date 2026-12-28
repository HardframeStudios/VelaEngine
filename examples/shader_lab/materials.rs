//! Dual GLSL (`#version 450`) and TSL (`NodeMaterial`) animated PBR surface shaders
//! compiling through Vela's shared [`scene_contract`], plus a TSL full-screen visual diff pass.

use std::time::Instant;
use vela::{
    gpu::wgpu as w,
    shader::{
        CompiledShader, FAST_PIPELINE_OPTIONS, MaterialContext, NodeMaterial, ShaderContract,
        ShaderError, StageMask, bind_group_layout_from_contract, compile_glsl_str,
        create_shader_module, scene_contract,
        tsl::{self, TslType},
        tsl_ops::{
            f32_from_u32, float, i32_from_u32, int, ivec2, select, u32_from_f32, uint, vec3,
            vec3_splat, vec4, vec4_xyz,
        },
    },
};

/// Shared Vela lighting helpers (`tonemap`, `brdf_energy`, `specular_sky_weight`) included by [`CUSTOM_GLSL_SHADER`].
pub const LIGHTING_GLSL: &str = vela::shader::LIGHTING_GLSL;

/// Custom animated procedural surface shader authored in GLSL `#version 450` targeting
/// Vela's canonical [`scene_contract`] (`depth`, `vertex`, `fragment`).
pub const CUSTOM_GLSL_SHADER: &str = include_str!("orbital.glsl");

/// Match the untextured GLSL jet streams, ice grooves and limb scattering.
pub fn build_tsl_material() -> NodeMaterial {
    NodeMaterial::standard()
        .color_node(|ctx: MaterialContext| {
            let p = ctx.position_local;
            let jet = p.y() * 15.0 + (p.x() * 4.0 + ctx.time * 0.6).sin() * 0.7;
            let band = float(0.5) + jet.sin() * 0.36 + (jet * 3.7).cos() * 0.14;
            let planet = vec3(float(0.018), float(0.16), float(0.29)).mix(ctx.base_color, band);
            let radius = p.length();
            let grooves =
                float(0.72) + (radius * 147.0).cos() * 0.17 + (radius * 331.0).sin() * 0.11;
            let ring = select(
                radius.gt(float(2.4)),
                ctx.base_color * grooves,
                ctx.base_color,
            );
            select(
                ctx.instance_row.eq(uint(1)),
                planet,
                select(ctx.instance_row.eq(uint(0)), ctx.base_color, ring),
            )
        })
        .emissive_node(|ctx: MaterialContext| {
            let n = ctx.normal_world;
            let limb = float(1.0) - n.dot(ctx.view_dir).clamp(float(0.0), float(1.0));
            let day = n.dot(ctx.sun_dir).smoothstep(float(-0.28), float(0.5));
            let haze = vec3(float(0.14), float(0.54), float(1.0))
                * (limb * limb * limb * (float(0.08) + day * 0.72));
            let v = ctx.view_dir;
            let belt = v.y() + v.x() * 0.38 - 0.27;
            let sky = vec3(float(0.003), float(0.006), float(0.017))
                + vec3(float(0.01), float(0.022), float(0.045)) * (belt * belt * (-18.0)).exp();
            select(
                ctx.instance_row.eq(uint(1)),
                haze,
                select(ctx.instance_row.eq(uint(0)), sky, ctx.emissive),
            )
        })
}

/// Compile [`CUSTOM_GLSL_SHADER`] through `vela::shader::compile_glsl_str` against [`scene_contract`].
pub fn compile_custom_glsl() -> Result<CompiledShader, ShaderError> {
    compile_glsl_str(
        CUSTOM_GLSL_SHADER,
        &[("lighting.glsl", LIGHTING_GLSL)],
        scene_contract(),
    )
}

/// Compile [`build_tsl_material`] through `NodeMaterial::compile` against [`scene_contract`].
pub fn compile_custom_tsl() -> Result<CompiledShader, ShaderError> {
    build_tsl_material().compile()
}

/// Compiled GLSL and TSL shaders along with startup compilation latency in microseconds.
pub struct CompiledPair {
    pub glsl: CompiledShader,
    pub tsl: CompiledShader,
    pub glsl_us: f64,
    pub tsl_us: f64,
}

impl CompiledPair {
    pub fn speedup(&self) -> f64 {
        self.glsl_us / self.tsl_us.max(0.001)
    }
}

/// Compile both GLSL `#version 450` and TSL `NodeMaterial` variants and record compile durations.
pub fn compile_pair() -> Result<CompiledPair, ShaderError> {
    let t0 = Instant::now();
    let glsl = compile_custom_glsl()?;
    let glsl_us = t0.elapsed().as_secs_f64() * 1e6;

    let t1 = Instant::now();
    let tsl = compile_custom_tsl()?;
    let tsl_us = t1.elapsed().as_secs_f64() * 1e6;

    Ok(CompiledPair {
        glsl,
        tsl,
        glsl_us,
        tsl_us,
    })
}

/// Contract for the full-screen `|GLSL - TSL| * 16` visual diff pass.
pub fn diff_contract() -> ShaderContract {
    ShaderContract::new("shader_lab_diff")
        .texture_2d(0, 0, "tex_glsl", StageMask::FRAGMENT, false)
        .texture_2d(0, 1, "tex_tsl", StageMask::FRAGMENT, false)
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

/// Compile the full-screen visual diff shader using Vela's low-level TSL arena API.
pub fn compile_diff_shader() -> Result<CompiledShader, ShaderError> {
    tsl::compile(diff_contract(), |prog| {
        let tex_glsl = prog.texture_2d(0, 0, "tex_glsl");
        let tex_tsl = prog.texture_2d(0, 1, "tex_tsl");

        prog.vertex("vertex", false, |b| {
            let vid = b.vertex_index();
            let x = f32_from_u32((vid & uint(1)) << uint(2)) - 1.0;
            let y = f32_from_u32((vid & uint(2)) << uint(1)) - 1.0;
            let clip = vec4(x, y, float(0.0), float(1.0));
            b.output_position(clip.0, false);
        });

        prog.fragment("fragment", |b| {
            let frag = b.frag_coord();
            let px = ivec2(
                i32_from_u32(u32_from_f32(frag.x())),
                i32_from_u32(u32_from_f32(frag.y())),
            );
            let a = tex_glsl.load(px, int(0)).rgb();
            let c = tex_tsl.load(px, int(0)).rgb();
            let diff = ((a - c).abs() * 16.0).clamp(vec3_splat(float(0.0)), vec3_splat(float(1.0)));
            let out = vec4_xyz(diff, float(1.0));
            b.output_location(0, "color", TslType::Vec4F, out.0, false);
        });
    })
}

/// GPU full-screen pipeline rendering amplified `|GLSL - TSL| * 16` directly from two render targets.
pub struct DiffPipeline {
    pub layout: w::BindGroupLayout,
    pub pipeline: w::RenderPipeline,
}

impl DiffPipeline {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Result<Self, ShaderError> {
        let compiled = compile_diff_shader()?;
        let layout = bind_group_layout_from_contract(
            device,
            &compiled.contract,
            0,
            Some("shader lab diff bgl"),
        );
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("shader lab diff pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = create_shader_module(device, &compiled, Some("shader lab diff shader"));
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("shader lab diff"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self { layout, pipeline })
    }

    pub fn bind_group(
        &self,
        device: &w::Device,
        glsl: &w::TextureView,
        tsl: &w::TextureView,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("shader lab diff bg"),
            layout: &self.layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(glsl),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(tsl),
                },
            ],
        })
    }

    pub fn draw(&self, pass: &mut w::RenderPass<'_>, group: &w::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
