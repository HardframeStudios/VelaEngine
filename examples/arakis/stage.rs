use super::experiment::{CONTOUR, CUT, DEPTH, WIDTH};
use anyhow::Result;
use vela::{
    bytemuck,
    gpu::{self, sand::SandPass, wgpu as w},
    shader::{ShaderContract, StageMask, compile_glsl_str},
    view::RenderList,
};

pub struct Table {
    pub pipeline: w::RenderPipeline,
    pub uniform: w::Buffer,
    pub group: w::BindGroup,
}
impl Table {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Result<Self> {
        let bytes = size_of::<[[f32; 4]; 6]>() as u64;
        let contract = ShaderContract::new("arakis_stage")
            .uniform(0, 0, "stage", StageMask::VERTEX_FRAGMENT, Some(bytes))
            .vertex_entry("table_vs")
            .fragment_entry("table_fs");
        let bindings = contract.create_bind_group_layout(device, 0, Some("metrology table"));
        let module = compile_glsl_str(include_str!("stage.glsl"), &[], contract)?
            .create_shader_module(device, Some("metrology table"));
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("table"),
            bind_group_layouts: &[Some(&bindings)],
            immediate_size: 0,
        });
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("table camera"),
            size: bytes,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("table"),
            layout: &bindings,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("table"),
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("table_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("table_fs"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            depth_stencil: Some(w::DepthStencilState {
                format: gpu::DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            cache: None,
            multiview_mask: None,
        });
        Ok(Self {
            pipeline,
            uniform,
            group,
        })
    }
    pub fn draw(
        &self,
        view: &RenderList,
        queue: &w::Queue,
        pass: &mut w::RenderPass<'_>,
        surface: &SandPass,
    ) {
        let m = view.view_projection().inverse().to_cols_array_2d();
        let radius = surface.grid.radius();
        let data = [
            m[0],
            m[1],
            m[2],
            m[3],
            view.eye().extend(radius.unwrap_or_default()).to_array(),
            if radius.is_some() {
                surface.style.sun.normalize().extend(0.).to_array()
            } else {
                [WIDTH * 0.5, DEPTH * 0.5, CUT, CONTOUR]
            },
        ];
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}
