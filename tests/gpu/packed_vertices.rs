use crate::support;
use vela::{
    gpu::wgpu::{self as w, util::DeviceExt},
    shader::{
        AttrFormat, ShaderContract, ShaderError, VertexAttrSpec, VertexStep, compile_glsl_str,
        wgpu_attr_format,
    },
};

const SOURCE: &str = r#"#version 450
#ifdef ENTRY_packed_vs
layout(location = 0) in uvec4 position;
layout(location = 1) in vec4 normal;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    gl_Position = vec4(vec2(position.xy) / 65535.0 * 2.0 - 1.0, 0.0, 1.0);
    color = vec4(-normal.x, uv.x, -uv.y, float(position.z) / 65535.0);
}
#endif
#ifdef ENTRY_packed_fs
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;
void main() { result = color; }
#endif
"#;

const ATTRS: [VertexAttrSpec; 3] = [
    VertexAttrSpec {
        location: 0,
        offset: 0,
        format: AttrFormat::Uint16x4,
    },
    VertexAttrSpec {
        location: 1,
        offset: 8,
        format: AttrFormat::Snorm8x4,
    },
    VertexAttrSpec {
        location: 2,
        offset: 12,
        format: AttrFormat::Float16x2,
    },
];

fn contract(stride: u64, attrs: &[VertexAttrSpec]) -> ShaderContract {
    ShaderContract::new("compact triangle")
        .vertex_stream(0, stride, VertexStep::Vertex, attrs)
        .vertex_entry("packed_vs")
        .fragment_entry("packed_fs")
}

#[test]
fn packed_contract_checks_physical_bytes_and_logical_shader_types() -> anyhow::Result<()> {
    compile_glsl_str(SOURCE, &[], contract(16, &ATTRS))?;
    let mut misaligned = ATTRS;
    misaligned[2].offset = 10;
    for invalid in [contract(12, &ATTRS), contract(16, &misaligned)] {
        assert!(matches!(
            compile_glsl_str(SOURCE, &[], invalid),
            Err(ShaderError::ContractMismatch(_))
        ));
    }
    for (index, format) in [
        (0, AttrFormat::Snorm8x4),
        (1, AttrFormat::Uint16x4),
        (2, AttrFormat::Snorm8x4),
    ] {
        let mut wrong = ATTRS;
        wrong[index].format = format;
        assert!(matches!(
            compile_glsl_str(SOURCE, &[], contract(16, &wrong)),
            Err(ShaderError::ContractMismatch(_))
        ));
    }
    Ok(())
}

#[test]
fn native_fetch_preserves_unsigned_positions_signed_normals_and_half_uvs() -> anyhow::Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _cache) = lease.open()?;
    let module =
        compile_glsl_str(SOURCE, &[], contract(16, &ATTRS))?.create_shader_module(&device, None);
    let attrs = ATTRS.map(|a| w::VertexAttribute {
        format: wgpu_attr_format(a.format),
        offset: a.offset,
        shader_location: a.location,
    });
    let format = w::TextureFormat::Rgba8Unorm;
    let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: w::VertexState {
            module: &module,
            entry_point: Some("packed_vs"),
            compilation_options: Default::default(),
            buffers: &[Some(w::VertexBufferLayout {
                array_stride: 16,
                step_mode: w::VertexStepMode::Vertex,
                attributes: &attrs,
            })],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: &module,
            entry_point: Some("packed_fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    // Three corners of clip space, direction -X, UV (0.5, -0.25).
    let vertices = [[0u16, 0], [65535, 0], [0, 65535]]
        .map(|[x, y]| [x, y, 65535, 0, 0x0081, 0, 0x3800, 0xb400]);
    let buffer = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&vertices),
        usage: w::BufferUsages::VERTEX,
    });
    let target = support::target(&device, format, [2, 2]);
    let view = target.create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: Default::default(),
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let pixel = support::read_texel::<4>(&device, &queue, &target, [0, 1])?;
    assert_eq!(pixel, [255, 128, 64, 255]);
    Ok(())
}
