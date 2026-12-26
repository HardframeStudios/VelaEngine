use crate::support;
use vela::{
    geometry::packed::{pack_normals, pack_positions, pack_uvs},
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
    let mut streams = ShaderContract::new("compact streams")
        .vertex_entry("packed_vs")
        .fragment_entry("packed_fs");
    streams.vertex_buffers.reserve(ATTRS.len());
    for mut attr in ATTRS {
        attr.offset = 0;
        let stride = wgpu_attr_format(attr.format).size();
        streams = streams.vertex_stream(attr.location, stride, VertexStep::Vertex, &[attr]);
    }
    let attrs = ATTRS.map(|a| w::VertexAttribute {
        format: wgpu_attr_format(a.format),
        offset: 0,
        shader_location: a.location,
    });
    let module = compile_glsl_str(SOURCE, &[], streams)?.create_shader_module(&device, None);
    let layouts = attrs.each_ref().map(|a| {
        Some(w::VertexBufferLayout {
            array_stride: a.format.size(),
            step_mode: w::VertexStepMode::Vertex,
            attributes: std::slice::from_ref(a),
        })
    });
    let format = w::TextureFormat::Rgba8Unorm;
    let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: w::VertexState {
            module: &module,
            entry_point: Some("packed_vs"),
            compilation_options: Default::default(),
            buffers: &layouts,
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
    let mut p = [[0; 4]; 8];
    let mut n = [[0; 4]; 8];
    let mut t = [[0; 2]; 8];
    let mut points = [[0., 0., 1.]; 8];
    points[1][0] = 1.;
    points[2][1] = 1.;
    pack_positions(&mut p, &points, [0.; 3], [1.; 3])?;
    pack_normals(&mut n, &[[-1., 0., 0.]; 8])?;
    pack_uvs(&mut t, &[[0.5, -0.25]; 8])?;
    let buffers = [
        bytemuck::cast_slice(&p),
        bytemuck::cast_slice(&n),
        bytemuck::cast_slice(&t),
    ]
    .map(|contents| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: w::BufferUsages::VERTEX,
        })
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
        for (slot, buffer) in buffers.iter().enumerate() {
            pass.set_vertex_buffer(slot as u32, buffer.slice(..));
        }
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let pixel = support::read_texel::<4>(&device, &queue, &target, [0, 1])?;
    // 0.5 * 255 = 127.5, and Vulkan allows either of the two nearest integers.
    assert!(matches!(pixel, [255, 127 | 128, 64, 255]), "{pixel:?}");
    Ok(())
}
