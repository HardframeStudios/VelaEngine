//! In-place compute control: does the same work without round-tripping masks.
use super::grid::{Grid, Sphere};
use anyhow::{Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{
        gpu::LitRenderer,
        gpu_layouts::{create_compute_pipeline, storage_buffer},
    },
    prelude::Affine3A,
    vela_shader::{ShaderContract, StageMask, compile_glsl_str},
};

pub struct Control {
    pub cells: w::Buffer,
    pub lights: w::Buffer,
    pub staging: Vec<[f32; 4]>,
    pub pipeline: w::ComputePipeline,
    pub layout: w::BindGroupLayout,
    pub bindings: Option<(w::Buffer, w::Buffer, w::BindGroup)>,
    pub rows: u32,
    pub stride: u32,
}

impl Control {
    pub fn new(device: &w::Device, queue: &w::Queue, grid: &Grid) -> Result<Self> {
        let contract = ShaderContract::new("plaza_spheres")
            .storage_ro(0, 0, "cells", StageMask::COMPUTE, Some(16))
            .storage_ro(0, 1, "lights", StageMask::COMPUTE, Some(16))
            .storage_rw(0, 2, "headers", StageMask::COMPUTE, Some(8))
            .storage_rw(0, 3, "indices", StageMask::COMPUTE, Some(4))
            .compute_entry("spheres_cs", [64, 1, 1]);
        let shader = compile_glsl_str(include_str!("spheres.glsl"), &[], contract)?;
        let layout = shader.contract.create_bind_group_layout(device, 0, None);
        let module = shader.create_shader_module(device, None);
        let pipeline = create_compute_pipeline(device, "plaza", &layout, &module, "spheres_cs");
        let mut data = Vec::with_capacity(grid.cells.len() * 2);
        for cell in &grid.cells {
            data.push(cell.sphere.center.extend(cell.sphere.radius).to_array());
            data.push([cell.slot as f32, 0.0, 0.0, 0.0]);
        }
        let cells = storage_buffer(device, "plaza cells", data.len() as u64 * 16);
        queue.write_buffer(&cells, 0, bytemuck::cast_slice(&data));
        let lights = storage_buffer(device, "plaza lights", (grid.width + 1) as u64 * 16);
        Ok(Self {
            cells,
            lights,
            pipeline,
            layout,
            bindings: None,
            rows: grid.cells.len() as u32,
            stride: grid.width as u32,
            staging: Vec::with_capacity(grid.width + 1),
        })
    }

    pub fn encode(
        &mut self,
        renderer: &mut LitRenderer,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        view: Affine3A,
        cutoff: f32,
    ) -> Result<()> {
        let lights = &renderer.uploaded_lights;
        ensure!(
            lights.len() <= self.stride as usize
                && self.stride * self.rows <= renderer.indices_capacity,
            "GPU control exceeds device limits"
        );
        self.staging.clear();
        self.staging
            .push([lights.len() as f32, self.stride as f32, 0.0, 0.0]);
        self.staging.extend(lights.iter().map(|lamp| {
            let sphere = Sphere::emitter(lamp, view, cutoff);
            sphere.center.extend(sphere.radius).to_array()
        }));
        queue.write_buffer(&self.lights, 0, bytemuck::cast_slice(&self.staging));
        let (headers, indices) = (&renderer.cell_headers, &renderer.cell_indices);
        if self
            .bindings
            .as_ref()
            .is_some_and(|(h, i, _)| h != headers || i != indices)
        {
            self.bindings = None;
        }
        let (_, _, bindings) = self.bindings.get_or_insert_with(|| {
            let entries = [
                (0, &self.cells),
                (1, &self.lights),
                (2, headers),
                (3, indices),
            ]
            .map(|(binding, buf)| w::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            });
            let group = renderer.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("plaza"),
                layout: &self.layout,
                entries: &entries,
            });
            (headers.clone(), indices.clone(), group)
        });
        encoder.clear_buffer(headers, 0, None);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &*bindings, &[]);
        pass.dispatch_workgroups(self.rows, 1, 1);
        renderer.active_grid_dims = [0; 3];
        Ok(())
    }
}
