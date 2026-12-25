//! A dim room with a rug, a rolled up one and a pane of glass before a dark passage.
use crate::GLASS;
use anyhow::{Context, Result, ensure};
use vela::{
    gpu::wgpu as w,
    lighting::{LightingPipeline, gpu_surface::SurfaceInputs, ibl::Probe},
    prelude::*,
    texture::{AlphaMode, MaterialTable, PbrMaterial, Texture, TextureLayout},
};

pub const MASK: u32 = 256;
const WINDOW: Vec3 = Vec3::new(9., 9.5, 10.);
const WALLS: Vec3 = Vec3::new(0.1, 0.095, 0.09);
/// Triangles of a cluster of the roll.
const CLUSTER: u32 = 64;

/// `Rug` of `rug.glsl`.
pub const RUG: [f32; 8] = [0.33, 0.27, 0.2, 0.55, 0.32, 0.3, 260., 0.];

fn matte(color: Vec3, roughness: f32) -> Material {
    Material {
        color,
        roughness,
        ..Default::default()
    }
}

pub struct Objects {
    pub camera: Object,
    pub rugs: [Object; 2],
}

/// `mesh`, `position`: boxes given by their size.
pub fn build(scene: &mut Scene) -> Result<Objects> {
    let mut block = |name: &str, size: [f32; 3], at: [f32; 3], material: Material| -> Result<_> {
        let [x, y, z] = size;
        let mesh = Mesh::new(Geometry::box_geometry(x, y, z)?, material);
        let [x, y, z] = at;
        let mesh = mesh.as_static().with_shadows(true);
        Ok(scene.add(name).at(x, y, z).with(mesh).id())
    };
    let (plaster, wood) = (Vec3::new(0.62, 0.59, 0.54), Vec3::new(0.24, 0.14, 0.08));
    block("floor", [9.2, 0.2, 9.8], [0., -0.1, -0.9], matte(wood, 0.5))?;
    for (size, at) in [
        ([5.4, 3., 0.2], [-1.8, 1.5, -3.]),
        ([0.9, 3., 0.2], [3.95, 1.5, -3.]),
        ([2.7, 0.5, 0.2], [2.2, 2.75, -3.]),
        ([0.2, 3., 8.], [-4.5, 1.5, 0.]),
        ([0.2, 3., 8.], [4.5, 1.5, 0.]),
    ] {
        block("wall", size, at, matte(plaster, 0.9))?;
    }
    // Behind the glass: dark, with one lamp and one thing to look at.
    block(
        "passage",
        [4.6, 3., 0.1],
        [2.2, 1.5, -5.6],
        matte(Vec3::splat(0.03), 0.9),
    )?;
    block(
        "shelf",
        [0.5, 1.3, 0.5],
        [2.9, 0.65, -4.4],
        matte(Vec3::new(0.5, 0.12, 0.05), 0.7),
    )?;
    let rug = matte(Vec3::new(0.34, 0.07, 0.075), 0.95);
    let flat = block("rug", [4.4, 0.03, 3.2], [-0.8, 0.015, 0.4], rug)?;
    let roll = Geometry::cylinder_geometry(0.22, 0.22, 2.4, 96)?.virtualized(CLUSTER)?;
    let roll = scene
        .add("rolled rug")
        .at(-0.9, 0.22, -2.3)
        .rotate(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2))
        .with(Mesh::new(roll, rug).as_static().with_shadows(true))
        .id();
    let pane = Mesh::new(
        Geometry::plane_geometry(2.6, 2.5)?,
        matte(Vec3::splat(0.5), 0.05),
    );
    scene
        .add("glass")
        .at(2.2, 1.25, -2.95)
        .with(pane.with_shadows(false).with_material_id(GLASS));
    let sun = DirectionalLight::new(Vec3::new(1., 0.93, 0.82), 1.4).with_shadows(true);
    scene.add("sun").at(1.5, 6., 5.).with(sun);
    let camera = scene
        .add("camera")
        .with(Camera::perspective(48., 0.1, 60.))
        .id();
    Ok(Objects {
        camera,
        rugs: [flat, roll],
    })
}

/// A room with one bright window behind the eye. The glass has nothing else to mirror.
pub fn environment(pipe: &mut LightingPipeline, queue: &w::Queue) -> Result<()> {
    const SIZE: [u32; 2] = [128, 64];
    let mut texels = Vec::with_capacity((SIZE[0] * SIZE[1]) as usize);
    texels.extend((0..SIZE[1]).flat_map(|y| {
        (0..SIZE[0]).map(move |x| {
            // Column 0 looks along +Z, row 32 to the horizon.
            let x = (x + SIZE[0] / 2) % SIZE[0];
            let pane = (59..68).contains(&x) && (25..34).contains(&y);
            let bar = x == 63 || y == 29;
            (if pane && !bar { WINDOW } else { WALLS }).to_array()
        })
    }));
    let probe = Probe::bake(&texels, SIZE, 64, 128).context("environment")?;
    ensure!(pipe.renderer.set_environment(queue, Some(&probe)));
    Ok(())
}

/// The path that feet took over the rug.
pub fn mask() -> Vec<u8> {
    let mut texels = Vec::with_capacity((MASK * MASK) as usize * 4);
    let at = |i: u32| (i as f32 + 0.5) / MASK as f32 * 8. - 4.;
    texels.extend((0..MASK).flat_map(|z| {
        (0..MASK).flat_map(move |x| {
            let (x, z) = (at(x), at(z));
            let path = (z - 0.5 - 0.5 * (x * 1.3).sin()).abs() / 0.32;
            let ragged = 0.25 * ((x * 9.).sin() * (z * 11.).cos());
            let worn = (1.15 - path + ragged).clamp(0., 1.) * 0.6;
            [(worn * 255.) as u8, 0, 0, 255]
        })
    }));
    texels
}

fn rgba(size: u32) -> TextureLayout {
    TextureLayout {
        size: w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: 1,
    }
}

pub fn inputs(device: &w::Device, queue: &w::Queue) -> Result<SurfaceInputs> {
    let params = device.create_buffer(&w::BufferDescriptor {
        label: Some("rug"),
        size: size_of_val(&RUG) as u64,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&params, 0, RUG.map(f32::to_le_bytes).as_flattened());
    let mask = Texture::upload(device, queue, rgba(MASK), &[&mask()])?;
    Ok(SurfaceInputs {
        params,
        maps: mask.view.clone(),
        sampler: mask.sampler.clone(),
    })
}

/// [`GLASS`]: clear, and it mirrors like any other glass.
pub fn glass(device: &w::Device, queue: &w::Queue, opacity: f32) -> Result<MaterialTable> {
    let white = Texture::upload(device, queue, rgba(1), &[&[255; 4]])?;
    let glass = PbrMaterial {
        alpha: AlphaMode::Blend,
        opacity,
        ..Default::default()
    };
    Ok(MaterialTable::new(white, [glass]))
}
