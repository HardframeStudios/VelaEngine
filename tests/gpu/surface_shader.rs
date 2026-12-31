//! A function of the application in the resolve. A pixel it changes has to look like an
//! ordinary material of the values it returned.
#![cfg(all(
    feature = "surface-shader",
    feature = "glsl",
    feature = "baked-light",
    feature = "clustered-lights",
    feature = "ssr",
    feature = "texture-rgba8",
    feature = "texture-rgba16f",
    not(target_arch = "wasm32")
))]
use crate::{
    baked_light::{Bench, DAY, FORMAT, LEFT, SIZE, by_vertex, stream},
    support,
};
use anyhow::{Context, Result, ensure};
use vela::{
    asset::light::BakedSurface,
    gpu::wgpu as w,
    lighting::{
        STAGE_SSR, baked::BakedLight, gpu_surface::SurfaceInputs, surface_shader::SurfaceShader,
    },
    prelude::*,
    texture::{Texture, TextureLayout},
};

/// Paint by a mask, laid over the world by surface 0 and over the object by surface 1.
pub const PAINT: &str = "
layout(std140, set = 2, binding = 20) uniform AppParams { vec4 paint; } app;
layout(set = 2, binding = 21) uniform texture2DArray app_maps;
layout(set = 2, binding = 22) uniform sampler app_sampler;

Surface app_surface(Surface s, uint id) {
    vec2 at = (id == 0u ? s.p.xy : s.object_p.xy) / 8.0 + 0.5;
    float mask = step(0.5, textureLod(sampler2DArray(app_maps, app_sampler), vec3(at, 0.0), 0.0).r);
    s.base.rgb = mix(s.base.rgb, app.paint.rgb, mask);
    s.glow.w = mix(s.glow.w, app.paint.a, mask);
    return s;
}
";
const PLAIN: Material = Material {
    color: Vec3::new(0.2, 0.3, 0.6),
    emissive: Vec3::ZERO,
    metalness: 0.,
    roughness: 0.9,
};
pub const PAINTED: Material = Material {
    color: Vec3::new(0.7, 0.1, 0.05),
    emissive: Vec3::ZERO,
    metalness: 0.,
    roughness: 0.25,
};

pub fn inputs(device: &w::Device, queue: &w::Queue) -> Result<SurfaceInputs> {
    let params = device.create_buffer(&w::BufferDescriptor {
        label: Some("paint"),
        size: 16,
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let paint = PAINTED.color.extend(PAINTED.roughness).to_array();
    queue.write_buffer(&params, 0, paint.map(f32::to_le_bytes).as_flattened());
    let layout = TextureLayout {
        size: w::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba8Unorm,
        mip_count: 1,
    };
    let mask = Texture::upload(device, queue, layout, &[&[0, 0, 0, 0, 255, 0, 0, 0]])?;
    Ok(SurfaceInputs {
        params,
        maps: mask.view.clone(),
        sampler: mask.sampler.clone(),
    })
}

fn wear(b: &mut Bench, panel: Object, material: Material, detail: SurfaceDetail) -> Result<()> {
    let mesh = b.scene.get_mut::<Mesh>(panel).context("panel")?;
    (mesh.material, mesh.surface_detail) = (material, detail);
    Ok(())
}

fn near(a: Vec3, b: Vec3) -> bool {
    a.abs_diff_eq(b, 0.002 * b.max_element())
}

#[test]
fn diffuse_hook_reaches_standard_meshes_and_leaves_direct_light_alone() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let shader = SurfaceShader::compile(
        "#define VELA_APP_INDIRECT 1
         #define VELA_APP_CLOUD_LIGHT 1
         Surface app_surface(Surface s, uint id) { return s; }
         vec2 app_cloud_light(vec2 p, float bias) { return vec2(bias, 1.0); }
         vec3 app_indirect(Surface s, vec3 bent, vec3 hemi) {
             return s.p.x < 0.0 ? hemi : vec3(0.0);
         }",
    )?;
    b.environment(Vec3::ONE);
    b.sun();
    b.panel(0., &Geometry::plane_geometry(16., 4.)?, PLAIN);
    let before = b.shot()?;
    let inputs = inputs(&b.device, &b.queue)?;
    b.pipe.renderer.set_surface_shader(Some((&shader, inputs)));
    let [left, right] = b.shot()?;
    ensure!(near(left, before[0]) && right.cmplt(before[1]).all());
    b.pipe.settings.debug_view = vela::lighting::DebugView::DirectOnly;
    let direct = b.shot()?;
    b.pipe.renderer.set_surface_shader(None);
    ensure!(direct == b.shot()? && direct[1].min_element() > 0.);
    Ok(())
}

#[test]
fn weather_hooks_change_standard_material_sun_and_final_air_separately() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let shader = SurfaceShader::compile(
        "#define VELA_APP_MATERIAL 1
         #define VELA_APP_SUN 1
         #define VELA_APP_AIR 1
         Surface app_surface(Surface s, uint id) { return s; }
         Surface app_material(Surface s) { s.base.rgb = s.base.bgr; return s; }
         float app_sun(Surface s) { return s.p.x < 0.0 ? 1.0 : 0.0; }
         vec3 app_air(vec3 ray, float depth, vec3 hdr) { return vec3(0.5, 0.25, 0.125); }",
    )?;
    b.sun();
    b.panel(0., &Geometry::plane_geometry(16., 4.)?, PLAIN);
    let view = b.pipe.settings.debug_view;
    let before = b.shot()?;
    let inputs = inputs(&b.device, &b.queue)?;
    b.pipe.renderer.set_surface_shader(Some((&shader, inputs)));
    let air = Vec3::new(0.5, 0.25, 0.125);
    ensure!(b.shot()? == [air, air]);
    b.pipe.settings.debug_view = vela::lighting::DebugView::DirectOnly;
    let [left, right] = b.shot()?;
    ensure!(left.x > left.z && left.z > 0. && right == Vec3::ZERO);
    b.pipe.renderer.set_surface_shader(None);
    b.pipe.settings.debug_view = view;
    ensure!(b.shot()? == before);
    Ok(())
}

#[test]
fn a_function_of_the_application_changes_the_surface() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let shader = SurfaceShader::compile(PAINT)?;
    b.environment(Vec3::new(0.5, 0.8, 1.));
    b.sun();
    let plain = Geometry::plane_geometry(16., 4.)?;
    let vertices = plain.vertices().len();
    let lit = plain.clone().with_light_uvs(vec![[0; 2]; vertices])?;
    let light = by_vertex(&[DAY], vertices, &[&[Vec3::new(2., 1., 0.5)]]);
    let group = b.group(&light, &[(1, 1.)])?;
    let whole: BakedSurface = stream(1);
    for (name, geometry, baked) in [
        ("whole", plain.clone(), false),
        ("clusters", plain.virtualized(64)?, false),
        ("baked", lit, true),
    ] {
        let panel = b.panel(0., &geometry, PLAIN);
        if baked {
            b.scene.insert(panel, BakedLight::new(group, whole))?;
        }
        let before = b.shot()?;
        wear(&mut b, panel, PAINTED, SurfaceDetail::Standard)?;
        let painted = b.shot()?;
        ensure!(!near(before[1], painted[1]), "{name}: the paint is unseen");

        // Without a shader `App` is an ordinary dielectric, drawn by the pipelines there were.
        wear(&mut b, panel, PLAIN, SurfaceDetail::App(0))?;
        let pipelines = b.pipe.pipelines().items.len();
        ensure!(b.shot()? == before, "{name}: another surface without paint");
        let inputs = inputs(&b.device, &b.queue)?;
        b.pipe
            .renderer
            .set_surface_shader(Some((&shader, inputs.clone())));
        let more = b.pipe.pipelines().items.len() - pipelines;
        ensure!(more == 4, "{name}: {more} more pipelines");

        // By place in the world: the right half. A standard surface is left alone.
        let [left, right] = b.shot()?;
        ensure!(near(left, before[0]), "{name}: {left} for {}", before[0]);
        ensure!(near(right, painted[1]), "{name}: {right}, {}", painted[1]);
        wear(&mut b, panel, PLAIN, SurfaceDetail::Standard)?;
        let [_, right] = b.shot()?;
        ensure!(near(right, before[1]), "{name}: standard {right}");

        // By place in the object, which goes three metres to the right: past both pixels.
        wear(&mut b, panel, PLAIN, SurfaceDetail::App(1))?;
        ensure!(near(b.shot()?[1], painted[1]), "{name}: object at rest");
        b.scene.transform_mut(panel)?.position.x = 3.;
        ensure!(near(b.shot()?[1], before[1]), "{name}: object moved");
        b.scene.transform_mut(panel)?.position.x = 0.;

        // New parameters are a buffer write, a new size of the frame a new bind group.
        wear(&mut b, panel, PLAIN, SurfaceDetail::App(0))?;
        let white = [1_f32; 4].map(f32::to_le_bytes);
        b.queue
            .write_buffer(&inputs.params, 0, white.as_flattened());
        ensure!(b.shot()?[1].min_element() > painted[1].min_element());
        let half = SIZE.map(|n| n / 2);
        b.pipe.renderer.prepare_hdr(half[0], half[1]);
        let small = support::target(&b.device, FORMAT, half).create_view(&Default::default());
        let target = std::mem::replace(&mut b.target, small);
        b.draw()?;
        let corner = LEFT.map(|n| n / 2);
        ensure!(near(b.at(corner)?, before[0]), "{name}: small");
        // The targets of the old size still show the panel.
        b.scene.set_visible(panel, false)?;
        b.draw()?;
        ensure!(b.at(corner)? == Vec3::ZERO, "{name}: old targets");
        b.scene.set_visible(panel, true)?;
        b.pipe.renderer.prepare_hdr(SIZE[0], SIZE[1]);
        b.target = target;

        b.pipe.renderer.set_surface_shader(None);
        ensure!(b.pipe.pipelines().items.len() == pipelines);
        ensure!(b.shot()? == before, "{name}: not as before");
        b.scene.remove(panel)?;
    }
    Ok(())
}

/// A mirror shows the surface the function returned.
#[test]
fn a_reflection_shows_the_same_surface() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let format = w::TextureFormat::Rgba16Float;
    let seen = |b: &mut Bench| -> Result<Vec<u8>> {
        b.draw()?;
        let hdr = &b.pipe.renderer.screen.hdr_texture;
        ensure!(hdr.format() == format);
        support::read_pixels(&b.device, &b.queue, hdr)
    };
    b.pipe.settings.set_stage(STAGE_SSR, true);
    b.camera = b
        .scene
        .add("eye")
        .with(Camera::perspective(60., 0.1, 100.))
        .id();
    b.environment(Vec3::splat(0.1));
    b.sun();
    b.scene.add("mirror").at(0., -1.1, -5.).with(Mesh::new(
        Geometry::box_geometry(12., 0.2, 12.)?,
        Material::metal(Vec3::ONE, 0.1),
    ));
    // The mask covers everything to the right of the middle of the world.
    let wall = Geometry::box_geometry(4., 3., 0.2)?;
    let wall = b
        .scene
        .add("wall")
        .at(2.1, 0.5, -8.)
        .with(Mesh::new(wall, PLAIN));
    let wall = wall.id();
    let plain = seen(&mut b)?;
    wear(&mut b, wall, PAINTED, SurfaceDetail::Standard)?;
    let painted = seen(&mut b)?;
    wear(&mut b, wall, PLAIN, SurfaceDetail::App(0))?;
    let shader = SurfaceShader::compile(PAINT)?;
    let inputs = inputs(&b.device, &b.queue)?;
    b.pipe.renderer.set_surface_shader(Some((&shader, inputs)));
    let shown = seen(&mut b)?;
    // The mirror alone fills the lower third.
    let floor = plain.len() * 2 / 3..;
    let differ = |a: &[u8], b: &[u8]| {
        let halves = |x: &[u8]| {
            x.as_chunks()
                .0
                .iter()
                .map(|&h| u16::from_le_bytes(h))
                .collect::<Vec<_>>()
        };
        let pairs = halves(a).into_iter().zip(halves(b));
        pairs.filter(|&(a, b)| a.abs_diff(b) > 8).count()
    };
    let changed = differ(&plain[floor.clone()], &painted[floor.clone()]);
    ensure!(changed > 60, "the mirror shows no paint: {changed}");
    let wrong = differ(&shown, &painted);
    ensure!(
        wrong == 0,
        "{wrong} values differ, the paint changes {changed}"
    );
    Ok(())
}

#[test]
fn a_mistake_in_the_source_is_an_error() -> Result<()> {
    let error = SurfaceShader::compile("Surface app_surface(Surface s, uint id) { return lost; }")
        .err()
        .context("compiled")?;
    ensure!(error.to_string().contains("lost"), "{error}");
    Ok(())
}
