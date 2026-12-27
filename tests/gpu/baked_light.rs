//! Baked light in `LightingPipeline`, read before exposure and tone mapping.
#![cfg(all(
    feature = "baked-light",
    feature = "clustered-lights",
    feature = "texture-rgba16f",
    not(target_arch = "wasm32")
))]
use crate::support;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;
use vela::{
    asset::{
        AssetData, Node,
        light::{
            AssetLight, BakedSurface, LightContent, LightEncoding, LightGroup, LightLayer,
            LightMap, LightStream, LightSurface, pack_rgb9e5,
        },
        lod::LodInstantiateOptions,
    },
    gpu::{Refused, RenderError, wgpu as w},
    lighting::{
        LightingPipeline, STAGE_CLUSTERED_LIGHTS, STAGE_HDR,
        baked::{BakedGroup, BakedLight, BakedLightError},
        baked_gpu::{BakedLightOptions, LightMapError},
    },
    prelude::*,
    simd::{f16_to_f32, f32_to_f16},
    texture::TextureLayout,
    three::InstancedMesh,
};

pub const SIZE: [u32; 2] = [64, 32];
pub const LEFT: [u32; 2] = [16, 16];
pub const RIGHT: [u32; 2] = [48, 16];
pub const FORMAT: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
pub const DAY: LightContent = LightContent(LightContent::SUN.0 | LightContent::SKY.0);
pub const WARM: Vec3 = Vec3::new(3., 1.5, 0.25);

pub struct Bench {
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipe: LightingPipeline,
    pub target: w::TextureView,
    pub scene: Scene,
    pub camera: Object,
    // Closed last: the device must outlive nothing of the above.
    pub _guards: (support::Pipelines, support::Lease),
}

impl Bench {
    /// An orthographic view of 8 by 4 metres. `None` without a GPU.
    pub fn new() -> Result<Option<Self>> {
        let Some(lease) = support::lease() else {
            return Ok(None);
        };
        let (device, queue, pipelines) = lease.open()?;
        let mut pipe = LightingPipeline::new(&device, &queue, FORMAT, SIZE[0], SIZE[1], 64);
        pipe.settings.stages = STAGE_HDR | STAGE_CLUSTERED_LIGHTS;
        pipe.settings.hdr.linear_output = true;
        let target = support::target(&device, FORMAT, SIZE).create_view(&Default::default());
        let mut scene = Scene::new();
        scene.background = Vec3::ZERO;
        let camera = scene
            .add("camera")
            .at(0., 0., 4.)
            .with(Camera::orthographic(4., 0.1, 100.))
            .id();
        Ok(Some(Self {
            device,
            queue,
            pipe,
            target,
            scene,
            camera,
            _guards: (pipelines, lease),
        }))
    }

    /// A panel in the left (`-2`) or right (`2`) half.
    pub fn panel(&mut self, x: f32, geometry: &Geometry, material: Material) -> Object {
        self.scene
            .add("panel")
            .at(x, 0., 0.)
            .with(Mesh::new(geometry.clone(), material))
            .id()
    }

    pub fn environment(&mut self, sky: Vec3) -> Object {
        self.scene
            .add("sky")
            .with(HemisphereLight::new(sky, sky, 1.))
            .id()
    }

    pub fn sun(&mut self) -> Object {
        self.scene
            .add("sun")
            .at(1., 1., 3.)
            .with(DirectionalLight::new(Vec3::ONE, 5.))
            .id()
    }

    pub fn group(&mut self, light: &Arc<AssetLight>, layers: &[(u32, f32)]) -> Result<Object> {
        let active = LightGroup::new(layers).context("too many layers")?;
        let light = Arc::clone(light);
        Ok(self
            .scene
            .add("group")
            .with(BakedGroup { light, active })
            .id())
    }

    pub fn weigh(&mut self, group: Object, layer: u32, weight: f32) -> Result<()> {
        let group = self.scene.get_mut::<BakedGroup>(group).context("group")?;
        ensure!(
            group.set_weight(layer, weight),
            "layer {layer} is not active"
        );
        Ok(())
    }

    pub fn draw(&mut self) -> Result<(), RenderError> {
        self.pipe
            .render(&self.queue, &mut self.scene, self.camera, &self.target)
    }

    pub fn at(&self, pixel: [u32; 2]) -> Result<Vec3> {
        let texture = &self.pipe.renderer.screen.hdr_texture;
        let texel: [u8; 8] = support::read_texel(&self.device, &self.queue, texture, pixel)?;
        Ok(Vec3::from_array(std::array::from_fn(|i| {
            f16_to_f32(u16::from_le_bytes([texel[2 * i], texel[2 * i + 1]]))
        })))
    }

    pub fn shot(&mut self) -> Result<[Vec3; 2]> {
        self.draw()?;
        Ok([self.at(LEFT)?, self.at(RIGHT)?])
    }

    /// Load one map of `size` whose mips hold the given colours.
    pub fn load(
        &mut self,
        light: &Arc<AssetLight>,
        layer: u32,
        size: u32,
        mips: &[Vec3],
    ) -> Result<(), LightMapError> {
        let mut levels = Vec::with_capacity(mips.len());
        levels.extend(
            mips.iter()
                .enumerate()
                .map(|(mip, &color)| texels((size >> mip).pow(2), |_| color)),
        );
        self.pipe.baked.load_map(
            &self.device,
            &self.queue,
            (light, layer),
            layout(size, mips.len() as u32),
            &levels,
        )
    }
}

pub fn layout(size: u32, mip_count: u32) -> TextureLayout {
    TextureLayout {
        size: w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        format: w::TextureFormat::Rgba16Float,
        mip_count,
    }
}

pub fn texels(count: u32, color: impl Fn(u32) -> Vec3) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count as usize * 8);
    for i in 0..count {
        let color = color(i).extend(1.).to_array();
        bytes.extend(color.map(f32_to_f16).iter().flat_map(|h| h.to_le_bytes()));
    }
    bytes
}

pub fn near(a: Vec3, b: Vec3) -> bool {
    a.abs_diff_eq(b, 0.004 * b.abs().max_element().max(0.25))
}

pub fn matte(color: f32) -> Material {
    Material {
        color: Vec3::splat(color),
        roughness: 1.,
        ..Default::default()
    }
}

/// 3 by 3 metres with light UVs over all of the square.
pub fn quad() -> Result<Geometry> {
    let quad = Geometry::plane_geometry(3., 3.)?;
    let mut uvs = Vec::with_capacity(quad.vertices().len());
    uvs.extend(quad.vertices().iter().map(|v| {
        let [x, y, _] = v.position;
        [x, y].map(|c| if c > 0. { u16::MAX } else { 0 })
    }));
    Ok(quad.with_light_uvs(uvs)?)
}

/// Layers of even light by vertex, one stream for every entry of `colors`.
pub fn by_vertex(content: &[LightContent], vertices: usize, colors: &[&[Vec3]]) -> Arc<AssetLight> {
    let mut light = AssetLight::default();
    light
        .layers
        .extend(content.iter().map(|&contains| LightLayer {
            contains,
            ..Default::default()
        }));
    light.streams.extend(colors.iter().map(|colors| {
        LightStream {
            geometry: 1,
            planes: colors
                .iter()
                .map(|color| Some(vec![pack_rgb9e5(color.to_array()); vertices].into()))
                .collect(),
        }
    }));
    Arc::new(light)
}

pub fn by_map(content: &[LightContent], size: u32, encoding: &[LightEncoding]) -> Arc<AssetLight> {
    let mut light = AssetLight::default();
    light
        .layers
        .extend(content.iter().zip(encoding).map(|(&contains, &encoding)| {
            let file = "test".into();
            LightLayer {
                contains,
                map: Some(LightMap {
                    file,
                    size,
                    encoding,
                }),
                ..Default::default()
            }
        }));
    Arc::new(light)
}

pub fn stream(stream: u32) -> BakedSurface {
    BakedSurface::Vertices { stream }
}

pub const WHOLE_MAP: BakedSurface = BakedSurface::Maps {
    rect: [0., 0., 1., 1.],
    texels_per_metre: 1.,
};

/// A white matte surface under an even environment sends out what arrives. The same light
/// baked, with the live sky and sun replaced, must give the same picture.
#[test]
fn baked_light_stands_in_for_the_live_light() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let n = quad.vertices().len();
    let left = b.panel(-2., &quad, matte(1.));
    b.panel(2., &quad, matte(0.));
    b.environment(WARM);
    let [live, glossy] = b.shot()?;
    ensure!(near(live, WARM), "live {live} for {WARM}");
    ensure!(
        b.pipe.renderer.baked.get().is_none(),
        "made without a lit surface"
    );

    let vertices = by_vertex(&[DAY], n, &[&[WARM]]);
    let maps = by_map(&[DAY], 4, &[LightEncoding::Linear]);
    b.load(&maps, 1, 4, &[WARM])?;
    for (light, surface) in [(vertices, stream(1)), (maps, WHOLE_MAP)] {
        let group = b.group(&light, &[(1, 1.)])?;
        b.scene.insert(left, BakedLight::new(group, surface))?;
        let sun = b.sun();
        // The sun is baked, so only its glint is left. The black surface has the same one.
        let [with_sun, black_with_sun] = b.shot()?;
        ensure!(b.pipe.baked.visible, "{surface:?} is not seen as lit");
        let glint = black_with_sun - glossy;
        ensure!(glint.min_element() > 0.001, "the sun has no glint: {glint}");
        ensure!(
            near(with_sun, WARM + glint),
            "{surface:?}: {with_sun} for {WARM} + {glint}"
        );
        b.scene.remove(sun)?;
        let [baked, neighbour] = b.shot()?;
        ensure!(near(baked, WARM), "{surface:?}: {baked} for {WARM}");
        ensure!(neighbour == glossy, "the neighbour changed: {neighbour}");

        // Without weight nothing diffuse remains, not even of the live light.
        b.pipe.settings.baked.reflection_dimming = 0.;
        b.weigh(group, 1, 0.)?;
        let [dark, _] = b.shot()?;
        ensure!(near(dark, glossy), "{surface:?}: {dark} for {glossy}");
        // And reflections go with the light when they should.
        b.pipe.settings.baked.reflection_dimming = 1.;
        ensure!(b.shot()?[0] == Vec3::ZERO, "a reflection in the dark");
        b.weigh(group, 1, 0.5)?;
        let [dusk, _] = b.shot()?;
        ensure!(near(dusk, WARM / 2.), "{surface:?}: {dusk} at half light");
        b.pipe.settings.baked.reflection_dimming = 0.5;
        let [dusk, _] = b.shot()?;
        let expected = (WARM - glossy) * 0.5 + glossy * 0.75;
        ensure!(near(dusk, expected), "{dusk} for {expected}");
        b.pipe.settings.baked = Default::default();
    }
    Ok(())
}

#[test]
fn metal_keeps_its_reflection_and_takes_no_diffuse_light() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let n = quad.vertices().len();
    let metal = Material::metal(Vec3::new(1., 0.7, 0.3), 0.4);
    let left = b.panel(-2., &quad, metal);
    b.panel(2., &quad, metal);
    b.environment(Vec3::ONE);
    b.sun();
    let [live, _] = b.shot()?;
    // Four times brighter than the open sky: reflections are dimmed, never raised.
    let light = by_vertex(&[DAY], n, &[&[Vec3::splat(4.)]]);
    let group = b.group(&light, &[(1, 1.)])?;
    b.scene.insert(left, BakedLight::new(group, stream(1)))?;
    let [lit, reference] = b.shot()?;
    ensure!(live.min_element() > 0.1, "a black metal: {live}");
    ensure!(near(reference, live), "{reference} for {live}");
    ensure!(near(lit, live), "{lit} for {live}");
    Ok(())
}

/// Lamps that move add to baked light, and baked lamps add to the live sun and sky.
#[test]
fn local_light_adds_up() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let n = quad.vertices().len();
    let white = b.panel(-2., &quad, matte(1.));
    b.environment(WARM);
    b.sun();
    let lamp = |b: &mut Bench| {
        let light = PointLight::new(Vec3::ONE, 8., 10.);
        b.scene.add("lamp").at(-2., 0., 2.).with(light).id()
    };
    let [day, _] = b.shot()?;
    let id = lamp(&mut b);
    let shine = b.shot()?[0] - day;
    b.scene.remove(id)?;
    ensure!(shine.min_element() > 0.1, "the lamp is dark: {shine}");

    let light = by_vertex(&[DAY, LightContent::LOCAL], n, &[&[Vec3::ONE, Vec3::X]]);
    let group = b.group(&light, &[(2, 0.)])?;
    b.scene.insert(white, BakedLight::new(group, stream(1)))?;
    ensure!(
        near(b.shot()?[0], day),
        "a lamp without weight changed the day"
    );
    b.weigh(group, 2, 2.)?;
    let added = b.shot()?[0] - day;
    ensure!(added.x > 1.7 && added.x < 2., "a baked lamp of 2: {added}");
    ensure!(added.y.abs() < 0.01 && added.z.abs() < 0.01, "{added}");

    let group = b.group(&light, &[(1, 1.)])?;
    b.scene.insert(white, BakedLight::new(group, stream(1)))?;
    let [baked, _] = b.shot()?;
    lamp(&mut b);
    let again = b.shot()?[0] - baked;
    ensure!(
        near(again, shine),
        "a live lamp on baked light: {again} for {shine}"
    );
    Ok(())
}

/// Weights 0, 1/2, 1 of one group leave the other alone, and new layers reuse the room of
/// the old ones: no geometry goes up again, no buffer or texture is made.
#[test]
fn weights_and_layers_change_in_place() -> Result<()> {
    const LAYERS: u32 = 7;
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let n = quad.vertices().len();
    let (left, right) = (
        b.panel(-2., &quad, matte(1.)),
        b.panel(2., &quad, matte(1.)),
    );
    let color = |layer: u32| Vec3::new(layer as f32, 1., 8. - layer as f32);
    let mut colors = Vec::with_capacity(LAYERS as usize);
    colors.extend((1..=LAYERS).map(color));
    let content = [DAY; LAYERS as usize];
    let vertices = by_vertex(&content, n, &[&colors, &colors]);
    let maps = by_map(&content, 4, &[LightEncoding::Linear; LAYERS as usize]);
    b.pipe.baked.options = BakedLightOptions {
        map_places: 4,
        ..Default::default()
    };
    for (light, surfaces) in [(vertices, [stream(1), stream(2)]), (maps, [WHOLE_MAP; 2])] {
        let mapped = surfaces[0] == WHOLE_MAP;
        if mapped {
            b.load(&light, 1, 4, &[color(1)])?;
            b.load(&light, 2, 4, &[color(2)])?;
        }
        let (moving, still) = (
            b.group(&light, &[(1, 1.), (2, 0.)])?,
            b.group(&light, &[(1, 1.)])?,
        );
        for (object, group, surface) in [(left, moving, surfaces[0]), (right, still, surfaces[1])] {
            b.scene.insert(object, BakedLight::new(group, surface))?;
        }
        // No live light, so all of the picture is baked and the first shot is the unit.
        let [unit, neighbour] = b.shot()?;
        let share = unit.y;
        ensure!((0.9..1.).contains(&share), "diffuse share {share}");
        ensure!(near(unit, color(1) * share), "{unit}");
        let mut previous = 1;
        // The first change may grow into the spare room, later ones may not.
        let mut counts = None;
        for step in 0..3 * LAYERS {
            let next = previous % LAYERS + 1;
            if mapped {
                b.load(&light, next, 4, &[color(next)])?;
            }
            let active = LightGroup::new(&[(previous, 1.), (next, 0.)]).context("group")?;
            b.scene
                .get_mut::<BakedGroup>(moving)
                .context("group")?
                .active = active;
            b.draw()?;
            let rebuilds = b.pipe.baked.rebuilds;
            for weight in [0., 0.5, 1.] {
                b.weigh(moving, previous, 1. - weight)?;
                b.weigh(moving, next, weight)?;
                let [lit, other] = b.shot()?;
                let expected = color(previous).lerp(color(next), weight) * share;
                ensure!(
                    near(lit, expected),
                    "step {step}, {weight}: {lit}, {expected}"
                );
                ensure!(other == neighbour, "the neighbour changed: {other}");
            }
            let baked = &b.pipe.baked;
            ensure!(baked.rebuilds == rebuilds, "a weight wrote all records");
            let gpu = vela::gpu::lock_scene(&b.pipe.scene_gpu);
            let now = (
                baked.resources_created,
                baked.planes.buffers_created,
                baked.planes.capacity,
                gpu.pool.vertex_moves,
                gpu.pool.generation,
            );
            ensure!(
                *counts.get_or_insert(now) == now,
                "step {step}: {now:?}, {counts:?}"
            );
            previous = next;
        }
    }
    Ok(())
}

/// The place in the map: orientation, the rectangle, a mip by distance, square roots.
#[test]
fn maps_are_read_where_the_surface_says() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let left = b.panel(-2., &quad, matte(1.));
    // Red grows with u, green with v: texel centres of an 8 by 8 map.
    let light = by_map(&[DAY], 8, &[LightEncoding::Linear]);
    let ramp = texels(64, |i| Vec3::new((i % 8) as f32, (i / 8) as f32, 1.));
    let (device, queue) = (b.device.clone(), b.queue.clone());
    b.pipe
        .baked
        .load_map(&device, &queue, (&light, 1), layout(8, 1), &[ramp])?;
    let group = b.group(&light, &[(1, 1.)])?;
    for rect in [[0., 0., 1., 1.], [0.5, 0.25, 0.25, 0.5]] {
        let surface = BakedSurface::Maps {
            rect,
            texels_per_metre: 1.,
        };
        b.scene.insert(left, BakedLight::new(group, surface))?;
        b.draw()?;
        for pixel in [[8, 8], [16, 16], [22, 10], [11, 24]] {
            // 8 pixels per metre, the panel spans 3 metres around (-2, 0).
            let place = |p: u32, center: f32, sign: f32| {
                ((p as f32 + 0.5 - center) / 8. * sign / 3. + 0.5).clamp(0., 1.)
            };
            let (u, v) = (place(pixel[0], 16., 1.), place(pixel[1], 16., -1.));
            let texel = |at: f32| (at * 8. - 0.5).clamp(0., 7.);
            let expected = [texel(rect[0] + u * rect[2]), texel(rect[1] + v * rect[3])];
            let found = b.at(pixel)?;
            let found = [found.x / found.z, found.y / found.z];
            ensure!(
                found
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 0.03),
                "{rect:?} at {pixel:?}: {found:?} for {expected:?}"
            );
        }
    }

    // One pixel covers 1/8 metre: 32 texels per metre are four texels, the second mip.
    b.pipe.baked.unload_maps();
    let mips = [Vec3::X, Vec3::Y, Vec3::Z];
    b.load(&light, 1, 8, &mips)?;
    for (texels_per_metre, mip) in [(4., 0), (8., 0), (16., 1), (32., 2), (900., 2)] {
        let surface = BakedSurface::Maps {
            rect: [0., 0., 1., 1.],
            texels_per_metre,
        };
        b.scene.insert(left, BakedLight::new(group, surface))?;
        let [found, _] = b.shot()?;
        let expected = mips[mip] * found.max_element();
        ensure!(
            near(found, expected),
            "{texels_per_metre}: {found}, {expected}"
        );
    }

    // `range * texel²`, with a range of its own for each layer.
    b.pipe.baked.unload_maps();
    let roots = [8., 2.].map(|range| LightEncoding::SquareRoot { range });
    let light = by_map(&[DAY, DAY], 4, &roots);
    b.load(&light, 1, 4, &[Vec3::new(0.5, 1., 0.)])?;
    b.load(&light, 2, 4, &[Vec3::new(1., 0., 0.5)])?;
    let group = b.group(&light, &[(1, 1.), (2, 0.5)])?;
    b.scene.insert(left, BakedLight::new(group, WHOLE_MAP))?;
    let [found, _] = b.shot()?;
    let expected = Vec3::new(3., 8., 0.25) * (found.y / 8.);
    ensure!(near(found, expected), "{found} for {expected}");
    Ok(())
}

/// Every level of detail has light of its own, and one without any takes the live light.
#[test]
fn levels_and_instances_have_their_own_light() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let (fine, coarse) = (quad()?, quad()?);
    let n = fine.vertices().len();
    let mesh = Mesh::new(fine.clone(), matte(1.)).with_lod(coarse, 0.1)?;
    let object = b.scene.add("levels").at(-2., 0., 0.).with(mesh).id();
    b.environment(Vec3::ONE);
    let light = by_vertex(&[DAY], n, &[&[Vec3::X * 2.], &[Vec3::Y * 2.]]);
    let group = b.group(&light, &[(1, 1.)])?;
    for (lod_pixels, second, expected) in [
        (0.01, Some(stream(2)), [2., 0.]),
        (100., Some(stream(2)), [0., 2.]),
        (0.01, None, [2., 0.]),
        (100., None, [1., 1.]),
    ] {
        b.scene
            .get_mut::<Camera>(b.camera)
            .context("camera")?
            .lod_pixels = lod_pixels;
        b.pipe.list.lod_fade = 0.;
        let surfaces = vec![Some(stream(1)), second];
        b.scene.insert(object, BakedLight { group, surfaces })?;
        b.pipe.settings.baked.reflection_dimming = 0.;
        let [found, _] = b.shot()?;
        let expected = Vec3::new(expected[0], expected[1], found.z);
        ensure!(
            found.abs_diff_eq(expected, 0.12),
            "{lod_pixels} px, {second:?}: {found} for {expected}"
        );
    }
    b.scene.remove(object)?;

    let mut panels = InstancedMesh::new(fine, matte(1.), 2);
    for (i, x) in [-2., 2.].into_iter().enumerate() {
        let place = Affine3A::from_translation(Vec3::X * x);
        ensure!(panels.set_matrix_at(i, place), "instance {i}");
    }
    let object = b.scene.add("instances").with(panels).id();
    for (surfaces, second) in [
        (vec![Some(stream(1))], Vec3::X),
        (vec![Some(stream(1)), Some(stream(2))], Vec3::Y),
    ] {
        b.scene.insert(object, BakedLight { group, surfaces })?;
        let [first, other] = b.shot()?;
        ensure!(first.x > 1.8 && first.y < 0.2, "{first}");
        ensure!(other.dot(second) > 1.8, "{other} for {second}");
    }
    Ok(())
}

/// Flat clusters keep the vertices of their mesh and with them the light. Pages of a
/// cluster tree have others, whose light lies behind it.
#[test]
fn clusters_of_the_mesh_are_lit() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let grid = Geometry::surface(24, 24, |u, v| {
        Vertex::new(Vec3::new((u - 0.5) * 40., (v - 0.5) * 40., 0.), Vec3::Z)
    })?;
    // `surface` may wind either way: clusters are culled by their cone.
    let mesh = Mesh::new(grid.clustered(32)?, matte(1.));
    let pages = grid.virtualized(64)?;
    let values = grid.vertices().len() + pages.dag().map_or(0, |dag| dag.light_vertices());
    let paged = Mesh::new(pages, matte(1.));
    let light = by_vertex(&[DAY], grid.vertices().len(), &[&[Vec3::X * 2.]]);
    let group = b.group(&light, &[(1, 1.)])?;
    b.environment(Vec3::Y);
    let object = b.scene.add("grid").with(mesh).id();
    b.scene.insert(object, BakedLight::new(group, stream(1)))?;
    let [found, _] = b.shot()?;
    if b.pipe.supports_gpu_cull() {
        let clusters = &b.pipe.renderer.culler.main_clusters;
        ensure!(clusters.active_clusters > 0, "drawn as a whole");
    }
    ensure!(found.x > 1.8 && found.y < 0.2, "{found}");
    // A baked file holds the light of the pages behind that of the vertices.
    let light = by_vertex(&[DAY], values, &[&[Vec3::X * 2.]]);
    let group = b.group(&light, &[(1, 1.)])?;
    b.scene.insert(object, BakedLight::new(group, stream(1)))?;
    b.scene.insert(object, paged)?;
    let [found, _] = b.shot()?;
    ensure!(
        b.pipe.extractor.baked.paged_levels == 1,
        "pages not counted"
    );
    ensure!(found.x > 1.8 && found.y < 0.2, "{found}");
    // Without that light the pages take the live light, and that is told.
    let light = by_vertex(&[DAY], grid.vertices().len(), &[&[Vec3::X * 2.]]);
    let group = b.group(&light, &[(1, 1.)])?;
    b.scene.insert(object, BakedLight::new(group, stream(1)))?;
    let [found, _] = b.shot()?;
    let told = b.pipe.take_refused();
    let error = BakedLightError::Geometry(object);
    ensure!(told == [Refused::BakedLight(error)], "{told:?}");
    ensure!(found.y > found.x, "{found} is not the live light");
    Ok(())
}

/// A frame that sees no lit surface draws with the pipelines and targets it always had.
#[test]
fn an_unlit_view_is_drawn_as_before() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    b.panel(-2., &quad, matte(1.));
    b.environment(WARM);
    b.sun();
    let before = b.shot()?;
    let light = by_vertex(&[DAY], quad.vertices().len(), &[&[Vec3::ONE]]);
    let group = b.group(&light, &[(1, 1.)])?;
    let far = b.panel(100., &quad, matte(1.));
    b.scene.insert(far, BakedLight::new(group, stream(1)))?;
    ensure!(b.shot()? == before, "another picture");
    ensure!(b.pipe.renderer.baked.get().is_none(), "made out of view");
    let place = |b: &mut Bench, x: f32| -> Result<()> {
        b.scene.transform_mut(far)?.position.x = x;
        Ok(())
    };
    place(&mut b, 2.)?;
    b.shot()?;
    let state = |b: &Bench| b.pipe.renderer.baked.get().map(|baked| baked.active);
    ensure!(state(&b) == Some(true), "not drawn as lit");
    place(&mut b, 100.)?;
    ensure!(b.shot()? == before, "another picture afterwards");
    ensure!(state(&b) == Some(false), "still drawn as lit");
    b.scene.take::<BakedLight>(far);
    place(&mut b, 2.)?;
    let [left, right] = b.shot()?;
    ensure!(
        near(left, right) && state(&b) == Some(false),
        "{left} {right}"
    );
    Ok(())
}

/// The records lead to vertices, and these get their place when they are first seen.
#[test]
fn geometry_that_comes_later_is_lit() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let (here, there) = (quad()?, quad()?);
    let light = by_vertex(&[DAY], here.vertices().len(), &[&[Vec3::X], &[Vec3::Y]]);
    let group = b.group(&light, &[(1, 1.)])?;
    let left = b.panel(-2., &here, matte(1.));
    let far = b.panel(100., &there, matte(1.));
    b.scene.insert(left, BakedLight::new(group, stream(1)))?;
    b.scene.insert(far, BakedLight::new(group, stream(2)))?;
    let [first, _] = b.shot()?;
    ensure!(first.x > 0.9 && first.y == 0., "{first}");
    b.scene.transform_mut(far)?.position.x = 2.;
    let [left, right] = b.shot()?;
    ensure!(left == first, "{left} for {first}");
    ensure!(right.y > 0.9 && right.x == 0., "{right}");
    Ok(())
}

#[test]
fn mistakes_have_names() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let quad = quad()?;
    let n = quad.vertices().len();
    let panel = b.panel(-2., &quad, matte(1.));
    let light = by_vertex(&[DAY, LightContent::SKY], n, &[&[Vec3::ONE; 2]]);
    let other = by_vertex(&[DAY], n + 1, &[&[Vec3::ONE]]);
    let maps = by_map(&[DAY; 2], 4, &[LightEncoding::Linear; 2]);
    let good = b.group(&light, &[(1, 1.)])?;
    let mixed = b.group(&light, &[(1, 1.), (2, 1.)])?;
    let foreign = b.group(&other, &[(1, 1.)])?;
    let unloaded = b.group(&maps, &[(1, 1.)])?;
    let one = |group, surface| BakedLight::new(group, surface);
    let cases = [
        (one(panel, stream(1)), BakedLightError::Group(panel)),
        (one(mixed, stream(1)), BakedLightError::Layers(mixed)),
        (one(good, stream(2)), BakedLightError::Geometry(panel)),
        (one(foreign, stream(1)), BakedLightError::Geometry(panel)),
        (
            BakedLight {
                group: good,
                surfaces: vec![None; 3],
            },
            BakedLightError::Surfaces(panel),
        ),
        (
            one(unloaded, WHOLE_MAP),
            BakedLightError::Map {
                group: unloaded,
                layer: 1,
            },
        ),
    ];
    for (lit, error) in cases {
        b.scene.insert(panel, lit)?;
        if matches!(error, BakedLightError::Map { .. }) {
            for _ in 0..2 {
                ensure!(b.draw() == Err(error.into()), "expected {error}");
            }
        } else {
            // One wrong object does not stop the frame, and is told once.
            b.draw()?;
            let told = b.pipe.take_refused();
            ensure!(
                told == [Refused::BakedLight(error)],
                "{told:?}, not {error}"
            );
            b.draw()?;
            ensure!(b.pipe.take_refused().is_empty(), "{error} told twice");
        }
        // The scene recovers as soon as it is right again.
        b.scene.insert(panel, one(good, stream(1)))?;
        b.draw()?;
    }
    b.pipe.settings.set_stage(STAGE_HDR, false);
    ensure!(
        b.draw() == Err(BakedLightError::NeedsHdr.into()),
        "drawn without HDR"
    );
    b.pipe.settings.set_stage(STAGE_HDR, true);
    b.draw()?;

    b.pipe.baked.options.map_places = 1;
    let refused = |b: &mut Bench, layer, size, mips: &[Vec3]| b.load(&maps, layer, size, mips);
    let e = refused(&mut b, 3, 4, &[Vec3::ONE]);
    ensure!(matches!(e, Err(LightMapError::Layer(3))), "{e:?}");
    let e = refused(&mut b, 1, 8, &[Vec3::ONE]);
    ensure!(matches!(e, Err(LightMapError::Layout)), "{e:?}");
    b.load(&maps, 1, 4, &[Vec3::ONE])?;
    let e = refused(&mut b, 2, 4, &[Vec3::ONE; 2]);
    ensure!(matches!(e, Err(LightMapError::Array { .. })), "{e:?}");
    b.scene.insert(panel, one(unloaded, WHOLE_MAP))?;
    b.draw()?;
    let e = refused(&mut b, 2, 4, &[Vec3::ONE]);
    ensure!(matches!(e, Err(LightMapError::Full)), "{e:?}");
    Ok(())
}

/// Nodes named as levels of another become its levels, and their light goes with them.
#[test]
fn light_of_an_asset_follows_folded_levels() -> Result<()> {
    let geometries = vec![quad()?, quad()?];
    let node = |geometry| {
        let node = Node {
            geometry,
            material: 1,
            ..Default::default()
        };
        (node, ["LOD0/wall", "LOD1/wall"][geometry as usize - 1])
    };
    let n = geometries[0].vertices().len();
    let plane = |color: Vec3| Some(Arc::from(vec![pack_rgb9e5(color.to_array()); n]));
    let mut light = AssetLight::default();
    light.layers.push(LightLayer {
        contains: DAY,
        ..Default::default()
    });
    light
        .groups
        .push(LightGroup::new(&[(1, 0.5)]).context("group")?);
    for (i, color) in [Vec3::X, Vec3::Y].into_iter().enumerate() {
        let id = i as u32 + 1;
        light.streams.push(LightStream {
            geometry: id,
            planes: vec![plane(color)],
        });
        light.surfaces.push(LightSurface {
            node: id,
            group: 1,
            light: stream(id),
        });
    }
    let asset = AssetData::<&str, ()> {
        materials: vec![Default::default()],
        geometries,
        nodes: vec![node(1), node(2)],
        #[cfg(feature = "asset-scene")]
        components: Vec::new(),
        images: Default::default(),
        light: AssetLight::default(),
        diffuse: None,
    };
    let light = Arc::new(light);
    let mut scene = Scene::new();
    let made = asset.instantiate_with_lod_options(&mut scene, LodInstantiateOptions::default())?;
    ensure!(made.attached_levels == 1, "{:?}", made.plan);
    let groups = asset.attach_light(&mut scene, &light, &made.resolved, &made.plan)?;
    let lit = scene.get::<BakedLight>(made.resolved[0]).context("light")?;
    ensure!(lit.group == groups[0] && groups.len() == 1, "{lit:?}");
    ensure!(
        lit.surfaces == [Some(stream(1)), Some(stream(2))],
        "{lit:?}"
    );
    let group = scene.get::<BakedGroup>(groups[0]).context("group")?;
    ensure!(group.active == light.groups[0], "{group:?}");

    let mut plain = Scene::new();
    let objects = asset.instantiate(&mut plain)?;
    asset.attach_light(&mut plain, &light, &objects, &Default::default())?;
    for (i, &object) in objects.iter().enumerate() {
        let lit = plain.get::<BakedLight>(object).context("light")?;
        ensure!(lit.surfaces == [Some(stream(i as u32 + 1))], "{lit:?}");
    }
    Ok(())
}

/// From the file to the picture: `vela-bake` wrote it, its test keeps it up to date.
#[test]
fn a_baked_file_is_lit() -> Result<()> {
    let Some(mut b) = Bench::new()? else {
        return Ok(());
    };
    let bytes = include_bytes!("baked_light.vela");
    let mut asset = vela::asset::Asset::read(bytes)?;
    let light = Arc::new(std::mem::take(&mut asset.light));
    ensure!(light.layers.len() == 2 && light.surfaces.len() == 2);
    // Two strips of six quads, a metre each, at the height 0 and 3.
    let objects = asset.instantiate(&mut b.scene)?;
    let groups = asset.attach_light(&mut b.scene, &light, &objects, &Default::default())?;
    ensure!(groups.len() == 2, "{groups:?}");
    for &object in &objects {
        b.scene.get_mut::<Mesh>(object).context("mesh")?.material = matte(1.);
    }
    b.scene.transform_mut(b.camera)?.position = Vec3::new(3., 2., 4.);
    ensure!(
        b.draw()
            == Err(RenderError::BakedLight(BakedLightError::Map {
                group: groups[1],
                layer: 1
            })),
        "drawn without its maps"
    );
    b.load(&light, 1, 4, &[Vec3::X])?;
    b.load(&light, 2, 4, &[Vec3::new(0.5, 0., 1.)])?;
    b.draw()?;
    // 8 pixels per metre, the picture from x = -1 and down from y = 4.
    let share = b.at([12, 28])?.y / 3.;
    ensure!((0.9..1.).contains(&share), "diffuse share {share}");
    for quad in 0..6u16 {
        let x = 12 + 8 * u32::from(quad);
        let q = f32::from(quad);
        let (found, expected) = (b.at([x, 28])?, Vec3::new(q + 1., 6. - q, 0.) / 2. * share);
        ensure!(near(found, expected), "quad {quad}: {found} for {expected}");
        let (found, expected) = (b.at([x, 4])?, Vec3::new(2.5, 0., 2.) * share);
        ensure!(
            near(found, expected),
            "mapped {quad}: {found} for {expected}"
        );
    }
    Ok(())
}
