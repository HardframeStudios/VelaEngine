//! Three.js-style `NodeMaterial` (`MeshStandardNodeMaterial` equivalent) compiled through
//! Vela's TSL arena into the standard `scene` [`ShaderContract`] (`depth`, `vertex`, `fragment`).

use crate::{
    contract::{AttrFormat, CompiledShader, ShaderContract, StageMask, VertexAttrSpec, VertexStep},
    error::ShaderError,
    tsl,
    tsl_ops::{
        Bool, Float, Mat4Node, Uint, Vec3Node, Vec4Node, float, if_, select, uint, vec2, vec3,
        vec3_splat, vec4_xyz, wgsl_call_pure,
    },
};

/// Build the canonical [`ShaderContract`] for Vela's forward + shadow `gpu::Renderer` scene pass.
pub fn scene_contract() -> ShaderContract {
    ShaderContract::new("scene")
        .uniform(0, 0, "frame", StageMask::VERTEX_FRAGMENT, Some(224))
        .depth_texture_2d(0, 1, "shadow_map", StageMask::FRAGMENT)
        .comparison_sampler(0, 2, "shadow_sampler", StageMask::FRAGMENT)
        .storage_ro(0, 3, "instances", StageMask::VERTEX, Some(80))
        .vertex_stream(
            0,
            24,
            VertexStep::Vertex,
            &[
                VertexAttrSpec {
                    location: 0,
                    offset: 0,
                    format: AttrFormat::Float32x3,
                },
                VertexAttrSpec {
                    location: 1,
                    offset: 12,
                    format: AttrFormat::Float32x3,
                },
            ],
        )
        .vertex_stream(
            1,
            4,
            VertexStep::Instance,
            &[VertexAttrSpec {
                location: 2,
                offset: 0,
                format: AttrFormat::Uint32,
            }],
        )
        .vertex_entry("depth")
        .vertex_entry("vertex")
        .fragment_entry("fragment")
}

/// Vertex-stage inputs exposed to [`NodeMaterial::position_node`].
#[derive(Clone, Copy, Debug)]
pub struct VertexContext {
    pub position_local: Vec3Node,
    pub normal_local: Vec3Node,
    pub instance_row: Uint,
    pub time: Float,
}

/// Fragment-stage surface inputs exposed to [`NodeMaterial`] shading hooks.
#[derive(Clone, Copy, Debug)]
pub struct MaterialContext {
    pub position_local: Vec3Node,
    pub position_world: Vec3Node,
    pub normal_world: Vec3Node,
    pub view_dir: Vec3Node,
    pub sun_dir: Vec3Node,
    pub base_color: Vec3Node,
    pub metalness: Float,
    pub roughness: Float,
    pub emissive: Vec3Node,
    pub time: Float,
    pub frag_coord: Vec4Node,
    pub instance_row: Uint,
}

pub type PositionHook = Box<dyn Fn(VertexContext) -> Vec3Node + Send + Sync>;
pub type Vec3Hook = Box<dyn Fn(MaterialContext) -> Vec3Node + Send + Sync>;
pub type FloatHook = Box<dyn Fn(MaterialContext) -> Float + Send + Sync>;
pub type BoolHook = Box<dyn Fn(MaterialContext) -> Bool + Send + Sync>;

/// Composable Three.js-style PBR node material targeting Vela's [`scene_contract`].
#[derive(Default)]
pub struct NodeMaterial {
    pub position_hook: Option<PositionHook>,
    pub normal_hook: Option<Vec3Hook>,
    pub color_hook: Option<Vec3Hook>,
    pub roughness_hook: Option<FloatHook>,
    pub metalness_hook: Option<FloatHook>,
    pub emissive_hook: Option<Vec3Hook>,
    pub mask_hook: Option<BoolHook>,
}

impl NodeMaterial {
    /// Create a default standard PBR node material matching Vela's built-in `scene` shader.
    pub fn standard() -> Self {
        Self::default()
    }

    /// Override local vertex position before world transform (applied in both `depth` and `vertex`).
    pub fn position_node(
        mut self,
        f: impl Fn(VertexContext) -> Vec3Node + Send + Sync + 'static,
    ) -> Self {
        self.position_hook = Some(Box::new(f));
        self
    }

    /// Override world-space shading normal (normalized automatically).
    pub fn normal_node(
        mut self,
        f: impl Fn(MaterialContext) -> Vec3Node + Send + Sync + 'static,
    ) -> Self {
        self.normal_hook = Some(Box::new(f));
        self
    }

    /// Override linear RGB base albedo color.
    pub fn color_node(
        mut self,
        f: impl Fn(MaterialContext) -> Vec3Node + Send + Sync + 'static,
    ) -> Self {
        self.color_hook = Some(Box::new(f));
        self
    }

    /// Override GGX surface roughness (`[0.08, 1.0]`).
    pub fn roughness_node(
        mut self,
        f: impl Fn(MaterialContext) -> Float + Send + Sync + 'static,
    ) -> Self {
        self.roughness_hook = Some(Box::new(f));
        self
    }

    /// Override PBR metalness (`[0.0, 1.0]`).
    pub fn metalness_node(
        mut self,
        f: impl Fn(MaterialContext) -> Float + Send + Sync + 'static,
    ) -> Self {
        self.metalness_hook = Some(Box::new(f));
        self
    }

    /// Override linear RGB emissive radiance.
    pub fn emissive_node(
        mut self,
        f: impl Fn(MaterialContext) -> Vec3Node + Send + Sync + 'static,
    ) -> Self {
        self.emissive_hook = Some(Box::new(f));
        self
    }

    /// Provide a boolean fragment keep-mask (`false` executes `discard`).
    pub fn mask_node(
        mut self,
        f: impl Fn(MaterialContext) -> Bool + Send + Sync + 'static,
    ) -> Self {
        self.mask_hook = Some(Box::new(f));
        self
    }

    /// Compile this [`NodeMaterial`] through TSL into a validated WGSL [`CompiledShader`]
    /// conforming to [`scene_contract`].
    pub fn compile(&self) -> Result<CompiledShader, ShaderError> {
        let contract = scene_contract();
        tsl::compile(contract, |prog| {
            prog.wgsl_decl(SCENE_STRUCTS_AND_HELPERS);
            let frame = prog.uniform_struct(0, 0, "frame", "Frame");
            let _shadow_map = prog.depth_texture_2d(0, 1, "shadow_map");
            let _shadow_sampler = prog.comparison_sampler(0, 2, "shadow_sampler");
            let instances = prog.storage_ro(0, 3, "instances", "Instance");

            // 1. Shadow depth entry point (`depth`).
            prog.vertex("depth", false, |b| {
                let p = b.attr_vec3(0, "p");
                let n = b.attr_vec3(1, "n");
                let row = b.attr_u32(2, "row");
                let time = frame.field::<Vec4Node>("eye").w();
                let inst_idx = row & uint(0x03ff_ffff);
                let local_p = match &self.position_hook {
                    Some(hook) => hook(VertexContext {
                        position_local: p,
                        normal_local: n,
                        instance_row: inst_idx,
                        time,
                    }),
                    None => p,
                };
                let p4 = vec4_xyz(local_p, float(1.0));
                let a: Vec4Node = instances.field_of(inst_idx, "a");
                let bv: Vec4Node = instances.field_of(inst_idx, "b");
                let c: Vec4Node = instances.field_of(inst_idx, "c");
                let world = vec3(a.dot(p4), bv.dot(p4), c.dot(p4));
                let shadow_mat: Mat4Node = frame.field("shadow");
                let clip = shadow_mat * vec4_xyz(world, float(1.0));
                b.output_position(clip.0, false);
            });

            // 2. Main color vertex entry point (`vertex`).
            prog.vertex("vertex", false, |b| {
                let p = b.attr_vec3(0, "p");
                let n = b.attr_vec3(1, "n");
                let row = b.attr_u32(2, "row");
                let time = frame.field::<Vec4Node>("eye").w();
                let inst_idx = row & uint(0x03ff_ffff);
                let local_p = match &self.position_hook {
                    Some(hook) => hook(VertexContext {
                        position_local: p,
                        normal_local: n,
                        instance_row: inst_idx,
                        time,
                    }),
                    None => p,
                };
                let p4 = vec4_xyz(local_p, float(1.0));
                let a: Vec4Node = instances.field_of(inst_idx, "a");
                let bv: Vec4Node = instances.field_of(inst_idx, "b");
                let c: Vec4Node = instances.field_of(inst_idx, "c");
                let base: Vec4Node = instances.field_of(inst_idx, "base");
                let glow: Vec4Node = instances.field_of(inst_idx, "glow");
                let world = vec3(a.dot(p4), bv.dot(p4), c.dot(p4));
                let cx = bv.xyz().cross(c.xyz());
                let cy = c.xyz().cross(a.xyz());
                let cz = a.xyz().cross(bv.xyz());
                let world_n =
                    vec3(cx.dot(n), cy.dot(n), cz.dot(n)).normalize() * cx.dot(a.xyz()).sign();
                let clip_mat: Mat4Node = frame.field("clip");
                let clip = clip_mat * vec4_xyz(world, float(1.0));

                b.output_position(clip.0, false);
                b.output_location(0, "p", tsl::TslType::Vec3F, world.0, false);
                b.output_location(1, "n", tsl::TslType::Vec3F, world_n.0, false);
                b.output_location(2, "base", tsl::TslType::Vec4F, base.0, true);
                b.output_location(3, "glow", tsl::TslType::Vec4F, glow.0, true);
                b.output_location(4, "draw", tsl::TslType::U32, row.0, true);
                b.output_location(5, "local_p", tsl::TslType::Vec3F, local_p.0, false);
            });

            // 3. Main PBR fragment entry point (`fragment`).
            prog.fragment("fragment", |b| {
                let frag_pos = b.frag_coord();
                let world_p = b.varying_vec3(0, "p");
                let world_n_in = b.varying_vec3(1, "n");
                let base_in = b.varying_flat_vec4(2, "base");
                let glow_in = b.varying_flat_vec4(3, "glow");
                let draw = b.varying_flat_u32(4, "draw");
                let local_p = b.varying_vec3(5, "local_p");

                // Dithered LOD split matching `scene.glsl`.
                let split = (draw >> uint(26)) & uint(31);
                if_(split.ne(uint(0)), || {
                    let seed = crate::tsl_ops::f32_from_u32(draw & uint(255)) * 5.588_238;
                    let px = frag_pos.xy() + vec2(seed, seed);
                    let rank = ((px.x() * 0.067_110_56 + px.y() * 0.005_837_15).fract()
                        * 52.982_918)
                        .fract();
                    let low = (rank * 32.0).lt(crate::tsl_ops::f32_from_u32(split));
                    let side = (draw >> uint(31)).ne(uint(0));
                    if_(low.ne(side), || {
                        crate::tsl_ops::discard();
                    });
                });

                let eye: Vec4Node = frame.field("eye");
                let parallel: Vec4Node = frame.field("parallel");
                let sun: Vec4Node = frame.field("sun");
                let v = select(
                    parallel.w().gt(float(0.0)),
                    parallel.xyz(),
                    eye.xyz() - world_p,
                )
                .normalize();
                let front = world_n_in.normalize();
                let raw_ng = world_p.dpdx().cross(world_p.dpdy());
                let ng = select(raw_ng.dot(v).lt(float(0.0)), -raw_ng, raw_ng);
                let flip = select(
                    ng.dot(ng).gt(float(1e-20)),
                    front.dot(ng).lt(float(0.0)),
                    front.dot(v).lt(float(0.0)),
                );
                let oriented_n = select(flip, -front, front);
                // The whole twos are the mesh's environment, see `Instance::roughness`.
                let stored = glow_in.w().abs();

                let ctx = MaterialContext {
                    position_local: local_p,
                    position_world: world_p,
                    normal_world: oriented_n,
                    view_dir: v,
                    sun_dir: sun.xyz(),
                    base_color: base_in.rgb(),
                    metalness: base_in.w().max(float(0.0)),
                    roughness: stored - (stored * 0.5).floor() * 2.0,
                    emissive: glow_in.rgb(),
                    time: eye.w(),
                    frag_coord: frag_pos,
                    instance_row: draw & uint(0x03ff_ffff),
                };

                if let Some(mask) = &self.mask_hook {
                    let keep = mask(ctx);
                    if_(!keep, || {
                        crate::tsl_ops::discard();
                    });
                }

                let n = match &self.normal_hook {
                    Some(hook) => hook(ctx).normalize(),
                    None => oriented_n,
                };
                let base_rgb = match &self.color_hook {
                    Some(hook) => hook(ctx),
                    None => ctx.base_color,
                };
                let metal = match &self.metalness_hook {
                    Some(hook) => hook(ctx).clamp(float(0.0), float(1.0)),
                    None => ctx.metalness,
                };
                // `scene.glsl` has the same floor, and `directional_albedo` is fitted from it up.
                let rough = match &self.roughness_hook {
                    Some(hook) => hook(ctx),
                    None => ctx.roughness,
                }
                .clamp(float(0.08), float(1.0));
                let emissive = match &self.emissive_hook {
                    Some(hook) => hook(ctx),
                    None => ctx.emissive,
                };

                let l = sun.xyz();
                let h = (v + l).normalize();
                let nl = n.dot(l).max(float(0.0));
                let nv = n.dot(v).max(float(0.001));
                let nh = n.dot(h).max(float(0.0));
                let a2 = rough * rough * rough * rough;
                let denom = nh * nh * (a2 - 1.0) + 1.0;
                let d = a2 / (float(std::f32::consts::PI) * denom * denom);
                let smith = float(0.5)
                    / (nl * (nv * nv * (float(1.0) - a2) + a2).sqrt()
                        + nv * (nl * nl * (float(1.0) - a2) + a2).sqrt())
                    .max(float(0.000_01));
                let f0 = vec3_splat(float(0.04)).mix(base_rgb, metal);
                let f = f0.mix(
                    vec3_splat(float(1.0)),
                    (float(1.0) - v.dot(h).clamp(float(0.0), float(1.0))).pow(float(5.0)),
                );
                let albedo = base_rgb * (float(1.0) - metal);
                let [white, raw] = crate::ggx::directional_albedo(nv, rough, nv.sqrt());
                let bias = raw.clamp(float(0.), white);
                let one = vec3_splat(float(1.));
                let gain = one + f0 * (float(1.) / white - 1.);
                let spec = ((f0 * (white - bias) + vec3_splat(bias)) * gain).min(one);
                let diffuse = albedo * (one - spec);
                let vis: Float = wgsl_call_pure("_scene_visibility", &[world_p.0, n.0, nl.0]);
                let radiance: Vec4Node = frame.field("radiance");
                let direct = (diffuse / float(std::f32::consts::PI) + f * gain * (d * smith))
                    * radiance.rgb()
                    * (nl * vis);

                let r_dir = (-v).reflect(n);
                let sky: Vec4Node = frame.field("sky");
                let ground: Vec4Node = frame.field("ground");
                let hemi_diff = ground.rgb().mix(sky.rgb(), n.y() * 0.5 + 0.5);
                let a = rough * rough;
                let width = a * 1.6;
                let ry = r_dir.y();
                let lobe = ry * (ry * ry + width * width).inverse_sqrt();
                let tilt = (n.y() * n.y()).min(float(1.));
                let support =
                    tilt * tilt * width * width / (width * width + (1.0 - tilt) * ry * ry);
                let t = support + (1.0 - support) * a * a;
                let weight = 0.5 + 0.5 * (lobe * (1.0 - t) + n.y() * t);
                let hemi_spec = ground.rgb().mix(sky.rgb(), weight);
                let ambient = hemi_diff * diffuse + hemi_spec * spec;
                let mapped: Vec3Node =
                    wgsl_call_pure("_scene_tonemap", &[(emissive + ambient + direct).0]);
                let out_color = vec4_xyz(mapped, float(1.0));
                b.output_location(0, "color", tsl::TslType::Vec4F, out_color.0, false);
            });
        })
    }
}

pub const SCENE_STRUCTS_AND_HELPERS: &str = r#"struct Frame {
    clip: mat4x4f,
    shadow: mat4x4f,
    eye: vec4f,
    parallel: vec4f,
    sun: vec4f,
    radiance: vec4f,
    sky: vec4f,
    ground: vec4f,
}

struct Instance {
    a: vec4f,
    b: vec4f,
    c: vec4f,
    base: vec4f,
    glow: vec4f,
}

fn _scene_tonemap(radiance: vec3f) -> vec3f {
    let c = max(radiance, vec3f(0.0));
    return (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
}

fn _scene_visibility(p: vec3f, n: vec3f, nl: f32) -> f32 {
    if frame.radiance.w == 0.0 { return 1.0; }
    let l = frame.sun.xyz;
    let perp = n - l * dot(n, l);
    let perp_len = length(perp);
    let n_perp = select(n, perp / max(perp_len, 1e-5), perp_len > 1e-4);
    let q0 = frame.shadow * vec4f(p, 1.0);
    let texel_world = frame.sky.w * max(abs(q0.w), 1e-5);
    let offset = max(0.0002, texel_world * 1.35) * sqrt(max(1.0 - nl * nl, 0.0));
    let q = frame.shadow * vec4f(p + n_perp * offset, 1.0);
    let ndc = q.xyz / q.w;
    if any(abs(ndc.xy) > vec2f(1.0)) || ndc.z < 0.0 || ndc.z > 1.0 { return 1.0; }
    let uv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, min(ndc.z + frame.sun.w * 0.5 / q.w, 1.0));
}
"#;
