//! Burns & Hunt true triangle-ID visibility buffer with decoupled analytic barycentric decode
//! (`render-visibility-true`).
//!
//! - Pass 1 (`encode_true_vis_prepass`): ultra-thin 12 B/px visibility prepass writing only
//!   `Depth32Float` (4 B) + `Rg32Uint vis_id` (8 B) via portable non-indexed vertex pulling
//!   (zero `PRIMITIVE_INDEX`, zero `surface_tex` write, zero normal packing, zero `dFdx`/`dFdy`).
//! - Pass 2 (`encode_true_vis_decode`): decoupled compute barycentric decode calling
//!   `eval_barycentrics_1rcp` once per visible pixel to reconstruct exact world position, smooth
//!   normal, analytic face normal `ng`, and analytic DAG UV gradients, followed by a fullscreen
//!   output pass (plus Equal-Z zero-overdraw material overlay for textured whole/flat draws).

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_coverage::Coverage,
    gpu_cull::{ClusterSlotBuffers, WholeInstSlotBuffers, buf_entry, ro_storage},
    gpu_layouts::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module, uniform_buffer},
    gpu_passes::FrameCullFlags,
    gpu_prewarm::lazy_compute,
    gpu_targets::{DEPTH_FORMAT, VIS_FORMAT},
    gpu_timers::{SLOT_PREPASS, SLOT_PREPASS_LATE},
    true_vis_contracts::{TV_PARAMS_BYTES, true_vis_contract},
};
use vela_shader::{LazyCompute, LazyPipeline, LazyRender};
use wgpu as w;
/// Build-time Naga-validated WGSL compiled from `src/shaders/true_vis.glsl`.
pub const TRUE_VIS_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/true_vis.wgsl"));

pub use crate::gpu_true_vis_types::*;
/// Render pipelines rebuilt together when `MapWraps` toggles at runtime.
pub struct TrueVisRenderSet {
    pub whole: [LazyRender; 2],
    pub virtual_p: [LazyRender; 2],
    pub decode_fs: LazyRender,
    #[cfg(feature = "materials")]
    pub tex_whole: [LazyRender; 2],
    #[cfg(feature = "materials")]
    pub tex_virtual: [LazyRender; 2],
}
/// Pipeline and bind-group layouts owned by [`TrueVisState`].
pub struct TrueVisLayouts {
    pub compact_bgl: w::BindGroupLayout,
    pub virtual_bgl: w::BindGroupLayout,
    pub compute_tex_bgl: w::BindGroupLayout,
    pub render0_prepass_bgl: w::BindGroupLayout,
    pub render0_decode_bgl: w::BindGroupLayout,
    pub v3_bgl: w::BindGroupLayout,
    pub prepass_pl: w::PipelineLayout,
    pub decode_fs_pl: w::PipelineLayout,
    #[cfg(feature = "materials")]
    pub tex_pl: w::PipelineLayout,
}
/// Pipelines, transient buffers, and cached bind groups for `RenderMethod::TrueVisibility`.
pub struct TrueVisState {
    pub module: w::ShaderModule,
    pub layouts: TrueVisLayouts,
    /// `[prep_virtual, prep_whole, fill_inst_batch, decode_whole, decode_virtual]`.
    pub cs: [LazyCompute; 5],
    pub render: TrueVisRenderSet,
    pub map_wraps: bool,
    pub map_parallax: bool,
    pub targets: TrueVisTargets,
    pub targets_ready: bool,
    pub dummy_buf: w::Buffer,
    pub dummy_rw_buf: w::Buffer,
    /// `[early, late, prep_whole, fill_batch]` uniform buffers.
    pub params: [w::Buffer; 4],
    pub uploaded: [[u32; 32]; 4],
    pub virt_draws: [w::Buffer; 2],
    pub whole_draws: [w::Buffer; 2],
    pub whole_draws_cap: u32,
    pub cpu_batches_buf: w::Buffer,
    pub cpu_batches_cap: u32,
    pub inst_batch_buf: w::Buffer,
    pub inst_batch_cap: u32,
    pub cpu_batches_scratch: Vec<[u32; 4]>,
    pub cpu_inst_batch_scratch: Vec<u32>,
    pub cpu_draws_digest: u64,
    pub cpu_draw_count: u32,
    /// `[early, late, prep_whole, fill_batch]` Group 2 compute bind groups.
    pub compute_tex_bg: [Option<w::BindGroup>; 4],
    pub render0_prepass: [Option<w::BindGroup>; 2],
    pub render0_decode_bg: Option<w::BindGroup>,
    /// Whole-mesh `[v2_bg, v3_bg, decode_g0_bg]` keyed by `[verts, indices, batches, rows, inst_batch]`.
    pub cached_whole: [Option<CachedTvBgs<5, 3>>; 2],
    /// Virtual-cluster `[v3_bg]` keyed by `[indices]`.
    pub cached_virt: [Option<CachedTvBgs<1, 1>>; 2],
    /// `[virt_e, virt_l, whole_e, whole_l, fill_batch]` compute prep Group 0 caches.
    pub cached_prep: [Option<CachedTvBgs<3, 1>>; 5],
    pub ran_whole: [bool; 2],
    pub ran_virt: [bool; 2],
    pub ran_whole_occ: bool,
    pub ran_fallback: bool,
}
/// Upload 4-byte-aligned bytes to `dst` via a one-shot mapped staging buffer copy.
pub fn tv_upload_staging(
    d: &w::Device,
    enc: &mut w::CommandEncoder,
    dst: &w::Buffer,
    bytes: &[u8],
) {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return;
    }
    let size = bytes.len() as u64;
    let stg = d.create_buffer(&w::BufferDescriptor {
        label: Some("tv staging"),
        size,
        usage: w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let ok = stg.slice(..).get_mapped_range_mut().is_ok_and(|mut v| {
        v.copy_from_slice(bytes);
        true
    });
    stg.unmap();
    if ok {
        enc.copy_buffer_to_buffer(&stg, 0, dst, 0, size);
    }
}

pub fn tv_sbuf(d: &w::Device, l: &str, size: u64, extra: w::BufferUsages) -> w::Buffer {
    let usage = w::BufferUsages::STORAGE | extra;
    d.create_buffer(&w::BufferDescriptor {
        label: Some(l),
        size: size.max(16),
        usage,
        mapped_at_creation: false,
    })
}

pub fn tv_bg(
    d: &w::Device,
    l: &str,
    layout: &w::BindGroupLayout,
    entries: &[w::BindGroupEntry<'_>],
) -> w::BindGroup {
    d.create_bind_group(&w::BindGroupDescriptor {
        label: Some(l),
        layout,
        entries,
    })
}

pub fn tv_dispatch(
    cp: &mut w::ComputePass<'_>,
    pipe: &LazyCompute,
    bgs: [&w::BindGroup; 3],
    wg: [u32; 3],
) {
    cp.set_pipeline(pipe);
    for (i, bg) in bgs.into_iter().enumerate() {
        cp.set_bind_group(i as u32, bg, &[]);
    }
    cp.dispatch_workgroups(wg[0], wg[1], wg[2]);
}

pub fn build_tv_render_set(
    d: &w::Device,
    l: &TrueVisLayouts,
    m: &w::ShaderModule,
    wraps: &crate::gpu_map_wraps::MapWraps,
) -> TrueVisRenderSet {
    let mk = |pl: &w::PipelineLayout,
              (vs, fs),
              (depth, surf): (Option<(bool, w::CompareFunction)>, bool),
              opts: w::PipelineCompilationOptions<'static>| {
        let (pl, m) = (pl.clone(), m.clone());
        LazyPipeline::new(d, move |d| {
            let targets = [
                Some(VIS_FORMAT.into()),
                #[cfg(feature = "materials")]
                Some(crate::gpu_targets::SURFACE_FORMAT.into()),
            ];
            let ds = depth.map(|(wr, cmp)| w::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(wr),
                depth_compare: Some(cmp),
                stencil: Default::default(),
                bias: Default::default(),
            });
            d.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: w::VertexState {
                    module: &m,
                    entry_point: Some(vs),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: ds,
                multisample: Default::default(),
                fragment: Some(w::FragmentState {
                    module: &m,
                    entry_point: Some(fs),
                    compilation_options: opts.clone(),
                    targets: &targets[..if surf { targets.len() } else { 1 }],
                }),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(d),
            })
        })
    };
    let (cut, surf) = (wraps.options(), wraps.surface_options());
    let dp_pre = Some((true, w::CompareFunction::Greater));
    #[cfg(feature = "materials")]
    let (dp_dec, dp_eq) = (
        Some((false, w::CompareFunction::Always)),
        Some((false, w::CompareFunction::GreaterEqual)),
    );
    #[cfg(not(feature = "materials"))]
    let dp_dec = None;
    let dec_opts = if cfg!(all(feature = "materials", feature = "textured-geometry")) {
        surf.clone()
    } else {
        FAST_PIPELINE_OPTIONS
    };
    let pre = |vs| {
        let ds = (dp_pre, false);
        [
            mk(
                &l.prepass_pl,
                (vs, "tv_fs_solid"),
                ds,
                FAST_PIPELINE_OPTIONS,
            ),
            mk(&l.prepass_pl, (vs, "tv_fs_cutout"), ds, cut.clone()),
        ]
    };
    #[cfg(feature = "materials")]
    let tex = |vs| {
        let ds = (dp_eq, true);
        [
            mk(&l.tex_pl, (vs, "tv_tex_fs_solid"), ds, surf.clone()),
            mk(&l.tex_pl, (vs, "tv_tex_fs_cutout"), ds, surf.clone()),
        ]
    };
    TrueVisRenderSet {
        whole: pre("tv_vs_whole"),
        virtual_p: pre("tv_vs_virtual"),
        decode_fs: mk(
            &l.decode_fs_pl,
            ("tv_decode_vs", "tv_decode_fs"),
            (dp_dec, cfg!(feature = "materials")),
            dec_opts,
        ),
        #[cfg(feature = "materials")]
        tex_whole: tex("tv_tex_vs_whole"),
        #[cfg(feature = "materials")]
        tex_virtual: tex("tv_tex_vs_virtual"),
    }
}

/// Draw whole meshes for Pass 1 (`tv_vs_whole`) or Pass 2b Equal-Z (`tv_tex_vs_whole`).
pub fn draw_tv_whole_phase(
    pass: &mut w::RenderPass<'_>,
    st: &TrueVisState,
    whole: &WholeInstSlotBuffers,
    stream: &MeshStreamRef<'_>,
    pipes: &[LazyRender; 2],
    phase: usize,
    use_occ: bool,
) -> bool {
    let Some(c) = st.cached_whole[if use_occ { phase } else { 0 }].as_ref() else {
        return false;
    };
    pass.set_bind_group(2, &c.bgs[0], &[]);
    pass.set_bind_group(3, &c.bgs[1], &[]);
    if use_occ {
        let mut drew = false;
        for cut in [false, true] {
            let r = whole.part(cut);
            if !r.is_empty() {
                pass.set_pipeline(&pipes[usize::from(cut)]);
                let off = u64::from(r.start) * 16;
                pass.multi_draw_indirect(&st.whole_draws[phase], off, r.len() as u32);
                drew = true;
            }
        }
        return drew;
    }
    pass.set_pipeline(&pipes[usize::from(!stream.solid)]);
    for d in stream.draws {
        pass.draw(0..d.index_count, d.instances.clone());
    }
    !stream.draws.is_empty()
}

/// Draw virtual clusters for Pass 1 (`tv_vs_virtual`) or Pass 2b Equal-Z (`tv_tex_vs_virtual`).
pub fn draw_tv_virtual_phase(
    pass: &mut w::RenderPass<'_>,
    st: &TrueVisState,
    slot: &ClusterSlotBuffers,
    pipes: &[LazyRender; 2],
    phase: usize,
) -> bool {
    let vbgs = [
        slot.virtual_bg_early.as_ref(),
        slot.virtual_bg_late.as_ref(),
    ];
    let (Some(vbg), Some(v3)) = (vbgs[phase], st.cached_virt[phase].as_ref()) else {
        return false;
    };
    pass.set_bind_group(2, vbg, &[]);
    pass.set_bind_group(3, &v3.bgs[0], &[]);
    let mut drew = false;
    for cut in [false, true] {
        if slot.coverage.has(cut) {
            pass.set_pipeline(&pipes[usize::from(cut)]);
            let off = if slot.coverage == Coverage::Split && cut {
                16
            } else {
                0
            };
            pass.draw_indirect(&st.virt_draws[phase], off);
            drew = true;
        }
    }
    drew
}

impl TrueVisState {
    pub fn new(d: &w::Device) -> Self {
        let comp = crate::contracts::cluster_compact_contract().create_bind_group_layout(
            d,
            0,
            Some("tv compact bgl"),
        );
        let inst = crate::gpu_layouts::create_instances_bgl(d);
        #[cfg(feature = "materials")]
        let mesh = crate::contracts::prepass_contract().create_bind_group_layout(
            d,
            1,
            Some("tv mesh bgl"),
        );
        #[cfg(not(feature = "materials"))]
        let mesh = inst.clone();
        // Must match `GpuClusterCuller::layouts.virtual_bgl` (min_binding_size: None).
        let vs = w::ShaderStages::VERTEX;
        let virt = d.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("tv virtual bgl"),
            entries: &[ro_storage(0, vs), ro_storage(1, vs), ro_storage(2, vs)],
        });
        let pb = |n, g, ef: fn(&str) -> bool, bf: fn(&vela_shader::BindingSpec) -> bool| {
            true_vis_contract()
                .pass(n, ef, bf)
                .create_bind_group_layout(d, g, Some(n))
        };
        let v3 = pb("tv_v3", 3, |e| e.starts_with("tv_vs_"), |b| b.group == 3);
        let ctex = pb(
            "tv_ctex",
            2,
            |e| e.ends_with("_cs"),
            |b| b.group == 2 && b.binding >= 3,
        );
        let r0p = pb(
            "tv_r0p",
            0,
            |e| e.starts_with("tv_vs_"),
            |b| b.group == 0 && (b.binding == 8 || b.binding == 9),
        );
        let r0d = pb(
            "tv_r0d",
            0,
            |e| e.starts_with("tv_decode"),
            |b| b.group == 0 && b.binding >= 8,
        );

        // SAFETY: Build-time Naga-validated GLSL shader matching true_vis_contract().
        let module = unsafe { create_trusted_shader_module(d, Some("tv"), TRUE_VIS_SHADER) };
        let pl = |l, bgls: &[Option<&w::BindGroupLayout>]| {
            d.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(l),
                bind_group_layouts: bgls,
                immediate_size: 0,
            })
        };
        let comp_pl = pl("tv cs pl", &[Some(&comp), Some(&inst), Some(&ctex)]);
        let pre_pl = pl(
            "tv pre pl",
            &[Some(&r0p), Some(&mesh), Some(&virt), Some(&v3)],
        );
        #[cfg(feature = "materials")]
        let dec_pl = pl("tv dec pl", &[Some(&r0d), Some(&mesh)]);
        #[cfg(not(feature = "materials"))]
        let dec_pl = pl("tv dec pl", &[Some(&r0d)]);
        #[cfg(feature = "materials")]
        let tex_pl = pl(
            "tv tex pl",
            &[Some(&r0d), Some(&mesh), Some(&virt), Some(&v3)],
        );
        let layouts = TrueVisLayouts {
            compact_bgl: comp,
            virtual_bgl: virt,
            compute_tex_bgl: ctex,
            render0_prepass_bgl: r0p,
            render0_decode_bgl: r0d,
            v3_bgl: v3,
            prepass_pl: pre_pl,
            decode_fs_pl: dec_pl,
            #[cfg(feature = "materials")]
            tex_pl,
        };
        let render = build_tv_render_set(
            d,
            &layouts,
            &module,
            &crate::gpu_map_wraps::MapWraps::default(),
        );
        let cs = [
            "tv_prep_virtual_cs",
            "tv_prep_whole_cs",
            "tv_fill_inst_batch_cs",
            "tv_decode_whole_cs",
            "tv_decode_virtual_cs",
        ]
        .map(|n| lazy_compute(d, n, &comp_pl, &module, n));
        let (ib, ir) = (32u32, 256u32);
        let (ind, dst) = (w::BufferUsages::INDIRECT, w::BufferUsages::COPY_DST);
        Self {
            module,
            layouts,
            cs,
            render,
            map_wraps: false,
            map_parallax: false,
            targets: TrueVisTargets::new(d, 1, 1),
            targets_ready: false,
            dummy_buf: tv_sbuf(d, "tv dummy", 128, w::BufferUsages::UNIFORM),
            dummy_rw_buf: tv_sbuf(d, "tv dummy rw", 128, w::BufferUsages::empty()),
            params: std::array::from_fn(|_| uniform_buffer(d, "tv params", TV_PARAMS_BYTES)),
            uploaded: [[u32::MAX; 32]; 4],
            virt_draws: std::array::from_fn(|_| tv_sbuf(d, "tv virt", 32, ind)),
            whole_draws: std::array::from_fn(|_| tv_sbuf(d, "tv whole", u64::from(ib) * 16, ind)),
            whole_draws_cap: ib,
            cpu_batches_buf: tv_sbuf(d, "tv cpu b", u64::from(ib) * 64, dst),
            cpu_batches_cap: ib,
            inst_batch_buf: tv_sbuf(d, "tv inst b", u64::from(ir) * 4, dst),
            inst_batch_cap: ir,
            cpu_batches_scratch: Vec::with_capacity(ib as usize * 4),
            cpu_inst_batch_scratch: Vec::with_capacity(ir as usize),
            cpu_draws_digest: 0,
            cpu_draw_count: u32::MAX,
            compute_tex_bg: [None, None, None, None],
            render0_prepass: [None, None],
            render0_decode_bg: None,
            cached_whole: [None, None],
            cached_virt: [None, None],
            cached_prep: [None, None, None, None, None],
            ran_whole: [false; 2],
            ran_virt: [false; 2],
            ran_whole_occ: false,
            ran_fallback: false,
        }
    }

    pub fn sync_map_wraps(&mut self, d: &w::Device, wraps: &crate::gpu_map_wraps::MapWraps) {
        let (cur_w, cur_p) = (wraps.get(), wraps.parallax());
        if cfg!(feature = "materials") && (self.map_wraps != cur_w || self.map_parallax != cur_p) {
            self.map_wraps = cur_w;
            self.map_parallax = cur_p;
            self.render = build_tv_render_set(d, &self.layouts, &self.module, wraps);
        }
    }

    pub fn ensure_targets(&mut self, d: &w::Device, width: u32, height: u32, pre: &w::Buffer) {
        let (w_px, h_px) = (width.max(1), height.max(1));
        if self.targets_ready && self.targets.width == w_px && self.targets.height == h_px {
            return;
        }
        self.targets = TrueVisTargets::new(d, w_px, h_px);
        self.targets_ready = true;
        let t = &self.targets;
        let tv = |b, v| w::BindGroupEntry {
            binding: b,
            resource: w::BindingResource::TextureView(v),
        };
        self.compute_tex_bg = std::array::from_fn(|i| {
            let e = [
                buf_entry(3, &self.params[i]),
                tv(5, &t.vis_id_view),
                tv(6, &t.decoded_vis_view),
                #[cfg(all(feature = "materials", feature = "textured-geometry"))]
                tv(7, &t.decoded_dag_view),
            ];
            Some(tv_bg(d, "tv ctex bg", &self.layouts.compute_tex_bgl, &e))
        });
        self.render0_prepass = std::array::from_fn(|i| {
            let e = [buf_entry(8, pre), buf_entry(9, &self.params[i])];
            Some(tv_bg(d, "tv r0 pre", &self.layouts.render0_prepass_bgl, &e))
        });
        let dec_e = [
            buf_entry(8, pre),
            buf_entry(9, &self.params[0]),
            tv(10, &t.decoded_vis_view),
            tv(12, &t.vis_id_view),
            #[cfg(all(feature = "materials", feature = "textured-geometry"))]
            tv(13, &t.decoded_dag_view),
        ];
        self.render0_decode_bg = Some(tv_bg(
            d,
            "tv r0 dec",
            &self.layouts.render0_decode_bgl,
            &dec_e,
        ));
    }

    pub fn ensure_whole_capacity(&mut self, d: &w::Device, batches: u32, inst_slots: u32) {
        let grow = |n: u32, min: u32| n.checked_next_power_of_two().unwrap_or(n).max(min);
        let (ind, dst) = (w::BufferUsages::INDIRECT, w::BufferUsages::COPY_DST);
        if batches > self.whole_draws_cap {
            self.whole_draws_cap = grow(batches, 32);
            let b = u64::from(self.whole_draws_cap) * 16;
            self.whole_draws = std::array::from_fn(|_| tv_sbuf(d, "tv whole", b, ind));
            (self.cached_prep[2], self.cached_prep[3]) = (None, None);
        }
        if batches > self.cpu_batches_cap {
            self.cpu_batches_cap = grow(batches, 32);
            self.cpu_batches_buf =
                tv_sbuf(d, "tv cpu b", u64::from(self.cpu_batches_cap) * 64, dst);
            (self.cached_whole[0], self.cpu_draw_count) = (None, u32::MAX);
        }
        if inst_slots > self.inst_batch_cap {
            self.inst_batch_cap = grow(inst_slots, 256);
            self.inst_batch_buf = tv_sbuf(d, "tv inst b", u64::from(self.inst_batch_cap) * 4, dst);
            (self.cached_whole, self.cached_prep[4], self.cpu_draw_count) =
                ([None, None], None, u32::MAX);
        }
    }

    pub fn sync_param(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        slot: usize,
        p: TvParamsUniform,
    ) {
        let words: [u32; 32] = bytemuck::cast(p);
        if self.uploaded[slot] != words {
            tv_upload_staging(d, enc, &self.params[slot], bytemuck::bytes_of(&p));
            self.uploaded[slot] = words;
        }
    }

    pub fn prep_g0_bg<'a>(
        d: &w::Device,
        bgl: &w::BindGroupLayout,
        dums: [&w::Buffer; 2],
        cache: &'a mut Option<CachedTvBgs<3, 1>>,
        io: [&w::Buffer; 3],
    ) -> &'a w::BindGroup {
        if !cache.as_ref().is_some_and(|c| c.keys.iter().eq(io)) {
            *cache = None;
        }
        let (be, [dum, dum_rw]) = (buf_entry, dums);
        &cache
            .get_or_insert_with(|| {
                let e = [
                    be(0, dum),
                    be(1, dum),
                    be(2, dum),
                    be(3, io[0]),
                    be(4, dum),
                    be(5, io[1]),
                    be(6, io[2]),
                    be(7, dum_rw),
                ];
                CachedTvBgs {
                    keys: io.map(Clone::clone),
                    bgs: [tv_bg(d, "tv prep g0", bgl, &e)],
                }
            })
            .bgs[0]
    }

    pub fn sync_whole_bgs(&mut self, d: &w::Device, phase: usize, bufs: [&w::Buffer; 4]) {
        let [v, i, b, r] = bufs;
        let keys = [v, i, b, r, &self.inst_batch_buf];
        if self.cached_whole[phase]
            .as_ref()
            .is_some_and(|c| c.keys.iter().eq(keys))
        {
            return;
        }
        let (be, dum, dum_rw, ib) = (
            buf_entry,
            &self.dummy_buf,
            &self.dummy_rw_buf,
            &self.inst_batch_buf,
        );
        let v2 = [be(0, v), be(1, i), be(2, b)];
        let v3 = [be(0, r), be(1, ib)];
        let g0 = [
            be(0, dum),
            be(1, dum),
            be(2, v),
            be(3, i),
            be(4, r),
            be(5, b),
            be(6, ib),
            be(7, dum_rw),
        ];
        self.cached_whole[phase] = Some(CachedTvBgs {
            keys: keys.map(Clone::clone),
            bgs: [
                tv_bg(d, "tv w v2", &self.layouts.virtual_bgl, &v2),
                tv_bg(d, "tv w v3", &self.layouts.v3_bgl, &v3),
                tv_bg(d, "tv w g0", &self.layouts.compact_bgl, &g0),
            ],
        });
    }

    pub fn sync_virt_idx_bg(&mut self, d: &w::Device, phase: usize, indices: &w::Buffer) {
        if self.cached_virt[phase]
            .as_ref()
            .is_some_and(|c| c.keys[0] == *indices)
        {
            return;
        }
        let e = [buf_entry(0, indices), buf_entry(1, &self.dummy_buf)];
        self.cached_virt[phase] = Some(CachedTvBgs {
            keys: [indices.clone()],
            bgs: [tv_bg(d, "tv virt v3", &self.layouts.v3_bgl, &e)],
        });
    }

    pub fn sync_cpu_whole_draws(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
    ) {
        let (Some(bufs), Some(rows)) = (stream.buffers, stream.rows) else {
            return;
        };
        let draws = stream.draws;
        let n = draws.len() as u32;
        let max_end = draws.iter().map(|x| x.instances.end).max().unwrap_or(0);
        let mut h = 0xCBF2_9CE4_8422_2325_u64 ^ u64::from(n);
        for x in draws {
            let vals = [
                x.first_index,
                x.index_count,
                x.base_vertex as u32,
                x.instances.start,
                x.instances.end,
            ];
            for v in vals {
                h = (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01B3);
            }
        }
        self.ensure_whole_capacity(d, n, max_end);
        if h != self.cpu_draws_digest || n != self.cpu_draw_count {
            let (bs, is) = (
                &mut self.cpu_batches_scratch,
                &mut self.cpu_inst_batch_scratch,
            );
            bs.clear();
            bs.resize(draws.len() * 4, [0; 4]);
            is.clear();
            is.resize(max_end as usize, 0);
            for (bi, x) in draws.iter().enumerate() {
                bs[bi * 4] = [
                    x.first_index,
                    x.index_count,
                    x.base_vertex as u32,
                    x.instances.start,
                ];
                let (s, e) = (
                    x.instances.start as usize,
                    (x.instances.end as usize).min(is.len()),
                );
                if s < e {
                    is[s..e].fill(bi as u32);
                }
            }
            tv_upload_staging(d, enc, &self.cpu_batches_buf, bytemuck::cast_slice(bs));
            tv_upload_staging(d, enc, &self.inst_batch_buf, bytemuck::cast_slice(is));
            (self.cpu_draws_digest, self.cpu_draw_count) = (h, n);
        }
        let cb = self.cpu_batches_buf.clone();
        self.sync_whole_bgs(d, 0, [bufs.vertices, bufs.indices, &cb, rows]);
    }

    pub fn encode_prep_pass(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        dum_inst: &w::BindGroup,
        (whole, cl): (&WholeInstSlotBuffers, &ClusterSlotBuffers),
        flags: (usize, bool, bool),
        ts: Option<w::ComputePassTimestampWrites<'_>>,
    ) {
        let (ph, occ_w, draw_v) = flags;
        if !occ_w && !draw_v {
            return;
        }
        let lbl = ["tv prep", "tv prep late"][ph];
        let mut cp = enc.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some(lbl),
            timestamp_writes: ts,
        });
        let (bgl, dum, dums) = (
            &self.layouts.compact_bgl,
            &self.dummy_buf,
            [&self.dummy_buf, &self.dummy_rw_buf],
        );
        if occ_w {
            if ph == 0
                && let Some(tbg) = self.compute_tex_bg[3].as_ref()
            {
                let io = [dum, &whole.batches_buf, &self.inst_batch_buf];
                let g0 = Self::prep_g0_bg(d, bgl, dums, &mut self.cached_prep[4], io);
                let wg = [whole.active_instances.div_ceil(64), 1, 1];
                tv_dispatch(&mut cp, &self.cs[CS_FILL_BATCH], [g0, dum_inst, tbg], wg);
            }
            if let Some(tbg) = self.compute_tex_bg[2].as_ref() {
                let src = [&whole.early_draws, &whole.late_draws][ph];
                let io = [src, &whole.batches_buf, &self.whole_draws[ph]];
                let g0 = Self::prep_g0_bg(d, bgl, dums, &mut self.cached_prep[2 + ph], io);
                let wg = [whole.active_batches.div_ceil(64), 1, 1];
                tv_dispatch(&mut cp, &self.cs[CS_PREP_WHOLE], [g0, dum_inst, tbg], wg);
            }
        }
        if draw_v && let Some(tbg) = self.compute_tex_bg[ph].as_ref() {
            let io = [&cl.ctrl_buf, dum, &self.virt_draws[ph]];
            let g0 = Self::prep_g0_bg(d, bgl, dums, &mut self.cached_prep[ph], io);
            tv_dispatch(
                &mut cp,
                &self.cs[CS_PREP_VIRT],
                [g0, dum_inst, tbg],
                [1, 1, 1],
            );
        }
    }
}

impl LitRenderer {
    /// Pass 1: Ultra-thin 12 B/px True Triangle-ID Visibility Prepass (`Depth 4 B + vis_id 8 B`).
    pub fn encode_true_vis_prepass(
        &mut self,
        enc: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) {
        #[cfg(feature = "baked-light")]
        let has_baked = self.baked.get().and_then(|b| b.prepass()).is_some();
        #[cfg(not(feature = "baked-light"))]
        let has_baked = false;
        if has_baked || (!flags.has_whole_occ && stream.indirect.is_some()) {
            if let Some(st) = self.true_vis.as_mut() {
                st.ran_fallback = true;
            }
            self.encode_prepass_gpu_cull(enc, stream, flags, late);
            return;
        }

        let (ph, dev) = (usize::from(late), self.device.clone());
        let (w_px, h_px) = (self.screen.width.max(1), self.screen.height.max(1));
        let analytic = u32::from(self.render_config.true_vis.analytic_derivatives);
        let st = self.true_vis.get_or_insert_with(|| TrueVisState::new(&dev));
        st.sync_map_wraps(&dev, &self.map_wraps);
        st.ensure_targets(&dev, w_px, h_px, &self.prepass_uniform);
        if !late {
            (st.ran_whole, st.ran_virt) = ([false; 2], [false; 2]);
            (st.ran_whole_occ, st.ran_fallback) = (flags.has_whole_occ, false);
        }

        let cam = self.frame_cam;
        let clip = cam.clip.to_cols_array_2d();
        let eye = cam.eye.extend(0.0).to_array();
        let parallel = if cam.is_ortho {
            cam.view.row(2).truncate().extend(1.0).to_array()
        } else {
            [0.0, 0.0, 0.0, -1.0]
        };
        let (wf, hf) = (w_px as f32, h_px as f32);
        let inv_vp = [1.0 / wf, 1.0 / hf, wf, hf];
        let mk_p = |z, w| TvParamsUniform {
            clip,
            eye,
            parallel,
            inv_viewport: inv_vp,
            state: [w_px, h_px, z, w],
        };
        for idx in 0..=ph {
            st.sync_param(&dev, enc, idx, mk_p(idx as u32, analytic));
        }

        let draw_v = [flags.has_gpu_clusters, flags.has_cluster_occ][ph];
        let cpu_w = !flags.has_whole_occ && !late && !stream.is_empty();
        let whole = &self.culler.whole_insts;
        let occ_w = flags.has_whole_occ
            && whole.active_batches > 0
            && whole.active_instances > 0
            && stream.buffers.is_some();

        if occ_w {
            let (ab, ai) = (whole.active_batches, whole.active_instances);
            st.ensure_whole_capacity(&dev, ab, whole.rows_cap);
            st.sync_param(&dev, enc, 2, mk_p(ph as u32, ab));
            if !late {
                st.sync_param(&dev, enc, 3, mk_p(ab, ai));
            }
            if let Some(b) = stream.buffers {
                let rows = [&whole.early_rows, &whole.late_rows][ph];
                st.sync_whole_bgs(&dev, ph, [b.vertices, b.indices, &whole.batches_buf, rows]);
            }
        } else if cpu_w {
            st.sync_cpu_whole_draws(&dev, enc, stream);
        }

        let cl = &self.culler.main_clusters;
        if draw_v {
            st.sync_virt_idx_bg(&dev, ph, [&cl.indices_early, &cl.indices_late][ph]);
        }
        let d_bg = &self.vis_resolve.dummy_instances_bg;
        let slot = [SLOT_PREPASS, SLOT_PREPASS_LATE][ph];
        // No span for a pass that is not recorded: its timestamps would never be written.
        let ts = self
            .timers
            .as_mut()
            .filter(|_| occ_w || draw_v)
            .and_then(|t| t.compute_writes(slot));
        st.encode_prep_pass(&dev, enc, d_bg, (whole, cl), (ph, occ_w, draw_v), ts);

        let ts = self.timers.as_mut().and_then(|t| t.render_writes(slot));
        let Some(st) = self.true_vis.as_ref() else {
            return;
        };
        let (mut ran_w, mut ran_v) = (false, false);
        {
            let lc = [w::LoadOp::Clear(w::Color::TRANSPARENT), w::LoadOp::Load][ph];
            let ld = [w::LoadOp::Clear(0.0), w::LoadOp::Load][ph];
            let lbl = ["tv prepass", "tv prepass late"][ph];
            let store = w::StoreOp::Store;
            let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
                label: Some(lbl),
                timestamp_writes: ts,
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &st.targets.vis_id_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations { load: lc, store },
                })],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: &self.screen.depth_view,
                    depth_ops: Some(w::Operations { load: ld, store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if let (Some(r0), Some(bufs)) = (st.render0_prepass[ph].as_ref(), stream.buffers) {
                pass.set_bind_group(0, r0, &[]);
                pass.set_bind_group(1, bufs.instances, &[]);
                if occ_w || cpu_w {
                    let wh = &self.culler.whole_insts;
                    ran_w =
                        draw_tv_whole_phase(&mut pass, st, wh, stream, &st.render.whole, ph, occ_w);
                }
                if draw_v {
                    let c = &self.culler.main_clusters;
                    ran_v = draw_tv_virtual_phase(&mut pass, st, c, &st.render.virtual_p, ph);
                }
            }
        }
        if let Some(st) = self.true_vis.as_mut() {
            st.ran_whole[ph] |= ran_w;
            st.ran_virt[ph] |= ran_v;
        }
        self.render_stats.used_true_vis = true;
        self.render_stats.gbuffer_bytes_per_px = 12;
    }

    /// Pass 2: Decoupled Analytic Barycentric Compute Decode (`eval_barycentrics_1rcp`) +
    /// Fullscreen Output into `screen.vis_view` (+ `screen.surface_view` under `materials`).
    pub fn encode_true_vis_decode(
        &mut self,
        enc: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
    ) {
        let Some(st) = self.true_vis.as_ref() else {
            return;
        };
        if st.ran_fallback || !st.targets_ready {
            return;
        }
        let wg = [
            st.targets.width.div_ceil(8),
            st.targets.height.div_ceil(8),
            1,
        ];
        let d_bg = &self.vis_resolve.dummy_instances_bg;
        let inst_bg = stream.buffers.map_or(d_bg, |b| {
            #[cfg(feature = "materials")]
            {
                b.resolve_instances
            }
            #[cfg(not(feature = "materials"))]
            {
                b.instances
            }
        });

        if st.ran_whole.iter().any(|&x| x) || st.ran_virt.iter().any(|&x| x) {
            // Decoding is the price of the thin prepass, so it counts as part of it.
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_PREPASS));
            let mut cp = enc.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("tv barycentric decode"),
                timestamp_writes: ts,
            });
            let cl = &self.culler.main_clusters;
            let cbgs = [cl.compact_bg_early.as_ref(), cl.compact_bg_late.as_ref()];
            for ph in 0..2 {
                let Some(tbg) = st.compute_tex_bg[ph].as_ref() else {
                    continue;
                };
                if st.ran_whole[ph]
                    && let Some(c) = st.cached_whole[ph].as_ref()
                {
                    tv_dispatch(
                        &mut cp,
                        &st.cs[CS_DECODE_WHOLE],
                        [&c.bgs[2], inst_bg, tbg],
                        wg,
                    );
                }
                if st.ran_virt[ph]
                    && let Some(cbg) = cbgs[ph]
                {
                    tv_dispatch(&mut cp, &st.cs[CS_DECODE_VIRT], [cbg, d_bg, tbg], wg);
                }
            }
        }

        #[cfg(feature = "materials")]
        let depth_att = Some(w::RenderPassDepthStencilAttachment {
            view: &self.screen.depth_view,
            depth_ops: None,
            stencil_ops: None,
        });
        #[cfg(not(feature = "materials"))]
        let depth_att = None;

        let colors = self
            .screen
            .prepass_colors(w::LoadOp::Clear(w::Color::TRANSPARENT), None);
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_PREPASS));
        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("tv decode output"),
            timestamp_writes: ts,
            color_attachments: &colors,
            depth_stencil_attachment: depth_att,
            ..Default::default()
        });
        let Some(r0) = st.render0_decode_bg.as_ref() else {
            return;
        };
        #[cfg(feature = "materials")]
        let Some(bufs) = stream.buffers else {
            return;
        };

        pass.set_pipeline(&st.render.decode_fs);
        pass.set_bind_group(0, r0, &[]);
        #[cfg(feature = "materials")]
        pass.set_bind_group(1, bufs.instances, &[]);
        pass.draw(0..3, 0..1);

        #[cfg(feature = "materials")]
        for ph in 0..2 {
            let (wh, cl) = (&self.culler.whole_insts, &self.culler.main_clusters);
            if st.ran_whole[ph] {
                draw_tv_whole_phase(
                    &mut pass,
                    st,
                    wh,
                    stream,
                    &st.render.tex_whole,
                    ph,
                    st.ran_whole_occ,
                );
            }
            if st.ran_virt[ph] {
                draw_tv_virtual_phase(&mut pass, st, cl, &st.render.tex_virtual, ph);
            }
        }
    }
}
