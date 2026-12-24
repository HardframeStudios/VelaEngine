//! Every reader of the mesh column after one structural edit per frame: time, bytes, shadow pages.
use std::time::Instant;
type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;
fn med(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.)
}
fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n.max(1)
    }
    fn unit(&mut self) -> f32 {
        self.below(1 << 20) as f32 / (1 << 20) as f32
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Case {
    Camera,
    Pair,
    Despawn,
    Spawn,
    Material,
}
#[derive(Default)]
struct Out {
    view: Vec<f64>,
    light: Vec<f64>,
    motion: Vec<f64>,
    up: Vec<f64>,
    bytes: u64,
    rev: u64,
    miss: u64,
}
macro_rules! engine {
    ($m:ident, $v:ident) => {
        mod $m {
            use super::*;
            use $v::{
                gpu::InstanceBuffer,
                gpu::wgpu as w,
                lighting::{
                    LightingSettings, SceneLightingExtractor, SunLight, motion::MotionHistory,
                },
                post::PostFrame,
                prelude::*,
            };
            pub struct World {
                s: Scene,
                cam: Object,
                bullets: Vec<Object>,
                list: RenderList,
                g: Geometry,
                r: Rng,
                ex: SceneLightingExtractor,
                set: LightingSettings,
                buf: InstanceBuffer,
                mo: MotionHistory,
                prev: Option<PostFrame>,
            }
            impl World {
                pub fn new(n: usize, d: &w::Device) -> Res<Self> {
                    let mut r = Rng(n as u64);
                    let g = Geometry::box_geometry(1., 1., 1.)?;
                    let mut s = Scene::new();
                    let cam = s.add("cam").with(Camera::perspective(60., 0.1, 500.)).id();
                    let side = (n as f32).cbrt() * 3.;
                    let mut bullets = Vec::new();
                    for i in 0..n {
                        let m = Mesh::new(g.clone(), 0x808080);
                        // Three quarters static scenery, the rest small things that cast no shadow.
                        let bullet = i % 4 == 3;
                        let mut m = if bullet || std::env::var_os("RESTING").is_some() {
                            m
                        } else {
                            m.as_static()
                        };
                        m.cast_shadows = !bullet;
                        let id = s
                            .add("o")
                            .at(
                                side * (r.unit() - 0.5),
                                side * (r.unit() - 0.5),
                                side * (r.unit() - 0.5),
                            )
                            .with(m)
                            .id();
                        if bullet {
                            bullets.push(id);
                        }
                    }
                    Ok(Self {
                        s,
                        cam,
                        bullets,
                        list: RenderList::new().with_skip_cpu_instances(true),
                        g,
                        r,
                        ex: SceneLightingExtractor::new(),
                        set: LightingSettings::default(),
                        buf: InstanceBuffer::new(d),
                        mo: MotionHistory::default(),
                        prev: None,
                    })
                }
                pub fn frame(
                    &mut self,
                    f: usize,
                    case: Case,
                    d: &w::Device,
                    q: &w::Queue,
                    out: Option<&mut Out>,
                ) -> Res {
                    // The camera rests in the shadow count, or every frame misses the page cache.
                    if case == Case::Camera {
                        self.s.transform_mut(self.cam)?.rotation =
                            Quat::from_rotation_y((f % 2) as f32 * 1e-6);
                    }
                    if matches!(case, Case::Pair | Case::Despawn) {
                        let i = self.r.below(self.bullets.len());
                        let id = self.bullets.swap_remove(i);
                        self.s.remove(id)?;
                    }
                    if matches!(case, Case::Pair | Case::Spawn) {
                        let mut m = Mesh::new(self.g.clone(), 0xffffff);
                        m.cast_shadows = false;
                        self.bullets
                            .push(self.s.add("b").at(1., 2., -30.).with(m).id());
                    }
                    if case == Case::Material
                        && let Some(m) = self.s.get_mut::<Mesh>(self.bullets[f % 100])
                    {
                        m.material.roughness = self.r.unit();
                    }
                    let t = Instant::now();
                    self.s.update_world();
                    self.list.extract(&self.s, self.cam, 1920, 1080)?;
                    let a = us(t);
                    let t = Instant::now();
                    self.ex.extract(
                        &self.s,
                        &self.list,
                        SunLight::default(),
                        &self.set,
                        1920,
                        1080,
                    );
                    let b = us(t);
                    let miss = u64::from(self.ex.telemetry.cache_misses_frame);
                    self.ex.confirm_shadows_rendered(1);
                    let frame = PostFrame {
                        view: self.list.view_matrix().into(),
                        projection: self.list.projection,
                        ..Default::default()
                    };
                    let t = Instant::now();
                    self.mo.capture(&self.s, &self.list.table, frame, self.prev);
                    let c = us(t);
                    self.prev = Some(frame);
                    let t = Instant::now();
                    self.buf
                        .upload(d, q, &self.list.table)
                        .map_err(|_| "too large")?;
                    let e = us(t);
                    q.submit([]);
                    d.poll(w::PollType::wait_indefinitely())?;
                    if let Some(o) = out {
                        o.view.push(a);
                        o.light.push(b);
                        o.motion.push(c);
                        o.up.push(e);
                        o.bytes += self.buf.uploaded_bytes;
                        o.miss += miss;
                    }
                    Ok(())
                }
                pub fn revision(&self) -> u64 {
                    self.ex.static_revision
                }
            }
        }
    };
}
engine!(old, vela_old);
engine!(new, vela);
fn show(tag: &str, name: &str, n: usize, o: &mut Out) {
    let f = o.view.len() as f64;
    println!(
        "{name:9} {n:>7} {tag}: view {:>7.0} | lighting {:>7.0} | motion {:>7.0} | upload {:>7.0} us, {:>9.0} B/frame | static revisions {:>3}/{f}, page misses {:.2}/frame",
        med(&mut o.view),
        med(&mut o.light),
        med(&mut o.motion),
        med(&mut o.up),
        o.bytes as f64 / f,
        o.rev,
        o.miss as f64 / f
    );
}
fn main() -> Res {
    use vela::gpu::{self, wgpu as w};
    let adapter = pollster::block_on(w::Instance::default().request_adapter(
        &w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        },
    ))?;
    println!(
        "{} | load {}",
        adapter.get_info().name,
        std::fs::read_to_string("/proc/loadavg")?.trim()
    );
    let (d, q) = pollster::block_on(adapter.request_device(&gpu::device_descriptor(&adapter)))?;
    for n in std::env::args()
        .skip(1)
        .filter_map(|a| a.parse::<usize>().ok())
    {
        for (name, case) in [
            ("camera", Case::Camera),
            ("pair", Case::Pair),
            ("despawn", Case::Despawn),
            ("spawn", Case::Spawn),
            ("material", Case::Material),
        ] {
            let (mut a, mut b) = (old::World::new(n, &d)?, new::World::new(n, &d)?);
            let (mut oa, mut ob) = (Out::default(), Out::default());
            let mut r = (0, 0);
            for f in 0..67 {
                let on = f >= 6;
                if f == 6 {
                    r = (a.revision(), b.revision());
                }
                a.frame(f, case, &d, &q, on.then_some(&mut oa))?;
                b.frame(f, case, &d, &q, on.then_some(&mut ob))?;
            }
            (oa.rev, ob.rev) = (a.revision() - r.0, b.revision() - r.1);
            show("old", name, n, &mut oa);
            show("new", name, n, &mut ob);
        }
    }
    Ok(())
}
