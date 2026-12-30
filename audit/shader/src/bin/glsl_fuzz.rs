//! Differential fuzzer: random GLSL -> vela-shader -> WGSL -> GPU, compared with a CPU interpreter.
//! Usage: glsl_fuzz <classes> <programs> [seed] [--dump]; AUDIT_ADAPTER selects the device.
//! Classes: e expressions, s statements/loops, f functions with in/out/inout, a arrays/structs,
//! m matrices, w switch, q short-circuit/ternary with side effects, i increment side effects.
use anyhow::Result;
use std::collections::BTreeMap;
use vela_audit_shader::{Rng, open};
use vela_shader::{ShaderContract, StageMask, compile_glsl_str};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K { I, U, F, B }
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Ty { k: K, n: u8 }
const INT: Ty = Ty { k: K::I, n: 1 };
const BOOL: Ty = Ty { k: K::B, n: 1 };
impl Ty {
    fn name(self) -> String {
        match (self.k, self.n) {
            (K::I, 1) => "int".into(), (K::U, 1) => "uint".into(), (K::F, 1) => "float".into(), (K::B, _) => "bool".into(),
            (K::I, n) => format!("ivec{n}"), (K::U, n) => format!("uvec{n}"), (K::F, n) => format!("vec{n}"),
        }
    }
    fn one(self) -> Ty { Ty { k: self.k, n: 1 } }
}
type V = [u32; 4];

#[derive(Clone, Debug)]
enum E {
    Lit(Ty, V),
    Load(L),
    Un(char, Box<E>),
    Bin(&'static str, Box<E>, Box<E>),
    Cast(Ty, Box<E>),
    Make(Ty, Vec<E>),
    Swz(Box<E>, Vec<u8>),
    Tern(Box<E>, Box<E>, Box<E>),
    Fun(&'static str, Vec<E>),
    MatVec(Vec<E>, Box<E>, bool),
    Call(usize, Vec<Arg>, Ty),
    Inc(L, bool, bool),
}
#[derive(Clone, Debug)]
enum Arg { In(E), Ref(L) }
/// Slot base + optional dynamic element (index expression, element count, slot stride) + swizzle.
#[derive(Clone, Debug)]
struct L { text: String, base: usize, dynamic: Option<(Box<E>, u32, usize)>, ty: Ty, swz: Vec<u8>, global: bool }
#[derive(Clone, Debug)]
enum S {
    Decl(String, usize, Vec<E>, String),
    Set(L, &'static str, E),
    If(E, Vec<S>, Vec<S>),
    For(usize, String, u32, Vec<S>),
    While(usize, String, u32, Vec<S>, bool),
    Switch(E, Vec<(Option<u32>, Vec<S>, bool)>),
    Break, Continue,
    Ret(Option<E>),
    Expr(E),
}
#[derive(Clone, Debug)]
struct Fun { name: String, ret: Ty, params: Vec<(String, Ty, u8)>, body: Vec<S>, frame: usize }
#[derive(Clone)]
struct Var { text: String, slot: usize, ty: Ty, stride: usize, len: u32, global: bool, lock: bool }

struct Gen { r: Rng, on: String, vars: Vec<Var>, slots: usize, funs: Vec<Fun>, id: usize, depth: u32, loops: u32, nocont: bool, ret: Option<Ty>, pure: bool, sw: bool }
impl Gen {
    fn has(&self, c: char) -> bool { self.on.contains(c) }
    fn name(&mut self, p: &str) -> String { self.id += 1; format!("{p}{}", self.id) }
    fn ty(&mut self) -> Ty {
        let k = [K::I, K::U, K::F][self.r.below(3) as usize];
        let n = if self.r.chance(45) { 1 } else { 2 + self.r.below(3) as u8 };
        Ty { k, n }
    }
    fn lit(&mut self, ty: Ty) -> E {
        let mut v = [0; 4];
        for x in v.iter_mut().take(usize::from(ty.n)) {
            let s = [0, 1, 2, 3, 5, 7, 31, 100, 255][self.r.below(9) as usize];
            *x = match ty.k {
                K::I => if self.r.chance(30) { (s as i32).wrapping_neg() as u32 } else { s },
                K::U => if self.r.chance(10) { 0xffff_fff0 + (s & 15) } else { s },
                K::F => (s as f32 * if self.r.chance(30) { -1. } else { 1. }).to_bits(),
                K::B => s & 1,
            };
        }
        E::Lit(ty, v)
    }
    fn lval(&mut self, ty: Ty, write: bool) -> Option<L> {
        let list: Vec<Var> = self.vars.iter().filter(|v| v.ty.k == ty.k && v.ty.n >= ty.n && !(write && v.lock)).cloned().collect();
        if list.is_empty() { return None; }
        let v = list[self.r.below(list.len() as u32) as usize].clone();
        let (mut text, mut dynamic) = (v.text.clone(), None);
        let mut base = v.slot;
        if v.len > 1 {
            if self.r.chance(60) {
                let keep = std::mem::replace(&mut self.pure, true);
                let e = self.expr(Ty { k: K::U, n: 1 }, 1);
                self.pure = keep;
                let idx = E::Bin("%", Box::new(e), Box::new(E::Lit(Ty { k: K::U, n: 1 }, [v.len, 0, 0, 0])));
                text = text.replace('@', &format!("[{}]", show(&idx)));
                dynamic = Some((Box::new(idx), v.len, v.stride));
            } else {
                let i = self.r.below(v.len);
                text = text.replace('@', &format!("[{i}]"));
                base += i as usize * v.stride;
            }
        }
        let mut swz = Vec::new();
        if ty.n < v.ty.n || (v.ty.n > 1 && self.r.chance(25)) {
            let mut pool: Vec<u8> = (0..v.ty.n).collect();
            for _ in 0..ty.n {
                let i = self.r.below(pool.len() as u32) as usize;
                swz.push(if write { pool.remove(i) } else { pool[i] });
            }
            text.push('.');
            for &s in &swz { text.push(['x', 'y', 'z', 'w'][usize::from(s)]); }
        }
        Some(L { text, base, dynamic, ty, swz, global: v.global })
    }
    fn expr(&mut self, ty: Ty, d: u32) -> E {
        if d == 0 || self.r.chance(18) {
            if self.r.chance(75) && ty.k != K::B && let Some(l) = self.lval(ty, false) { return E::Load(l); }
            return self.lit(ty);
        }
        let b = |s: &mut Self, t| Box::new(s.expr(t, d - 1));
        if ty.k == K::B {
            let k = [K::I, K::U, K::F][self.r.below(3) as usize];
            let t = Ty { k, n: 1 };
            return match self.r.below(5) {
                0 if d > 1 => E::Un('!', b(self, BOOL)),
                1 if d > 1 => E::Bin(["&&", "||", "^^"][self.r.below(3) as usize], b(self, BOOL), b(self, BOOL)),
                _ => E::Bin(["<", "<=", ">", ">=", "==", "!="][self.r.below(6) as usize], b(self, t), b(self, t)),
            };
        }
        if !self.pure && self.has('f') && !self.funs.is_empty() && self.r.chance(12) {
            let pick: Vec<usize> = (0..self.funs.len()).filter(|&i| self.funs[i].ret == ty && self.funs[i].params.iter().all(|p| p.2 == 0)).collect();
            if !pick.is_empty() {
                let f = pick[self.r.below(pick.len() as u32) as usize];
                let keep = std::mem::replace(&mut self.pure, true);
                let params = self.funs[f].params.clone();
                let args = params.iter().map(|p| Arg::In(self.expr(p.1, d - 1))).collect();
                self.pure = keep;
                return E::Call(f, args, ty);
            }
        }
        match self.r.below(12) {
            0..=3 => {
                let ops: &[&str] = match ty.k { K::F => &["+", "-", "*"], _ => &["+", "-", "*", "&", "|", "^"] };
                let op = ops[self.r.below(ops.len() as u32) as usize];
                // vec op scalar
                if ty.n > 1 && self.r.chance(25) { E::Bin(op, b(self, ty), b(self, ty.one())) } else { E::Bin(op, b(self, ty), b(self, ty)) }
            }
            4 if ty.k != K::F => {
                // Divide by a value forced into 1..=8 (int and uint: never zero, never -1).
                let m = E::Bin("&", b(self, ty), Box::new(E::Lit(ty, [7; 4])));
                let den = E::Bin("+", Box::new(m), Box::new(E::Lit(ty, [1; 4])));
                let op = if ty.k == K::U || self.r.chance(50) { if self.r.chance(50) { "/" } else { "%" } } else { "/" };
                E::Bin(op, b(self, ty), Box::new(den))
            }
            5 if ty.k != K::F => {
                let sh = E::Bin("&", b(self, ty), Box::new(E::Lit(ty, [31; 4])));
                E::Bin(if self.r.chance(50) { "<<" } else { ">>" }, b(self, ty), Box::new(sh))
            }
            6 => {
                let k = match ty.k { K::I => [K::U, K::F][self.r.below(2) as usize], _ => K::I };
                let t = Ty { k, n: ty.n };
                let inner = if ty.k == K::F {
                    E::Bin("&", b(self, t), Box::new(E::Lit(t, [255; 4])))
                } else { *b(self, t) };
                E::Cast(ty, Box::new(inner))
            }
            7 if ty.n > 1 => {
                let mut left = ty.n;
                let mut parts = Vec::with_capacity(4);
                while left > 0 {
                    let n = (1 + self.r.below(u32::from(left)) as u8).min(if left == ty.n { ty.n - 1 } else { left });
                    parts.push(self.expr(Ty { k: ty.k, n }, d - 1));
                    left -= n;
                }
                E::Make(ty, parts)
            }
            8 => {
                let n = 2 + self.r.below(3) as u8;
                let s = (0..ty.n).map(|_| self.r.below(u32::from(n)) as u8).collect();
                E::Swz(b(self, Ty { k: ty.k, n }), s)
            }
            9 => E::Tern(b(self, BOOL), b(self, ty), b(self, ty)),
            10 => {
                let f = match (ty.k, self.r.below(4)) { (_, 0) => "min", (_, 1) => "max", (K::F | K::I, 2) => "abs", (K::F | K::I, _) => "sign", _ => "clamp" };
                match f {
                    "abs" | "sign" => E::Fun(f, vec![self.expr(ty, d - 1)]),
                    "clamp" => E::Fun(f, vec![self.expr(ty, d - 1), E::Lit(ty, [3; 4]), E::Lit(ty, [200; 4])]),
                    _ => E::Fun(f, vec![self.expr(ty, d - 1), self.expr(ty, d - 1)]),
                }
            }
            11 if ty.k == K::F && ty.n > 1 && self.has('m') => {
                let cols = 2 + self.r.below(3) as u8;
                if self.r.chance(50) {
                    let c = (0..cols).map(|_| self.expr(ty, d - 1)).collect();
                    E::MatVec(c, b(self, Ty { k: K::F, n: cols }), true)
                } else {
                    let t = Ty { k: K::F, n: cols };
                    let c = (0..ty.n).map(|_| self.expr(t, d - 1)).collect();
                    E::MatVec(c, b(self, t), false)
                }
            }
            _ => E::Un(if ty.k == K::F || (ty.k == K::I && self.r.chance(50)) || self.has('n') { '-' } else { '~' }, b(self, ty)),
        }
    }
    fn declare(&mut self, out: &mut Vec<S>) {
        let ty = self.ty();
        let name = self.name("v");
        let slot = self.slots;
        if self.has('a') && self.r.chance(35) {
            let len = 2 + self.r.below(3);
            let init: Vec<E> = (0..len).map(|_| self.expr(ty, 1)).collect();
            self.slots += len as usize;
            let t = format!("{} {name}[{len}]", ty.name());
            out.push(S::Decl(t, slot, init, format!("{}[{len}]", ty.name())));
            self.vars.push(Var { text: format!("{name}@"), slot, ty, stride: 1, len, global: false, lock: false });
        } else if self.has('a') && self.r.chance(30) {
            // struct Pack { int a; vec3 b; float c[3]; uvec2 d; };
            let tys = [INT, Ty { k: K::F, n: 3 }, Ty { k: K::F, n: 1 }, Ty { k: K::F, n: 1 }, Ty { k: K::F, n: 1 }, Ty { k: K::U, n: 2 }];
            let init: Vec<E> = tys.iter().map(|&t| self.expr(t, 1)).collect();
            self.slots += 6;
            out.push(S::Decl(format!("Pack {name}"), slot, init, "Pack".into()));
            for (f, s, ty, stride, len) in [("a", 0, tys[0], 1, 1), ("b", 1, tys[1], 1, 1), ("c@", 2, tys[2], 1, 3), ("d", 5, tys[5], 1, 1)] {
                self.vars.push(Var { text: format!("{name}.{f}"), slot: slot + s, ty, stride, len, global: false, lock: false });
            }
        } else {
            let e = self.expr(ty, 3);
            self.slots += 1;
            out.push(S::Decl(format!("{} {name}", ty.name()), slot, vec![e], String::new()));
            self.vars.push(Var { text: name, slot, ty, stride: 1, len: 1, global: false, lock: false });
        }
    }
    fn block(&mut self, n: u32) -> Vec<S> {
        let mark = self.vars.len();
        let mut out = Vec::with_capacity(8);
        for _ in 0..n { self.stmt(&mut out); }
        self.vars.truncate(mark);
        out
    }
    fn stmt(&mut self, out: &mut Vec<S>) {
        let deep = self.depth >= 3;
        match self.r.below(16) {
            0..=2 => self.declare(out),
            3..=7 => {
                let ty = self.ty();
                if let Some(l) = self.lval(ty, true) {
                    let ops: &[&str] = if ty.k == K::F { &["=", "=", "+=", "-=", "*="] } else { &["=", "=", "+=", "-=", "*=", "^=", "|=", "&="] };
                    let op = ops[self.r.below(ops.len() as u32) as usize];
                    let e = self.expr(ty, 3);
                    out.push(S::Set(l, op, e));
                }
            }
            8 | 9 if !deep && self.has('s') => {
                let c = self.expr(BOOL, 2);
                self.depth += 1;
                let n = 1 + self.r.below(3);
                let a = self.block(n);
                let b = if self.r.chance(50) { self.block(n) } else { Vec::new() };
                self.depth -= 1;
                out.push(S::If(c, a, b));
            }
            10 | 11 if !deep && self.has('s') && self.loops < 2 => {
                let i = self.name("i");
                let slot = self.slots;
                self.slots += 1;
                let n = 1 + self.r.below(5);
                self.vars.push(Var { text: i.clone(), slot, ty: INT, stride: 1, len: 1, global: false, lock: true });
                self.depth += 1;
                self.loops += 1;
                let for_ = self.r.chance(60);
                let post = self.r.chance(50);
                let keep = std::mem::replace(&mut self.sw, false);
                let hold = !for_ && post && !self.has('d');
                let cont = std::mem::replace(&mut self.nocont, hold);
                let k = 1 + self.r.below(4);
                let body = self.block(k);
                self.sw = keep;
                self.nocont = cont;
                self.loops -= 1;
                self.depth -= 1;
                if for_ { self.vars.pop(); out.push(S::For(slot, i, n, body)); } else { out.push(S::While(slot, i, n, body, post)); self.vars.pop(); }
            }
            12 if self.loops > 0 && self.has('s') => {
                let c = self.expr(BOOL, 2);
                let j = if self.r.chance(50) && !self.sw { S::Break } else { S::Continue };
                if self.nocont && matches!(j, S::Continue) { return; }
                out.push(S::If(c, vec![j], Vec::new()));
            }
            13 if self.has('s') && self.ret.is_some() && self.r.chance(50) => {
                let c = self.expr(BOOL, 2);
                let t = self.ret;
                let r = t.map(|t| self.expr(t, 2));
                out.push(S::If(c, vec![S::Ret(r)], Vec::new()));
            }
            14 if self.has('w') && !deep => {
                let e = E::Bin("&", Box::new(self.expr(INT, 2)), Box::new(E::Lit(INT, [3, 0, 0, 0])));
                self.depth += 1;
                let keep = std::mem::replace(&mut self.sw, true);
                let mut cases = Vec::with_capacity(4);
                for v in 0..3 { if self.r.chance(80) { let n = self.r.below(3); let b = self.block(n); let fall = b.is_empty() || (self.has('z') && self.r.chance(30)); cases.push((Some(v), b, fall)); } }
                let b = self.block(1);
                cases.push((None, b, false));
                self.sw = keep;
                self.depth -= 1;
                out.push(S::Switch(e, cases));
            }
            15 if self.has('f') && !self.funs.is_empty() => {
                let f = self.r.below(self.funs.len() as u32) as usize;
                let params = self.funs[f].params.clone();
                let keep = std::mem::replace(&mut self.pure, true);
                let mut args = Vec::with_capacity(4);
                let mut used: Vec<String> = Vec::with_capacity(4);
                for p in &params {
                    if p.2 == 0 { args.push(Arg::In(self.expr(p.1, 1))); continue; }
                    // Aliased out arguments have an undefined copy-back order: keep roots distinct, skip globals.
                    let l = (0..20).find_map(|_| self.lval(p.1, true).filter(|l| { let root = l.text.split(['[', '.']).next().unwrap_or("").to_string(); !l.global && !used.contains(&root) }));
                    let Some(l) = l else { self.pure = keep; return; };
                    used.push(l.text.split(['[', '.']).next().unwrap_or("").to_string());
                    args.push(Arg::Ref(l));
                }
                self.pure = keep;
                out.push(S::Expr(E::Call(f, args, self.funs[f].ret)));
            }
            8..=10 if self.has('q') => {
                // g_count is only touched through bump(); short-circuit and ternary decide whether it runs.
                let c = self.expr(BOOL, 2);
                let bump = E::Bin("!=", Box::new(E::Call(0, vec![Arg::In(self.lit(INT))], INT)), Box::new(E::Lit(INT, [1, 0, 0, 0])));
                let e = match self.r.below(3) { 0 => E::Bin("&&", Box::new(c), Box::new(bump)), 1 => E::Bin("||", Box::new(c), Box::new(bump)), _ => E::Tern(Box::new(c), Box::new(bump), Box::new(E::Lit(BOOL, [1, 0, 0, 0]))) };
                let l = self.lval(INT, true);
                if let Some(l) = l { out.push(S::Set(l, "=", E::Cast(INT, Box::new(e)))); }
            }
            11 | 12 if self.has('i') => {
                let t = if self.r.chance(50) { INT } else { Ty { k: K::U, n: 1 } };
                if let (Some(a), Some(b)) = (self.lval(t, true), self.lval(t, true)) {
                    let root = |l: &L| l.text.split(['[', '.']).next().unwrap_or("").to_string();
                    if root(&a) != root(&b) && a.dynamic.is_none() && b.dynamic.is_none() {
                        let (pre, plus) = (self.r.chance(50), self.r.chance(50));
                        let k = E::Lit(t, [3, 0, 0, 0]);
                        out.push(S::Set(a, "=", E::Bin("+", Box::new(k), Box::new(E::Inc(b, pre, plus)))));
                    }
                }
            }
            _ => self.declare(out),
        }
    }
}

fn lit(ty: Ty, v: &V) -> String {
    let one = |b: u32| match ty.k {
        K::I => if b == 0x8000_0000 { "(-2147483647-1)".into() } else { format!("{}", b as i32) },
        K::U => format!("{b}u"),
        K::F => format!("{:.1}", f32::from_bits(b)),
        K::B => format!("{}", b != 0),
    };
    if ty.n == 1 { let s = one(v[0]); return if s.starts_with('-') { format!("({s})") } else { s }; }
    format!("{}({})", ty.name(), v[..usize::from(ty.n)].iter().map(|&b| one(b)).collect::<Vec<_>>().join(", "))
}
fn show(e: &E) -> String {
    let join = |v: &[E]| v.iter().map(show).collect::<Vec<_>>().join(", ");
    match e {
        E::Lit(t, v) => lit(*t, v),
        E::Load(l) => l.text.clone(),
        E::Un(c, a) => format!("({c}{})", show(a)),
        E::Bin(op, a, b) => format!("({} {op} {})", show(a), show(b)),
        E::Cast(t, a) => format!("{}({})", t.name(), show(a)),
        E::Make(t, v) => format!("{}({})", t.name(), join(v)),
        E::Swz(a, s) => format!("{}.{}", show(a), s.iter().map(|&i| ['x', 'y', 'z', 'w'][usize::from(i)]).collect::<String>()),
        E::Tern(c, a, b) => format!("({} ? {} : {})", show(c), show(a), show(b)),
        E::Fun(f, v) => format!("{f}({})", join(v)),
        E::MatVec(c, v, true) => format!("({}({}) * {})", mat(c.len(), width(&c[0])), join(c), show(v)),
        E::MatVec(c, v, false) => format!("({} * {}({}))", show(v), mat(c.len(), width(&c[0])), join(c)),
        E::Call(f, a, _) => format!("{}({})", if *f == usize::MAX { "bump".into() } else { format!("fn{f}") }, a.iter().map(|a| match a { Arg::In(e) => show(e), Arg::Ref(l) => l.text.clone() }).collect::<Vec<_>>().join(", ")),
        E::Inc(l, pre, plus) => { let o = if *plus { "++" } else { "--" }; if *pre { format!("({o}{})", l.text) } else { format!("({}{o})", l.text) } }
    }
}
fn mat(c: usize, r: u8) -> String { if c == usize::from(r) { format!("mat{c}") } else { format!("mat{c}x{r}") } }
fn width(e: &E) -> u8 { ty_of(e).n }
fn ty_of(e: &E) -> Ty {
    match e {
        E::Lit(t, _) | E::Cast(t, _) | E::Make(t, _) => *t,
        E::Load(l) | E::Inc(l, ..) => l.ty,
        E::Un(_, a) => ty_of(a),
        E::Bin(op, a, b) => if ["<", "<=", ">", ">=", "==", "!=", "&&", "||", "^^"].contains(op) { BOOL } else { let (x, y) = (ty_of(a), ty_of(b)); if x.n >= y.n { x } else { y } },
        E::Swz(a, s) => Ty { k: ty_of(a).k, n: s.len() as u8 },
        E::Tern(_, a, _) => ty_of(a),
        E::Fun(_, v) => ty_of(&v[0]),
        E::MatVec(c, _, true) => ty_of(&c[0]),
        E::MatVec(c, _, false) => Ty { k: K::F, n: c.len() as u8 },
        E::Call(_, _, t) => *t,
    }
}
fn print(b: &[S], ind: usize, out: &mut String) {
    let p = "  ".repeat(ind);
    for s in b {
        out.push_str(&p);
        match s {
            S::Decl(t, _, v, c) if c.is_empty() => out.push_str(&format!("{t} = {};\n", show(&v[0]))),
            S::Decl(t, _, v, c) if c == "Pack" => { let n = t.trim_start_matches("Pack "); out.push_str(&format!("{t}; {n}.a = {}; {n}.b = {}; {n}.c[0] = {}; {n}.c[1] = {}; {n}.c[2] = {}; {n}.d = {};\n", show(&v[0]), show(&v[1]), show(&v[2]), show(&v[3]), show(&v[4]), show(&v[5]))); }
            S::Decl(t, _, v, c) => out.push_str(&format!("{t} = {c}({});\n", v.iter().map(show).collect::<Vec<_>>().join(", "))),
            S::Set(l, op, e) => out.push_str(&format!("{} {op} {};\n", l.text, show(e))),
            S::If(c, a, b) => {
                out.push_str(&format!("if ({}) {{\n", show(c)));
                print(a, ind + 1, out);
                if !b.is_empty() { out.push_str(&format!("{p}}} else {{\n")); print(b, ind + 1, out); }
                out.push_str(&format!("{p}}}\n"));
            }
            S::For(_, i, n, b) => { out.push_str(&format!("for (int {i} = 0; {i} < {n}; {i}++) {{\n")); print(b, ind + 1, out); out.push_str(&format!("{p}}}\n")); }
            S::While(_, i, n, b, post) => {
                // The counter moves first, so continue cannot loop forever.
                out.push_str(&format!("int {i} = -1;\n{p}{} {{\n{p}  {i}++;\n", if *post { "do".into() } else { format!("while ({i} < {n})") }));
                print(b, ind + 1, out);
                out.push_str(&if *post { format!("{p}}} while ({i} < {n});\n") } else { format!("{p}}}\n") });
            }
            S::Switch(e, cases) => {
                out.push_str(&format!("switch ({}) {{\n", show(e)));
                for (v, b, fall) in cases {
                    if b.is_empty() && *fall && let Some(v) = v { out.push_str(&format!("{p}case {v}:\n")); continue; }
                    out.push_str(&v.map_or_else(|| format!("{p}default: {{\n"), |v| format!("{p}case {v}: {{\n")));
                    print(b, ind + 2, out);
                    out.push_str(&format!("{p}}}{}\n", if *fall { "" } else { " break;" }));
                }
                out.push_str(&format!("{p}}}\n"));
            }
            S::Break => out.push_str("break;\n"),
            S::Continue => out.push_str("continue;\n"),
            S::Ret(e) => out.push_str(&e.as_ref().map_or_else(|| "return;\n".into(), |e| format!("return {};\n", show(e)))),
            S::Expr(e) => out.push_str(&format!("{};\n", show(e))),
        }
    }
}

enum Flow { Next, Break, Continue, Ret(V) }
struct Cpu<'a> { mem: Vec<V>, funs: &'a [Fun], inexact: bool, steps: u32 }
impl Cpu<'_> {
    fn at(&mut self, l: &L) -> usize {
        match &l.dynamic { Some((e, _, stride)) => { let i = self.eval(e)[0] as usize; l.base + i * stride } None => l.base }
    }
    fn get(&self, slot: usize, l: &L) -> V {
        let v = self.mem[slot];
        if l.swz.is_empty() { return v; }
        let mut o = [0; 4];
        for (o, &s) in o.iter_mut().zip(&l.swz) { *o = v[usize::from(s)]; }
        o
    }
    fn put(&mut self, slot: usize, l: &L, v: V) {
        if l.swz.is_empty() { self.mem[slot] = v; return; }
        for (i, &s) in l.swz.iter().enumerate() { self.mem[slot][usize::from(s)] = v[i]; }
    }
    fn f(&mut self, v: f32) -> u32 {
        if !v.is_finite() || v.abs() > 8_388_608.0 || v.fract() != 0.0 { self.inexact = true; }
        (if v == 0.0 { 0.0 } else { v }).to_bits()
    }
    fn bin(&mut self, op: &str, k: K, a: u32, b: u32) -> u32 {
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        let (ia, ib) = (a as i32, b as i32);
        match (op, k) {
            ("+", K::F) => self.f(fa + fb), ("-", K::F) => self.f(fa - fb), ("*", K::F) => self.f(fa * fb),
            ("+", _) => a.wrapping_add(b), ("-", _) => a.wrapping_sub(b), ("*", _) => a.wrapping_mul(b),
            ("/", K::I) => ia.wrapping_div(ib) as u32, ("%", K::I) => ia.wrapping_rem(ib) as u32,
            ("/", _) => a / b.max(1), ("%", _) => a % b.max(1),
            ("&", _) => a & b, ("|", _) => a | b, ("^", _) => a ^ b,
            ("<<", _) => a << (b & 31), (">>", K::I) => (ia >> (b & 31)) as u32, (">>", _) => a >> (b & 31),
            ("<", K::F) => u32::from(fa < fb), ("<=", K::F) => u32::from(fa <= fb), (">", K::F) => u32::from(fa > fb), (">=", K::F) => u32::from(fa >= fb), ("==", K::F) => u32::from(fa == fb), ("!=", K::F) => u32::from(fa != fb),
            ("<", K::I) => u32::from(ia < ib), ("<=", K::I) => u32::from(ia <= ib), (">", K::I) => u32::from(ia > ib), (">=", K::I) => u32::from(ia >= ib),
            ("<", _) => u32::from(a < b), ("<=", _) => u32::from(a <= b), (">", _) => u32::from(a > b), (">=", _) => u32::from(a >= b),
            ("==", _) => u32::from(a == b), ("!=", _) => u32::from(a != b),
            ("^^", _) => u32::from((a != 0) != (b != 0)),
            _ => 0,
        }
    }
    fn eval(&mut self, e: &E) -> V {
        self.steps += 1;
        match e {
            E::Lit(t, v) => { let mut v = *v; if t.k == K::F { for x in &mut v { if f32::from_bits(*x) == 0.0 { *x = 0; } } } v }
            E::Load(l) => { let s = self.at(l); self.get(s, l) }
            E::Un(c, a) => {
                let k = ty_of(a).k;
                let mut v = self.eval(a);
                for x in &mut v { *x = match (c, k) { ('-', K::F) => { let n = -f32::from_bits(*x); self.f(n) } ('-', _) => x.wrapping_neg(), ('~', _) => !*x, _ => u32::from(*x == 0) }; }
                v
            }
            E::Bin("&&", a, b) => if self.eval(a)[0] != 0 { self.eval(b) } else { [0; 4] },
            E::Bin("||", a, b) => if self.eval(a)[0] != 0 { [1, 0, 0, 0] } else { self.eval(b) },
            E::Bin(op, a, b) => {
                let (ta, tb) = (ty_of(a), ty_of(b));
                let (mut x, mut y) = (self.eval(a), self.eval(b));
                let n = ta.n.max(tb.n);
                if ta.n == 1 { x = [x[0]; 4]; }
                if tb.n == 1 { y = [y[0]; 4]; }
                let mut o = [0; 4];
                for i in 0..usize::from(n) { o[i] = self.bin(op, ta.k, x[i], y[i]); }
                o
            }
            E::Cast(t, a) => {
                let k = ty_of(a).k;
                let mut v = self.eval(a);
                for x in v.iter_mut().take(usize::from(t.n)) {
                    *x = match (t.k, k) {
                        (K::F, K::I) => self.f(*x as i32 as f32), (K::F, K::U) => self.f(*x as f32),
                        (K::I, K::F) => f32::from_bits(*x) as i32 as u32, (K::U, K::F) => f32::from_bits(*x) as u32, _ => *x,
                    };
                }
                v
            }
            E::Make(_, p) => {
                let (mut o, mut i) = ([0; 4], 0);
                for e in p { let v = self.eval(e); for x in v.iter().take(usize::from(ty_of(e).n)) { o[i] = *x; i += 1; } }
                o
            }
            E::Swz(a, s) => { let v = self.eval(a); let mut o = [0; 4]; for (o, &s) in o.iter_mut().zip(s) { *o = v[usize::from(s)]; } o }
            E::Tern(c, a, b) => if self.eval(c)[0] != 0 { self.eval(a) } else { self.eval(b) },
            E::Fun(f, v) => {
                let t = ty_of(&v[0]);
                let a: Vec<V> = v.iter().map(|e| self.eval(e)).collect();
                let mut o = [0; 4];
                for i in 0..usize::from(t.n) {
                    let lt = |x: u32, y: u32| match t.k { K::F => f32::from_bits(x) < f32::from_bits(y), K::I => (x as i32) < (y as i32), _ => x < y };
                    let (x, y) = (a[0][i], a.get(1).map_or(0, |v| v[i]));
                    o[i] = match *f {
                        "min" => if lt(y, x) { y } else { x }, "max" => if lt(x, y) { y } else { x },
                        "abs" => if t.k == K::F { f32::from_bits(x).abs().to_bits() } else { (x as i32).wrapping_abs() as u32 },
                        "sign" => if t.k == K::F { let f = f32::from_bits(x); (if f == 0.0 { 0.0 } else { f.signum() }).to_bits() } else { (x as i32).signum() as u32 },
                        _ => { let lo = if lt(x, y) { y } else { x }; if lt(a[2][i], lo) { a[2][i] } else { lo } }
                    };
                }
                o
            }
            E::MatVec(c, v, post) => {
                let cols: Vec<V> = if *post { c.iter().map(|e| self.eval(e)).collect() } else { Vec::new() };
                let x = self.eval(v);
                let cols = if *post { cols } else { c.iter().map(|e| self.eval(e)).collect() };
                let mut o = [0u32; 4];
                if *post {
                    for r in 0..usize::from(width(&c[0])) { let mut s = 0.0; for (i, col) in cols.iter().enumerate() { let p = f32::from_bits(col[r]) * f32::from_bits(x[i]); self.f(p); s += p; self.f(s); } o[r] = self.f(s); }
                } else {
                    for (i, col) in cols.iter().enumerate() { let mut s = 0.0; for r in 0..usize::from(ty_of(v).n) { let p = f32::from_bits(col[r]) * f32::from_bits(x[r]); self.f(p); s += p; self.f(s); } o[i] = self.f(s); }
                }
                o
            }
            E::Inc(l, pre, plus) => {
                let s = self.at(l);
                let old = self.get(s, l);
                let mut new = old;
                new[0] = if *plus { old[0].wrapping_add(1) } else { old[0].wrapping_sub(1) };
                self.put(s, l, new);
                if *pre { new } else { old }
            }
            E::Call(f, args, _) => {
                let fun = &self.funs[*f];
                let mut refs = Vec::with_capacity(4);
                let mut vals = Vec::with_capacity(4);
                for (a, p) in args.iter().zip(&fun.params) {
                    match a { Arg::In(e) => vals.push(self.eval(e)), Arg::Ref(l) => { let s = self.at(l); vals.push(if p.2 == 1 { [0; 4] } else { self.get(s, l) }); refs.push((vals.len() - 1, s, l)); } }
                }
                for (i, v) in vals.iter().enumerate() { self.mem[fun.frame + i] = *v; }
                let r = match self.block(&fun.body) { Flow::Ret(v) => v, _ => [0; 4] };
                for (i, s, l) in refs { let v = self.mem[fun.frame + i]; self.put(s, l, v); }
                r
            }
        }
    }
    fn block(&mut self, b: &[S]) -> Flow {
        for s in b {
            self.steps += 1;
            match s {
                S::Decl(_, slot, v, _) => for (i, e) in v.iter().enumerate() { let x = self.eval(e); self.mem[slot + i] = x; },
                S::Set(l, op, e) => {
                    let slot = self.at(l);
                    let rhs = self.eval(e);
                    let v = if *op == "=" { rhs } else { let old = self.get(slot, l); let mut o = [0; 4]; for i in 0..usize::from(l.ty.n) { o[i] = self.bin(&op[..1], l.ty.k, old[i], rhs[i]); } o };
                    self.put(slot, l, v);
                }
                S::If(c, a, b) => { let f = if self.eval(c)[0] != 0 { self.block(a) } else { self.block(b) }; if !matches!(f, Flow::Next) { return f; } }
                S::For(slot, _, n, b) => for i in 0..*n { self.mem[*slot] = [i, 0, 0, 0]; match self.block(b) { Flow::Break => break, f @ Flow::Ret(_) => return f, _ => {} } },
                S::While(slot, _, n, b, post) => {
                    let mut i = -1i32;
                    self.mem[*slot] = [i as u32, 0, 0, 0];
                    while *post || i < *n as i32 {
                        i += 1;
                        self.mem[*slot] = [i as u32, 0, 0, 0];
                        match self.block(b) { Flow::Break => break, f @ Flow::Ret(_) => return f, _ => {} }
                        if i >= *n as i32 { break; }
                    }
                }
                S::Switch(e, cases) => {
                    let v = self.eval(e)[0];
                    let start = cases.iter().position(|c| c.0 == Some(v)).or_else(|| cases.iter().position(|c| c.0.is_none()));
                    if let Some(start) = start { for c in &cases[start..] { match self.block(&c.1) { Flow::Next => {} Flow::Break => break, f => return f } if !c.2 { break; } } }
                }
                S::Break => return Flow::Break,
                S::Continue => return Flow::Continue,
                S::Ret(e) => return Flow::Ret(e.as_ref().map_or([0; 4], |e| self.eval(e))),
                S::Expr(e) => { self.eval(e); }
            }
        }
        Flow::Next
    }
}

const N: usize = 16;
#[rustfmt::skip]
const DO_WHILE: &str = "do-while bodies never contain continue unless class d is on";
struct Program { glsl: String, funs: Vec<Fun>, main: Vec<S>, slots: usize, outs: Vec<(usize, Ty)> }
fn generate(seed: u64, on: &str) -> Program {
    let mut g = Gen { r: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1), on: on.into(), vars: Vec::new(), slots: 0, funs: Vec::new(), id: 0, depth: 0, loops: 0, nocont: false, ret: None, pure: true, sw: false };
    // Slots 0..3: globals loaded from the input buffer.
    let globals = [("gi", Ty { k: K::I, n: 4 }), ("gu", Ty { k: K::U, n: 4 }), ("gf", Ty { k: K::F, n: 4 }), ("g_count", INT)];
    for (i, (n, ty)) in globals.iter().enumerate() { if i < 3 { g.vars.push(Var { text: (*n).into(), slot: i, ty: *ty, stride: 1, len: 1, global: true, lock: false }); } }
    g.slots = 4;
    if g.has('q') {
        let l = L { text: "g_count".into(), base: 3, dynamic: None, ty: INT, swz: vec![], global: true };
        let p = L { text: "p".into(), base: 4, dynamic: None, ty: INT, swz: vec![], global: false };
        g.funs.push(Fun { name: "fn0".into(), ret: INT, params: vec![("p".into(), INT, 0)], body: vec![S::Set(l, "+=", E::Lit(INT, [1, 0, 0, 0])), S::Ret(Some(E::Load(p)))], frame: 4 });
        g.slots = 5;
    }
    if g.has('f') {
        for _ in 0..3 {
            let keep = g.vars.clone();
            let frame = g.slots;
            let np = 1 + g.r.below(3) as usize;
            let mut params = Vec::with_capacity(np);
            for _ in 0..np { let ty = g.ty(); let name = g.name("p"); let mode = g.r.below(3) as u8; params.push((name, ty, mode)); }
            g.slots += np;
            let mut body = Vec::with_capacity(8);
            for (i, p) in params.iter().enumerate() {
                if p.2 == 1 { let e = g.lit(p.1); body.push(S::Set(L { text: p.0.clone(), base: frame + i, dynamic: None, ty: p.1, swz: vec![], global: false }, "=", e)); }
                g.vars.push(Var { text: p.0.clone(), slot: frame + i, ty: p.1, stride: 1, len: 1, global: false, lock: false });
            }
            let ret = g.ty();
            g.ret = Some(ret);
            // Writing globals from a function called inside an expression has an unspecified order.
            for v in &mut g.vars { if v.global { v.lock = !g.on.contains('g'); } }
            g.pure = true;
            let n = 2 + g.r.below(4);
            for _ in 0..n { g.stmt(&mut body); }
            let e = g.expr(ret, 2);
            body.push(S::Ret(Some(e)));
            g.ret = None;
            g.vars = keep;
            let name = format!("fn{}", g.funs.len());
            g.funs.push(Fun { name, ret, params, body, frame });
        }
    }
    g.pure = false;
    let mut main = Vec::with_capacity(24);
    let n = 8 + g.r.below(8);
    for _ in 0..n { g.stmt(&mut main); }
    let mut outs: Vec<(usize, Ty)> = Vec::with_capacity(N);
    let mut tail = String::new();
    let mut w = 0;
    let mut vars = g.vars.clone();
    vars.reverse();
    for v in vars { for i in 0..v.len { if outs.len() < N - 1 {
        let name = v.text.replace('@', &format!("[{i}]"));
        let conv = match v.ty.k { K::I => "uvec4", K::U => "uvec4", _ => "floatBitsToUint" };
        let pad = match v.ty.n { 1 => format!("{}4({name})", match v.ty.k { K::I => "ivec", K::U => "uvec", _ => "vec" }), 4 => name.clone(), n => format!("{}4({name}{})", match v.ty.k { K::I => "ivec", K::U => "uvec", _ => "vec" }, ", 0".repeat(usize::from(4 - n))) };
        let pad = if v.ty.k == K::F { format!("({pad} + vec4(0.0))") } else { pad };
        tail.push_str(&format!("  o[base + {w}u] = {conv}({pad});\n"));
        outs.push((v.slot + i as usize * v.stride, v.ty));
        w += 1;
    } } }
    tail.push_str(&format!("  o[base + {w}u] = uvec4(g_count);\n"));
    outs.push((3, INT));
    let mut s = String::from("#version 450\nlayout(local_size_x=8) in;\nlayout(set=0,binding=0,std430) readonly buffer I { uvec4 d[]; };\nlayout(set=0,binding=1,std430) buffer O { uvec4 o[]; };\nstruct Pack { int a; vec3 b; float c[3]; uvec2 d; };\nivec4 gi; uvec4 gu; vec4 gf; int g_count;\n");
    for f in &g.funs {
        s.push_str(&format!("{} {}({}) {{\n", f.ret.name(), f.name, f.params.iter().map(|p| format!("{} {} {}", ["in", "out", "inout"][usize::from(p.2)], p.1.name(), p.0)).collect::<Vec<_>>().join(", ")));
        print(&f.body, 1, &mut s);
        s.push_str("}\n");
    }
    s.push_str(&format!("void main() {{\n  uint id = gl_GlobalInvocationID.x; uint base = id * {N}u;\n  gi = ivec4(d[id*3u]); gu = d[id*3u+1u]; gf = vec4(ivec4(d[id*3u+2u])); g_count = 0;\n"));
    print(&main, 1, &mut s);
    s.push_str(&tail);
    s.push_str("}\n");
    Program { glsl: s, funs: g.funs, main, slots: g.slots, outs }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let on = args.first().cloned().unwrap_or_else(|| "esfamw".into());
    let count: u64 = args.get(1).map_or(Ok(200), |v| v.parse())?;
    let first: u64 = args.get(2).filter(|s| !s.starts_with('-')).map_or(Ok(1), |v| v.parse())?;
    let dump = args.iter().any(|a| a == "--dump");
    let gpu = open()?;
    const INV: usize = 64;
    let mut input = Vec::with_capacity(INV * 12);
    let mut r = Rng(77);
    for _ in 0..INV * 3 { for _ in 0..4 { let v = r.draw() as u32; input.push(match r.below(3) { 0 => v, 1 => v % 17, _ => (v % 41).wrapping_sub(20) }); } }
    for i in 0..INV { for c in 0..4 { let x = &mut input[i * 12 + 8 + c]; *x = ((*x as i32) % 50) as u32; } }
    let (mut ok, mut skipped, mut bad, mut errors) = (0u32, 0u32, 0u32, BTreeMap::<String, (u32, u64)>::new());
    for seed in first..first + count {
        let p = generate(seed, &on);
        let mut want: Vec<Option<Vec<V>>> = Vec::with_capacity(INV);
        for id in 0..INV {
            let q = |k: usize| { let b = (id * 3 + k) * 4; [input[b], input[b + 1], input[b + 2], input[b + 3]] };
            let mut mem = vec![[0u32; 4]; p.slots + 8];
            mem[0] = q(0); mem[1] = q(1); mem[2] = q(2).map(|v| (v as i32 as f32).to_bits());
            let mut cpu = Cpu { mem, funs: &p.funs, inexact: false, steps: 0 };
            cpu.block(&p.main);
            want.push((!cpu.inexact).then(|| p.outs.iter().map(|&(s, t)| { let v = cpu.mem[s]; let mut o = [0; 4]; for i in 0..4 { o[i] = if t.n == 1 { v[0] } else if i < usize::from(t.n) { v[i] } else { 0 }; if t.k == K::F && f32::from_bits(o[i]) == 0.0 { o[i] = 0; } } o }).collect()));
        }
        if want.iter().all(Option::is_none) { skipped += 1; continue; }
        let contract = ShaderContract::new("fuzz").storage_ro(0, 0, "d", StageMask::COMPUTE, Some(16)).storage_rw(0, 1, "o", StageMask::COMPUTE, Some(16)).compute_entry("main_cs", [8, 1, 1]);
        let mut fail = |msg: String| { let e = errors.entry(msg).or_insert((0, seed)); e.0 += 1; };
        let compiled = match compile_glsl_str(&p.glsl, &[], contract) {
            Ok(c) => c,
            Err(e) => {
                let t = format!("{e}");
                let key: String = t.lines().filter(|l| l.contains("error") || l.trim_start().starts_with('=')).take(5).collect::<Vec<_>>().join(" | ").chars().filter(|c| !c.is_ascii_digit()).take(230).collect();
                fail(format!("COMPILE {key}"));
                if dump { println!("// seed {seed}\n{}\n/* {t} */", p.glsl); }
                continue;
            }
        };
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gpu.run(&compiled.wgsl, "main_cs", &[input.clone(), vec![0; INV * N * 4]], (INV / 8) as u32)));
        let Ok(run) = run else { fail("naga PANIC while creating the pipeline".into()); if dump { println!("{}", p.glsl); } if std::env::var("KEEP_GOING").is_err() { break; } continue; };
        let got = match run {
            Ok(v) => v,
            Err(e) => { fail(format!("GPU {}", format!("{e}").chars().take(200).collect::<String>())); continue; }
        };
        let mut diff = None;
        'o: for (id, w) in want.iter().enumerate() {
            let Some(w) = w else { continue };
            for (k, w) in w.iter().enumerate() {
                let b = (id * N + k) * 4;
                let g: &[u32] = &got[1][b..b + 4];
                let g4: V = [g[0], g[1], g[2], g[3]].map(|v| if p.outs[k].1.k == K::F && f32::from_bits(v) == 0.0 { 0 } else { v });
                if g4 != *w { diff = Some((id, k, *w, g4)); break 'o; }
            }
        }
        if let Some((id, k, w, g)) = diff {
            bad += 1;
            if bad <= 12 { println!("MISMATCH seed {seed} invocation {id} out {k}: cpu {w:?} gpu {g:?}"); }
            if dump { println!("{}\n//---- WGSL\n{}", p.glsl, compiled.wgsl); }
        } else { ok += 1; }
    }
    println!("{DO_WHILE}\n{} | classes {on}: {ok} agree, {bad} mismatch, {skipped} skipped (inexact floats)", gpu.info.name);
    for (k, (n, s)) in errors { println!("  {n}x first seed {s}: {k}"); }
        Ok(())
}
