//! TSL differential fuzz in the domain where values are captured with to_var(): integer expressions,
//! select, if_/else_, loop_range, break/continue. Compares the GPU with a CPU model of the builder calls.
//! Usage: tsl_fuzz <programs> [seed]
use anyhow::{Result, anyhow};
use std::{cell::RefCell, rc::Rc};
use vela_audit_shader::{Rng, open};
use vela_shader::{ShaderContract, StageMask, tsl, tsl_ops::*};

#[derive(Clone, Debug)]
enum X { Lit(u32), Var(usize), It(usize), Bin(u8, Box<X>, Box<X>), Sel(Box<X>, Box<X>, Box<X>), Neg(Box<X>) }
#[derive(Clone, Debug)]
enum T { Set(usize, X), Add(usize, X), Mul(usize, X), If(X, Vec<T>, Vec<T>), Loop(u32, Vec<T>), Break(X), Cont(X) }
const VARS: usize = 5;

fn expr(r: &mut Rng, its: usize, d: u32) -> X {
    if d == 0 || r.chance(20) {
        return match r.below(3) { 0 => X::Lit([0, 1, 2, 7, 31, 1000, u32::MAX, 0x8000_0000][r.below(8) as usize]), 1 if its > 0 => X::It(r.below(its as u32) as usize), _ => X::Var(r.below(VARS as u32) as usize) };
    }
    match r.below(10) {
        0 => X::Sel(Box::new(expr(r, its, d - 1)), Box::new(expr(r, its, d - 1)), Box::new(expr(r, its, d - 1))),
        1 => X::Neg(Box::new(expr(r, its, d - 1))),
        _ => X::Bin(r.below(14) as u8, Box::new(expr(r, its, d - 1)), Box::new(expr(r, its, d - 1))),
    }
}
fn block(r: &mut Rng, its: usize, d: u32, n: u32) -> Vec<T> {
    (0..n).map(|_| { let v = r.below(VARS as u32) as usize; match r.below(9) {
        0 if d > 0 => { let c = expr(r, its, 2); let (a, b) = (1 + r.below(3), r.below(3)); T::If(c, block(r, its, d - 1, a), block(r, its, d - 1, b)) }
        1 | 2 if d > 0 && its < 2 => { let k = 1 + r.below(5); let m = 1 + r.below(4); T::Loop(k, block(r, its + 1, d - 1, m)) }
        3 if its > 0 => T::Break(expr(r, its, 2)),
        4 if its > 0 => T::Cont(expr(r, its, 2)),
        5 => T::Add(v, expr(r, its, 3)),
        6 => T::Mul(v, expr(r, its, 3)),
        _ => T::Set(v, expr(r, its, 3)),
    } }).collect()
}
fn bin(op: u8, a: u32, b: u32) -> u32 {
    match op { 0 => a.wrapping_add(b), 1 => a.wrapping_sub(b), 2 => a.wrapping_mul(b), 3 => a & b, 4 => a | b, 5 => a ^ b, 6 => a << (b & 31), 7 => a >> (b & 31), 8 => a / (b | 1), 9 => a % (b | 1), 10 => a.min(b), 11 => a.max(b), 12 => u32::from(a < b), _ => u32::from(a == b) }
}
fn eval(x: &X, v: &[u32; VARS], it: &[u32]) -> u32 {
    match x { X::Lit(l) => *l, X::Var(i) => v[*i], X::It(i) => it[*i], X::Bin(o, a, b) => bin(*o, eval(a, v, it), eval(b, v, it)), X::Sel(c, a, b) => if eval(c, v, it) & 1 == 1 { eval(a, v, it) } else { eval(b, v, it) }, X::Neg(a) => u32::from(eval(a, v, it) == 0) }
}
fn exec(b: &[T], v: &mut [u32; VARS], it: &mut Vec<u32>) -> u8 {
    for s in b { match s {
        T::Set(i, x) => v[*i] = eval(x, v, it), T::Add(i, x) => v[*i] = v[*i].wrapping_add(eval(x, v, it)), T::Mul(i, x) => v[*i] = v[*i].wrapping_mul(eval(x, v, it)),
        T::If(c, a, e) => { let f = if eval(c, v, it) & 1 == 1 { exec(a, v, it) } else { exec(e, v, it) }; if f != 0 { return f; } }
        T::Loop(n, b) => for k in 0..*n { it.push(k); let f = exec(b, v, it); it.pop(); if f == 1 { break; } },
        T::Break(c) => if eval(c, v, it) & 1 == 1 { return 1; }, T::Cont(c) => if eval(c, v, it) & 1 == 1 { return 2; },
    } }
    0
}
fn to(x: &X, v: &[Var<Uint>], it: &[Uint]) -> Uint {
    match x {
        X::Lit(l) => uint(*l), X::Var(i) => v[*i].get(), X::It(i) => it[*i],
        X::Bin(o, a, b) => { let (a, b) = (to(a, v, it), to(b, v, it)); match o { 0 => a + b, 1 => a - b, 2 => a * b, 3 => a & b, 4 => a | b, 5 => a ^ b, 6 => a << (b & uint(31)), 7 => a >> (b & uint(31)), 8 => a / (b | uint(1)), 9 => a % (b | uint(1)), 10 => a.min(b), 11 => a.max(b), 12 => select(a.lt(b), uint(1), uint(0)), _ => select(a.eq(b), uint(1), uint(0)) } }
        X::Sel(c, a, b) => select((to(c, v, it) & uint(1)).eq(uint(1)), to(a, v, it), to(b, v, it)),
        X::Neg(a) => select(!to(a, v, it).ne(uint(0)), uint(1), uint(0)),
    }
}
fn emit(b: &[T], v: &[Var<Uint>], it: &Rc<RefCell<Vec<Uint>>>) {
    let odd = |x: &X| (to(x, v, &it.borrow()) & uint(1)).eq(uint(1));
    for s in b { match s {
        T::Set(i, x) => v[*i].assign(to(x, v, &it.borrow())), T::Add(i, x) => v[*i].add_assign(to(x, v, &it.borrow())), T::Mul(i, x) => v[*i].mul_assign(to(x, v, &it.borrow())),
        T::If(c, a, e) => if_(odd(c), || emit(a, v, it)).else_(|| emit(e, v, it)),
        T::Loop(n, b) => loop_range(uint(0), uint(*n), |i| { it.borrow_mut().push(i); emit(b, v, it); it.borrow_mut().pop(); }),
        T::Break(c) => { if_(odd(c), break_); } T::Cont(c) => { if_(odd(c), continue_); }
    } }
}

fn main() -> Result<()> {
    let count: u64 = std::env::args().nth(1).map_or(Ok(300), |v| v.parse())?;
    let first: u64 = std::env::args().nth(2).map_or(Ok(1), |v| v.parse())?;
    let gpu = open()?;
    const INV: usize = 32;
    let mut r = Rng(99);
    let input: Vec<u32> = (0..INV * VARS).map(|_| { let v = r.draw() as u32; if v & 1 == 0 { v } else { v % 9 } }).collect();
    let (mut ok, mut bad, mut err) = (0, 0, 0);
    for seed in first..first + count {
        let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n = 4 + r.below(6);
        let prog = block(&mut r, 0, 3, n);
        let c = ShaderContract::new("f").storage_ro(0, 0, "src", StageMask::COMPUTE, Some(4)).storage_rw(0, 1, "dst", StageMask::COMPUTE, Some(4)).compute_entry("main", [8, 1, 1]);
        let s = tsl::compile(c, |p| {
            let src = p.storage_ro(0, 0, "src", "u32");
            let dst = p.storage_rw(0, 1, "dst", "u32");
            p.compute("main", [8, 1, 1], |b| {
                let base = b.global_invocation_id().x() * uint(VARS as u32);
                let v: Vec<Var<Uint>> = (0..VARS).map(|i| src.load::<Uint>(base + uint(i as u32)).to_var()).collect();
                emit(&prog, &v, &Rc::new(RefCell::new(Vec::with_capacity(4))));
                for (i, v) in v.iter().enumerate() { dst.store(base + uint(i as u32), v.get()); }
            });
        });
        let wgsl = match s { Ok(s) => s.wgsl, Err(e) => { err += 1; if err < 4 { println!("seed {seed} compile: {}", format!("{e}").chars().take(300).collect::<String>()); } continue; } };
        let out = gpu.run(&wgsl, "main", &[input.clone(), vec![0; INV * VARS]], (INV / 8) as u32).map_err(|e| anyhow!("seed {seed}: {e}"))?;
        let miss = (0..INV).find_map(|id| { let mut v = [0; VARS]; v.copy_from_slice(&input[id * VARS..(id + 1) * VARS]); exec(&prog, &mut v, &mut Vec::with_capacity(4)); let g = &out[1][id * VARS..(id + 1) * VARS]; (g != v).then(|| (id, v, g.to_vec())) });
        if let Some(m) = miss { bad += 1; if bad < 4 { println!("MISMATCH seed {seed}: {m:?}"); } } else { ok += 1; }
    }
    println!("{}: {ok} agree, {bad} mismatch, {err} compile errors", gpu.info.name);
    Ok(())
}
