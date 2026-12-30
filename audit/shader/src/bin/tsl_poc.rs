//! TSL arena defects: shared/dropped side effects, lazy reads, exponential code, depth, literals.
//! Usage: tsl_poc [case]; AUDIT_ADAPTER selects the device.
use anyhow::{Result, anyhow};
use std::time::Instant;
use vela_audit_shader::{Gpu, open};
use vela_shader::{ShaderContract, StageMask, tsl, tsl_ops::*};

fn contract() -> ShaderContract {
    ShaderContract::new("t")
        .storage_rw(0, 0, "data", StageMask::COMPUTE, Some(4))
        .storage_atomic(0, 1, "counter", StageMask::COMPUTE)
        .compute_entry("main", [1, 1, 1])
}

fn build(f: impl FnOnce(&tsl::StorageRef, &tsl::StorageRef)) -> Result<String, vela_shader::ShaderError> {
    tsl::compile(contract(), |p| {
        let data = p.storage_rw(0, 0, "data", "u32");
        let counter = p.storage_rw(0, 1, "counter", "atomic<u32>");
        p.compute("main", [1, 1, 1], |_| {
            // Both bindings stay referenced, so the automatic layout is the same for every case.
            data.store(uint(15), counter.atomic_load(uint(7)));
            f(&data, &counter);
        });
    })
    .map(|s| s.wgsl.into_owned())
}

fn body(wgsl: &str) -> String {
    wgsl.lines().skip_while(|l| !l.starts_with("fn main")).map(|l| format!("      {l}\n")).collect()
}

fn exec(gpu: &Gpu, name: &str, expect: &str, f: impl FnOnce(&tsl::StorageRef, &tsl::StorageRef)) -> Result<()> {
    let wgsl = build(f).map_err(|e| anyhow!("{e}"))?;
    let data: Vec<u32> = (0..16).map(|i| 100 + i).collect();
    let out = gpu.run(&wgsl, "main", &[data, vec![0; 8]], 1)?;
    println!("== {name}\n   expected {expect}\n   got data[0..4]={:?} counter[0]={}\n{}", &out[0][..4], out[1][0], body(&wgsl));
    Ok(())
}

fn deep() -> Result<()> {
    let n: u32 = std::env::var("TSL_DEEP")?.parse()?;
    let handle = std::thread::Builder::new().stack_size(2 << 20).spawn(move || {
        build(|d, _| {
            let mut x: Uint = d.load(uint(0));
            for i in 0..n {
                x = x + uint(i);
            }
            d.store(uint(1), x);
        })
        .map(|s| s.len())
        .map_err(|e| format!("{e}").chars().take(120).collect::<String>())
    })?;
    println!("{:?}", handle.join().map_err(|_| anyhow!("panicked"))?);
    Ok(())
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("deep") {
        return deep();
    }
    let gpu = open()?;
    println!("adapter: {} ({})", gpu.info.name, gpu.info.driver_info);
    exec(&gpu, "T1 atomicAdd result used twice", "counter=1, data[0]==data[1]==0", |d, c| {
        let slot = c.atomic_add(uint(0), uint(1));
        d.store(uint(0), slot);
        d.store(uint(1), slot);
    })?;
    exec(&gpu, "T2 atomicAdd result unused", "counter=1", |_, c| {
        let _ = c.atomic_add(uint(0), uint(1));
    })?;
    exec(&gpu, "T3 swap through two loads", "data[0]=101 data[1]=100", |d, _| {
        let a: Uint = d.load(uint(0));
        let b: Uint = d.load(uint(1));
        d.store(uint(0), b);
        d.store(uint(1), a);
    })?;
    exec(&gpu, "T4 Var::get before assign", "data[0]=5 (old value)", |d, _| {
        let v = uint(5).to_var();
        let old = v.get();
        v.assign(uint(9));
        d.store(uint(0), old);
    })?;
    println!("== T5 code size: x = x*x + x repeated n times on a storage load");
    for n in [2u32, 4, 6, 8, 9] {
        let t = Instant::now();
        let r = build(|d, _| {
            let mut x: Uint = d.load(uint(0));
            for _ in 0..n {
                x = x * x + x;
            }
            d.store(uint(1), x);
        });
        let len = r.as_ref().map_or_else(|e| format!("{e}").len(), String::len);
        println!("   n={n:2} ok={} text={len} bytes, {:.1} ms", r.is_ok(), t.elapsed().as_secs_f64() * 1e3);
    }
    println!("== T5b same chain on a pure value (hoisted)");
    let r = build(|d, _| {
        let mut x = uint(3);
        for _ in 0..20 {
            x = x * x + x;
        }
        d.store(uint(1), x);
    });
    println!("   n=20 ok={} text={:?}", r.is_ok(), r.map(|s| s.len()).map_err(|e| format!("{e}").chars().take(200).collect::<String>()));
    println!("== T6 linear chains: sum of n terms");
    for n in [50u32, 100, 120, 126, 130, 200, 250, 260, 500, 1000] {
        let r = build(|d, _| {
            let mut x: Uint = d.load(uint(0));
            for i in 0..n {
                x = x + uint(i);
            }
            d.store(uint(1), x);
        });
        println!("   n={n} -> {}", r.map_or_else(|e| format!("ERR {}", format!("{e}").chars().take(220).collect::<String>().replace('\n', " ")), |_| "ok".into()));
    }
    println!("== T7 literals");
    let lit = |name: &str, f: &dyn Fn() -> Float| {
        let r = build(|d, _| d.store(uint(0), bitcast_u32(f())));
        match r {
            Ok(wgsl) => match gpu.run(&wgsl, "main", &[vec![0; 16], vec![0; 8]], 1) {
                Ok(out) => println!("   {name}: bits {:#010x}", out[0][0]),
                Err(e) => println!("   {name}: GPU ERR {}", format!("{e}").chars().take(300).collect::<String>().replace('\n', " ")),
            },
            Err(e) => println!("   {name}: ERR {}", format!("{e}").chars().take(300).collect::<String>().replace('\n', " ")),
        }
    };
    lit("-0.0 (want 0x80000000)", &|| float(-0.0));
    lit("NaN", &|| float(f32::NAN));
    lit("inf", &|| float(f32::INFINITY));
    lit("f32::MAX (want 0x7f7fffff)", &|| float(f32::MAX));
    lit("f32::MIN_POSITIVE (want 0x00800000)", &|| float(f32::MIN_POSITIVE));
    lit("-float(-1.5) (want 0x3fc00000)", &|| -float(-1.5));
    lit("16777216+1-16777216 in f32 (want 0)", &|| float(16_777_216.0) + float(1.0) - float(16_777_216.0));
    let ilit = |name: &str, f: &dyn Fn() -> Int| {
        let r = build(|d, _| {
            let v = f().to_var();
            d.store(uint(0), select(v.get().lt(int(0)), uint(1), uint(2)));
        });
        println!("   {name}: {}", r.map_or_else(|e| format!("ERR {}", format!("{e}").chars().take(300).collect::<String>().replace('\n', " ")), |_| "ok".into()));
    };
    ilit("int(i32::MIN)", &|| int(i32::MIN));
    ilit("int(-5)", &|| int(-5));
    ilit("int(3) - int(-5)", &|| int(3) - int(-5));
    println!("== T8 deep graph on a 2 MiB thread (recursive mark_expr)");
    for n in [2_000u32, 10_000, 40_000] {
        let exe = std::env::current_exe()?;
        let out = std::process::Command::new(exe).env("TSL_DEEP", n.to_string()).arg("deep").output()?;
        println!("   n={n}: {} {}", out.status, String::from_utf8_lossy(&out.stdout).lines().last().unwrap_or("").chars().take(160).collect::<String>());
    }
    Ok(())
}
