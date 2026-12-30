//! Hostile clients against the loopback DevTools server.
use anyhow::{Context, Result};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    sync::{Arc, atomic::{AtomicBool, Ordering}},
    thread,
    time::{Duration, Instant},
};
use vela::{devtools::*, prelude::*};

fn http(addr: SocketAddr, method: &str, path: &str, headers: &str, body: &[u8]) -> Result<(u16, String)> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    s.set_read_timeout(Some(Duration::from_secs(8)))?;
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n", body.len())?;
    s.write_all(body)?;
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    let (head, b) = out.split_once("\r\n\r\n").context("empty reply")?;
    Ok((head.split_whitespace().nth(1).context("status")?.parse()?, b.chars().take(220).collect()))
}

fn main() -> Result<()> {
    let nodes: usize = std::env::args().nth(1).map_or(Ok(200), |v| v.parse())?;
    let mut app = App::new();
    let scene = &mut app.world.scene;
    let camera = scene.add("camera").at(0., 0., 30.).with(Camera::default()).id();
    let evil = "<img src=x onerror=document.title='PWNED'>\"'><script>document.title='PWNED'</script>";
    let first = scene.add(evil).with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE)).id();
    let g = Geometry::box_geometry(1., 1., 1.)?;
    for i in 1..nodes { scene.add(format!("n{i}")).at((i % 40) as f32, (i / 40) as f32, 0.).with(Mesh::new(g.clone(), Vec3::ONE)); }
    let mut inspector = Inspector::new(90);
    let server = web::listen_with_fallback(inspector.hub(), Some(0))?;
    let addr = server.addr;
    println!("listening {addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let id = first.debug_id();
    let keep = std::env::var_os("SERVE").is_some();
    let client = {
        let stop = Arc::clone(&stop);
        let id = id.clone();
        thread::spawn(move || -> Result<()> {
            if keep { thread::sleep(Duration::from_secs(40)); stop.store(true, Ordering::SeqCst); return Ok(()); }
            let edit = |patch: &str| http(addr, "POST", "/api/edit", "", format!("{{\"id\":\"{id}\",{patch}}}").as_bytes());
            println!("E1 edit with no Origin header, no token: {:?}", edit("\"visible\":false")?);
            for p in ["\"color\":[1e39,0,0]", "\"color\":[3e38,3e38,3e38]", "\"position\":[1e30,0,0]", "\"position\":[3.4e38,3.4e38,3.4e38]", "\"scale\":[1e-30,1,1]", "\"scale\":[1e-20,1e-20,1e-20]", "\"rotation\":[1e-30,0,0,0]", "\"roughness\":-0.0", "\"roughness\":1e-46", "\"position\":[\"NaN\",0,0]", "\"layers\":4294967296"] {
                println!("E2 {p}: {:?}", edit(p)?);
            }
            println!("E3 stale id: {:?}", http(addr, "POST", "/api/edit", "", br#"{"id":"1:999999:7","visible":true}"#)?);
            let mut deep = vec![b'['; 900_000];
            deep.extend(vec![b']'; 100_000]);
            println!("J1 900k nested arrays /mcp: {:?}", http(addr, "POST", "/mcp", "", &deep)?);
            let smug = format!("GET / HTTP/1.1\r\nHost: {addr}\r\nContent-Length: 4\r\nContent-Length: 4\r\n\r\n");
            let mut s = TcpStream::connect(addr)?; s.write_all(smug.as_bytes())?; let mut o = String::new(); s.read_to_string(&mut o)?; println!("H1 duplicate Content-Length: {:?}", o.lines().next());
            for (h, v) in [("Host: evil.example", 403), ("Host: localhost", 403), ("Host: 127.0.0.1", 403)] { let mut s = TcpStream::connect(addr)?; write!(s, "GET /api/timeline HTTP/1.1\r\n{h}\r\n\r\n")?; let mut o = String::new(); s.read_to_string(&mut o)?; println!("H2 {h} (want {v}): {:?}", o.lines().next()); }
            println!("H3 same-site page on another loopback port: {:?}", http(addr, "POST", "/api/control", "Origin: http://127.0.0.1:3000\r\nSec-Fetch-Site: same-site\r\n", br#"{"action":"pause"}"#)?.0);
            let _ = http(addr, "POST", "/api/control", "", br#"{"action":"resume"}"#)?;
            let time = |n: usize| -> (u32, f64) { let (mut ok, mut worst) = (0, 0.0f64); for _ in 0..n { let t = Instant::now(); if http(addr, "POST", "/api/timeline", "", b"{\"limit\":1}").is_ok_and(|r| r.0 == 200) { ok += 1; } worst = worst.max(t.elapsed().as_secs_f64() * 1e3); } (ok, worst) };
            println!("S1 idle server: {:?} of 20 ok, worst ms", time(20));
            let flood = Arc::new(AtomicBool::new(true));
            let f = Arc::clone(&flood);
            let attacker = thread::spawn(move || { let mut held = Vec::with_capacity(64); while f.load(Ordering::Relaxed) { if let Ok(s) = TcpStream::connect(addr) { held.push((Instant::now(), s)); } held.retain(|(t, _)| t.elapsed() < Duration::from_secs(4)); thread::sleep(Duration::from_millis(50)); } });
            thread::sleep(Duration::from_secs(3));
            println!("S2 one client opening 20 silent connections/s: {:?} of 5 ok, worst ms", time(5));
            flood.store(false, Ordering::Relaxed);
            let _ = attacker.join();
            stop.store(true, Ordering::SeqCst);
            Ok(())
        })
    };
    let mut view = RenderList::new();
    let mut frames = Vec::with_capacity(4096);
    while !stop.load(Ordering::SeqCst) && !client.is_finished() {
        let t = Instant::now();
        inspector.update(&mut app, Duration::from_millis(16), |app, probe| -> Result<Frame> { view.extract(&app.world.scene, camera, 64, 64)?; Ok(probe.capture(&app.world, camera, &view)?) })?;
        frames.push(t.elapsed().as_secs_f64() * 1e3);
        thread::sleep(Duration::from_millis(8));
    }
    client.join().map_err(|_| anyhow::anyhow!("client panicked"))??;
    println!("host frames {} max update {:.2} ms", frames.len(), frames.iter().copied().fold(0.0, f64::max));
    let t = Instant::now();
    drop(server);
    println!("server drop {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    // Does a capture see an edit made by game code, not by the devtools?
    if let Some(m) = app.world.scene.get_mut::<Mesh>(first) { m.material.color = Vec3::new(0.25, 0.5, 0.75).into(); }
    app.world.scene.update_world();
    view.extract(&app.world.scene, camera, 64, 64)?;
    let probe = Probe::default();
    let f = probe.capture(&app.world, camera, &view)?;
    println!("P1 capture after a game-side edit: {:?} (want [0.25, 0.5, 0.75])", f.nodes.iter().find(|n| n.id == id).and_then(|n| n.mesh.as_ref()).map(|m| m.color));
    Ok(())
}
