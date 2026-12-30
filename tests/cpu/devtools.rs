#![cfg(feature = "devtools")]
use anyhow::Result;
use std::{
    thread,
    time::{Duration, Instant},
};
use vela::{devtools::*, prelude::*};

#[test]
fn captures_survive_reuse_and_report_all_components() -> Result<()> {
    struct Weight(u32);
    let mut app = App::new();
    app.world.resources.insert(Weight(73));
    let scene = &mut app.world.scene;
    let camera = scene
        .add("camera")
        .at(0., 0., 4.)
        .with(Camera::default())
        .id();
    let parent = scene.spawn("Étage");
    let cube = scene
        .child(parent, "box")?
        .with(Mesh::new(Geometry::box_geometry(1., 1., 1.)?, Vec3::ONE))
        .with(Weight(42))
        .id();
    let id = cube.debug_id();
    let mut probe = Probe::default();
    probe
        .watch::<Weight>(|w| json!(w.0))
        .watch_resource::<Weight>(|w| json!(w.0));
    let mut view = RenderList::new();
    let mut inspector = Inspector::new(2);
    let hub = inspector.hub();
    assert!(probe.capture(&app.world, camera, &view).is_err());
    view.capture(&mut app.world.scene, camera, 64, 64)?;
    inspector
        .recorder
        .publish(probe.capture(&app.world, camera, &view)?, false);
    assert_eq!(hub.query("scene", json!({"search":"weight"}))?["total"], 1);
    for search in ["étAGE", "WeIgHt"] {
        let args = json!({"search":search,"limit":1});
        let page = hub.query("scene", args.clone())?;
        assert_eq!(page["total"], 1);
        assert_eq!(hub.query_json("scene", args)?, page.to_string());
    }
    let summary = hub.query("frame", json!({"include_nodes":false}))?;
    assert!(summary.get("nodes").is_none());
    assert_eq!(summary["resources"][std::any::type_name::<Weight>()], 73);
    let node = hub.query("inspect", json!({"id":id}))?;
    assert_eq!(node["parent"], parent.debug_id());
    assert_eq!(node["data"][std::any::type_name::<Weight>()], 42);
    assert_eq!(node["mesh"]["status"], "drawn");
    assert_eq!(node["mesh"]["metalness"], 0.0);
    assert_eq!(node["mesh"]["emissive"], json!([0.0, 0.0, 0.0]));
    // Verify canonical `metalness`/`emissive` and legacy `metallic`/`emission` aliases deserialize.
    let canonical: Edit = serde_json::from_value(json!({
        "id": id,
        "metalness": 0.75,
        "emissive": [0.2, 0.4, 0.6]
    }))?;
    assert_eq!(canonical.metalness, Some(0.75));
    assert_eq!(canonical.emissive, Some([0.2, 0.4, 0.6]));
    let legacy: Edit = serde_json::from_value(json!({
        "id": id,
        "metallic": 0.5,
        "emission": [0.1, 0.2, 0.3]
    }))?;
    assert_eq!(legacy.metalness, Some(0.5));
    assert_eq!(legacy.emissive, Some([0.1, 0.2, 0.3]));
    assert!(inspector.select(0., 0.)?);
    let timeline = hub.query("timeline", json!({}))?;
    assert_eq!(timeline["paused"], true);
    assert_eq!(timeline["selection"]["capture"], 1);
    assert_eq!(timeline["selection"]["hit"]["id"], id);
    assert_eq!(hub.query_json("timeline", json!({}))?, timeline.to_string());
    inspector.set_paused(false);
    let scene = &mut app.world.scene;
    let mut patch = Edit {
        id: id.clone(),
        visible: Some(false),
        scale: Some([0.; 3]),
        ..Default::default()
    };
    assert!(edit(scene, &patch).is_err());
    assert!(scene.local_visibility(cube)?);
    scene.remove(cube)?;
    let replacement = scene.spawn("box");
    patch.scale = None;
    assert!(edit(scene, &patch).is_err());
    assert!(scene.local_visibility(replacement)?);
    view.capture(scene, camera, 64, 64)?;
    inspector
        .recorder
        .publish(probe.capture(&app.world, camera, &view)?, false);
    let hit = hub.query("pick", json!({"capture":1,"x":0,"y":0}))?;
    assert_eq!(hit["id"], id);
    assert_eq!(hit["area"], 0.5);
    assert_eq!(hit["vertices"].as_array().map(Vec::len), Some(3));
    assert!(hub.query("pick", json!({"x":0,"y":0}))?.is_null());
    let diff = hub.query("diff", json!({"from":1}))?;
    assert_eq!(diff["added"], json!([replacement.debug_id()]));
    assert_eq!(diff["removed"], json!([id]));
    assert!(!inspector.select(0., 0.)?);
    assert!(hub.query("timeline", json!({}))?["selection"].is_null());
    inspector.recorder.publish(Frame::default(), true);
    assert!(hub.frame(Some(1)).is_err());
    assert_eq!(hub.query("timeline", json!({}))?["frames"][0]["capture"], 2);
    assert_eq!(
        hub.query("timeline", json!({"limit":1}))?["frames"][0]["capture"],
        3
    );
    assert!(hub.query("scene", json!({"limit":501})).is_err());
    assert!(hub.query("pick", json!({"x":2,"y":0})).is_err());
    assert!(hub.query("edit", json!({"id":id,"bad":true})).is_err());
    Ok(())
}

#[test]
fn commands_acknowledge_the_published_pose() -> Result<()> {
    let mut app = App::new();
    let mut inspector = Inspector::new(8);
    inspector.paused = true;
    let camera = app.world.scene.add("camera").with(Camera::default()).id();
    let empty = app.world.scene.spawn("empty");
    let id = empty.debug_id();
    app.add_system_at(Stage::FixedUpdate, -3, |_| {});
    let dt = app.schedule().fixed();
    let mut view = RenderList::new();
    let mut capture = |app: &App, probe: &Probe| {
        view.extract(&app.world.scene, camera, 64, 64)?;
        probe.capture(&app.world, camera, &view)
    };
    let hub = inspector.hub();
    let client = thread::spawn(move || -> Result<()> {
        let step = hub.query("control", json!({"action":"step"}))?;
        assert_eq!(step["frame"], 1);
        assert_eq!(hub.frame(None)?.systems[0].priority, -3);
        let result = hub.query("edit", json!({"id":id,"position":[3,4,5],"visible":false}))?;
        assert_eq!(result["frame"], 1);
        assert_eq!(result["paused"], true);
        assert_eq!(hub.query("inspect", json!({"id":id}))?["world"][12], 3.0);
        assert!(
            hub.query("edit", json!({"id":id,"visible":true,"roughness":0.4}))
                .is_err()
        );
        Ok(())
    });
    let start = Instant::now();
    while !client.is_finished() && start.elapsed() < Duration::from_secs(5) {
        inspector.update(&mut app, dt, &mut capture)?;
        thread::yield_now();
    }
    client
        .join()
        .map_err(|_| anyhow::anyhow!("client failed"))??;
    assert!(!app.world.scene.is_visible(empty));
    assert!(!inspector.update(&mut app, dt, capture)?);
    assert_eq!(app.world.time.frame(), 1);
    Ok(())
}

#[test]
fn stdio_recovers_and_returns_native_image_content() -> Result<()> {
    let mut recorder = Recorder::new(1);
    let mut frame = Frame::default();
    frame.pixels(Image::new(1, 1, vec![255, 1, 2])?);
    recorder.publish(frame, true);
    let input = br#"bad
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":"tools","method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"screenshot"}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"frame","arguments":{"capture":500}}}
"#;
    let mut output = Vec::new();
    mcp::serve(recorder.hub.clone(), &input[..], &mut output)?;
    let messages = std::str::from_utf8(&output)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(messages.len(), 5);
    assert_eq!(messages[0]["error"]["code"], -32700);
    assert_eq!(messages[1]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(
        messages[2]["result"]["tools"].as_array().map(Vec::len),
        Some(mcp::TOOL_NAMES.len())
    );
    assert!(
        messages[3]["result"]["content"][0]["data"]
            .as_str()
            .is_some_and(|s| s.starts_with("iVBOR"))
    );
    assert_eq!(messages[4]["result"]["isError"], true);
    Ok(())
}

#[test]
fn devtools_serves_panel_and_mcp_on_one_listener() -> Result<()> {
    use std::{
        io::{Read, Write},
        net::TcpStream,
    };
    let mut recorder = Recorder::new(1);
    recorder.publish(Frame::default(), true);
    // Nobody has asked for anything yet: a host may skip its periodic captures.
    assert!(!recorder.hub.watch.watched());
    let server = web::listen(recorder.hub.clone(), 0)?;
    let addr = server.addr;
    let request = |path: &str, headers: &str, body: &str| -> Result<(u16, String)> {
        let mut socket = TcpStream::connect(addr)?;
        socket.set_read_timeout(Some(Duration::from_secs(3)))?;
        let method = if body.is_empty() { "GET" } else { "POST" };
        write!(
            socket,
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )?;
        let mut reply = String::new();
        socket.read_to_string(&mut reply)?;
        let (head, body) = reply
            .split_once("\r\n\r\n")
            .ok_or_else(|| anyhow::anyhow!("invalid HTTP reply"))?;
        let status = head
            .split_whitespace()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("missing status"))?;
        Ok((status.parse()?, body.into()))
    };
    let (status, html) = request("/", "", "")?;
    assert_eq!(status, 200);
    assert!(html.contains("Frame budget") && !html.contains("<img"));
    // The request marks the host as watched. A paused host is not waited for;
    // a running one whose capture went stale is, but only briefly.
    assert!(recorder.hub.watch.watched());
    let asked = std::time::Instant::now();
    recorder
        .hub
        .await_fresh(Duration::ZERO, Duration::from_secs(5));
    assert!(asked.elapsed() < Duration::from_secs(1));
    recorder.publish(Frame::default(), false);
    recorder
        .hub
        .await_fresh(Duration::ZERO, Duration::from_millis(30));
    assert!(asked.elapsed() >= Duration::from_millis(30));
    recorder.publish(Frame::default(), true);
    let (status, body) = request("/api/timeline", "", "{}")?;
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body)?["mcp"], true);
    let call = r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"timeline"}}"#;
    assert_eq!(request("/mcp", "", "")?.0, 405);
    assert_eq!(
        request("/mcp", "Origin: https://example.com\r\n", call)?.0,
        403
    );
    assert_eq!(
        request("/mcp", "MCP-Protocol-Version: unknown\r\n", call)?.0,
        400
    );
    assert_eq!(request("/mcp", "", "{")?.0, 400);
    let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#;
    let (status, body) = request("/mcp", "", init)?;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body)?["result"]["protocolVersion"],
        "2025-06-18"
    );
    let version = "MCP-Protocol-Version: 2025-06-18\r\n";
    let note = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    assert_eq!(request("/mcp", version, note)?, (202, String::new()));
    let (status, body) = request("/mcp", version, call)?;
    assert_eq!(status, 200);
    let reply = serde_json::from_str::<Value>(&body)?;
    assert_eq!(reply["id"], 7);
    let timeline = &reply["result"]["content"][0]["text"];
    assert_eq!(
        timeline.as_str(),
        Some(recorder.hub.query_json("timeline", json!({}))?.as_str())
    );
    Ok(())
}

#[cfg(feature = "devtools-capture")]
#[test]
fn comic_samples_exact_frames_and_preserves_blank_cells() -> Result<()> {
    let mut recorder = Recorder::new(5);
    let hub = recorder.hub.clone();
    let mut stream = hub.media.subscribe(3, 1)?;
    assert!(hub.media.subscribe(1, 0).is_err());
    for red in 1..=5 {
        let mut frame = Frame::default();
        frame.pixels(Image::new(1, 1, vec![red, 0, 0])?);
        recorder.publish(frame, false);
    }
    for id in [1, 3, 5] {
        assert_eq!(stream.next_frame()?.sample.capture, id);
    }
    drop(stream);
    let args = json!({"capture":1,"frames":3,"columns":2,"skip":1});
    let expected = Image::new(2, 2, vec![1, 0, 0, 3, 0, 0, 5, 0, 0, 0, 0, 0])?
        .png()
        .map_err(Error::msg)?;
    assert_eq!(hub.comic(serde_json::from_value(args.clone())?)?, expected);
    let call = |args| {
        mcp::handle_message(
            &hub,
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"comic","arguments":args}}),
        )
    };
    assert_eq!(
        call(args)
            .as_ref()
            .and_then(|m| m.pointer("/result/content/0/mimeType"))
            .and_then(Value::as_str),
        Some("image/png")
    );
    for args in [
        json!({"capture":1,"frames":3,"columns":0}),
        json!({"capture":1,"frames":3,"columns":1,"skip":3}),
        json!({"frames":0,"columns":1}),
    ] {
        assert!(hub.comic(serde_json::from_value(args)?).is_err());
    }
    Ok(())
}

#[cfg(feature = "devtools-capture")]
#[test]
fn capture_queue_overload_is_explicit_and_recoverable() -> Result<()> {
    let media = media::Media::default();
    let mut stream = media.subscribe(media::QUEUE + 1, 0)?;
    for _ in 0..=media::QUEUE {
        media.present(|| Box::new(|| Ok(std::sync::Arc::default())));
    }
    for _ in 0..media::QUEUE {
        stream.next_frame()?;
    }
    assert!(stream.next_frame().is_err());
    drop(stream);
    media.present(|| panic!("idle capture prepared a readback"));
    assert!(media.subscribe(1, 0).is_ok());
    Ok(())
}

#[cfg(feature = "devtools-video")]
#[test]
fn video_rejects_invalid_limits_before_arming() -> Result<()> {
    let hub = Recorder::new(1).hub;
    for (frames, fps, skip) in [
        (0, 30, 1),
        (601, 30, 1),
        (1, 0, 0),
        (1, 121, 0),
        (1, 30, 121),
    ] {
        assert!(hub.video(video::Video { frames, fps, skip }).is_err());
    }
    assert!(
        serde_json::from_value::<video::Video>(json!({"frames":1,"fps":30,"path":"invalid"}))
            .is_err()
    );
    Ok(())
}

#[test]
fn mcp_scene_parent_batches_and_custom_commands() -> Result<()> {
    let mut rec = Recorder::new(4);
    let hub = rec.hub.clone();
    hub.register_command(CustomCommandSpec {
        name: "teleport".into(),
        description: "Move player".into(),
        input_schema: json!({"type": "object", "properties": {"x": {"type": "number"}}}),
        read_only: false,
    });
    let tools = mcp::tools_for(&hub);
    assert!(
        tools
            .as_array()
            .is_some_and(|arr| arr.iter().any(|t| t["name"] == "teleport"))
    );

    let mut frame = Frame::default();
    let mk = |id: &str, name: &str, parent: Option<&str>| {
        std::sync::Arc::new(Node {
            id: id.into(),
            name: name.into(),
            parent: parent.map(str::to_string),
            components: Vec::new(),
            data: Default::default(),
            visible: true,
            inherited: true,
            position: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            world: [
                1.0, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
            camera: None,
            mesh: None,
        })
    };
    frame.nodes.push(mk("root", "Root", None));
    frame.nodes.push(mk("child", "Child", Some("root")));
    frame.nodes.push(mk("grand", "Grand", Some("child")));
    frame.batches.push(Draw {
        start: 0,
        count: 1,
        vertices: 24,
        triangles: 12,
        bytes: 576,
    });
    rec.publish(frame, false);

    let direct = hub.query("scene", json!({"parent": "root", "recursive": false}))?;
    assert_eq!(direct["total"], 1);
    assert_eq!(direct["nodes"][0]["id"], "child");

    let deep = hub.query("scene", json!({"parent": "root", "recursive": true}))?;
    assert_eq!(deep["total"], 2);

    let f_no_batches = hub.query(
        "frame",
        json!({"include_nodes": false, "include_batches": false}),
    )?;
    assert!(f_no_batches.get("batches").is_none());

    let f_batches = hub.query(
        "frame",
        json!({"include_nodes": false, "include_batches": true}),
    )?;
    assert_eq!(f_batches["batches"].as_array().map(Vec::len), Some(1));

    let hub2 = hub.clone();
    let handle = std::thread::spawn(move || {
        hub2.query("command", json!({"name": "teleport", "args": {"x": 42}}))
    });
    loop {
        if let Some(req) = rec.pending() {
            match req.command {
                Command::Custom { name, args } => {
                    assert_eq!(name, "teleport");
                    let _ = req.reply.send(Ok(json!({"moved": args["x"]})));
                    break;
                }
                _ => {
                    let _ = req.reply.send(Err(anyhow::anyhow!("unexpected command")));
                    break;
                }
            }
        }
        std::thread::yield_now();
    }
    let resp = handle
        .join()
        .map_err(|_| anyhow::anyhow!("join failed"))??;
    assert_eq!(resp["moved"], 42);
    Ok(())
}

#[test]
fn resized_capture_picks_the_selected_lod() -> Result<()> {
    let mut app = App::new();
    let scene = &mut app.world.scene;
    let camera = scene
        .add("camera")
        .with(Camera::orthographic(10., 0.1, 100.))
        .id();
    let fine = Geometry::sphere_geometry(1., 16, 8)?;
    let coarse = Geometry::box_geometry(1., 1., 1.)?;
    scene
        .add("test")
        .at(0., 0., -5.)
        .with(Mesh::new(fine.clone(), Vec3::ONE).with_lod(coarse.clone(), 0.1)?);
    let probe = Probe::default();
    let mut view = RenderList::new();
    for (size, geometry) in [(32, coarse), (512, fine)] {
        view.capture(&mut app.world.scene, camera, size, size)?;
        assert_eq!(view.batches()[0].geometry.key(), geometry.key());
        let frame = probe.capture(&app.world, camera, &view)?;
        assert_eq!(
            frame.sample.triangles,
            (geometry.indices().len() / 3) as u64
        );
        let cache = probe.cache.lock().unwrap_or_else(|p| p.into_inner());
        let picked = cache
            .last_pick
            .as_ref()
            .and_then(|p| p.list.as_ref())
            .map(|l| l.batches()[0].geometry.key());
        assert_eq!(picked, Some(geometry.key()));
    }
    Ok(())
}

#[test]
fn simd_bgra_swizzle_frustum_planes_and_bodyless_screenshot() -> Result<()> {
    // 1. SIMD BGRA -> RGBA swizzle matches scalar across aligned + unaligned tail widths
    for px_count in [0usize, 1, 3, 4, 7, 15, 16, 17, 31, 64, 71] {
        let src: Vec<u8> = (0..px_count * 4)
            .map(|i| (i.wrapping_mul(37) & 255) as u8)
            .collect();
        let mut simd_dst = vec![0u8; src.len()];
        vela::devtools::readback::swizzle_bgra_to_rgba(&src, &mut simd_dst);
        for (i, (s, d)) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(simd_dst.as_chunks::<4>().0.iter())
            .enumerate()
        {
            assert_eq!(
                *d,
                [s[2], s[1], s[0], s[3]],
                "mismatch at pixel {i} (n={px_count})"
            );
        }
    }

    // 2. frustum_planes & normalized_frustum_planes agree with in_frustum
    let cam = Camera::perspective(60., 0.1, 100.);
    let clip = cam.projection_matrix(16. / 9.)? * glam::Mat4::IDENTITY;
    let planes = vela::prelude::frustum_planes(clip);
    let norm = vela::view::normalized_frustum_planes(clip);
    for p in norm {
        assert!((p.truncate().length() - 1.0).abs() < 1e-4);
    }
    let inside = Bounds {
        center: Vec3::new(0., 0., -5.),
        half_size: Vec3::splat(0.5),
    };
    let behind = Bounds {
        center: Vec3::new(0., 0., 5.),
        half_size: Vec3::splat(0.5),
    };
    assert!(vela::view::in_frustum(inside, &planes));
    assert!(!vela::view::in_frustum(behind, &planes));

    // 3. Bodyless POST /api/screenshot (no Content-Length header) must NOT fail with 411!
    #[cfg(feature = "devtools-capture")]
    {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        let inspector = Inspector::new(4);
        let server = vela::devtools::web::listen(inspector.recorder.hub.clone(), 0)?;
        let addr = server.addr;
        // Spawn a responder thread that immediately fulfills the screenshot request
        let hub = inspector.recorder.hub.clone();
        let feed = std::thread::spawn(move || {
            for _ in 0..200 {
                if hub.media.active.load(std::sync::atomic::Ordering::Acquire) {
                    if let Ok(img) = vela::devtools::Image::new(2, 2, vec![255; 12]) {
                        let mut frame = vela::devtools::Frame::default();
                        frame.pixels(img);
                        let frame = std::sync::Arc::new(frame);
                        hub.media.offer(|| Box::new(move || Ok(frame)));
                    }
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        let mut stream = TcpStream::connect(addr)?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(3)))?;
        write!(
            stream,
            "POST /api/screenshot HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        )?;
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp)?;
        let _ = feed.join();
        let head = String::from_utf8_lossy(&resp[..resp.len().min(64)]);
        assert!(
            head.starts_with("HTTP/1.1 200"),
            "bodyless POST /api/screenshot failed: {head:?}"
        );
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn live_bridge_defers_custom_reply_until_publish_world_and_block_on_wakes() -> Result<()> {
    use std::sync::mpsc;
    use std::time::Duration;
    use vela::devtools::{CustomCommandSpec, LiveBridge, LiveWorldTarget, Span, json};
    use vela::runtime::FrameStats;

    // 1. LiveBridge::poll_command_with_custom must defer custom reply until fresh frame publishes,
    //    and publish_world must attach watched World resources, FrameStats, and Spans.
    let mut bridge = LiveBridge::start(4, None, true, Duration::from_millis(50))?;
    bridge
        .inspector
        .probe
        .watch_resource::<u32>(|v| json!({ "counter": *v }));

    let mut world = World::default();
    world.resources.insert(42u32);
    let cam = world
        .scene
        .add("cam")
        .at(0.0, 1.0, 4.0)
        .look_at(Vec3::ZERO)
        .with(Camera::perspective(60.0, 0.1, 100.0))
        .id();
    world.scene.update_world();
    let mut view = RenderList::new();
    view.extract(&world.scene, cam, 160, 90)?;

    let hub = bridge.inspector.hub();
    hub.register_command(CustomCommandSpec {
        name: "ping".into(),
        description: "test ping".into(),
        input_schema: json!({"type": "object"}),
        read_only: false,
    });
    let (done_tx, done_rx) = mpsc::channel();
    let caller = std::thread::spawn(move || {
        let res = hub.query("command", json!({"name": "ping", "args": {"x": 7}}));
        let _ = done_tx.send(res);
    });

    // Wait until the command is queued on the hub.
    let mut paused = false;
    let mut handled = false;
    for _ in 0..200 {
        let _ = bridge.poll_command_with_custom(&mut world.scene, &mut paused, |name, args| {
            handled = name == "ping";
            Ok(json!({ "ok": true, "echo": args["x"] }))
        });
        if handled {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(handled, "custom command was not received");
    assert!(
        done_rx.try_recv().is_err(),
        "custom command reply must be deferred until after fresh frame publish!"
    );

    // Publish world with stats + system spans -> releases deferred custom reply!
    bridge.publish_world(
        LiveWorldTarget {
            world: &world,
            camera: cam,
            view: &view,
            paused,
            stats: Some(FrameStats {
                fixed_steps: 2,
                transforms: 3,
                ..Default::default()
            }),
            systems: vec![Span {
                stage: "Update",
                system: 1,
                priority: 0,
                source: "ai".into(),
                ms: 0.42,
            }],
        },
        |_| {},
    );
    let reply = done_rx.recv_timeout(Duration::from_secs(2))??;
    assert_eq!(reply["ok"], true);
    assert_eq!(reply["echo"], 7);
    let _ = caller.join();
    assert_eq!(bridge.inspector.recorder.sequence, 1);

    // 2. Verify zero-dep vela::gpu::block_on drives woken multi-poll futures cleanly.
    #[cfg(feature = "gpu")]
    {
        use std::future::Future;
        use std::pin::Pin;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        use std::task::{Context, Poll};

        struct Delayed(Arc<AtomicBool>);
        impl Future for Delayed {
            type Output = u32;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
                if self.0.load(Ordering::Acquire) {
                    Poll::Ready(99)
                } else {
                    let flag = self.0.clone();
                    let waker = cx.waker().clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(2));
                        flag.store(true, Ordering::Release);
                        waker.wake();
                    });
                    Poll::Pending
                }
            }
        }
        let val = vela::gpu::block_on(Delayed(Arc::new(AtomicBool::new(false))));
        assert_eq!(val, 99);
    }
    Ok(())
}

#[test]
fn live_bridge_start_reports_port_conflict_and_frame_pacer_parks_on_occlusion() -> anyhow::Result<()>
{
    use std::time::Duration;
    use vela::{devtools::LiveBridge, pacing::FramePacer};
    use winit::{dpi::PhysicalSize, event::WindowEvent};

    // 1. Explicit conflicting port returns Err instead of silently swallowing socket bind failure.
    let first = LiveBridge::start(4, Some(0), false, Duration::from_millis(50))?;
    let port = first
        .server
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("expected bound server"))?
        .addr
        .port();
    let second = LiveBridge::start(4, Some(port), false, Duration::from_millis(50));
    assert!(
        second.is_err(),
        "LiveBridge::start must return Err on conflicting explicit port {port}"
    );
    drop(first);

    // 2. FramePacer occlusion state machine: RedrawRequested must NOT unhide while occluded!
    let mut pacer = FramePacer::new();
    pacer.window_event(&WindowEvent::Occluded(true));
    assert!(pacer.occluded && pacer.hidden && pacer.retry_at.is_none());
    pacer.window_event(&WindowEvent::RedrawRequested);
    assert!(
        pacer.occluded && pacer.hidden,
        "RedrawRequested while occluded must keep pacer hidden/parked"
    );
    pacer.window_event(&WindowEvent::Resized(PhysicalSize::new(0, 0)));
    assert!(pacer.hidden && pacer.retry_at.is_none());
    pacer.window_event(&WindowEvent::Occluded(false));
    assert!(!pacer.occluded && !pacer.hidden);
    Ok(())
}

#[cfg(feature = "devtools-capture")]
#[test]
fn write_png_rgb_streaming_matches_encode_png_rgb_and_parallel_fill_with() -> Result<()> {
    use vela::{devtools::readback, workers};

    let (w, h) = (64u32, 48u32);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = (x * 4) as u8;
            rgb[idx + 1] = (y * 5) as u8;
            rgb[idx + 2] = ((x ^ y) * 3) as u8;
        }
    }
    let mut streamed = Vec::new();
    readback::write_png_rgb(&mut streamed, w, h, &rgb)?;
    let encoded = readback::encode_png_rgb(w, h, &rgb)?;
    assert_eq!(
        streamed, encoded,
        "streaming write_png_rgb must match encode_png_rgb byte-for-byte"
    );

    // Verify indexed parallel_fill_with and lock-free parallel_fill produce identical results.
    let mut indexed = vec![0u64; 1024];
    workers::parallel_fill_with(&mut indexed, 4, |i| {
        (i as u64).wrapping_mul(2654435761) ^ 0x55aa
    });
    for (i, &v) in indexed.iter().enumerate() {
        assert_eq!(v, (i as u64).wrapping_mul(2654435761) ^ 0x55aa);
    }

    let chunks: Vec<&[u64]> = indexed.chunks(128).collect();
    let mut concat: Vec<std::mem::MaybeUninit<u64>> =
        vec![std::mem::MaybeUninit::uninit(); indexed.len()];
    workers::parallel_fill(&mut concat, &chunks, 4);
    // SAFETY: `parallel_fill` initialized every element across all chunks.
    let out: Vec<u64> = concat
        .into_iter()
        .map(|u| unsafe { u.assume_init() })
        .collect();
    assert_eq!(out, indexed);
    Ok(())
}

#[test]
fn live_bridge_publication_due_try_publish_world_and_wake_hook() -> anyhow::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;
    use vela::{
        devtools::{Action, Command, LiveBridge, LiveWorldTarget},
        prelude::*,
    };

    let mut bridge = LiveBridge::start(4, None, true, Duration::from_millis(50))?;
    let wakes = Arc::new(AtomicUsize::new(0));
    let w_clone = Arc::clone(&wakes);
    bridge.set_wake_hook(Some(Arc::new(move || {
        w_clone.fetch_add(1, Ordering::Relaxed);
    })));

    // Unwatched headless bridge with no server/reply is not due.
    assert!(!bridge.publication_due(false));

    // Touching watch wakes the hook and makes initial sequence-0 publish due.
    let hub = bridge.inspector.hub();
    hub.watch.touch();
    assert_eq!(wakes.load(Ordering::Relaxed), 1);
    assert!(bridge.publication_due(false));

    // Submitting a command also triggers wake hook and marks demand active.
    let _rx = hub.submit(Command::Control(Action::Pause))?;
    assert_eq!(wakes.load(Ordering::Relaxed), 2);
    assert!(bridge.inspector.has_active_demand());
    let mut dummy_scene = Scene::new();
    let mut paused = false;
    let _ = bridge.poll_command(&mut dummy_scene, &mut paused);
    assert!(paused);
    assert!(bridge.publication_due(paused));

    // Clear pending reply so we test watched-hub + removed camera + NO pending command.
    bridge.pending_reply = None;
    bridge.force_publish = false;
    let mut world = World::default();
    let cam = world
        .scene
        .add("cam")
        .with(Camera::perspective(50.0, 0.1, 100.0))
        .id();
    world.scene.update_world();
    let mut list = RenderList::default();
    list.capture(&mut world.scene, cam, 64, 64)?;
    world.scene.remove(cam)?;
    world.scene.update_world();

    assert!(bridge.publication_due(false));
    let res = bridge.try_publish_world(
        LiveWorldTarget {
            world: &world,
            camera: cam,
            view: &list,
            paused: false,
            stats: None,
            systems: Vec::new(),
        },
        |_| {},
    );
    assert!(
        res.is_err(),
        "try_publish_world must report probe failure on removed camera"
    );
    Ok(())
}

#[cfg(feature = "devtools-capture")]
#[test]
fn readback_png_rgba8_and_gray_alpha_and_simd_parity() -> Result<()> {
    use vela::devtools::readback::{
        encode_png_gray_alpha, encode_png_rgba8, rgba8_to_gray_alpha_simd, write_png_gray_alpha,
        write_png_rgba8,
    };

    // Verify SIMD RGBA8 -> GrayAlpha parity across non-aligned lengths (1, 15, 16, 17, 63, 65).
    for count in [1usize, 15, 16, 17, 63, 64, 65] {
        let mut rgba = Vec::with_capacity(count * 4);
        for i in 0..count {
            rgba.push(((i * 37 + 13) & 255) as u8);
            rgba.push(((i * 73 + 41) & 255) as u8);
            rgba.push(((i * 19 + 97) & 255) as u8);
            rgba.push(((i * 53 + 7) & 255) as u8);
        }
        let mut simd_out = Vec::new();
        rgba8_to_gray_alpha_simd(&rgba, &mut simd_out);
        assert_eq!(simd_out.len(), count * 2);
        for i in 0..count {
            let r = u16::from(rgba[i * 4]);
            let g = u16::from(rgba[i * 4 + 1]);
            let b = u16::from(rgba[i * 4 + 2]);
            let a = rgba[i * 4 + 3];
            let expected_gray = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
            assert_eq!(
                simd_out[i * 2],
                expected_gray,
                "luma mismatch at {i} (count={count})"
            );
            assert_eq!(
                simd_out[i * 2 + 1],
                a,
                "alpha mismatch at {i} (count={count})"
            );
        }
    }

    // Encode RGBA8 and GrayscaleAlpha PNGs and verify PNG signature + IHDR color type bytes.
    // PNG layout: 8-byte sig, 4-byte len, "IHDR" (4), width (4), height (4), bit_depth (1), color_type (1) -> byte 25.
    let rgba = [
        255u8, 0, 128, 64, 0, 255, 64, 200, 10, 20, 30, 0, 200, 200, 200, 255,
    ];
    let png_rgba = encode_png_rgba8(2, 2, &rgba)?;
    assert_eq!(&png_rgba[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_rgba[12..16], b"IHDR");
    assert_eq!(
        png_rgba[25], 6,
        "RGBA8 PNG IHDR color type must be 6 (Truecolor+Alpha)"
    );

    let mut ga = Vec::new();
    rgba8_to_gray_alpha_simd(&rgba, &mut ga);
    let png_ga = encode_png_gray_alpha(2, 2, &ga)?;
    assert_eq!(&png_ga[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_ga[12..16], b"IHDR");
    assert_eq!(
        png_ga[25], 4,
        "GrayscaleAlpha PNG IHDR color type must be 4"
    );

    // Verify streaming writers accept any Write sink and reject mismatched buffer lengths.
    let mut sink = Vec::new();
    write_png_rgba8(&mut sink, 2, 2, &rgba)?;
    assert_eq!(sink, png_rgba);
    let mut sink2 = Vec::new();
    write_png_gray_alpha(&mut sink2, 2, 2, &ga)?;
    assert_eq!(sink2, png_ga);
    assert!(write_png_gray_alpha(&mut Vec::new(), 2, 2, &ga[..2]).is_err());
    assert!(write_png_rgba8(&mut Vec::new(), 2, 2, &rgba[..4]).is_err());
    Ok(())
}
