//! Loopback HTTP server for the embedded browser panel.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const DEFAULT_PORT: u16 = 53353;
pub const INDEX_HTML: &str = include_str!("../web/index.html");
pub const STYLE_CSS: &str = include_str!("../web/style.css");
pub const APP_JS: &str = include_str!("../web/app.js");
pub const WORKER_THREADS: usize = 8;
pub const CONNECTION_QUEUE: usize = 32;
pub const MAX_LINE: usize = 8 * 1024;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const MAX_TARGET: usize = 2048;
pub const MAX_BODY: usize = 1024 * 1024;
pub const FIRST_BYTE_TIMEOUT: Duration = Duration::from_millis(200);
pub const READ_TIMEOUT: Duration = Duration::from_secs(3);
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(5);
pub const CONTENT_SECURITY_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'";

/// Reply tuple: status, content type, body.
pub type Reply = (u16, &'static str, Vec<u8>);

pub struct Server {
    pub addr: SocketAddr,
    pub stop: Arc<AtomicBool>,
    pub listener: Option<JoinHandle<()>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        // Wake blocking accept without polling when the panel is idle. If a
        // connect fails, detach rather than waiting forever on a closed port.
        if let Some(handle) = self.listener.take()
            && TcpStream::connect_timeout(&self.addr, Duration::from_millis(100)).is_ok()
        {
            let _ = handle.join();
        }
    }
}

/// Bind `127.0.0.1:port` (port `0` chooses an ephemeral port) and serve.
pub fn listen(hub: crate::Hub, port: u16) -> io::Result<Server> {
    let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))?;
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let (sender, receiver) = sync_channel::<TcpStream>(CONNECTION_QUEUE);
    let receiver = Arc::new(Mutex::new(receiver));
    for _ in 0..WORKER_THREADS {
        let (hub, stop, receiver) = (hub.clone(), Arc::clone(&stop), Arc::clone(&receiver));
        thread::Builder::new()
            .name("vela-http-worker".into())
            .spawn(move || worker_loop(&hub, stop.as_ref(), receiver.as_ref(), addr))?;
    }
    let listener_stop = Arc::clone(&stop);
    let listener = thread::Builder::new()
        .name("vela-http".into())
        .spawn(move || accept_loop(listener, sender, listener_stop.as_ref()))?;
    Ok(Server {
        addr,
        stop,
        listener: Some(listener),
    })
}

/// Bind an explicit `port` if given, otherwise try [`DEFAULT_PORT`] and fall back to an ephemeral port.
pub fn listen_with_fallback(hub: crate::Hub, port: Option<u16>) -> io::Result<Server> {
    if let Some(p) = port {
        return listen(hub, p);
    }
    listen(hub.clone(), DEFAULT_PORT).or_else(|_| listen(hub, 0))
}

/// Reader enforcing a total wall-clock deadline across all `read()` calls on one HTTP request,
/// preventing slowloris trickle connections from holding worker threads past [`READ_TIMEOUT`].
/// One that falls silent within a request is given up after [`FIRST_BYTE_TIMEOUT`], like one that
/// never starts.
pub struct DeadlineReader<'a> {
    pub stream: &'a mut TcpStream,
    pub deadline: Instant,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(remaining) = self.deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request read deadline exceeded",
            ));
        };
        let patience = remaining.min(FIRST_BYTE_TIMEOUT);
        let _ = self.stream.set_read_timeout(Some(patience));
        self.stream.read(buf)
    }
}

/// Blocking accept; dropping the server wakes the listener with a local connection.
pub fn accept_loop(listener: TcpListener, sender: SyncSender<TcpStream>, stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _)) if !stop.load(Ordering::Relaxed) => {
                let _ = sender.try_send(stream);
            }
            Ok(_) => {}
            Err(_) => thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// Fixed-size worker pool. Workers block on the queue; a full queue drops
/// connections and no thread is spawned per request.
pub fn worker_loop(
    hub: &crate::Hub,
    stop: &AtomicBool,
    receiver: &Mutex<Receiver<TcpStream>>,
    addr: SocketAddr,
) {
    loop {
        let next = {
            let guard = match receiver.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.recv()
        };
        match next {
            Ok(stream) if !stop.load(Ordering::Relaxed) => serve(hub, stream, addr),
            _ => break,
        }
    }
}

/// Oldest capture a request is answered from while the host runs, and how long
/// a request waits for a newer one.
pub const FRESH: Duration = Duration::from_millis(300);
pub const PATIENCE: Duration = Duration::from_millis(120);

/// Read one request from a connection and write one response.
pub fn serve(hub: &crate::Hub, mut stream: TcpStream, addr: SocketAddr) {
    let _ = stream.set_nonblocking(false);
    // Silent connections must not monopolize the request workers. Keep
    // the full header/body deadline once the local client starts writing.
    if stream.set_read_timeout(Some(FIRST_BYTE_TIMEOUT)).is_err()
        || !matches!(stream.peek(&mut [0]), Ok(1))
    {
        return;
    }
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let mut allow_post = false;
    let reply = {
        let mut reader = BufReader::new(DeadlineReader {
            stream: &mut stream,
            deadline: Instant::now() + READ_TIMEOUT,
        });
        match read_request(&mut reader, addr) {
            Ok(request) => {
                allow_post = request.target == "/mcp" && cfg!(feature = "devtools");
                let is_health = request.method == "GET" && request.target == "/api/health";
                let is_static = request.method == "GET"
                    && matches!(
                        request.target.as_str(),
                        "/" | "/style.css" | "/media.js" | "/app.js"
                    );
                if !is_health {
                    // An unwatched host stops capturing: wake it immediately.
                    hub.watch.touch();
                    if !is_static {
                        hub.await_fresh(FRESH, PATIENCE);
                    }
                }
                route(hub, &request)
            }
            Err(Fail::Close) => return,
            Err(Fail::Status(status)) => error(status),
        }
    };
    let _ = write_response(&mut stream, reply, allow_post);
}

pub struct HttpRequest {
    pub method: String,
    pub target: String,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

pub enum Fail {
    Close,
    Status(u16),
}

/// Parse a request. Host must be the exact bound address, a present Origin must
/// match it, and cross-site requests are rejected.
pub fn read_request<R: Read>(
    reader: &mut BufReader<R>,
    addr: SocketAddr,
) -> Result<HttpRequest, Fail> {
    let line = read_line(reader)?.ok_or(Fail::Close)?;
    let text = std::str::from_utf8(&line).map_err(|_| Fail::Status(400))?;
    let mut parts = text.split_ascii_whitespace();
    let method = parts.next().ok_or(Fail::Status(400))?;
    let target = parts.next().ok_or(Fail::Status(400))?;
    let version = parts.next().ok_or(Fail::Status(400))?;
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err(Fail::Status(400));
    }
    if !target.starts_with('/')
        || target.len() > MAX_TARGET
        || !target.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err(Fail::Status(400));
    }
    if method != "GET" && method != "POST" {
        return Err(Fail::Status(405));
    }

    let (mut host, mut origin, mut site, mut content_type) = (None, None, None, None);
    let (mut length, mut total) = (None, 0usize);
    #[cfg(feature = "devtools")]
    let mut protocol = None;
    loop {
        let line = read_line(reader)?.ok_or(Fail::Status(400))?;
        total += line.len() + 2;
        if total > MAX_HEADER_BYTES {
            return Err(Fail::Status(431));
        }
        if line.is_empty() {
            break;
        }
        let text = std::str::from_utf8(&line).map_err(|_| Fail::Status(400))?;
        let (name, value) = text.split_once(':').ok_or(Fail::Status(400))?;
        let (name, value) = (name.to_ascii_lowercase(), value.trim());
        if value.len() > 4096 {
            return Err(Fail::Status(400));
        }
        match name.as_str() {
            "host" => {
                if host.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            "origin" => {
                if origin.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            "sec-fetch-site" => {
                if site.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            "content-type" => {
                if content_type.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            #[cfg(feature = "devtools")]
            "mcp-protocol-version" if target == "/mcp" => {
                if protocol.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            "content-length" => {
                if length.replace(value.to_owned()).is_some() {
                    return Err(Fail::Status(400));
                }
            }
            "transfer-encoding" | "expect" => return Err(Fail::Status(400)),
            _ => {}
        }
    }

    let length = match length {
        None => None,
        Some(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => {
            Some(value.parse::<usize>().map_err(|_| Fail::Status(400))?)
        }
        Some(_) => return Err(Fail::Status(400)),
    };
    let body = if method == "POST" {
        let length = match length {
            Some(length) => length,
            None if target == "/api/screenshot" => 0,
            None => return Err(Fail::Status(411)),
        };
        if length > MAX_BODY {
            return Err(Fail::Status(413));
        }
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body).map_err(|_| Fail::Close)?;
        body
    } else {
        if length.unwrap_or(0) != 0 {
            return Err(Fail::Status(400));
        }
        Vec::new()
    };
    // Consume bounded, correctly framed requests before rejecting their headers:
    // leaving a body unread can reset TCP before the client receives its status.
    let expected_host = addr.to_string();
    if host.as_deref() != Some(expected_host.as_str()) {
        return Err(Fail::Status(403));
    }
    if origin.is_some_and(|value| value != format!("http://{addr}")) {
        return Err(Fail::Status(403));
    }
    if site.is_some_and(|value| value.eq_ignore_ascii_case("cross-site")) {
        return Err(Fail::Status(403));
    }

    #[cfg(feature = "devtools")]
    if protocol
        .as_deref()
        .is_some_and(|v| !crate::mcp::SUPPORTED_PROTOCOL_VERSIONS.contains(&v))
    {
        return Err(Fail::Status(400));
    }
    Ok(HttpRequest {
        method: method.to_owned(),
        target: target.to_owned(),
        content_type,
        body,
    })
}

pub fn read_line<R: Read>(reader: &mut BufReader<R>) -> Result<Option<Vec<u8>>, Fail> {
    let mut line = Vec::new();
    let read = reader
        .by_ref()
        .take((MAX_LINE + 1) as u64)
        .read_until(b'\n', &mut line)
        .map_err(|_| Fail::Close)?;
    if read == 0 {
        return Ok(None);
    }
    if line.len() > MAX_LINE || !line.ends_with(b"\n") {
        return Err(Fail::Status(431));
    }
    line.pop();
    if line.ends_with(b"\r") {
        line.pop();
    }
    Ok(Some(line))
}

pub fn asset(body: &'static str, content_type: &'static str) -> Reply {
    (200, content_type, body.as_bytes().to_vec())
}

pub fn error(status: u16) -> Reply {
    error_message(status, status_reason(status))
}

pub fn error_message(status: u16, message: &str) -> Reply {
    (
        status,
        "application/json",
        serde_json::json!({ "error": message })
            .to_string()
            .into_bytes(),
    )
}

pub fn route(hub: &crate::Hub, request: &HttpRequest) -> Reply {
    match (request.method.as_str(), request.target.as_str()) {
        ("GET", "/") => asset(INDEX_HTML, "text/html; charset=utf-8"),
        ("GET", "/style.css") => asset(STYLE_CSS, "text/css; charset=utf-8"),
        ("GET", "/media.js") => {
            #[cfg(feature = "capture")]
            let script = include_str!("../web/media.js");
            #[cfg(not(feature = "capture"))]
            let script = "";
            asset(script, "text/javascript; charset=utf-8")
        }
        ("GET", "/app.js") => asset(APP_JS, "text/javascript; charset=utf-8"),
        ("GET", "/api/health") => {
            let frames = hub.history.read().map(|h| h.frames.len()).unwrap_or(0);
            let paused = hub.history.read().map(|h| h.paused).unwrap_or(false);
            (
                200,
                "application/json",
                serde_json::json!({ "ok": true, "frames": frames, "paused": paused })
                    .to_string()
                    .into_bytes(),
            )
        }
        ("GET", "/api/frame") => {
            let args = serde_json::json!({ "include_nodes": false, "include_batches": false });
            match hub.query_json("frame", args) {
                Ok(text) => (200, "application/json", text.into_bytes()),
                Err(e) => error_message(400, &e.to_string()),
            }
        }
        #[cfg(feature = "devtools")]
        ("POST", "/mcp") => mcp_response(hub, request),
        #[cfg(feature = "devtools")]
        (_, "/mcp") => error(405),
        ("GET", target) => image_response(hub, target),
        ("POST", _) => post_response(hub, request),
        _ => error(405),
    }
}

pub fn is_json(request: &HttpRequest) -> bool {
    request
        .content_type
        .as_deref()
        .and_then(|t| t.split(';').next())
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
}

/// Stateless Streamable HTTP: one JSON-RPC message per POST. No SSE stream,
/// server-initiated requests or session id, so clients can attach independently.
#[cfg(feature = "devtools")]
pub fn mcp_response(hub: &crate::Hub, request: &HttpRequest) -> Reply {
    use crate::{Value, mcp};
    if !is_json(request) {
        return error(415);
    }
    let reply = match serde_json::from_slice::<Value>(&request.body) {
        Ok(message) => mcp::handle_message(hub, message),
        Err(e) => Some(mcp::rpc_error(Value::Null, mcp::PARSE_ERROR, e.to_string())),
    };
    let Some(reply) = reply else {
        return (202, "application/json", Vec::new());
    };
    let status = match reply.pointer("/error/code").and_then(Value::as_i64) {
        Some(mcp::INVALID_REQUEST | mcp::PARSE_ERROR) => 400,
        _ => 200,
    };
    (status, "application/json", reply.to_string().into_bytes())
}

pub fn post_response(hub: &crate::Hub, request: &HttpRequest) -> Reply {
    let Some(tool) = request.target.strip_prefix("/api/") else {
        return error(404);
    };
    if tool.is_empty()
        || tool.len() > 64
        || (tool == "screenshot" && !cfg!(feature = "capture"))
        || !tool
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return error(404);
    }
    let arguments = if tool == "screenshot" && request.body.is_empty() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        if !is_json(request) {
            return error(415);
        }
        let Ok(arguments) = serde_json::from_slice::<serde_json::Value>(&request.body) else {
            return error(400);
        };
        if !arguments.is_object() {
            return error(400);
        }
        arguments
    };
    #[cfg(feature = "capture")]
    match tool {
        "screenshot" => {
            if let Some(map) = arguments.as_object()
                && let Err(e) = crate::mcp::validate_screenshot(map)
            {
                return error_message(400, &e.message);
            }
            return binary(
                "image/png",
                hub.screenshot(arguments.get("capture").and_then(crate::Value::as_u64))
                    .map(|b| b.to_vec()),
            );
        }
        "comic" => {
            return binary(
                "image/png",
                serde_json::from_value(arguments)
                    .map_err(Into::into)
                    .and_then(|spec| hub.comic(spec))
                    .map(|b| b.to_vec()),
            );
        }
        #[cfg(feature = "video")]
        "video" => {
            return binary(
                "video/mp4",
                serde_json::from_value(arguments)
                    .map_err(Into::into)
                    .and_then(|spec| hub.video(spec)),
            );
        }
        _ => {}
    }
    match hub.query_json(tool, arguments) {
        Ok(text) => (200, "application/json", text.into_bytes()),
        Err(message) => error_message(400, &message.to_string()),
    }
}

#[cfg(feature = "capture")]
pub fn binary(mime: &'static str, result: anyhow::Result<Vec<u8>>) -> Reply {
    match result {
        Ok(bytes) => (200, mime, bytes),
        Err(e) => error_message(400, &e.to_string()),
    }
}

pub fn image_response(hub: &crate::Hub, target: &str) -> Reply {
    let Some(raw) = target.strip_prefix("/image/") else {
        return error(404);
    };
    if raw.is_empty() || raw.len() > 20 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return error(400);
    }
    let Ok(id) = raw.parse::<u64>() else {
        return error(400);
    };
    if id == 0 {
        return error(400);
    }
    match hub.screenshot(Some(id)) {
        Ok(png) => (200, "image/png", png.to_vec()),
        Err(message) => error_message(404, &message.to_string()),
    }
}

pub fn write_response(stream: &mut TcpStream, reply: Reply, mcp: bool) -> io::Result<()> {
    let (status, content_type, body) = reply;
    let allow = match (status, mcp) {
        (405, true) => "Allow: POST\r\n",
        (405, false) => "Allow: GET, POST\r\n",
        _ => "",
    };
    let head = format!(
        "HTTP/1.1 {status} {}\r\n{allow}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: {CONTENT_SECURITY_POLICY}\r\nReferrer-Policy: no-referrer\r\nX-Frame-Options: DENY\r\nCross-Origin-Resource-Policy: same-origin\r\n\r\n",
        status_reason(status),
        body.len(),
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

pub fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}
