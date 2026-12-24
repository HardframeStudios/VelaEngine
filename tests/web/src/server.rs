//! A web server for one page and its files, on a free port of this machine.
use crate::Outcome;
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{Receiver, Sender, channel},
    },
    thread,
    time::Duration,
};

/// A verdict is text, a shot is a picture.
pub const MAX_BODY: usize = 64 * 1024 * 1024;
/// Between the pieces of a file under `/slow/`.
pub const SLOW_PIECE: Duration = Duration::from_millis(60);
pub const SLOW_PIECES: usize = 20;

pub struct Site {
    pub index: String,
    pub dir: PathBuf,
    /// Where pictures that the page posts to `/shot/<name>` go.
    pub shots: Option<PathBuf>,
}

pub struct Server {
    pub url: String,
    pub verdict: Receiver<String>,
}

impl Server {
    pub fn start(site: Site) -> Outcome<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}/", listener.local_addr()?);
        let (send, verdict) = channel();
        let site = Arc::new(site);
        let asked = Arc::new(Mutex::new(Vec::with_capacity(32)));
        thread::spawn(move || {
            // One thread per connection: Chrome opens some that it never uses.
            for stream in listener.incoming().flatten() {
                let (send, site, asked) = (send.clone(), Arc::clone(&site), Arc::clone(&asked));
                thread::spawn(move || answer(stream, &site, &asked, &send));
            }
        });
        Ok(Self { url, verdict })
    }
}

/// Answer one request. A page posts its verdict to `/`; `/asked` lists the paths requested
/// so far. The same files misbehave under `/slow/` (come in pieces), `/cut/` (end half way)
/// and `/garbage/` (hold something else).
pub fn answer(
    mut stream: TcpStream,
    site: &Site,
    asked: &Mutex<Vec<String>>,
    verdict: &Sender<String>,
) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request = String::with_capacity(256);
    reader.read_line(&mut request)?;
    let mut length = 0;
    loop {
        let mut header = String::with_capacity(256);
        if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    let path = request.split(' ').nth(1).unwrap_or("/");
    let path = path.split(['?', '#']).next().unwrap_or("/");
    if request.starts_with("POST ") {
        let mut body = vec![0; length.min(MAX_BODY)];
        reader.read_exact(&mut body)?;
        if let (Some(name), Some(shots)) = (path.strip_prefix("/shot/"), &site.shots)
            && is_plain(name)
        {
            fs::create_dir_all(shots)?;
            fs::write(shots.join(name), body)?;
        } else {
            // Fails when the verdict is already in.
            let _ = verdict.send(String::from_utf8_lossy(&body).into_owned());
        }
        return stream.write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n");
    }
    if path == "/asked" {
        let list = asked.lock().map(|asked| asked.join("\n"));
        return send(
            &mut stream,
            "text/plain",
            list.unwrap_or_default().as_bytes(),
        );
    }
    if let Ok(mut asked) = asked.lock() {
        asked.push(path.to_owned());
    }
    if path == "/" {
        return send(
            &mut stream,
            "text/html; charset=utf-8",
            site.index.as_bytes(),
        );
    }
    let mut name = path.trim_start_matches('/');
    let mut trouble = "";
    if let Some((first, rest)) = name.split_once('/')
        && ["slow", "cut", "garbage"].contains(&first)
    {
        (trouble, name) = (first, rest);
    }
    let file = is_plain(name).then(|| fs::read(site.dir.join(name)));
    let Some(Ok(body)) = file else {
        return stream.write_all(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
    };
    let kind = match Path::new(name).extension().and_then(|end| end.to_str()) {
        Some("js") => "text/javascript",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    };
    match trouble {
        "garbage" => send(&mut stream, kind, b"<html>Sign in to this network</html>"),
        "cut" => {
            head(&mut stream, kind, body.len())?;
            stream.write_all(&body[..body.len() / 2])
        }
        "slow" => {
            head(&mut stream, kind, body.len())?;
            for piece in body.chunks(body.len().div_ceil(SLOW_PIECES).max(1)) {
                stream.write_all(piece)?;
                stream.flush()?;
                thread::sleep(SLOW_PIECE);
            }
            Ok(())
        }
        _ => send(&mut stream, kind, &body),
    }
}

/// One file name, with no way out of its directory.
pub fn is_plain(name: &str) -> bool {
    let mut parts = Path::new(name).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(Component::Normal(_)), None)
    )
}

pub fn head(stream: &mut TcpStream, kind: &str, length: usize) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {length}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
    )
}

pub fn send(stream: &mut TcpStream, kind: &str, body: &[u8]) -> io::Result<()> {
    head(stream, kind, body.len())?;
    stream.write_all(body)
}
