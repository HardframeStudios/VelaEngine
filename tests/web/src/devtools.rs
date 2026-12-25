//! Chrome's DevTools protocol over a pair of pipes: real fingers, real keys, a real loss of
//! the GPU process. The page under test sends the calls itself, through the server.
use crate::Outcome;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Write},
    process::{ChildStdin, ChildStdout},
    sync::{
        Arc, Mutex, PoisonError,
        mpsc::{Sender, channel},
    },
    thread,
    time::Duration,
};

/// Longer than Chrome needs to open or close a tab on a loaded machine.
pub const ANSWER: Duration = Duration::from_secs(20);

pub type Waiting = Arc<Mutex<HashMap<u64, Sender<Value>>>>;

pub struct DevTools {
    pub pipe: Mutex<(ChildStdin, u64)>,
    pub waiting: Waiting,
    pub session: String,
}

impl DevTools {
    /// Attach to the page that Chrome opened.
    pub fn attach(input: ChildStdin, output: ChildStdout, url: &str) -> Outcome<Self> {
        let waiting = Waiting::default();
        let answers = Arc::clone(&waiting);
        thread::spawn(move || {
            // Every message ends with a zero byte.
            for message in BufReader::new(output).split(0).map_while(Result::ok) {
                let Ok(message) = serde_json::from_slice::<Value>(&message) else {
                    continue;
                };
                let mut waiting = answers.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(asked) = message["id"].as_u64().and_then(|id| waiting.remove(&id)) {
                    // Fails when nobody waits any more.
                    let _ = asked.send(message);
                }
            }
        });
        let mut tools = Self {
            pipe: Mutex::new((input, 0)),
            waiting,
            session: String::new(),
        };
        for _ in 0..100 {
            let targets = tools.call("Target.getTargets", json!({}), false)?;
            let mut pages = targets["targetInfos"].as_array().into_iter().flatten();
            let page = pages.find(|page| {
                page["type"] == "page" && page["url"].as_str().is_some_and(|at| at.starts_with(url))
            });
            if let Some(page) = page {
                let wish = json!({ "targetId": page["targetId"], "flatten": true });
                let attached = tools.call("Target.attachToTarget", wish, false)?;
                tools.session = attached["sessionId"].as_str().unwrap_or_default().into();
                return Ok(tools);
            }
            thread::sleep(Duration::from_millis(100));
        }
        Err("Chrome did not open the page".into())
    }

    /// Call the page's part of the protocol, or the browser's.
    pub fn call(&self, method: &str, params: Value, page: bool) -> Outcome<Value> {
        let (send, answer) = channel();
        {
            let mut pipe = self.pipe.lock().unwrap_or_else(PoisonError::into_inner);
            pipe.1 += 1;
            let id = pipe.1;
            let mut message = json!({ "id": id, "method": method, "params": params });
            if page {
                message["sessionId"] = self.session.as_str().into();
            }
            let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
            waiting.insert(id, send);
            drop(waiting);
            let mut bytes = serde_json::to_vec(&message)?;
            bytes.push(0);
            pipe.0.write_all(&bytes)?;
            pipe.0.flush()?;
        }
        let mut answer = answer
            .recv_timeout(ANSWER)
            .map_err(|_| format!("Chrome did not answer {method}"))?;
        match answer.get("error") {
            Some(error) => Err(format!("{method}: {error}").into()),
            None => Ok(answer["result"].take()),
        }
    }
}
