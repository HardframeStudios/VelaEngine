use crate::{Frame, Hub, Reply, Sample, Value, json};
use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

#[derive(Serialize)]
pub struct SceneNode<'a> {
    pub components: &'a [&'static str],
    pub id: &'a str,
    pub inherited: bool,
    pub name: &'a str,
    pub parent: Option<&'a str>,
    pub status: Option<&'static str>,
    pub visible: bool,
}
#[derive(Serialize)]
pub struct ScenePage<'a> {
    pub capture: u64,
    pub nodes: Vec<SceneNode<'a>>,
    pub offset: usize,
    pub total: usize,
}
#[derive(Serialize)]
pub struct Timeline {
    pub capacity: usize,
    pub frames: Vec<TimelineSample>,
    pub mcp: bool,
    pub media: bool,
    pub paused: bool,
    pub retained: usize,
    pub selection: Option<Value>,
    pub video: bool,
}

/// Preserve the sorted keys and f32 promotion of the former JSON Value path.
pub struct TimelineSample(pub Sample);
impl Serialize for TimelineSample {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let s = &self.0;
        let mut state = serializer.serialize_struct("Sample", 25)?;
        state.serialize_field("alpha", &f64::from(s.alpha))?;
        state.serialize_field("capture", &s.capture)?;
        state.serialize_field("capture_ms", &s.capture_ms)?;
        state.serialize_field("clamped_ms", &s.clamped_ms)?;
        state.serialize_field("considered", &s.considered)?;
        state.serialize_field("culled", &s.culled)?;
        state.serialize_field("draws", &s.draws)?;
        state.serialize_field("dt_ms", &s.dt_ms)?;
        state.serialize_field("elapsed_ms", &s.elapsed_ms)?;
        state.serialize_field("extract_ms", &s.extract_ms)?;
        state.serialize_field("fixed_steps", &s.fixed_steps)?;
        state.serialize_field("frame", &s.frame)?;
        state.serialize_field("geometry_bytes", &s.geometry_bytes)?;
        state.serialize_field("objects", &s.objects)?;
        state.serialize_field("render_ms", &s.render_ms)?;
        state.serialize_field("simplified", &s.simplified)?;
        state.serialize_field("skipped_ticks", &s.skipped_ticks)?;
        state.serialize_field("step_ms", &s.step_ms)?;
        state.serialize_field("stream_bytes", &s.stream_bytes)?;
        state.serialize_field("tick", &s.tick)?;
        state.serialize_field("transforms", &s.transforms)?;
        state.serialize_field("triangles", &s.triangles)?;
        state.serialize_field("visible", &s.visible)?;
        state.serialize_field("wall_ms", &s.wall_ms)?;
        state.serialize_field("warnings", &s.warnings)?;
        state.end()
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    pub id: String,
    pub visible: Option<bool>,
    pub position: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub scale: Option<[f32; 3]>,
    pub color: Option<[f32; 3]>,
    #[serde(alias = "emission")]
    pub emissive: Option<[f32; 3]>,
    pub roughness: Option<f32>,
    #[serde(alias = "metallic")]
    pub metalness: Option<f32>,
    pub layers: Option<u32>,
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Pause,
    Resume,
    Step,
}
pub enum Command {
    Control(Action),
    Edit(Edit),
    Custom { name: String, args: Value },
}

#[derive(Deserialize)]
#[serde(
    tag = "tool",
    content = "args",
    rename_all = "lowercase",
    deny_unknown_fields
)]
pub enum Query {
    Timeline {
        limit: Option<usize>,
    },
    Frame {
        include_nodes: Option<bool>,
        include_batches: Option<bool>,
        capture: Option<u64>,
    },
    Scene {
        capture: Option<u64>,
        search: Option<String>,
        parent: Option<String>,
        recursive: Option<bool>,
        offset: Option<usize>,
        limit: Option<usize>,
    },
    Inspect {
        capture: Option<u64>,
        id: String,
    },
    Pick {
        capture: Option<u64>,
        x: f32,
        y: f32,
    },
    Diff {
        from: u64,
        capture: Option<u64>,
    },
    Control {
        action: Action,
    },
    Edit(Edit),
    Command {
        name: String,
        #[serde(default)]
        args: Value,
    },
}
impl Query {
    pub fn parse(tool: &str, args: Value) -> anyhow::Result<Self> {
        if !args.is_object()
            || args
                .as_object()
                .is_some_and(|a| a.values().any(Value::is_null))
        {
            bail!("expected an arguments object without null values");
        }
        Ok(serde_json::from_value(json!({"tool":tool,"args":args}))?)
    }
}
/// `search` is the lowercased query, normalized once per page.
pub fn search_matches(value: &str, search: &str) -> bool {
    if !search.is_ascii() || !value.is_ascii() {
        return value.to_lowercase().contains(search);
    }
    let needle = search.as_bytes();
    if needle.is_empty() {
        return true;
    }
    let lower = needle[0].to_ascii_lowercase();
    let upper = needle[0].to_ascii_uppercase();
    value.as_bytes().windows(needle.len()).any(|window| {
        (window[0] == lower || window[0] == upper) && window.eq_ignore_ascii_case(needle)
    })
}

pub struct SceneQuery {
    pub search: Option<String>,
    pub parent: Option<String>,
    pub recursive: bool,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
}

pub fn scene_page(frame: &Frame, q: SceneQuery) -> anyhow::Result<ScenePage<'_>> {
    let search = q.search.unwrap_or_default().to_lowercase();
    let limit = q.limit.unwrap_or(100);
    if !(1..=500).contains(&limit) {
        bail!("limit must be in 1..=500");
    }
    let offset = q.offset.unwrap_or(0);
    let descendants: Option<std::collections::HashSet<&str>> = if let Some(ref pid) = q.parent
        && q.recursive
    {
        let parent_of: HashMap<&str, Option<&str>> = frame
            .nodes
            .iter()
            .map(|n| (n.id.as_str(), n.parent.as_deref()))
            .collect();
        let mut set = std::collections::HashSet::new();
        for n in &frame.nodes {
            let mut cur = n.parent.as_deref();
            let mut depth = 0usize;
            while let Some(p) = cur
                && depth <= frame.nodes.len()
            {
                if p == pid.as_str() {
                    set.insert(n.id.as_str());
                    break;
                }
                cur = parent_of.get(p).copied().flatten();
                depth += 1;
            }
        }
        Some(set)
    } else {
        None
    };
    let mut nodes = Vec::with_capacity(limit.min(frame.nodes.len()));
    let mut total = 0;
    for n in &frame.nodes {
        if let Some(ref pid) = q.parent {
            if let Some(ref set) = descendants {
                if !set.contains(n.id.as_str()) {
                    continue;
                }
            } else if n.parent.as_deref() != Some(pid.as_str()) {
                continue;
            }
        }
        if !search.is_empty()
            && !search_matches(&n.name, &search)
            && !n.id.contains(&search)
            && !n.components.iter().any(|c| search_matches(c, &search))
        {
            continue;
        }
        if total >= offset && nodes.len() < limit {
            nodes.push(SceneNode {
                components: &n.components,
                id: &n.id,
                inherited: n.inherited,
                name: &n.name,
                parent: n.parent.as_deref(),
                status: n.mesh.as_ref().map(|m| m.status),
                visible: n.visible,
            });
        }
        total += 1;
    }
    Ok(ScenePage {
        capture: frame.sample.capture,
        nodes,
        total,
        offset,
    })
}

/// Snapshot samples under the read lock, then serialize without blocking publication.
pub fn timeline_data(hub: &Hub, limit: Option<usize>) -> anyhow::Result<Timeline> {
    if limit == Some(0) {
        bail!("limit must be positive");
    }
    let history = hub.history.read().unwrap_or_else(|e| e.into_inner());
    let (capacity, paused) = (history.capacity, history.paused);
    let selection = history.selection.clone();
    let retained = history.frames.len();
    let start = retained.saturating_sub(limit.unwrap_or(retained));
    let samples: Vec<_> = history
        .frames
        .range(start..)
        .map(|f| TimelineSample(f.sample.clone()))
        .collect();
    drop(history);
    Ok(Timeline {
        capacity,
        retained,
        paused,
        selection,
        frames: samples,
        mcp: cfg!(feature = "devtools"),
        media: cfg!(feature = "capture"),
        video: cfg!(feature = "video"),
    })
}

impl Hub {
    pub fn query(&self, tool: &str, args: Value) -> Reply {
        self.execute(Query::parse(tool, args)?)
    }
    /// Stream full snapshots straight into JSON, avoiding a second object tree
    /// and promotion of every f32 to an unnecessarily long f64 on the wire.
    pub fn query_json(&self, tool: &str, args: Value) -> anyhow::Result<String> {
        if self.has_custom_command(tool) {
            return Ok(serde_json::to_string(&self.send(Command::Custom {
                name: tool.to_owned(),
                args,
            })?)?);
        }
        match Query::parse(tool, args)? {
            Query::Frame {
                capture,
                include_nodes: None | Some(true),
                include_batches: None | Some(true),
            } => Ok(serde_json::to_string(&*self.frame(capture)?)?),
            Query::Scene {
                capture,
                search,
                parent,
                recursive,
                offset,
                limit,
            } => {
                let f = self.frame(capture)?;
                Ok(serde_json::to_string(&scene_page(
                    &f,
                    SceneQuery {
                        search,
                        parent,
                        recursive: recursive.unwrap_or(false),
                        offset,
                        limit,
                    },
                )?)?)
            }
            Query::Timeline { limit } => Ok(serde_json::to_string(&timeline_data(self, limit)?)?),
            query => Ok(serde_json::to_string(&self.execute(query)?)?),
        }
    }
    pub fn execute(&self, query: Query) -> Reply {
        match query {
            Query::Timeline { limit } => Ok(serde_json::to_value(timeline_data(self, limit)?)?),
            Query::Frame {
                capture,
                include_nodes,
                include_batches,
            } => {
                let f = self.frame(capture)?;
                let want_nodes = include_nodes.unwrap_or(true);
                let want_batches = include_batches.unwrap_or(true);
                if !want_nodes || !want_batches {
                    let mut map = serde_json::Map::new();
                    map.insert("sample".into(), serde_json::to_value(&f.sample)?);
                    map.insert("camera".into(), serde_json::to_value(&f.camera)?);
                    map.insert("eye".into(), serde_json::to_value(&f.eye)?);
                    map.insert("clip".into(), serde_json::to_value(&f.clip)?);
                    map.insert("size".into(), serde_json::to_value(&f.size)?);
                    if want_nodes {
                        map.insert("nodes".into(), serde_json::to_value(&f.nodes)?);
                    }
                    if want_batches {
                        map.insert("batches".into(), serde_json::to_value(&f.batches)?);
                    }
                    map.insert("systems".into(), serde_json::to_value(&f.systems)?);
                    map.insert("metrics".into(), serde_json::to_value(&f.metrics)?);
                    map.insert("resources".into(), serde_json::to_value(&f.resources)?);
                    map.insert("warnings".into(), serde_json::to_value(&f.warnings)?);
                    return Ok(Value::Object(map));
                }
                serde_json::to_value(&*f).map_err(Into::into)
            }
            Query::Scene {
                capture,
                search,
                parent,
                recursive,
                offset,
                limit,
            } => {
                let f = self.frame(capture)?;
                Ok(serde_json::to_value(scene_page(
                    &f,
                    SceneQuery {
                        search,
                        parent,
                        recursive: recursive.unwrap_or(false),
                        offset,
                        limit,
                    },
                )?)?)
            }
            Query::Inspect { capture, id } => {
                let f = self.frame(capture)?;
                let n = f
                    .nodes
                    .iter()
                    .find(|n| n.id == id)
                    .context("object not in capture")?;
                serde_json::to_value(n).map_err(Into::into)
            }
            Query::Pick { capture, x, y } => {
                if !(-1.0..=1.0).contains(&x) || !(-1.0..=1.0).contains(&y) {
                    bail!("pick coordinates must be within [-1,1]");
                }
                let f = self.frame(capture)?;
                Ok(f.pick.as_ref().context("no picking data")?(x, y))
            }
            Query::Diff { from, capture } => {
                Ok(diff(&*self.frame(Some(from))?, &*self.frame(capture)?))
            }
            Query::Control { action } => self.send(Command::Control(action)),
            Query::Edit(edit) => self.send(Command::Edit(edit)),
            Query::Command { name, args } => self.send(Command::Custom { name, args }),
        }
    }
}

pub fn diff(before: &Frame, after: &Frame) -> Value {
    let mut old: HashMap<_, _> = before.nodes.iter().map(|n| (&n.id, n)).collect();
    let mut added = Vec::new();
    let mut changed = Vec::new();
    for node in &after.nodes {
        match old.remove(&node.id) {
            Some(previous) if !Arc::ptr_eq(previous, node) && previous != node => {
                changed.push(&node.id)
            }
            None => added.push(&node.id),
            _ => (),
        }
    }
    let mut removed: Vec<_> = old.into_keys().collect();
    removed.sort_unstable();
    json!({"before":before.sample,"after":after.sample,"added":added,"removed":removed,"changed":changed})
}
