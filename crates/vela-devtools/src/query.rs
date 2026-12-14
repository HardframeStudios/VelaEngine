use crate::{Frame, Hub, Reply, Value, json};
use anyhow::{Context, bail};
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};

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
        capture: Option<u64>,
    },
    Scene {
        capture: Option<u64>,
        search: Option<String>,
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
impl Hub {
    pub fn query(&self, tool: &str, args: Value) -> Reply {
        self.execute(Query::parse(tool, args)?)
    }
    /// Stream full snapshots straight into JSON, avoiding a second object tree
    /// and promotion of every f32 to an unnecessarily long f64 on the wire.
    pub fn query_json(&self, tool: &str, args: Value) -> anyhow::Result<String> {
        let query = Query::parse(tool, args)?;
        if let Query::Frame {
            capture,
            include_nodes: None | Some(true),
        } = query
        {
            return Ok(serde_json::to_string(&*self.frame(capture)?)?);
        }
        Ok(serde_json::to_string(&self.execute(query)?)?)
    }
    pub fn execute(&self, query: Query) -> Reply {
        match query {
            Query::Timeline { limit } => {
                if limit == Some(0) {
                    bail!("limit must be positive");
                }
                let h = self.history.read().unwrap_or_else(|e| e.into_inner());
                let (capacity, paused) = (h.capacity, h.paused);
                let selection = h.selection.clone();
                let retained = h.frames.len();
                let start = retained.saturating_sub(limit.unwrap_or(retained));
                let samples: Vec<_> = h.frames.range(start..).map(|f| f.sample.clone()).collect();
                drop(h);
                Ok(json!({
                    "capacity":capacity, "retained":retained, "paused":paused, "frames":samples,
                    "mcp":cfg!(feature="devtools"), "selection":selection
                }))
            }
            Query::Frame {
                capture,
                include_nodes,
            } => {
                let f = self.frame(capture)?;
                if include_nodes == Some(false) {
                    return Ok(json!({
                        "sample":f.sample, "camera":f.camera, "eye":f.eye, "clip":f.clip, "size":f.size,
                        "batches":f.batches, "systems":f.systems, "metrics":f.metrics, "resources":f.resources, "warnings":f.warnings
                    }));
                }
                serde_json::to_value(&*f).map_err(Into::into)
            }
            Query::Scene {
                capture,
                search,
                offset,
                limit,
            } => {
                let f = self.frame(capture)?;
                let search = search.unwrap_or_default().to_lowercase();
                let limit = limit.unwrap_or(100);
                if !(1..=500).contains(&limit) {
                    bail!("limit must be in 1..=500");
                }
                let offset = offset.unwrap_or(0);
                let mut nodes = Vec::new();
                let mut total = 0;
                for n in &f.nodes {
                    if !search.is_empty()
                        && !n.name.to_lowercase().contains(&search)
                        && !n.id.contains(&search)
                        && !n
                            .components
                            .iter()
                            .any(|c| c.to_lowercase().contains(&search))
                    {
                        continue;
                    }
                    if total >= offset && nodes.len() < limit {
                        nodes.push(json!({
                            "id":n.id, "name":n.name, "parent":n.parent, "components":n.components,
                            "visible":n.visible, "inherited":n.inherited, "status":n.mesh.as_ref().map(|m|m.status)
                        }));
                    }
                    total += 1;
                }
                Ok(json!({"capture":f.sample.capture,"total":total,"offset":offset,"nodes":nodes}))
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
