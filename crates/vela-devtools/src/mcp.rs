//! Shared MCP JSON-RPC dispatch for stdio and Streamable HTTP (`web::listen`).
//!
//! On stdio, messages are newline-delimited JSON-RPC 2.0 values, one per line. The server
//! writes one response line per request, flushes, and never logs to stdout.
//! Media tools use typed arguments separately from `Query::parse`.

use std::io::{self, BufRead, Read, Write};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Map, Value, json};

/// Newest MCP protocol revision understood by this server.
pub const LATEST_PROTOCOL_VERSION: &str = "2025-11-25";
/// Protocol revisions accepted during initialize negotiation.
pub const SUPPORTED_PROTOCOL_VERSIONS: [&str; 4] =
    ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Maximum accepted size of one request line.
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
/// JSON-RPC parse error code.
pub const PARSE_ERROR: i64 = -32700;
/// JSON-RPC invalid request code.
pub const INVALID_REQUEST: i64 = -32600;
/// JSON-RPC method not found code.
pub const METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC invalid params code.
pub const INVALID_PARAMS: i64 = -32602;
/// Exact names of the tools exposed by this server.
#[rustfmt::skip]
pub const TOOL_NAMES: &[&str] = &[
    "timeline", "frame", "scene", "inspect", "pick", "diff", "control", "edit", "command", "screenshot",
    #[cfg(feature = "capture")] "comic",
    #[cfg(feature = "video")] "video",
];

pub const INSTRUCTIONS: &str = "Inspect the running Vela scene: timeline, frame, scene, inspect, pick, \
     diff, control, edit and screenshot. See tools/list for optional comic and video capture.";

/// Serve MCP over a pair of streams until `input` reaches end-of-file.
pub fn serve(hub: crate::Hub, mut input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut line = Vec::new();
    loop {
        let response = match read_line(&mut input, &mut line)? {
            LineStatus::Eof => return Ok(()),
            LineStatus::TooLong => {
                Some(rpc_error(Value::Null, INVALID_REQUEST, "Message too large"))
            }
            LineStatus::Line => {
                let message = line.as_slice().trim_ascii();
                if message.is_empty() {
                    continue;
                }
                match serde_json::from_slice::<Value>(message) {
                    Ok(value) => handle_message(&hub, value),
                    Err(error) => Some(rpc_error(Value::Null, PARSE_ERROR, error.to_string())),
                }
            }
        };
        if let Some(response) = response {
            write_message(&mut output, &response)?;
        }
    }
}

/// Result of reading one framed line.
pub enum LineStatus {
    /// No more input is available.
    Eof,
    /// The line exceeded [`MAX_MESSAGE_BYTES`] and was discarded.
    TooLong,
    /// A complete line is available.
    Line,
}

/// Read one newline-delimited message, discarding oversized lines completely.
pub fn read_line(input: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<LineStatus> {
    line.clear();
    let read = {
        let mut limited = input.by_ref().take((MAX_MESSAGE_BYTES + 1) as u64);
        limited.read_until(b'\n', line)?
    };
    if read == 0 {
        return Ok(LineStatus::Eof);
    }
    if read <= MAX_MESSAGE_BYTES {
        return Ok(LineStatus::Line);
    }
    if line.last() != Some(&b'\n') {
        loop {
            let chunk = input.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            let found = chunk.iter().position(|byte| *byte == b'\n');
            let length = found.map_or(chunk.len(), |position| position + 1);
            input.consume(length);
            if found.is_some() {
                break;
            }
        }
    }
    line.clear();
    Ok(LineStatus::TooLong)
}

/// Write one compact JSON message followed by a newline, then flush.
pub fn write_message(output: &mut impl Write, message: &Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(message).map_err(io::Error::other)?;
    output.write_all(&bytes)?;
    output.write_all(b"\n")?;
    output.flush()
}

/// Build a successful JSON-RPC response.
pub fn rpc_success(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// Build a JSON-RPC error response.
pub fn rpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

/// A protocol-level error; tool execution failures are results instead.
pub struct RpcError {
    /// JSON-RPC error code.
    pub code: i64,
    /// Human-readable error message.
    pub message: String,
}

impl RpcError {
    /// Method-not-found error.
    pub fn method_not_found(method: &str) -> Self {
        Self {
            code: METHOD_NOT_FOUND,
            message: format!("Method not found: {method}"),
        }
    }

    /// Invalid-params error.
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self {
            code: INVALID_PARAMS,
            message: message.into(),
        }
    }
}

/// Validate one decoded JSON-RPC message and return the response, if any.
pub fn handle_message(hub: &crate::Hub, message: Value) -> Option<Value> {
    let Some(object) = message.as_object() else {
        return Some(rpc_error(
            Value::Null,
            INVALID_REQUEST,
            "expected an object",
        ));
    };
    let id = match object.get("id") {
        None => Value::Null,
        Some(id @ (Value::String(_) | Value::Number(_) | Value::Null)) => id.clone(),
        Some(_) => return Some(rpc_error(Value::Null, INVALID_REQUEST, "bad id")),
    };
    if object.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(rpc_error(id, INVALID_REQUEST, "expected jsonrpc 2.0"));
    }
    let Some(method) = object.get("method").and_then(Value::as_str) else {
        // Client responses have no corresponding server request in this stateless transport.
        if !object.contains_key("method")
            && object.contains_key("id")
            && (object.contains_key("result") ^ object.contains_key("error"))
        {
            return None;
        }
        return Some(rpc_error(id, INVALID_REQUEST, "method must be a string"));
    };
    if !object.contains_key("id") {
        return None; // Notification, never dispatch a tool without a request ID.
    }
    let outcome = match method {
        "initialize" => initialize(object.get("params")),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools_for(hub)})),
        "tools/call" => call_tool(hub, object.get("params")),
        other => Err(RpcError::method_not_found(other)),
    };
    Some(match outcome {
        Ok(result) => rpc_success(id, result),
        Err(error) => rpc_error(id, error.code, error.message),
    })
}

/// Negotiate the protocol version and describe server capabilities.
pub fn initialize(params: Option<&Value>) -> Result<Value, RpcError> {
    let params = params
        .and_then(Value::as_object)
        .ok_or_else(|| RpcError::invalid_params("initialize requires params"))?;
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .ok_or_else(|| RpcError::invalid_params("initialize requires protocolVersion"))?;
    let version = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
        requested
    } else {
        LATEST_PROTOCOL_VERSION
    };
    Ok(json!({
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": false}},
        "serverInfo": {"name": "vela-devtools", "version": env!("CARGO_PKG_VERSION")},
        "instructions": INSTRUCTIONS,
    }))
}

/// Dispatch one `tools/call`; query arguments pass through to `Query::parse`.
pub fn call_tool(hub: &crate::Hub, params: Option<&Value>) -> Result<Value, RpcError> {
    let params = match params {
        Some(Value::Object(params)) => params,
        None => return Err(RpcError::invalid_params("tools/call requires params")),
        Some(_) => return Err(RpcError::invalid_params("params must be an object")),
    };
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| RpcError::invalid_params("tools/call requires a name"))?;
    if !TOOL_NAMES.contains(&name) && !hub.has_custom_command(name) {
        return Err(RpcError::invalid_params(format!("Unknown tool: {name}")));
    }
    let arguments = match params.get("arguments") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(arguments)) => arguments.clone(),
        Some(_) => return Err(RpcError::invalid_params("arguments must be an object")),
    };
    #[cfg(feature = "video")]
    if name == "video" {
        let spec = serde_json::from_value(Value::Object(arguments))
            .map_err(|e| RpcError::invalid_params(e.to_string()))?;
        return Ok(match hub.video(spec) {
            Ok(mp4) => json!({"content":[{"type":"resource","resource":{
                "uri":"vela://capture/clip.mp4", "mimeType":"video/mp4", "blob":BASE64.encode(mp4)
            }}]}),
            Err(e) => tool_failure(e.to_string()),
        });
    }
    #[cfg(feature = "capture")]
    if name == "comic" {
        let spec = serde_json::from_value(Value::Object(arguments))
            .map_err(|e| RpcError::invalid_params(e.to_string()))?;
        return Ok(image_result(hub.comic(spec)));
    }
    if name == "screenshot" {
        validate_screenshot(&arguments)?;
        let capture = arguments.get("capture").and_then(Value::as_u64);
        return Ok(image_result(hub.screenshot(capture)));
    }
    match hub.query_json(name, Value::Object(arguments)) {
        Ok(text) => Ok(tool_success(text)),
        Err(message) => Ok(tool_failure(message.to_string())),
    }
}

pub fn image_result(result: anyhow::Result<std::sync::Arc<[u8]>>) -> Value {
    match result {
        Ok(png) => {
            json!({"content":[{"type":"image", "data":BASE64.encode(png), "mimeType":"image/png"}]})
        }
        Err(e) => tool_failure(e.to_string()),
    }
}

/// Check the screenshot arguments, which never reach `Query::parse`.
pub fn validate_screenshot(args: &Map<String, Value>) -> Result<(), RpcError> {
    if let Some(key) = args.keys().find(|key| key.as_str() != "capture") {
        return Err(RpcError::invalid_params(format!("Unknown argument: {key}")));
    }
    match args.get("capture") {
        None => Ok(()),
        Some(value) if value.as_u64().is_some_and(|capture| capture >= 1) => Ok(()),
        Some(_) => Err(RpcError::invalid_params("capture must be an integer >= 1")),
    }
}

/// Wrap a successful tool value as MCP text content.
pub fn tool_success(text: String) -> Value {
    json!({"content": [{"type": "text", "text": text}]})
}

/// Wrap a tool execution failure as an MCP error result.
pub fn tool_failure(message: String) -> Value {
    json!({"content": [{"type": "text", "text": message}], "isError": true})
}

/// Build one MCP tool description with an object input schema.
pub fn tool(
    name: &str,
    description: &str,
    properties: Vec<(&str, Value)>,
    required: &[&str],
) -> Value {
    let map: Map<String, Value> = properties
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
    let mut input = json!({"type": "object", "properties": map, "additionalProperties": false});
    if !required.is_empty() {
        input["required"] = json!(required);
    }
    json!({"name": name, "description": description, "inputSchema": input,
        "annotations":{"readOnlyHint": !matches!(name,"control"|"edit"|"command"), "openWorldHint":false}
    })
}

/// Schema for an optional capture number.
pub fn capture_schema() -> Value {
    json!({"type": "integer", "minimum": 1, "description": "Capture number; omit for latest."})
}

/// Schema for a fixed-length numeric vector.
pub fn vector_schema(length: usize, description: &str) -> Value {
    json!({"type": "array", "items": {"type": "number"}, "minItems": length, "maxItems": length, "description": description})
}

/// Schema for a fixed-length numeric vector with non-negative components.
pub fn nonnegative_vector_schema(length: usize, description: &str) -> Value {
    let mut schema = vector_schema(length, description);
    schema["items"] = json!({"type": "number", "minimum": 0});
    schema
}

/// The MCP `tools/list` payload.
#[rustfmt::skip]
pub fn tools() -> Value {
    let tools = vec![
        tool("timeline", "Frame samples oldest first: timing, counts, culling, triangles, draws and any native selection.", vec![("limit", json!({"type":"integer","minimum":1,"description":"Return only the most recent N samples."}))], &[]),
        tool("frame", "Snapshot: sample, camera, systems, metrics, resources, warnings and optionally nodes/batches. Set include_nodes=false and include_batches=false for lightweight profiling.", vec![
            ("capture", capture_schema()),
            ("include_nodes", json!({"type":"boolean","default":true})),
            ("include_batches", json!({"type":"boolean","default":true})),
        ], &[]),
        tool("scene", "Compact page of scene objects, optionally filtered by name, id, component or parent subtree. Returns stable ids for inspect and edit.", vec![
            ("capture", capture_schema()),
            ("search", json!({"type": "string", "description": "Filter on name, id or component."})),
            ("parent", json!({"type": "string", "description": "Filter to children of this stable parent id."})),
            ("recursive", json!({"type": "boolean", "default": false, "description": "When parent is set, include all descendants recursively."})),
            ("offset", json!({"type": "integer", "minimum": 0, "default": 0, "description": "Matching objects to skip."})),
            ("limit", json!({"type": "integer", "minimum": 1, "maximum": 500, "default": 100, "description": "Maximum objects to return."})),
        ], &[]),
        tool("inspect", "One object by stable id: local and world transforms, visibility, material, mesh, camera and components.", vec![
            ("capture", capture_schema()),
            ("id", json!({"type": "string", "minLength": 1, "description": "Stable scene:slot:generation id."})),
        ], &["id"]),
        tool("pick", "Nearest triangle at NDC (y up), or null. Includes world vertices, normal, area and barycentrics for the actual LOD.", vec![
            ("capture", capture_schema()),
            ("x", json!({"type": "number", "minimum": -1, "maximum": 1, "description": "Normalized device x in [-1, 1]."})),
            ("y", json!({"type": "number", "minimum": -1, "maximum": 1, "description": "Normalized device y in [-1, 1], y up."})),
        ], &["x", "y"]),
        tool("diff", "Compare an earlier capture with the latest or a specified capture: added, removed and changed ids plus frame metrics.", vec![
            ("from", json!({"type": "integer", "minimum": 1, "description": "Earlier capture number."})),
            ("capture", capture_schema()),
        ], &["from"]),
        tool("control", "Pause or resume the simulation, or advance one host timestep and stay paused.", vec![
            ("action", json!({"type": "string", "enum": ["pause", "resume", "step"], "description": "Control operation."})),
        ], &["action"]),
        tool("edit", "Change live object properties; pauses the simulation and publishes a capture. Stale or foreign ids are rejected.", vec![
            ("id", json!({"type": "string", "minLength": 1, "description": "Stable scene:slot:generation id."})),
            ("visible", json!({"type": "boolean", "description": "Visibility."})),
            ("position", vector_schema(3, "Local position [x, y, z].")),
            ("scale", vector_schema(3, "Local scale [x, y, z] with non-zero components.")),
            ("rotation", vector_schema(4, "Local quaternion [x, y, z, w], normalized by the server.")),
            ("color", nonnegative_vector_schema(3, "Linear color [r, g, b].")),
            ("emissive", nonnegative_vector_schema(3, "Linear emissive [r, g, b].")),
            ("roughness", json!({"type": "number", "minimum": 0, "maximum": 1, "description": "Roughness."})),
            ("metalness", json!({"type": "number", "minimum": 0, "maximum": 1, "description": "Metalness value."})),
            ("layers", json!({"type": "integer", "minimum": 0, "maximum": u32::MAX, "description": "u32 mesh layer mask."})),
        ], &["id"]),
        tool("command", "Invoke an application-defined custom command on the live host thread.", vec![
            ("name", json!({"type": "string", "minLength": 1, "description": "Registered command name."})),
            ("args", json!({"type": "object", "description": "Command-specific JSON arguments."})),
        ], &["name"]),
        tool("screenshot", "Live frame (or latest attached pixels) as PNG. Explicit capture IDs require retained pixels. Returns MCP image content with image/png base64 data.", vec![("capture", capture_schema())], &[]),
    ];
    #[cfg(feature = "capture")]
    let tools = {
        let mut tools = tools;
        let skip = json!({"type":"integer","minimum":0,"maximum":120,"default":0,"description":"Frames to omit between samples. 2 takes frames 0, 3, 6…"});
        tools.push(tool("comic", "Tile upcoming rendered frames into one PNG, left to right. Optional capture starts at a retained pixel snapshot instead. Limit 32 megapixels.", vec![
            ("frames",json!({"type":"integer","minimum":1,"maximum":32})),
            ("columns",json!({"type":"integer","minimum":1,"maximum":32})),
            ("skip",skip.clone()), ("capture",json!({"type":"integer","minimum":1})),
        ], &["frames","columns"]));
        #[cfg(feature = "video")]
        tools.push(tool("video", "Record upcoming rendered frames as an embedded silent MP4. fps sets playback speed, not sampling. Requires ffmpeg with libx264. Limit 30 seconds of capture and 32 MiB.", vec![
            ("frames",json!({"type":"integer","minimum":1,"maximum":600})),
            ("fps",json!({"type":"integer","minimum":1,"maximum":120})),
            ("skip",skip),
        ], &["frames","fps"]));
        tools
    };
    Value::Array(tools)
}

/// Like [`tools`], appending any custom commands registered on `hub`.
pub fn tools_for(hub: &crate::Hub) -> Value {
    let mut list = match tools() {
        Value::Array(v) => v,
        _ => Vec::new(),
    };
    let custom = hub
        .custom_commands
        .read()
        .unwrap_or_else(|e| e.into_inner());
    for spec in custom.iter() {
        list.push(json!({
            "name": spec.name,
            "description": spec.description,
            "inputSchema": spec.input_schema,
            "annotations": {"readOnlyHint": spec.read_only, "openWorldHint": false},
        }));
    }
    Value::Array(list)
}
