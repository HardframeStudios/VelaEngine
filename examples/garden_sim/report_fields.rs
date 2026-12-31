//! A per-render view of the record. Only formatting a leaf consumes it; inspecting a
//! container or taking a conditional branch never hides its other fields.
use std::{cell::Cell, collections::BTreeMap, fmt::Write};
use vela::devtools::Value;

pub enum Field<'a> {
    Object(BTreeMap<&'a str, Self>),
    Array(Vec<Self>),
    Leaf(&'a Value, Cell<bool>),
}

impl<'a> Field<'a> {
    pub fn new(value: &'a Value) -> Self {
        match value {
            Value::Object(map) => Self::Object(
                map.iter()
                    .map(|(k, v)| (k.as_str(), Self::new(v)))
                    .collect(),
            ),
            Value::Array(list) => Self::Array(list.iter().map(Self::new).collect()),
            _ => Self::Leaf(value, Cell::new(false)),
        }
    }

    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn read<T>(&self, parse: impl FnOnce(&Value) -> Option<T>) -> Option<T> {
        let Self::Leaf(value, used) = self else {
            return None;
        };
        let result = parse(value)?;
        used.set(true);
        Some(result)
    }

    pub fn count(&self, key: &str) -> u64 {
        self.get(key)
            .and_then(|v| v.read(Value::as_u64))
            .unwrap_or(0)
    }

    pub fn text(&self, key: &str, default: &str) -> String {
        self.get(key)
            .and_then(|v| v.read(|s| s.as_str().map(escape_text)))
            .unwrap_or_else(|| default.to_owned())
    }

    pub fn strings(&self) -> Option<Vec<String>> {
        let Self::Array(items) = self else {
            return None;
        };
        items
            .iter()
            .map(|item| item.read(|value| value.as_str().map(str::to_owned)))
            .collect()
    }

    pub fn resolution(&self) -> Option<(u64, u64)> {
        let [Self::Leaf(w, width), Self::Leaf(h, height), ..] =
            self.get("resolution")?.as_array()?
        else {
            return None;
        };
        let size = (w.as_u64()?, h.as_u64()?);
        width.set(true);
        height.set(true);
        Some(size)
    }

    pub fn used(&self) -> bool {
        match self {
            Self::Object(fields) => fields.values().any(Self::used),
            Self::Array(items) => items.iter().any(Self::used),
            Self::Leaf(_, used) => used.get(),
        }
    }

    pub fn render_remaining(&self, out: &mut String, path: &str) {
        match self {
            Self::Object(map) if !map.is_empty() => {
                for (key, field) in map {
                    field.render_remaining(out, &field_path(path, key));
                }
            }
            Self::Array(items) if !items.is_empty() => {
                for (i, field) in items.iter().enumerate() {
                    field.render_remaining(out, &format!("{path}[{i}]"));
                }
            }
            Self::Leaf(_, used) if used.get() => (),
            _ => {
                let text = match self {
                    Self::Object(_) => "{}".to_owned(),
                    Self::Array(_) => "[]".to_owned(),
                    Self::Leaf(v, _) => v.to_string(),
                };
                let _ = writeln!(out, "| {} | {} |", code(path), code(&text));
            }
        }
    }
}

/// Simple names keep dotted notation. Quoted JSON subscripts cannot be confused with
/// nested fields or numeric array indices, and escape line breaks in names.
pub fn field_path(parent: &str, key: &str) -> String {
    if !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        if parent.is_empty() {
            key.to_owned()
        } else {
            format!("{parent}.{key}")
        }
    } else {
        format!("{parent}[{}]", Value::String(key.to_owned()))
    }
}

/// GFM splits tables at pipes even inside code spans. A longer delimiter protects
/// embedded backticks, and JSON quoting keeps strings distinct from numbers.
pub fn code(text: &str) -> String {
    let text = text.replace('|', "\\|");
    if !text.contains('`') {
        return format!("`{text}`");
    }
    let longest = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(longest + 1);
    format!("{fence} {text} {fence}")
}

pub fn escape_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\\' | '|' | '`' | '*' | '[' | ']' | '<' | '>' | '&' | '~' => {
                let _ = write!(out, "&#{};", c as u32);
            }
            _ => out.push(c),
        }
    }
    out
}

pub fn opt_f(v: Option<&Field<'_>>, d: usize) -> String {
    // A missing timestamp is represented by the table's `--`, not a second null row.
    match v {
        Some(Field::Leaf(Value::Null, used)) => used.set(true),
        Some(field) => {
            if let Some(x) = field.read(Value::as_f64) {
                return format!("{x:.d$}");
            }
        }
        None => (),
    }
    "--".into()
}
