//! What a run printed about its times. Everything is in milliseconds.

/// Times of the GPU by the names they are printed with. They measure different spans, so one
/// is only ever compared with itself.
pub const GPU: [&str; 2] = ["gpu", "lighting_chain"];
/// Times of whole frames, as the examples without GPU timers print them. Not one of them is
/// the same as another either.
pub const FRAMES: [&str; 3] = ["ms/f", "wall_ms", "frame_ms"];

#[derive(Clone, Copy, Default)]
pub struct Times {
    /// Not every example prints it.
    pub cpu: Option<f64>,
    /// The median over the frames of the run. Older revisions print the last frame only.
    pub cpu_median: Option<f64>,
    /// By the names in [`GPU`].
    pub gpu: [Option<f64>; GPU.len()],
    /// By the names in [`FRAMES`].
    pub frame: [Option<f64>; FRAMES.len()],
    /// The one that `--metric` asks for.
    pub named: Option<f64>,
}

impl Times {
    #[must_use]
    pub fn of(said: &str, metric: Option<&str>) -> Self {
        let last = |name| {
            said.lines()
                .rev()
                .find_map(|line| milliseconds(line, name, false))
        };
        Self {
            cpu: last("cpu "),
            cpu_median: named(said, "cpu_median"),
            gpu: [last("gpu "), last("lighting_chain=")],
            frame: FRAMES.map(|name| match name {
                "ms/f" => said.lines().rev().find_map(per_frame),
                _ => named(said, name),
            }),
            named: metric.and_then(|name| named(said, name)),
        }
    }
}

/// Only finite, strictly positive numbers are valid durations.
#[must_use]
pub fn positive(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
}

/// `name 1.23ms`, `name=1.23ms`, or a field of the last JSON record: `"name":1.23`, or the
/// `mean` of `"name":{…}`. A field that ends in `_us` or `_ns` is converted.
///
/// Once the last JSON record has been checked, earlier lines are not searched: a missing or
/// invalid field in the final record reports no time instead of silently reusing an older one.
#[must_use]
pub fn named(said: &str, name: &str) -> Option<f64> {
    let unit = match name.rsplit('_').next() {
        Some("us") => 1e-3,
        Some("ns") => 1e-6,
        _ => 1.0,
    };
    for line in said.lines().rev() {
        let trimmed = line.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            return field(trimmed, name).and_then(|value| positive(value * unit));
        }
        if let Some(value) = milliseconds(line, name, true) {
            return Some(value);
        }
    }
    None
}

/// The number in `name 1.23ms`. A `whole` name does not match the end of a longer one.
#[must_use]
pub fn milliseconds(line: &str, name: &str, whole: bool) -> Option<f64> {
    line.match_indices(name).find_map(|(at, _)| {
        let inside = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if whole && line[..at].ends_with(inside) {
            return None;
        }
        let rest = &line[at + name.len()..];
        let rest = if whole {
            rest.strip_prefix([' ', '='])?
        } else {
            rest
        };
        let rest = rest.trim_start();
        let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.')?;
        rest[end..]
            .trim_start()
            .starts_with("ms")
            .then(|| rest[..end].parse().ok().and_then(positive))?
    })
}

/// The number in `1.23 ms/f` or `1.23 ms/frame`.
#[must_use]
pub fn per_frame(line: &str) -> Option<f64> {
    let before = line[..line.find("ms/f")?].trim_end();
    let label = before.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    before[label.len()..].parse().ok().and_then(positive)
}

#[must_use]
pub fn field(record: &str, name: &str) -> Option<f64> {
    let key = format!("\"{name}\"");
    let rest = record.rmatch_indices(&key).find_map(|(at, _)| {
        let value = record[at + key.len()..].trim_start().strip_prefix(':')?;
        Some(value.trim_start())
    })?;
    if let Some(inner) = rest.strip_prefix('{') {
        return field(&inner[..inner.find('}')?], "mean");
    }
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && !"+-.eE".contains(c))
        .unwrap_or(rest.len());
    rest[..end].parse().ok().and_then(positive)
}
