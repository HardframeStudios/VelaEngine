//! Animation channels that the gltf crate cannot hold.
//!
//! It demands a node of every channel, which the format does not, and panics on a target it does
//! not know. Such channels go before it sees them.
use crate::{Warning, WarningKind};
use anyhow::{Result, ensure};
use gltf::json::{
    Root, Value,
    animation::Interpolation,
    deserialize::{from_slice, from_value},
    validation::Checked,
};

/// Properties that a channel can move.
pub const PATHS: [&str; 4] = ["translation", "rotation", "scale", "weights"];

/// Parse a document without the channels that move nothing this crate knows, each animation with
/// one warning for them. The animations keep their places, even without a channel left.
pub fn parse(json: &[u8], warnings: &mut Vec<Warning>) -> Result<Root> {
    let mut root: Root = match from_slice(json) {
        Ok(root) => root,
        // Every other file is parsed once.
        Err(error) => {
            let mut value: Value = from_slice(json)?;
            ensure!(drop_unknown(&mut value, warnings), error);
            from_value(value)?
        }
    };
    for (i, animation) in root.animations.iter_mut().enumerate() {
        let mut left_out = Vec::new();
        let samplers = &mut animation.samplers;
        animation.channels.retain(|c| {
            // A sampler that is not there is left for the check of the gltf crate.
            let sampler = samplers.get(c.sampler.value());
            let known = matches!(c.target.path, Checked::Valid(_))
                && sampler.is_none_or(|s| matches!(s.interpolation, Checked::Valid(_)));
            if !known {
                let node = c.target.node.value();
                left_out.push(match c.target.path {
                    Checked::Valid(path) => format!("{path:?} of node {node}"),
                    Checked::Invalid => format!("an unknown one of node {node}"),
                });
            }
            known
        });
        // Nothing uses these any more, and the crate would refuse the file for them.
        for sampler in samplers {
            if matches!(sampler.interpolation, Checked::Invalid) {
                sampler.interpolation = Checked::Valid(Interpolation::Linear);
            }
        }
        warn(i, &left_out, warnings);
    }
    Ok(root)
}

/// Remove the channels without a node or with an unknown path. Whether there were any.
pub fn drop_unknown(root: &mut Value, warnings: &mut Vec<Warning>) -> bool {
    let animations = root.get_mut("animations").and_then(Value::as_array_mut);
    let mut any = false;
    for (i, animation) in animations.into_iter().flatten().enumerate() {
        let Some(channels) = animation.get_mut("channels").and_then(Value::as_array_mut) else {
            continue;
        };
        let mut left_out = Vec::new();
        channels.retain(|channel| {
            let Some(target) = channel.get("target").and_then(Value::as_object) else {
                return true;
            };
            let known = |path: &Value| path.as_str().is_none_or(|path| PATHS.contains(&path));
            let kept = target.contains_key("node") && target.get("path").is_none_or(known);
            if !kept {
                let text = |value: Option<&Value>| value.and_then(Value::as_str).map(String::from);
                let pointer = channel.pointer("/target/extensions/KHR_animation_pointer/pointer");
                let name = text(pointer).or_else(|| text(target.get("path")));
                left_out.push(name.unwrap_or_else(|| "one without a property".into()));
            }
            kept
        });
        any |= !left_out.is_empty();
        warn(i, &left_out, warnings);
    }
    any
}

/// Channels that a warning names before it only counts them.
pub const NAMED: usize = 8;

pub fn warn(animation: usize, channels: &[String], warnings: &mut Vec<Warning>) {
    if !channels.is_empty() {
        let named = channels[..channels.len().min(NAMED)].join(", ");
        let more = match channels.len().saturating_sub(NAMED) {
            0 => String::new(),
            n => format!(" and {n} more"),
        };
        warnings.push(Warning::new(
            WarningKind::Animation,
            format!("animation {animation}"),
            format!(
                "channels without a node, or with a property or interpolation that is not \
                 supported, are left out: {named}{more}"
            ),
        ));
    }
}
