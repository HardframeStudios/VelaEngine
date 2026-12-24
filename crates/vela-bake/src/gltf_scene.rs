//! `VELA_scene` / `--scene-sidecar` JSON parser and validator for V4 scene components.
use crate::Bake;
use anyhow::{Result, bail};
use vela::asset::{
    Node,
    components::{
        AREA, CAMERA, Component, POINT, SPOT, SUN, VIEW_COLOR, ViewLook, ViewTransform, WORLD,
    },
};

/// Normalize an enum identifier by stripping `_`, `-`, and ASCII whitespace and lowercasing,
/// so both `snake_case` (`"khronos_pbr_neutral"`, `"medium_high_contrast"`) and `PascalCase`
/// (`"KhronosPbrNeutral"`, `"MediumHighContrast"`) are accepted unambiguously.
pub fn normalize_ident(raw: &str) -> String {
    raw.chars()
        .filter(|c| !matches!(c, '_' | '-' | ' ' | '\t'))
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub fn parse_view_transform(raw: &str) -> Result<ViewTransform> {
    match normalize_ident(raw).as_str() {
        "agx" => Ok(ViewTransform::Agx),
        "filmic" => Ok(ViewTransform::Filmic),
        "khronospbrneutral" | "pbrneutral" | "neutral" => Ok(ViewTransform::KhronosPbrNeutral),
        "raw" => Ok(ViewTransform::Raw),
        "standard" => Ok(ViewTransform::Standard),
        "other" => Ok(ViewTransform::Other),
        _ => bail!(
            "unknown view_transform {:?}; expected one of: agx, filmic, khronos_pbr_neutral (or KhronosPbrNeutral), raw, standard",
            raw
        ),
    }
}

pub fn parse_view_look(raw: &str) -> Result<ViewLook> {
    match normalize_ident(raw).as_str() {
        "" | "none" => Ok(ViewLook::None),
        "punchy" => Ok(ViewLook::Punchy),
        "verylowcontrast" => Ok(ViewLook::VeryLowContrast),
        "lowcontrast" => Ok(ViewLook::LowContrast),
        "mediumlowcontrast" => Ok(ViewLook::MediumLowContrast),
        "basecontrast" | "base" => Ok(ViewLook::BaseContrast),
        "mediumhighcontrast" => Ok(ViewLook::MediumHighContrast),
        "highcontrast" => Ok(ViewLook::HighContrast),
        "veryhighcontrast" => Ok(ViewLook::VeryHighContrast),
        "other" => Ok(ViewLook::Other),
        _ => bail!(
            "unknown color_management.look {:?}; expected one of: none, punchy, very_low_contrast, low_contrast, medium_low_contrast, base_contrast, medium_high_contrast, high_contrast, very_high_contrast (snake_case or PascalCase)",
            raw
        ),
    }
}

pub fn validate_keys(
    obj: &serde_json::Map<String, serde_json::Value>,
    section: &str,
    allowed: &[&str],
) -> Result<()> {
    for key in obj.keys() {
        if !allowed.iter().any(|&a| a == key) {
            if section == "world" && key == "intensity" {
                bail!(
                    "unknown key `world.intensity` in scene sidecar (did you mean `world.strength`?)"
                );
            }
            bail!(
                "unknown key `{section}.{key}` in scene sidecar (allowed: {})",
                allowed.join(", ")
            );
        }
    }
    Ok(())
}

pub fn read_vec3(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: [f32; 3],
) -> Result<[f32; 3]> {
    let Some(val) = obj.get(key) else {
        return Ok(default);
    };
    let Some(a) = val.as_array() else {
        bail!("expected 3-element array for `{key}`");
    };
    if a.len() != 3 {
        bail!("expected 3 elements for `{key}`, got {}", a.len());
    }
    let x = a[0]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[0]`"))? as f32;
    let y = a[1]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[1]`"))? as f32;
    let z = a[2]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[2]`"))? as f32;
    Ok([x, y, z])
}

pub fn read_quat(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Result<[f32; 4]> {
    let Some(val) = obj.get(key) else {
        return Ok([0.0, 0.0, 0.0, 1.0]);
    };
    let Some(a) = val.as_array() else {
        bail!("expected 4-element xyzw quaternion array for `{key}`");
    };
    if a.len() != 4 {
        bail!("expected 4 elements for `{key}`, got {}", a.len());
    }
    let q = vela::glam::Quat::from_xyzw(
        a[0].as_f64()
            .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[0]`"))? as f32,
        a[1].as_f64()
            .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[1]`"))? as f32,
        a[2].as_f64()
            .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[2]`"))? as f32,
        a[3].as_f64()
            .ok_or_else(|| anyhow::anyhow!("non-numeric `{key}[3]`"))? as f32,
    );
    if q.length_squared() <= 1e-12 {
        bail!("zero-length quaternion for `{key}`");
    }
    Ok(q.normalize().to_array())
}

pub fn read_f32(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: f32,
) -> Result<f32> {
    let Some(val) = obj.get(key) else {
        return Ok(default);
    };
    val.as_f64()
        .map(|x| x as f32)
        .ok_or_else(|| anyhow::anyhow!("expected number for `{key}`"))
}

pub fn read_bool(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: bool,
) -> Result<bool> {
    let Some(val) = obj.get(key) else {
        return Ok(default);
    };
    val.as_bool()
        .ok_or_else(|| anyhow::anyhow!("expected boolean for `{key}`"))
}

impl Bake {
    /// Remember the names of a component that its node does not carry.
    pub fn name_component(&mut self, node: u32, names: [Option<&str>; 2]) {
        for name in names.into_iter().flatten() {
            if self.nodes[node as usize - 1].1 != name {
                self.component_names.push((node, name.into()));
            }
        }
    }

    /// Indices of the components of these kinds with this name. The name of the
    /// baked node decides; the other glTF names count only if no node has it.
    pub fn components_named(&self, kinds: &[u32], name: &str) -> Vec<usize> {
        let find = |named: &dyn Fn(u32) -> bool| -> Vec<usize> {
            (self.components.iter().enumerate())
                .filter(|(_, c)| kinds.contains(&c.kind_code()) && named(c.node))
                .map(|(i, _)| i)
                .collect()
        };
        let by_node = find(&|node| {
            self.nodes
                .get((node as usize).wrapping_sub(1))
                .is_some_and(|(_, n)| n == name)
        });
        if !by_node.is_empty() {
            return by_node;
        }
        find(&|node| (self.component_names.iter()).any(|(id, other)| *id == node && other == name))
    }
}

/// Import validated `VELA_scene` sidecar JSON into `bake` (`area_lights`, `world`,
/// `view_color` / `color_management`, `active_camera`, and `light_shadows`).
pub fn import_vela_scene_json(bake: &mut Bake, v: &serde_json::Value) -> Result<()> {
    let Some(root) = v.as_object() else {
        bail!("VELA_scene sidecar must be a JSON object");
    };
    validate_keys(
        root,
        "scene",
        &[
            "area_lights",
            "extra_point_lights",
            "world",
            "view_color",
            "color_management",
            "active_camera",
            "light_shadows",
        ],
    )?;

    if let Some(active_val) = root.get("active_camera") {
        let Some(target_name) = active_val.as_str() else {
            bail!("expected string for `active_camera`");
        };
        let cameras = bake.components_named(&[CAMERA], target_name);
        for &i in &cameras {
            bake.components[i] = bake.components[i].with_active(true);
        }
        if cameras.is_empty() {
            bail!(
                "`active_camera` {:?} did not match any baked CAMERA node",
                target_name
            );
        }
    }

    if let Some(areas_val) = root.get("area_lights") {
        let Some(areas) = areas_val.as_array() else {
            bail!("expected array for `area_lights`");
        };
        for (idx, area_val) in areas.iter().enumerate() {
            let Some(area) = area_val.as_object() else {
                bail!("expected object at `area_lights[{idx}]`");
            };
            validate_keys(
                area,
                "area_lights[]",
                &[
                    "name",
                    "position",
                    "rotation",
                    "color",
                    "intensity",
                    "width",
                    "height",
                    "range",
                    "cast_shadow",
                ],
            )?;
            let name = match area.get("name") {
                Some(s) => s.as_str().ok_or_else(|| {
                    anyhow::anyhow!("expected string for `area_lights[{idx}].name`")
                })?,
                None => "AreaLight",
            };
            let node = Node {
                translation: read_vec3(area, "position", [0.0; 3])?,
                rotation: read_quat(area, "rotation")?,
                ..Node::default()
            };
            let color = read_vec3(area, "color", [1.0; 3])?;
            let intensity = read_f32(area, "intensity", 1.0)?;
            let width = read_f32(area, "width", 1.0)?;
            let height = read_f32(area, "height", 1.0)?;
            let range = read_f32(area, "range", 0.0)?;
            let cast_shadow = read_bool(area, "cast_shadow", false)?;
            let id = u32::try_from(bake.nodes.len() + 1)?;
            let comp = Component {
                node: id,
                kind: vela::asset::components::ComponentKind::from_code(AREA),
                color,
                value: intensity.max(0.0),
                params: [width.max(1e-3), height.max(1e-3)],
                aspect: range.max(0.0),
            }
            .with_cast_shadow(cast_shadow);
            comp.validate(&node)?;
            bake.nodes.push((node, name.into()));
            bake.components.push(comp);
        }
    }

    if let Some(points_val) = root.get("extra_point_lights") {
        let Some(points) = points_val.as_array() else {
            bail!("expected array for `extra_point_lights`");
        };
        for (idx, pt_val) in points.iter().enumerate() {
            let Some(pt) = pt_val.as_object() else {
                bail!("expected object at `extra_point_lights[{idx}]`");
            };
            validate_keys(
                pt,
                "extra_point_lights[]",
                &[
                    "name",
                    "position",
                    "color",
                    "intensity",
                    "power",
                    "range",
                    "cast_shadow",
                ],
            )?;
            let name = match pt.get("name") {
                Some(s) => s.as_str().ok_or_else(|| {
                    anyhow::anyhow!("expected string for `extra_point_lights[{idx}].name`")
                })?,
                None => "PointLight",
            };
            let node = Node {
                translation: read_vec3(pt, "position", [0.0; 3])?,
                ..Node::default()
            };
            let color = read_vec3(pt, "color", [1.0; 3])?;
            // Accept either `intensity` (candela, converted to Watts via * 4*PI matching glTF
            // KHR_lights_punctual) or explicit radiant `power` (Watts).
            let value = if pt.contains_key("power") {
                read_f32(pt, "power", 1.0)?.max(0.0)
            } else {
                read_f32(pt, "intensity", 1.0)?.max(0.0) * (4.0 * core::f32::consts::PI)
            };
            let range = read_f32(pt, "range", 10.0)?;
            let cast_shadow = read_bool(pt, "cast_shadow", false)?;
            let id = u32::try_from(bake.nodes.len() + 1)?;
            let comp = Component {
                node: id,
                kind: vela::asset::components::ComponentKind::from_code(POINT),
                color,
                value,
                params: [0.0, 0.0],
                aspect: range.max(0.0),
            }
            .with_cast_shadow(cast_shadow);
            comp.validate(&node)?;
            bake.nodes.push((node, name.into()));
            bake.components.push(comp);
        }
    }

    if let Some(shadows_val) = root.get("light_shadows") {
        let Some(map) = shadows_val.as_object() else {
            bail!("expected object mapping light names to booleans for `light_shadows`");
        };
        for (light_name, enabled_val) in map {
            let Some(enabled) = enabled_val.as_bool() else {
                bail!("expected boolean for `light_shadows.{light_name}`");
            };
            let lights = bake.components_named(&[SUN, POINT, SPOT, AREA], light_name);
            for &i in &lights {
                bake.components[i] = bake.components[i].with_cast_shadow(enabled);
            }
            if lights.is_empty() {
                bail!("`light_shadows.{light_name}` did not match any baked light node");
            }
        }
    }

    if let Some(world_val) = root.get("world") {
        let Some(world) = world_val.as_object() else {
            bail!("expected object for `world`");
        };
        validate_keys(world, "world", &["color", "strength"])?;
        let color = read_vec3(world, "color", [0.05; 3])?;
        let strength = read_f32(world, "strength", 1.0)?;
        let node = Node::default();
        let id = u32::try_from(bake.nodes.len() + 1)?;
        let comp = Component {
            node: id,
            kind: vela::asset::components::ComponentKind::from_code(WORLD),
            color,
            value: strength.max(0.0),
            params: [0.0, 0.0],
            aspect: 0.0,
        };
        comp.validate(&node)?;
        bake.nodes.push((node, "World".into()));
        bake.components.push(comp);
    }

    if let Some(cm_val) = root
        .get("view_color")
        .or_else(|| root.get("color_management"))
    {
        let Some(cm) = cm_val.as_object() else {
            bail!("expected object for `color_management` / `view_color`");
        };
        validate_keys(
            cm,
            "color_management",
            &["view_transform", "look", "exposure", "gamma"],
        )?;
        let vt = match cm.get("view_transform") {
            Some(s) => parse_view_transform(
                s.as_str()
                    .ok_or_else(|| anyhow::anyhow!("expected string for `view_transform`"))?,
            )?,
            None => ViewTransform::Agx,
        };
        let look = match cm.get("look") {
            Some(s) => parse_view_look(
                s.as_str()
                    .ok_or_else(|| anyhow::anyhow!("expected string for `look`"))?,
            )?,
            None => ViewLook::None,
        };
        let exposure = read_f32(cm, "exposure", 0.0)?;
        let gamma = read_f32(cm, "gamma", 1.0)?;
        let node = Node::default();
        let id = u32::try_from(bake.nodes.len() + 1)?;
        let comp = Component {
            node: id,
            kind: vela::asset::components::ComponentKind::from_code(VIEW_COLOR),
            color: [vt as u32 as f32, look as u32 as f32, 0.0],
            value: exposure,
            params: [gamma.max(0.1), 0.0],
            aspect: 0.0,
        };
        comp.validate(&node)?;
        bake.nodes.push((node, "ColorManagement".into()));
        bake.components.push(comp);
    }
    Ok(())
}
