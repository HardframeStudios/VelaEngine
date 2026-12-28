//! What a source holds and its bake does not.
//!
//! The importers never drop data silently: they either fail or add a [`Warning`]
//! to [`Bake::warnings`](crate::Bake::warnings).
use anyhow::{Result, bail};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarningKind {
    /// A glTF extension without support here.
    Extension,
    /// Scenes other than the baked one.
    Scene,
    /// Animations in a file baked to a static scene, or a channel that `.vanim` cannot play.
    Animation,
    /// Points or lines.
    Topology,
    /// Vertex colours, which are stored but not drawn.
    VertexColor,
    /// Materials or texture maps.
    Material,
    /// A level of detail without a mesh it can stand in for.
    Lod,
    Camera,
    Light,
    /// A node with a rotation that had to be scaled.
    Node,
}
impl WarningKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Extension => "extension",
            Self::Scene => "scene",
            Self::Animation => "animation",
            Self::Topology => "topology",
            Self::VertexColor => "vertex_color",
            Self::Material => "material",
            Self::Lod => "lod",
            Self::Camera => "camera",
            Self::Light => "light",
            Self::Node => "node",
        }
    }
}

/// What the source holds and the bake lacks. Import code that skips something pushes one,
/// never prints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    pub kind: WarningKind,
    /// Where in the source, for example `mesh 3 primitive 0`.
    pub place: String,
    pub detail: String,
}
impl Warning {
    pub fn new(kind: WarningKind, place: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            kind,
            place: place.into(),
            detail: detail.into(),
        }
    }
}
impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.place, self.detail)
    }
}

/// Fail with every warning at once, for sources that must arrive complete.
pub fn deny(warnings: &[Warning]) -> Result<()> {
    if warnings.is_empty() {
        return Ok(());
    }
    let list: Vec<_> = warnings.iter().map(Warning::to_string).collect();
    bail!("strict bake lost data:\n{}", list.join("\n"))
}
