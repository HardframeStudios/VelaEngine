//! Offline tool input. No JSON or file access is needed by the animation player.
use super::{Dense, InputKind, Job, Options, static_asset};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::path::Path;
use vela_animation::{Local, archive::v5 as v};
pub mod array;
pub mod geometry;
pub mod output;
pub use array::{Field, Reader};
pub use output::{Layout, Output, Summary};

pub struct Motion {
    pub name: String,
    pub input_kind: Option<InputKind>,
    pub rate: [u32; 2],
    pub locals: Vec<Local>,
    pub weights: Vec<f32>,
    pub cuts: Vec<u32>,
    pub seamless: bool,
}
impl Motion {
    pub fn dense(&self) -> Dense<'_> {
        Dense {
            name: &self.name,
            rate: self.rate,
            locals: &self.locals,
            weights: &self.weights,
            cuts: &self.cuts,
            seamless: self.seamless,
        }
    }
    pub fn read(reader: &mut Reader, f: &Field<'_>, asset: &v::Asset) -> Result<Self> {
        f.fields(&[
            "name",
            "rate",
            "trs",
            "weights",
            "matrices",
            "cuts",
            "loop",
            "input_kind",
        ])?;
        let name = f.get("name")?.text()?.to_owned();
        let rate = f.get("rate")?.fixed(Field::number)?;
        let input_kind = match f.opt("input_kind") {
            Some(kind) => Some(match kind.text()? {
                "keys" => InputKind::Keys,
                "samples" => InputKind::Samples,
                "sparse" => InputKind::Sparse,
                _ => anyhow::bail!("{}: expected keys, samples or sparse", kind.path),
            }),
            None => None,
        };
        let trs = f.get("trs")?;
        let n = trs.count(41_472_001)?;
        ensure!(
            n >= 2,
            "{}.shape[0]: expected at least two frames",
            trs.path
        );
        let skeleton = &asset.rig.skeleton;
        let locals =
            geometry::locals(reader, &trs, f.opt("matrices"), &[n, skeleton.joints.len()])?;
        let w = skeleton.weights.len();
        let weights = if w > 0 || f.opt("weights").is_some() {
            reader.array(&f.get("weights")?, &[n, w])?
        } else {
            Vec::default()
        };
        let cuts = if let Some(c) = f.opt("cuts") {
            let mut last = 0;
            let mut cuts = Vec::with_capacity(c.value.as_array().map_or(0, Vec::len));
            for item in c.list(n)? {
                let frame = item.number::<u32>()?;
                ensure!(
                    frame > last && (frame as usize) < n,
                    "{}: invalid cut frame",
                    item.path
                );
                cuts.push(frame);
                last = frame;
            }
            cuts
        } else {
            Vec::default()
        };
        let seamless = f
            .opt("loop")
            .map(|v| v.boolean())
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            name,
            input_kind,
            rate,
            locals,
            weights,
            cuts,
            seamless,
        })
    }
}

pub struct Scene {
    pub surface: v::Prepared,
    pub clips: Vec<Motion>,
    pub options: Options,
}
impl Scene {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        use std::io::Read;
        let path = path.as_ref();
        let mut file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
        let len = usize::try_from(file.metadata()?.len())?;
        ensure!(
            len <= v::Limits::default().strings,
            "job: manifest too large"
        );
        let mut buf = vec![0; len];
        file.read_exact(&mut buf)?;
        Self::parse(
            &buf,
            path.parent()
                .context("job: missing parent directory")?
                .join("."),
        )
    }
    /// Parse a UTF-8 manifest with child buffers relative to base.
    pub fn parse(json: &[u8], base: impl AsRef<Path>) -> Result<Self> {
        let limits = v::Limits::default();
        ensure!(json.len() <= limits.strings, "job: manifest too large");
        let doc: Value = serde_json::from_slice(json).context("job JSON")?;
        let root = Field {
            value: &doc,
            path: "job".into(),
        };
        root.fields(&[
            "version",
            "key_rate",
            "rig",
            "meshes",
            "skins",
            "rig_asset",
            "clips",
            "arms",
            "protected",
            "arm_m",
            "max_surface_mm",
            "rms_surface_mm",
            "protected_mm",
            "protected_rms_mm",
            "validation_hz",
            "intervals",
        ])?;
        ensure!(
            root.get("version")?.number::<u32>()? == 1,
            "job.version: expected 1"
        );
        let mut reader = Reader {
            root: base.as_ref().canonicalize()?,
            remaining: limits.memory,
        };
        let surface = geometry::prepare(&mut reader, &root)?;
        let asset = static_asset(&surface).context("job.rig_asset or inline surface")?;
        let options = options(&root, asset.rig.skeleton.joints.len())?;
        let list = root.get("clips")?.list(4096)?;
        let mut clips = Vec::with_capacity(list.len());
        for f in list {
            let clip = Motion::read(&mut reader, &f, &asset)?;
            Job::new(&asset, clip.dense(), &options)
                .map_err(|e| anyhow::anyhow!("{}: {e:#}", f.path))?;
            clips.push(clip);
        }
        Ok(Self {
            surface,
            clips,
            options,
        })
    }
}

pub fn options(root: &Field<'_>, n: usize) -> Result<Options> {
    let mut o = Options::default();
    if let Some(rate) = root.opt("key_rate") {
        o.key_rate = match rate.value.as_str() {
            Some("auto") => super::KeyRate::Auto,
            Some("source") => super::KeyRate::Source,
            _ => super::KeyRate::Hz(rate.number()?),
        };
    }
    let tolerance = |name| -> Result<Option<f32>> {
        root.opt(name)
            .map(|a| {
                let value = a.float()?;
                ensure!(value >= 0., "{}: negative tolerance", a.path);
                Ok(value)
            })
            .transpose()
    };
    if let Some(max) = tolerance("max_surface_mm")? {
        o.max_surface_mm = max;
    }
    o.rms_surface_mm = tolerance("rms_surface_mm")?;
    o.protected_mm = tolerance("protected_mm")?;
    o.protected_rms_mm = tolerance("protected_rms_mm")?;
    if let Some(field) = root.opt("validation_hz") {
        o.validation_hz = field.number()?;
    }
    if let Some(field) = root.opt("intervals") {
        o.intervals = Some(field.number()?);
    }
    if let Some(field) = root.opt("arm_m") {
        o.arm_m = field.float()?;
        ensure!(o.arm_m > 0., "job.arm_m: expected positive length");
    }
    let joint = |a: &Field<'_>| -> Result<u16> {
        let j = a.number::<u16>()?;
        ensure!((j as usize) < n, "{}: joint outside rig", a.path);
        Ok(j)
    };
    if let Some(field) = root.opt("protected") {
        o.protected = field.list(n)?.iter().map(joint).collect::<Result<_>>()?;
    }
    if let Some(field) = root.opt("arms") {
        let arms = field.list(n)?;
        let mut used = vec![false; n];
        o.arms = Vec::with_capacity(arms.len());
        for item in arms {
            let pair = item.list(2)?;
            let [j, length] = pair.as_slice() else {
                anyhow::bail!("{}: expected [joint, metres]", item.path);
            };
            let slot = joint(j)?;
            let length = length.float()?;
            ensure!(
                !used[slot as usize] && length > 0.,
                "{}: duplicate joint or invalid arm",
                item.path
            );
            used[slot as usize] = true;
            o.arms.push((slot, length));
        }
    }
    Ok(o)
}
