use super::*;
use vela::glam::{Mat4, Quat, Vec3};
use vela_animation::{
    Influence, Joint, MorphTargets, Skeleton, Skin, SurfacePoint,
    archive::{Primitive, PrimitiveMaterial},
};

/// Optional matrix witnesses catch shear before discarding the affine representation.
/// Rest rows use [joint], dense rows [frame,joint]. Never normalize input motion.
pub fn locals(
    reader: &mut Reader,
    f: &Field<'_>,
    matrix: Option<Field<'_>>,
    dims: &[usize],
) -> Result<Vec<Local>> {
    let mut shape = Vec::with_capacity(dims.len() + 1);
    shape.extend_from_slice(dims);
    shape.push(10);
    let trs = reader.rows::<f32, 10>(f, &shape)?;
    shape.pop();
    shape.push(16);
    let matrices = matrix
        .as_ref()
        .map(|m| reader.rows::<f32, 16>(m, &shape))
        .transpose()?;
    let mut out = Vec::with_capacity(trs.len());
    for (i, [x, y, z, qx, qy, qz, qw, sx, sy, sz]) in trs.into_iter().enumerate() {
        let at = || match dims {
            [_, n] => format!("[{}][{}]", i / n, i % n),
            _ => format!("[{i}]"),
        };
        let l = Local {
            translation: Vec3::new(x, y, z),
            rotation: Quat::from_xyzw(qx, qy, qz, qw),
            scale: Vec3::new(sx, sy, sz),
        };
        ensure!(
            l.rotation.is_normalized(),
            "{}{}.rotation: non-unit xyzw",
            f.path,
            at()
        );
        if let (Some(ms), Some(field)) = (&matrices, &matrix) {
            let m = ms[i];
            for (k, (a, b)) in m.into_iter().zip(l.matrix().to_cols_array()).enumerate() {
                ensure!(
                    b.is_finite() && (a - b).abs() <= 2e-5 * a.abs().max(1.),
                    "{}{}[{k}]: shear or mismatch with {}",
                    field.path,
                    at(),
                    f.path
                );
            }
        }
        out.push(l);
    }
    Ok(out)
}

pub fn names(field: &Field<'_>, max: usize) -> Result<Vec<String>> {
    let mut seen = std::collections::HashSet::with_capacity(
        field.value.as_array().map_or(0, |v| v.len().min(max)),
    );
    field
        .list(max)?
        .iter()
        .map(|item| {
            let name = item.text()?;
            ensure!(
                !name.is_empty() && seen.insert(name),
                "{}: empty or duplicate name",
                item.path
            );
            Ok(name.to_owned())
        })
        .collect()
}
pub fn rig(reader: &mut Reader, f: &Field<'_>) -> Result<(Skeleton, Vec<String>)> {
    f.fields(&[
        "names",
        "parents",
        "rest",
        "rest_matrices",
        "morph_names",
        "rest_weights",
    ])?;
    let labels = names(&f.get("names")?, 65535)?;
    let n = labels.len();
    ensure!(n > 0, "{}.names: empty rig", f.path);
    let parents = reader.array::<i32>(&f.get("parents")?, &[n])?;
    let rest = locals(reader, &f.get("rest")?, f.opt("rest_matrices"), &[n])?;
    let mut joints = Vec::with_capacity(n);
    for (i, ((name, p), rest)) in labels.into_iter().zip(parents).zip(rest).enumerate() {
        ensure!(
            p >= -1 && p < i as i32,
            "{}.parents[{i}] ({name}): expected -1 or earlier joint, got {p}",
            f.path
        );
        joints.push(Joint {
            name,
            parent: u32::try_from(p).ok(),
            rest,
        });
    }
    let mut skeleton = Skeleton::new(joints)?;
    let morph = f
        .opt("morph_names")
        .map(|v| names(&v, 65536))
        .transpose()?
        .unwrap_or_default();
    if !morph.is_empty() || f.opt("rest_weights").is_some() {
        skeleton.weights = reader.array(&f.get("rest_weights")?, &[morph.len()])?;
    }
    Ok((skeleton, morph))
}
pub fn skin(reader: &mut Reader, f: &Field<'_>, n: usize) -> Result<Skin> {
    f.fields(&["joints", "inverse_bind"])?;
    let field = f.get("joints")?;
    let k = field.count(65535)?;
    let joints = reader.array::<u32>(&field, &[k])?;
    let rows = reader.rows::<f32, 16>(&f.get("inverse_bind")?, &[k, 16])?;
    let mut inverse_bind = Vec::with_capacity(k);
    for (i, (&j, row)) in joints.iter().zip(rows).enumerate() {
        ensure!((j as usize) < n, "{}.joints[{i}]: outside rig", f.path);
        let m = Mat4::from_cols_array(&row);
        ensure!(
            Skin::invertible(m) && m.inverse().is_finite(),
            "{}.inverse_bind[{i}]: singular matrix",
            f.path
        );
        inverse_bind.push(m);
    }
    Ok(Skin {
        joints,
        inverse_bind,
    })
}
pub fn points(
    reader: &mut Reader,
    p: &Field<'_>,
    n: &Field<'_>,
    shape: &[usize],
) -> Result<Vec<SurfacePoint>> {
    let pos = reader.rows::<f32, 3>(p, shape)?;
    let norm = reader.rows::<f32, 3>(n, shape)?;
    Ok(pos
        .into_iter()
        .zip(norm)
        .map(|(p, n)| SurfacePoint {
            position: p.into(),
            normal: n.into(),
        })
        .collect())
}
pub fn material(f: &Field<'_>) -> Result<PrimitiveMaterial> {
    f.fields(&[
        "name",
        "base_color",
        "roughness",
        "metalness",
        "emissive",
        "double_sided",
    ])?;
    let factor = |key| -> Result<f32> {
        let x = f.get(key)?.float()?;
        ensure!((0. ..=1.).contains(&x), "{}.{key}: expected 0..1", f.path);
        Ok(x)
    };
    Ok(PrimitiveMaterial {
        name: f.get("name")?.text()?.to_owned(),
        base_color: f.get("base_color")?.fixed(Field::float)?,
        roughness: factor("roughness")?,
        metalness: factor("metalness")?,
        emissive: f.get("emissive")?.fixed(Field::float)?,
        double_sided: f.get("double_sided")?.boolean()?,
    })
}
pub fn mesh(
    reader: &mut Reader,
    f: &Field<'_>,
    rig: &Skeleton,
    skins: &[Skin],
) -> Result<Primitive> {
    f.fields(&[
        "node",
        "skin",
        "weight_offset",
        "position",
        "normal",
        "indices",
        "joints",
        "weights",
        "uv",
        "morph_position",
        "morph_normal",
        "material",
    ])?;
    let node = f.get("node")?.number::<u32>()?;
    ensure!(
        (node as usize) < rig.joints.len(),
        "{}.node: outside rig",
        f.path
    );
    let skin = f
        .opt("skin")
        .filter(|a| !a.value.is_null())
        .map(|a| a.number::<u32>())
        .transpose()?;
    let p = f.get("position")?;
    let n = p.count(4_000_000)?;
    let vertices = points(reader, &p, &f.get("normal")?, &[n, 3])?;
    let idx = f.get("indices")?;
    let count = idx.count(24_000_000)?;
    ensure!(
        count.is_multiple_of(3),
        "{}.shape[0]: expected triangles",
        idx.path
    );
    let indices = reader.array::<u32>(&idx, &[count])?;
    for (i, &j) in indices.iter().enumerate() {
        ensure!((j as usize) < n, "{}[{i}]: invalid vertex", idx.path);
    }
    let influences = if let Some(id) = skin {
        let k = skins
            .get(id as usize)
            .with_context(|| format!("{}.skin: outside skins", f.path))?
            .joints
            .len();
        let slots = reader.rows(&f.get("joints")?, &[n, 4])?;
        let weights = reader.rows(&f.get("weights")?, &[n, 4])?;
        let mut out = Vec::with_capacity(n);
        for (i, (joints, weights)) in slots.into_iter().zip(weights).enumerate() {
            let inf = Influence { joints, weights };
            inf.normalized(k)
                .with_context(|| format!("{}.joints/weights[{i}]", f.path))?;
            out.push(inf);
        }
        out
    } else {
        ensure!(
            f.opt("joints").is_none() && f.opt("weights").is_none(),
            "{}.skin: required for joints/weights",
            f.path
        );
        Vec::default()
    };
    let weight_offset = f
        .opt("weight_offset")
        .map(|a| a.number::<u32>())
        .transpose()?
        .unwrap_or_default();
    let deltas = if f.opt("morph_position").is_some() || f.opt("morph_normal").is_some() {
        let m = f.get("morph_position")?;
        let slots = m.count(8_000_000 / n)?;
        ensure!(
            (weight_offset as usize)
                .checked_add(slots)
                .is_some_and(|end| end <= rig.weights.len()),
            "{}.weight_offset: morph slots outside rig",
            f.path
        );
        points(reader, &m, &f.get("morph_normal")?, &[slots, n, 3])?
    } else {
        Vec::default()
    };
    let uvs = f
        .opt("uv")
        .map(|a| reader.rows(&a, &[n, 2]))
        .transpose()?
        .unwrap_or_default();
    let material = f
        .opt("material")
        .filter(|a| !a.value.is_null())
        .as_ref()
        .map(material)
        .transpose()?;
    Ok(Primitive {
        node,
        skin,
        weight_offset,
        vertices,
        indices,
        uvs,
        material,
        influences,
        morphs: MorphTargets {
            vertices: n,
            deltas,
        },
        envelope: None,
    })
}

pub fn prepare(reader: &mut Reader, root: &Field<'_>) -> Result<v::Prepared> {
    let limits = v::Limits::default();
    if let Some(file) = root.opt("rig_asset") {
        ensure!(
            ["rig", "skins", "meshes"]
                .iter()
                .all(|k| root.opt(k).is_none()),
            "job.rig_asset: conflicts with inline rig/skins/meshes"
        );
        let handle = reader.open(&file)?;
        let len = usize::try_from(handle.metadata()?.len())?;
        let bytes = reader.bytes(handle, 0, len)?;
        let ix = v::Index::read(&bytes, limits)?;
        ensure!(
            ix.embedded && ix.clips.is_empty(),
            "job.rig_asset: expected static V5"
        );
        let sections = ix
            .entries
            .iter()
            .map(|e| {
                Ok(v::Section {
                    key: e.key,
                    bytes: e.input(e.bytes(&bytes)?)?.bytes.to_vec(),
                })
            })
            .collect::<Result<_>>()?;
        return Ok(v::Prepared {
            rig: ix.header.rig,
            surface: ix.header.surface,
            sections,
        });
    }
    let (s, morph) = rig(reader, &root.get("rig")?)?;
    let mut skins = Vec::default();
    if let Some(array) = root.opt("skins") {
        skins = array
            .list(4096)?
            .iter()
            .map(|f| skin(reader, f, s.joints.len()))
            .collect::<Result<_>>()?;
    }
    let meshes = root
        .get("meshes")?
        .list(16384)?
        .iter()
        .map(|f| mesh(reader, f, &s, &skins))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!meshes.is_empty(), "job.meshes: missing surface");
    Ok(v::Prepared::bundle(&s, &morph, &skins, &meshes, limits)?)
}
