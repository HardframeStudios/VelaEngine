use super::*;
use crate::{
    Influence, Joint, Local, MorphTargets, Skeleton, Skin, SurfacePoint,
    archive::{Primitive, PrimitiveMaterial},
};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Rig {
    pub skeleton: Arc<Skeleton>,
    pub weight_names: Arc<[String]>,
    pub id: Id,
    pub surface: Id,
}
impl Rig {
    pub fn compatible(&self, header: &Header) -> Result<()> {
        HEAD.at(24).ensure(self.id == header.rig, "rig mismatch")?;
        HEAD.at(56).ensure(
            header.surface == [0; 32] || self.surface == header.surface,
            "surface mismatch",
        )
    }
    pub fn read(mut r: Input<'_>, header: &Header, b: &mut Budget) -> Result<Self> {
        let start = r.start;
        let n = r.count(65535, 48, "joints")?;
        start.ensure(n > 0, "empty skeleton")?;
        let mut joints = b.vector(n, start)?;
        let mut depths: Vec<u16> = b.vector(n, start)?;
        for i in 0..n {
            let name = r.name(b)?;
            let at = r.at();
            let parent = r.word()?.checked_sub(1);
            let d = match parent {
                Some(p) => *depths.get(p as usize).ok_or(at.error("parent order"))? + 1,
                None => 1,
            };
            at.ensure(d <= 1024 && i == depths.len(), "hierarchy depth")?;
            depths.push(d);
            let translation = r.floats::<3>()?.into();
            let at = r.at();
            let rotation = Quat::from_array(r.floats()?);
            at.ensure(
                rotation.is_normalized() && canonical(rotation),
                "rest rotation",
            )?;
            let scale = r.floats::<3>()?.into();
            joints.push(Joint {
                parent,
                name,
                rest: Local {
                    translation,
                    rotation,
                    scale,
                },
            });
        }
        let count = r.count(65536, 8, "weight slots")?;
        let mut weight_names = b.vector(count, r.at())?;
        let mut weights = b.vector(count, r.at())?;
        for _ in 0..count {
            weight_names.push(r.name(b)?);
            weights.push(r.float()?);
        }
        let mut names = b.vector(n.max(count), start)?;
        names.extend(joints.iter().map(|j| j.name.as_str()));
        unique_names(&mut names, start)?;
        names.clear();
        names.extend(weight_names.iter().map(String::as_str));
        unique_names(&mut names, start)?;
        drop(names);
        let id = rig_digest(&r.bytes[..r.pos]);
        r.finish()?;
        HEAD.at(24).ensure(id == header.rig, "rig digest")?;
        Ok(Self {
            skeleton: Arc::new(Skeleton { joints, weights }),
            weight_names: weight_names.into(),
            id,
            surface: header.surface,
        })
    }
}
pub fn canonical(q: Quat) -> bool {
    [q.w, q.x, q.y, q.z]
        .into_iter()
        .find(|x| *x != 0.)
        .is_some_and(|x| x > 0.)
}
pub fn unique_names(names: &mut [&str], at: Location) -> Result<()> {
    names.sort_unstable();
    at.ensure(
        names.first() != Some(&"") && names.windows(2).all(|w| w[0] != w[1]),
        "empty or duplicate name",
    )
}
pub fn write_rig(s: &Skeleton, names: &[String], limits: Limits) -> Result<(Section, Id)> {
    let mut w = Output::new(Key::new(RIG, 0, 0), limits.section_limit(RIG));
    w.at()
        .ensure(names.len() == s.weights.len(), "weight names")?;
    w.count(s.joints.len())?;
    for j in &s.joints {
        w.name(&j.name)?;
        let parent = match j.parent {
            Some(p) => p.checked_add(1).ok_or(w.at().error("parent"))?,
            None => 0,
        };
        w.word(parent)?;
        let q = j.rest.rotation;
        w.at().ensure(q.is_normalized(), "rest rotation")?;
        let q = q.normalize();
        let q = if canonical(q) { q } else { -q };
        for x in j
            .rest
            .translation
            .to_array()
            .into_iter()
            .chain(q.to_array())
            .chain(j.rest.scale.to_array())
        {
            w.float(if x == 0. { 0. } else { x })?;
        }
    }
    w.count(names.len())?;
    for (name, &weight) in names.iter().zip(&s.weights) {
        w.name(name)?;
        w.float(if weight == 0. { 0. } else { weight })?;
    }
    let id = rig_digest(&w.data);
    Ok((w.finish()?, id))
}
pub fn begin_surface(rig: Id) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(b"VANIM5-SURFACE").update(&rig);
    h
}
pub fn add_surface(h: &mut blake3::Hasher, key: Key, bytes: &[u8]) {
    h.update(&key.tag)
        .update(&key.id.to_le_bytes())
        .update(&(bytes.len() as u64).to_le_bytes())
        .update(bytes);
}
pub fn write_skins(skins: &[Skin], limits: Limits) -> Result<Section> {
    let mut w = Output::new(Key::new(SKIN, 0, 0), limits.section_limit(SKIN));
    w.count(skins.len())?;
    for s in skins {
        w.at()
            .ensure(s.joints.len() == s.inverse_bind.len(), "inverse bind count")?;
        w.count(s.joints.len())?;
        for (&j, m) in s.joints.iter().zip(&s.inverse_bind) {
            w.word(j)?;
            w.floats(&m.to_cols_array())?;
        }
    }
    w.finish()
}
pub fn read_skins(mut r: Input<'_>, rig: &Rig, b: &mut Budget) -> Result<Vec<Skin>> {
    let count = r.count(4096, 72, "skins")?;
    let mut skins = b.vector(count, r.at())?;
    for _ in 0..count {
        let at = r.at();
        let n = r.count(65535, 68, "palette length")?;
        at.ensure(n != 0, "empty palette")?;
        let mut joints = b.vector(n, at)?;
        let mut inverse_bind = b.vector(n, at)?;
        for _ in 0..n {
            let at = r.at();
            let j = r.word()?;
            at.ensure((j as usize) < rig.skeleton.joints.len(), "palette joint")?;
            let m = Mat4::from_cols_array(&r.floats()?);
            at.plus(4).ensure(
                Skin::invertible(m) && m.inverse().is_finite(),
                "inverse bind",
            )?;
            joints.push(j);
            inverse_bind.push(m);
        }
        skins.push(Skin {
            joints,
            inverse_bind,
        });
    }
    r.finish()?;
    Ok(skins)
}
pub fn points(r: &mut Input<'_>, b: &mut Budget, max: usize) -> Result<Vec<SurfacePoint>> {
    let n = r.count(max, 24, "surface count")?;
    let mut points = b.vector(n, r.at())?;
    for _ in 0..n {
        points.push(SurfacePoint {
            position: r.floats::<3>()?.into(),
            normal: r.floats::<3>()?.into(),
        });
    }
    Ok(points)
}
pub fn read_mesh(mut r: Input<'_>, rig: &Rig, skins: &[Skin], b: &mut Budget) -> Result<Primitive> {
    let node = r.word()?;
    r.start
        .ensure((node as usize) < rig.skeleton.joints.len(), "mesh node")?;
    let skin = r.word()?.checked_sub(1);
    let weight_offset = r.word()?;
    let envelope = if r.flag()? {
        let at = r.at();
        let lo = Vec3::from_array(r.floats()?);
        let hi = Vec3::from_array(r.floats()?);
        at.ensure(lo.cmple(hi).all() && (hi - lo).is_finite(), "bounds")?;
        Some([lo, hi])
    } else {
        None
    };
    let vertices = points(&mut r, b, 4_000_000)?;
    let n = vertices.len();
    let at = r.at();
    let ni = r.count(24_000_000, 4, "indices")?;
    at.ensure(
        n != 0 && ni != 0 && ni.is_multiple_of(3),
        "empty or non-triangle mesh",
    )?;
    let mut indices = b.vector(ni, at)?;
    for _ in 0..ni {
        let at = r.at();
        let j = r.word()?;
        at.ensure((j as usize) < n, "vertex index")?;
        indices.push(j)
    }
    let influences = if let Some(i) = skin {
        let k = skins
            .get(i as usize)
            .ok_or(r.start.plus(4).error("skin index"))?
            .joints
            .len();
        r.at()
            .ensure(n <= (r.bytes.len() - r.pos) / 24, "influences")?;
        let mut v = b.vector(n, r.at())?;
        for _ in 0..n {
            let at = r.at();
            let joints = [r.short()?, r.short()?, r.short()?, r.short()?];
            let inf = Influence {
                joints,
                weights: r.floats()?,
            };
            v.push(inf.normalized(k).map_err(|_| at.error("influence"))?);
        }
        v
    } else {
        Vec::default()
    };
    let deltas = points(&mut r, b, 8_000_000)?;
    r.start.plus(8).ensure(
        deltas.len().is_multiple_of(n)
            && (weight_offset as usize)
                .checked_add(deltas.len() / n)
                .is_some_and(|x| x <= rig.skeleton.weights.len()),
        "morph slots",
    )?;
    let uvs = if r.flag()? {
        let at = r.at();
        let lo = r.floats::<2>()?;
        let step = r.floats::<2>()?;
        at.ensure(
            (0..2).all(|i| step[i] >= 0. && (lo[i] + step[i] * 65535.).is_finite())
                && n <= (r.bytes.len() - r.pos) / 4,
            "UVs",
        )?;
        let mut v = b.vector(n, at)?;
        for _ in 0..n {
            v.push([
                lo[0] + step[0] * f32::from(r.short()?),
                lo[1] + step[1] * f32::from(r.short()?),
            ]);
        }
        v
    } else {
        Vec::default()
    };
    let material = if r.flag()? {
        let name = r.name(b)?;
        let base_color = r.floats()?;
        let at = r.at();
        let roughness = r.float()?;
        let metalness = r.float()?;
        at.ensure(
            (0. ..=1.).contains(&roughness) && (0. ..=1.).contains(&metalness),
            "material factors",
        )?;
        let emissive = r.floats()?;
        let at = r.at();
        let flag = r.byte()?;
        at.ensure(flag <= 1, "double sided")?;
        Some(PrimitiveMaterial {
            name,
            base_color,
            roughness,
            metalness,
            emissive,
            double_sided: flag != 0,
        })
    } else {
        None
    };
    r.finish()?;
    Ok(Primitive {
        node,
        skin,
        weight_offset,
        envelope,
        vertices,
        indices,
        influences,
        morphs: MorphTargets {
            vertices: n,
            deltas,
        },
        uvs,
        material,
    })
}
pub fn write_points(w: &mut Output, p: &[SurfacePoint]) -> Result<()> {
    w.count(p.len())?;
    for v in p {
        w.floats(&v.position.to_array())?;
        w.floats(&v.normal.to_array())?;
    }
    Ok(())
}
pub fn write_mesh(id: u32, m: &Primitive, limits: Limits) -> Result<Section> {
    let mut w = Output::new(Key::new(MESH, 0, id), limits.section_limit(MESH));
    w.word(m.node)?;
    w.word(match m.skin {
        None => 0,
        Some(i) => i.checked_add(1).ok_or(w.at().error("skin"))?,
    })?;
    w.word(m.weight_offset)?;
    w.word(m.envelope.is_some() as u32)?;
    if let Some(bounds) = m.envelope {
        for p in bounds {
            w.floats(&p.to_array())?;
        }
    }
    write_points(&mut w, &m.vertices)?;
    w.count(m.indices.len())?;
    for i in &m.indices {
        w.word(*i)?;
    }
    let n = m.vertices.len();
    w.at().ensure(
        m.influences.len() == if m.skin.is_some() { n } else { 0 },
        "influence count",
    )?;
    for inf in &m.influences {
        for j in inf.joints {
            w.push(&j.to_le_bytes())?;
        }
        w.floats(&inf.weights)?;
    }
    w.at().ensure(
        m.morphs.deltas.is_empty() || m.morphs.vertices == n,
        "morph vertices",
    )?;
    write_points(&mut w, &m.morphs.deltas)?;
    w.word((!m.uvs.is_empty()) as u32)?;
    if !m.uvs.is_empty() {
        w.at().ensure(n == m.uvs.len(), "UV length")?;
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        for uv in &m.uvs {
            for i in 0..2 {
                w.at().ensure(uv[i].is_finite(), "UV")?;
                min[i] = min[i].min(uv[i]);
                max[i] = max[i].max(uv[i]);
            }
        }
        let step = [(max[0] - min[0]) / 65535., (max[1] - min[1]) / 65535.];
        w.floats(&min)?;
        w.floats(&step)?;
        for uv in &m.uvs {
            for i in 0..2 {
                let q = if step[i] > 0. {
                    ((uv[i] - min[i]) / step[i]).round() as u16
                } else {
                    0
                };
                w.push(&q.to_le_bytes())?;
            }
        }
    }
    w.word(m.material.is_some() as u32)?;
    if let Some(mat) = &m.material {
        w.name(&mat.name)?;
        w.floats(&mat.base_color)?;
        w.float(mat.roughness)?;
        w.float(mat.metalness)?;
        w.floats(&mat.emissive)?;
        w.push(&[mat.double_sided as u8])?;
    }
    w.finish()
}
impl Prepared {
    pub fn bundle(
        rig: &Skeleton,
        names: &[String],
        skins: &[Skin],
        meshes: &[Primitive],
        limits: Limits,
    ) -> Result<Self> {
        HEAD.at(16).ensure(
            meshes.len() <= 16384 && skins.len() <= 4096,
            "static counts",
        )?;
        let (r, id) = write_rig(rig, names, limits)?;
        let mut sections = Vec::with_capacity(meshes.len() + 2);
        sections.push(r);
        let mut h = begin_surface(id);
        let mut used = sections[0].bytes.len();
        for section in (!skins.is_empty())
            .then(|| write_skins(skins, limits))
            .into_iter()
            .chain(
                meshes
                    .iter()
                    .enumerate()
                    .map(|(i, m)| write_mesh(i as u32, m, limits)),
            )
        {
            let s = section?;
            used = used
                .checked_add(s.bytes.len())
                .filter(|v| *v <= limits.memory)
                .ok_or(s.key.at(0).error("static memory"))?;
            add_surface(&mut h, s.key, &s.bytes);
            sections.push(s);
        }
        let surface = if sections.len() == 1 {
            [0; 32]
        } else {
            *h.finalize().as_bytes()
        };
        Ok(Self {
            rig: id,
            surface,
            sections,
        })
    }
}
