//! Versioned little-endian .vanim bundles. The loader needs neither JSON nor a
//! glTF library. Node indices refer to the same parent-first order throughout.
pub mod v5;

use crate::*;
use AnimationError::Archive;
use glam::Vec4;
use std::io::{self, Write};

pub const LEGACY_MAGIC: &[u8; 8] = b"VANIM\0\x01\0";
pub const MAGIC_V2: &[u8; 8] = b"VANIM\0\x02\0";
pub const MAGIC: &[u8; 8] = b"VANIM\0\x03\0";
pub const MAGIC_V4: &[u8; 8] = b"VANIM\0\x04\0";

/// Optional per-primitive authored PBR material metadata stored in V4 `.vanim` archives.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimitiveMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metalness: f32,
    pub emissive: [f32; 3],
    pub double_sided: bool,
}

impl Default for PrimitiveMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color: [1.0; 4],
            roughness: 1.0,
            metalness: 0.0,
            emissive: [0.0; 3],
            double_sided: false,
        }
    }
}

#[derive(Debug)]
pub struct Primitive {
    /// Conservative min/max for baked clips and blends. Absent in v1 assets.
    pub envelope: Option<[Vec3; 2]>,
    pub node: u32,
    pub skin: Option<u32>,
    pub weight_offset: u32,
    pub vertices: Vec<SurfacePoint>,
    pub indices: Vec<u32>,
    pub influences: Vec<Influence>,
    pub morphs: MorphTargets,
    /// Optional primary texture coordinates (`TEXCOORD_0`), encoded quantized in V3/V4 `.vanim`.
    pub uvs: Vec<[f32; 2]>,
    /// Optional authored PBR material factors/name, encoded in V4 `.vanim`.
    pub material: Option<PrimitiveMaterial>,
}
impl Primitive {
    pub fn weights<'a>(&self, pose: &'a Pose) -> &'a [f32] {
        let start = self.weight_offset as usize;
        &pose.weights[start..start + self.morphs.deltas.len() / self.vertices.len()]
    }
}
#[derive(Debug)]
pub struct AnimationAsset {
    pub skeleton: Arc<Skeleton>,
    pub clips: Vec<Arc<AnimationClip>>,
    pub skins: Vec<Skin>,
    pub meshes: Vec<Primitive>,
}

pub struct Encoder<W>(pub W);
impl<W: Write> Encoder<W> {
    pub fn count(&mut self, n: usize) -> io::Result<()> {
        self.0.write_all(
            &u32::try_from(n)
                .map_err(|_| io::ErrorKind::InvalidInput)?
                .to_le_bytes(),
        )
    }
    pub fn floats(&mut self, v: &[f32]) -> io::Result<()> {
        for f in v {
            self.0.write_all(&f.to_le_bytes())?;
        }
        Ok(())
    }
    pub fn name(&mut self, v: &str) -> io::Result<()> {
        self.count(v.len())?;
        self.0.write_all(v.as_bytes())
    }
    pub fn point(&mut self, p: &SurfacePoint) -> io::Result<()> {
        self.floats(&p.position.to_array())?;
        self.floats(&p.normal.to_array())
    }
    pub fn packed(&mut self, p: &PackedValues) -> io::Result<()> {
        self.floats(&p.min.to_array())?;
        self.floats(&p.step.to_array())?;
        for key in &p.keys {
            for lane in key {
                self.0.write_all(&lane.to_le_bytes())?;
            }
        }
        Ok(())
    }
    pub fn optional(&mut self, index: Option<u32>) -> io::Result<()> {
        self.count(index.map_or(0, |i| i as usize + 1))
    }
}
impl AnimationAsset {
    pub fn write(&self, output: impl Write) -> io::Result<()> {
        let mut w = Encoder(output);
        let has_materials = self.meshes.iter().any(|m| m.material.is_some());
        let has_uvs = self
            .meshes
            .iter()
            .any(|m| !m.uvs.is_empty() && m.uvs.len() == m.vertices.len());
        let magic = if has_materials {
            MAGIC_V4
        } else if has_uvs {
            MAGIC
        } else {
            MAGIC_V2
        };
        w.0.write_all(magic)?;
        w.count(self.skeleton.joints.len())?;
        for j in &self.skeleton.joints {
            w.name(&j.name)?;
            w.optional(j.parent)?;
            w.floats(&j.rest.translation.to_array())?;
            w.floats(&j.rest.rotation.to_array())?;
            w.floats(&j.rest.scale.to_array())?;
        }
        w.count(self.skeleton.weights.len())?;
        w.floats(&self.skeleton.weights)?;
        w.count(self.clips.len())?;
        for clip in &self.clips {
            w.name(&clip.name)?;
            w.count(clip.tracks.len())?;
            for t in &clip.tracks {
                w.0.write_all(&[t.channel as u8, t.interpolation as u8])?;
                w.count(t.index as usize)?;
                w.floats(&[t.duration])?;
                w.count(t.times.len())?;
                w.floats(&t.times)?;
                w.packed(&t.values)?;
                if let Some(d) = &t.tangents {
                    w.packed(d)?;
                }
            }
        }
        w.count(self.skins.len())?;
        for skin in &self.skins {
            w.count(skin.joints.len())?;
            for (&j, m) in skin.joints.iter().zip(&skin.inverse_bind) {
                w.count(j as usize)?;
                w.floats(&m.to_cols_array())?;
            }
        }
        w.count(self.meshes.len())?;
        for mesh in &self.meshes {
            w.count(mesh.node as usize)?;
            w.optional(mesh.skin)?;
            w.count(mesh.weight_offset as usize)?;
            w.count(usize::from(mesh.envelope.is_some()))?;
            if let Some(bounds) = mesh.envelope {
                for point in bounds {
                    w.floats(&point.to_array())?;
                }
            }
            w.count(mesh.vertices.len())?;
            for p in &mesh.vertices {
                w.point(p)?;
            }
            w.count(mesh.indices.len())?;
            for &i in &mesh.indices {
                w.count(i as usize)?;
            }
            for v in &mesh.influences {
                for j in v.joints {
                    w.0.write_all(&j.to_le_bytes())?;
                }
                w.floats(&v.weights)?;
            }
            w.count(mesh.morphs.deltas.len())?;
            for d in &mesh.morphs.deltas {
                w.point(d)?;
            }
            if has_uvs || has_materials {
                if mesh.uvs.len() == mesh.vertices.len() && !mesh.uvs.is_empty() {
                    w.count(1)?;
                    let mut min = [f32::INFINITY; 2];
                    let mut max = [f32::NEG_INFINITY; 2];
                    for &[u, v] in &mesh.uvs {
                        min[0] = min[0].min(u);
                        min[1] = min[1].min(v);
                        max[0] = max[0].max(u);
                        max[1] = max[1].max(v);
                    }
                    let step = [
                        if max[0] > min[0] {
                            (max[0] - min[0]) / 65535.
                        } else {
                            0.
                        },
                        if max[1] > min[1] {
                            (max[1] - min[1]) / 65535.
                        } else {
                            0.
                        },
                    ];
                    w.floats(&min)?;
                    w.floats(&step)?;
                    for &[u, v] in &mesh.uvs {
                        let qu = if step[0] > 0. {
                            ((u - min[0]) / step[0] + 0.5).clamp(0., 65535.) as u16
                        } else {
                            0
                        };
                        let qv = if step[1] > 0. {
                            ((v - min[1]) / step[1] + 0.5).clamp(0., 65535.) as u16
                        } else {
                            0
                        };
                        w.0.write_all(&qu.to_le_bytes())?;
                        w.0.write_all(&qv.to_le_bytes())?;
                    }
                } else {
                    w.count(0)?;
                }
            }
            if has_materials {
                if let Some(mat) = &mesh.material {
                    w.count(1)?;
                    w.name(&mat.name)?;
                    w.floats(&mat.base_color)?;
                    w.floats(&[mat.roughness, mat.metalness])?;
                    w.floats(&mat.emissive)?;
                    w.0.write_all(&[u8::from(mat.double_sided)])?;
                } else {
                    w.count(0)?;
                }
            }
        }
        Ok(())
    }
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let (version, rest) = if let Some(rest) = bytes.strip_prefix(MAGIC_V4) {
            (4u8, rest)
        } else if let Some(rest) = bytes.strip_prefix(MAGIC) {
            (3u8, rest)
        } else if let Some(rest) = bytes.strip_prefix(MAGIC_V2) {
            (2u8, rest)
        } else if let Some(rest) = bytes.strip_prefix(LEGACY_MAGIC) {
            (1u8, rest)
        } else {
            return Err(Archive);
        };
        let legacy = version == 1;
        let mut r = Decoder(rest);
        let joints = r.list(48, |r| {
            Ok(Joint {
                name: r.name()?,
                parent: r.u32()?.checked_sub(1),
                rest: Local {
                    translation: r.floats()?.into(),
                    rotation: Quat::from_array(r.floats()?),
                    scale: r.floats()?.into(),
                },
            })
        })?;
        let mut skeleton = Skeleton::new(joints)?;
        skeleton.weights = r.list(4, |r| r.float())?;
        let clips = r.list(8, |r| {
            let name = r.name()?;
            let tracks = r.list(58, |r| r.track(&skeleton))?;
            Ok(Arc::new(AnimationClip::new(name, tracks)))
        })?;
        let skins = r.list(72, |r| {
            let count = r.count(68)?;
            if count == 0 {
                return Err(Archive);
            }
            let mut joints = Vec::with_capacity(count);
            let mut inverse_bind = Vec::with_capacity(count);
            for _ in 0..count {
                joints.push(r.index(skeleton.joints.len())?);
                let ib = Mat4::from_cols_array(&r.floats()?);
                if !Skin::invertible(ib) {
                    return Err(Archive);
                }
                inverse_bind.push(ib);
            }
            Ok(Skin {
                joints,
                inverse_bind,
            })
        })?;
        let meshes = r.list(24, |r| {
            let node = r.index(skeleton.joints.len())?;
            let skin = r.u32()?.checked_sub(1);
            let weight_offset = r.u32()?;
            let envelope = match if legacy { 0 } else { r.u32()? } {
                0 => None,
                1 => {
                    let min = Vec3::from_array(r.floats()?);
                    let max = Vec3::from_array(r.floats()?);
                    if !min.cmple(max).all() || !(max - min).is_finite() {
                        return Err(Archive);
                    }
                    Some([min, max])
                }
                _ => return Err(Archive),
            };
            let vertices = r.list(24, |r| r.point())?;
            let n = vertices.len();
            let indices = r.list(4, |r| r.index(n))?;
            if n == 0 || indices.is_empty() || !indices.len().is_multiple_of(3) {
                return Err(Archive);
            }
            let influences = if let Some(i) = skin {
                let count = skins.get(i as usize).ok_or(Archive)?.joints.len();
                r.repeat(n, 24, |r| {
                    Influence {
                        joints: r.shorts()?,
                        weights: r.floats()?,
                    }
                    .normalized(count)
                })?
            } else {
                Vec::default()
            };
            let deltas = r.list(24, |r| r.point())?;
            if !deltas.len().is_multiple_of(n)
                || (weight_offset as usize)
                    .checked_add(deltas.len() / n)
                    .is_none_or(|end| end > skeleton.weights.len())
            {
                return Err(Archive);
            }
            let uvs = if version >= 3 {
                match r.u32()? {
                    0 => Vec::new(),
                    1 => {
                        let min = r.floats::<2>()?;
                        let step = r.floats::<2>()?;
                        if step[0] < 0.
                            || step[1] < 0.
                            || !(min[0] + step[0] * 65535.).is_finite()
                            || !(min[1] + step[1] * 65535.).is_finite()
                        {
                            return Err(Archive);
                        }
                        r.repeat(n, 4, |r| {
                            let b = r.bytes::<4>()?;
                            let qu = u16::from_le_bytes([b[0], b[1]]);
                            let qv = u16::from_le_bytes([b[2], b[3]]);
                            Ok([
                                min[0] + step[0] * f32::from(qu),
                                min[1] + step[1] * f32::from(qv),
                            ])
                        })?
                    }
                    _ => return Err(Archive),
                }
            } else {
                Vec::new()
            };
            let material = if version >= 4 {
                match r.u32()? {
                    0 => None,
                    1 => {
                        let name = r.name()?;
                        let base_color = r.floats::<4>()?;
                        let [roughness, metalness] = r.floats::<2>()?;
                        let emissive = r.floats::<3>()?;
                        let [ds] = r.bytes::<1>()?;
                        if ds > 1 {
                            return Err(Archive);
                        }
                        Some(PrimitiveMaterial {
                            name,
                            base_color,
                            roughness: roughness.clamp(0.0, 1.0),
                            metalness: metalness.clamp(0.0, 1.0),
                            emissive,
                            double_sided: ds != 0,
                        })
                    }
                    _ => return Err(Archive),
                }
            } else {
                None
            };
            Ok(Primitive {
                envelope,
                node,
                skin,
                weight_offset,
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
        })?;
        if !r.0.is_empty() {
            return Err(Archive);
        }
        Ok(Self {
            skeleton: Arc::new(skeleton),
            clips,
            skins,
            meshes,
        })
    }
}

/// Bound all allocations by the remaining encoded bytes before reserving.
pub struct Decoder<'a>(pub &'a [u8]);
impl Decoder<'_> {
    pub fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.0
            .split_off(..N)
            .ok_or(Archive)?
            .try_into()
            .map_err(|_| Archive)
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    pub fn index(&mut self, len: usize) -> Result<u32> {
        let i = self.u32()?;
        if i as usize >= len {
            Err(Archive)
        } else {
            Ok(i)
        }
    }
    pub fn count(&mut self, size: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n > self.0.len() / size {
            Err(Archive)
        } else {
            Ok(n)
        }
    }
    pub fn list<T>(
        &mut self,
        size: usize,
        read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let n = self.count(size)?;
        self.repeat(n, size, read)
    }
    pub fn repeat<T>(
        &mut self,
        n: usize,
        size: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        if n > self.0.len() / size {
            return Err(Archive);
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(read(self)?);
        }
        Ok(out)
    }
    pub fn name(&mut self) -> Result<String> {
        let n = self.count(1)?;
        Ok(std::str::from_utf8(self.0.split_off(..n).ok_or(Archive)?)
            .map_err(|_| Archive)?
            .into())
    }
    pub fn float(&mut self) -> Result<f32> {
        let v = f32::from_le_bytes(self.bytes()?);
        v.is_finite().then_some(v).ok_or(Archive)
    }
    pub fn floats<const N: usize>(&mut self) -> Result<[f32; N]> {
        let mut v = [0.; N];
        for x in &mut v {
            *x = self.float()?;
        }
        Ok(v)
    }
    pub fn shorts(&mut self) -> Result<[u16; 4]> {
        let mut v = [0; 4];
        for x in &mut v {
            *x = u16::from_le_bytes(self.bytes()?);
        }
        Ok(v)
    }
    pub fn point(&mut self) -> Result<SurfacePoint> {
        Ok(SurfacePoint {
            position: self.floats()?.into(),
            normal: self.floats()?.into(),
        })
    }
    pub fn packed(&mut self, n: usize) -> Result<PackedValues> {
        let min: Vec4 = self.floats()?.into();
        let step: Vec4 = self.floats()?.into();
        if step.min_element() < 0. || !(min + step * 65535.).is_finite() {
            return Err(Archive);
        }
        Ok(PackedValues {
            min,
            step,
            keys: self.repeat(n, 8, |r| r.shorts())?,
        })
    }
    pub fn track(&mut self, skeleton: &Skeleton) -> Result<AnimationTrack> {
        let [c, k] = self.bytes()?;
        let channel = *[
            Channel::Translation,
            Channel::Rotation,
            Channel::Scale,
            Channel::Weight,
        ]
        .get(c as usize)
        .ok_or(Archive)?;
        let interpolation = *[
            Interpolation::Step,
            Interpolation::Linear,
            Interpolation::Cubic,
        ]
        .get(k as usize)
        .ok_or(Archive)?;
        let index = self.index(if channel == Channel::Weight {
            skeleton.weights.len()
        } else {
            skeleton.joints.len()
        })?;
        let duration = self.float()?;
        let times = self.list(4, |r| r.float())?;
        if times.is_empty()
            || times[0] < 0.
            || times[times.len() - 1] > duration
            || times.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(Archive);
        }
        let values = self.packed(times.len())?;
        if channel == Channel::Rotation
            && (0..times.len()).any(|i| values.decode(i).try_normalize().is_none())
        {
            return Err(Archive);
        }
        let tangents = if interpolation == Interpolation::Cubic {
            Some(self.packed(times.len() * 2)?)
        } else {
            None
        };
        Ok(AnimationTrack {
            channel,
            index,
            interpolation,
            duration,
            times,
            values,
            tangents,
        })
    }
}
