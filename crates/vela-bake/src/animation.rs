//! Offline glTF/GLB → .vanim. Keep helper nodes, including animated ancestors
//! outside a skin, and map palette entries independently of traversal order.
//! The animation stream stores positions, normals, optional UVs and optional V4
//! primitive materials (`PrimitiveMaterial`), but omits tangents and tangent deltas.
use crate::{
    Warning, WarningKind,
    gltf::{
        is_triangles,
        read::{check, column},
        supported,
    },
    weld::{Weld, gather},
};
use anyhow::{Context, Result, ensure};
use gltf::{
    accessor::{DataType as D, Dimensions as Dim},
    animation::{Property, util::ReadOutputs},
    mesh::Semantic,
};
use std::{borrow::Cow, path::Path, sync::Arc};
use vela::{
    animation::{
        AnimationClip, AnimationTrack, Channel, Influence, Interpolation, Joint, Local,
        MorphTargets, Skeleton, Skin, SurfacePoint,
        archive::{AnimationAsset, Primitive, PrimitiveMaterial},
    },
    glam::{Mat4, Vec3, Vec4},
};

#[path = "envelope.rs"]
pub mod envelope;

#[derive(Clone, Copy, Default)]
pub struct Binding {
    pub node: u32,
    pub offset: u32,
    pub count: usize,
}

/// [`import_with_warnings`] for callers who do not ask what was left out.
pub fn import(bytes: &[u8], root: Option<&Path>) -> Result<AnimationAsset> {
    import_with_warnings(bytes, root, &mut Vec::new())
}

/// Import and add what `.vanim` cannot hold to `warnings`.
pub fn import_with_warnings(
    bytes: &[u8],
    root: Option<&Path>,
    warnings: &mut Vec<Warning>,
) -> Result<AnimationAsset> {
    let opts = crate::BakeOptions::default();
    let (doc, buffers) = crate::gltf::document_with_warnings(bytes, root, &opts, warnings)?;
    warnings.extend(crate::gltf::unsupported_extensions(&doc));
    if doc.textures().len() != 0 {
        warnings.push(Warning::new(
            WarningKind::Material,
            "glTF",
            ".vanim keeps the factors of materials, not their texture maps",
        ));
    }
    if doc.cameras().len() != 0 {
        warnings.push(Warning::new(
            WarningKind::Camera,
            "glTF",
            ".vanim holds no cameras",
        ));
    }
    let lights = "KHR_lights_punctual";
    if supported(lights) && doc.extensions_used().any(|e| e == lights) {
        warnings.push(Warning::new(
            WarningKind::Light,
            "glTF",
            ".vanim holds no lights",
        ));
    }
    let n = doc.nodes().len();
    let mut child = vec![false; n];
    for node in doc.nodes() {
        for c in node.children() {
            ensure!(
                !std::mem::replace(&mut child[c.index()], true),
                "shared child"
            );
        }
    }
    let mut stack = Vec::with_capacity(n);
    stack.extend(doc.nodes().filter(|j| !child[j.index()]).map(|j| (j, None)));
    stack.reverse();
    let mut bindings = vec![Binding::default(); n];
    let mut joints = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut meshes = Vec::with_capacity(
        doc.nodes()
            .filter_map(|j| j.mesh())
            .map(|m| m.primitives().len())
            .sum(),
    );
    while let Some((node, parent)) = stack.pop() {
        let id = u32::try_from(joints.len())?;
        let (translation, rotation, scale) =
            crate::gltf::node_transform_with_warnings(&node, warnings)
                .with_context(|| format!("node {}", node.index()))?;
        joints.push(Joint {
            name: node.name().unwrap_or_default().into(),
            parent,
            rest: Local {
                translation,
                rotation,
                scale,
            },
        });
        let mut binding = Binding {
            node: id,
            offset: u32::try_from(weights.len())?,
            count: 0,
        };
        if let Some(mesh) = node.mesh() {
            binding.count = mesh
                .primitives()
                .map(|p| p.morph_targets().len())
                .max()
                .context("empty mesh")?;
            if let Some(defaults) = node.weights().or_else(|| mesh.weights()) {
                let place = || format!("node {}", node.index());
                ensure!(
                    defaults.iter().all(|v| v.is_finite()),
                    "{}: default weights that are no finite numbers",
                    place()
                );
                if defaults.len() != binding.count {
                    let detail = format!(
                        "{} default weights for {} morph targets, the others count as 0",
                        defaults.len(),
                        binding.count
                    );
                    warnings.push(Warning::new(WarningKind::Animation, place(), detail));
                }
                let all = defaults.iter().copied().chain(std::iter::repeat(0.));
                weights.extend(all.take(binding.count));
            } else {
                weights.resize(weights.len() + binding.count, 0.);
            }
            for p in mesh.primitives() {
                if !is_triangles(p.mode()) {
                    warnings.push(Warning::new(
                        WarningKind::Topology,
                        format!("mesh {} primitive {}", mesh.index(), p.index()),
                        format!("{:?} are not supported and left out", p.mode()),
                    ));
                    continue;
                }
                let place = || {
                    let mesh = mesh.index();
                    format!("node {} mesh {mesh} primitive {}", node.index(), p.index())
                };
                let known = warnings.len();
                let bound = p
                    .attributes()
                    .any(|(s, _)| matches!(s, Semantic::Joints(_) | Semantic::Weights(_)));
                let skin = node.skin().filter(|_| bound);
                if node.skin().is_some() && !bound {
                    warnings.push(Warning::new(
                        WarningKind::Animation,
                        "",
                        "without JOINTS_0 and WEIGHTS_0 it follows its node, not the skin",
                    ));
                }
                let stored = primitive_with_warnings(&p, &buffers, binding, skin, warnings);
                meshes.push(stored.with_context(place)?);
                for warning in &mut warnings[known..] {
                    warning.place = place();
                }
            }
        }
        bindings[node.index()] = binding;
        let start = stack.len();
        stack.extend(node.children().map(|j| (j, Some(id))));
        stack[start..].reverse();
    }
    ensure!(joints.len() == n, "cyclic glTF hierarchy");
    let mut skeleton = Skeleton::new(joints)?;
    skeleton.weights = weights;
    let mut skins = Vec::with_capacity(doc.skins().len());
    for skin in doc.skins() {
        let joints: Vec<_> = skin.joints().map(|j| bindings[j.index()].node).collect();
        let mut inverse_bind: Vec<_> = if let Some(a) = skin.inverse_bind_matrices() {
            ensure!(
                a.data_type() == D::F32 && a.dimensions() == Dim::Mat4 && a.count() >= joints.len(),
                "invalid inverse binds"
            );
            skin.reader(|b| Some(&buffers[b.index()]))
                .read_inverse_bind_matrices()
                .context("missing inverse binds")?
                .take(joints.len())
                .map(|m| Mat4::from_cols_array_2d(&m))
                .collect()
        } else {
            vec![Mat4::IDENTITY; joints.len()]
        };
        // Playback and the archive refuse a matrix without an inverse. It changes nothing where no
        // vertex follows the joint.
        for (slot, (joint, bind)) in skin.joints().zip(&mut inverse_bind).enumerate() {
            if Skin::invertible(*bind) {
                continue;
            }
            let place = || {
                let (skin, node) = (skin.index(), joint.index());
                format!("skin {skin} joint {slot} (node {node})")
            };
            ensure!(
                bind.is_finite(),
                "{}: an inverse bind matrix with a number that is not finite",
                place()
            );
            ensure!(
                !is_followed(&meshes, skin.index(), slot),
                "{}: vertices follow a joint whose inverse bind matrix has no inverse",
                place()
            );
            *bind = Mat4::IDENTITY;
            warnings.push(Warning::new(
                WarningKind::Animation,
                place(),
                "its inverse bind matrix has no inverse and is left out, no vertex follows it",
            ));
        }
        skins.push(Skin {
            joints,
            inverse_bind,
        });
    }
    let mut clips = Vec::with_capacity(doc.animations().len());
    for anim in doc.animations() {
        let mut tracks = Vec::with_capacity(anim.channels().count());
        for (i, channel) in anim.channels().enumerate() {
            // The gltf crate checks no targets and panics on a node that is not there.
            let node = doc.as_json().animations[anim.index()].channels[i]
                .target
                .node;
            let binding = *bindings.get(node.value()).with_context(|| {
                format!("animation {} moves a node that is not there", anim.index())
            })?;
            let place = || {
                let path = match channel.target().property() {
                    Property::MorphTargetWeights => "weights",
                    Property::Translation => "translation",
                    Property::Rotation => "rotation",
                    Property::Scale => "scale",
                };
                format!("animation {} {path} of node {}", anim.index(), node.value())
            };
            let kept = tracks.len();
            match append_channel(channel.clone(), binding, &buffers, &mut tracks) {
                Err(error) if error.is::<UnplayableKeys>() => {
                    tracks.truncate(kept);
                    let detail = format!("left out, {error}");
                    warnings.push(Warning::new(WarningKind::Animation, place(), detail));
                }
                result => result.with_context(place)?,
            }
        }
        clips.push(Arc::new(AnimationClip::new(
            anim.name().unwrap_or_default(),
            tracks,
        )));
    }
    let mut asset = AnimationAsset {
        skeleton: Arc::new(skeleton),
        clips,
        skins,
        meshes,
    };
    envelope::bake(&mut asset)?;
    Ok(asset)
}

/// Whether a vertex has a weight for the joint at `slot` of a skin.
pub fn is_followed(meshes: &[Primitive], skin: usize, slot: usize) -> bool {
    meshes
        .iter()
        .filter(|p| p.skin.is_some_and(|s| s as usize == skin))
        .flat_map(|p| &p.influences)
        .any(|v| {
            v.joints
                .iter()
                .zip(v.weights)
                .any(|(joint, weight)| usize::from(*joint) == slot && weight != 0.)
        })
}

/// Why the keys of a channel cannot be played. Such a channel is left out of its clip, while
/// accessors of the wrong type mean a broken file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnplayableKeys(pub &'static str);
impl std::fmt::Display for UnplayableKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for UnplayableKeys {}

/// Keys that share one time are a jump: playback comes from the first of them and goes on from the
/// last. A track needs growing times, so the first moves to the number before. `None` if no keys
/// share a time or the times go back.
pub fn split_jumps(
    times: &[f32],
    values: &[Vec4],
    per_key: usize,
) -> Option<(Vec<f32>, Vec<Vec4>)> {
    if values.len() != times.len() * per_key
        || !times.is_sorted()
        || times.windows(2).all(|w| w[0] < w[1])
    {
        return None;
    }
    let mut out = (
        Vec::with_capacity(times.len()),
        Vec::with_capacity(values.len()),
    );
    let mut key = 0;
    for same in times.chunk_by(|a, b| a == b) {
        let (time, last) = (same[0], key + same.len() - 1);
        let before = time.next_down();
        if last != key && time > 0. && out.0.last().is_none_or(|&t| t < before) {
            out.0.push(before);
            out.1.extend_from_slice(&values[key * per_key..][..per_key]);
        }
        out.0.push(time);
        out.1
            .extend_from_slice(&values[last * per_key..][..per_key]);
        key = last + 1;
    }
    Some(out)
}

/// [`AnimationTrack::compress`] that takes jumps and tells what is wrong with other keys.
pub fn track(
    channel: Channel,
    index: u32,
    kind: Interpolation,
    times: &[f32],
    values: &[Vec4],
) -> Result<AnimationTrack, UnplayableKeys> {
    let per_key = if kind == Interpolation::Cubic { 3 } else { 1 };
    let mut track = AnimationTrack::compress(channel, index, kind, times, values);
    if track.is_err()
        && let Some((times, values)) = split_jumps(times, values, per_key)
    {
        track = AnimationTrack::compress(channel, index, kind, &times, &values);
    }
    track.map_err(|_| {
        UnplayableKeys(if values.len() != times.len() * per_key {
            "its values are more or fewer than its keys need"
        } else if !times.iter().all(|t| t.is_finite()) || !values.iter().all(|v| v.is_finite()) {
            "it has keys that are no finite numbers"
        } else if times.iter().any(|t| *t < 0.) {
            "it has key times below 0"
        } else if !times.is_sorted() {
            "its key times go back"
        } else {
            "it has a rotation of length 0 or values out of range"
        })
    })
}

/// Fails with [`UnplayableKeys`] if only this channel is of no use.
pub fn append_channel(
    channel: gltf::animation::Channel<'_>,
    binding: Binding,
    buffers: &[Cow<'_, [u8]>],
    tracks: &mut Vec<AnimationTrack>,
) -> Result<()> {
    use gltf::animation::Interpolation as I;
    let sampler = channel.sampler();
    let kind = match sampler.interpolation() {
        I::Step => Interpolation::Step,
        I::Linear => Interpolation::Linear,
        I::CubicSpline => Interpolation::Cubic,
    };
    let input = sampler.input();
    let output = sampler.output();
    ensure!(
        input.data_type() == D::F32 && input.dimensions() == Dim::Scalar,
        "invalid timeline"
    );
    let float = output.data_type() == D::F32;
    let numeric = float
        || (output.normalized() && matches!(output.data_type(), D::I8 | D::U8 | D::I16 | D::U16));
    let valid = match channel.target().property() {
        Property::Translation | Property::Scale => float && output.dimensions() == Dim::Vec3,
        Property::Rotation => numeric && output.dimensions() == Dim::Vec4,
        Property::MorphTargetWeights => numeric && output.dimensions() == Dim::Scalar,
    };
    ensure!(valid, "invalid animation output");
    let reader = channel.reader(|b| Some(&buffers[b.index()]));
    let times: Vec<_> = reader.read_inputs().context("missing times")?.collect();
    let (channel, values): (Channel, Vec<Vec4>) = match reader
        .read_outputs()
        .context("missing keys")?
    {
        ReadOutputs::Translations(it) => (
            Channel::Translation,
            it.map(|x| Vec3::from(x).extend(0.)).collect(),
        ),
        ReadOutputs::Scales(it) => (
            Channel::Scale,
            it.map(|x| Vec3::from(x).extend(0.)).collect(),
        ),
        ReadOutputs::Rotations(it) => (Channel::Rotation, it.into_f32().map(Vec4::from).collect()),
        ReadOutputs::MorphTargetWeights(it) => {
            ensure!(
                binding.count != 0,
                UnplayableKeys("the mesh of its node has no morph targets")
            );
            let weights: Vec<_> = it.into_f32().collect();
            ensure!(
                weights.len().is_multiple_of(binding.count),
                UnplayableKeys("its values do not fit the number of morph targets")
            );
            tracks.reserve(binding.count);
            let mut values = Vec::with_capacity(weights.len() / binding.count);
            for i in 0..binding.count {
                values.clear();
                values.extend(
                    weights
                        .chunks_exact(binding.count)
                        .map(|row| Vec4::X * row[i]),
                );
                tracks.push(track(
                    Channel::Weight,
                    binding.offset + u32::try_from(i)?,
                    kind,
                    &times,
                    &values,
                )?);
            }
            return Ok(());
        }
    };
    tracks.push(track(channel, binding.node, kind, &times, &values)?);
    Ok(())
}

/// One component of a morph target.
pub enum Offsets<'a> {
    /// As in the file, from the first element the primitive uses.
    PerElement(Option<Cow<'a, [[f32; 3]]>>),
    /// Computed for the vertices of a primitive without normals.
    PerVertex(Vec<[f32; 3]>),
}

impl Offsets<'_> {
    pub fn at(&self, vertex: usize, element: usize) -> Vec3 {
        match self {
            Self::PerElement(v) => v.as_ref().map_or(Vec3::ZERO, |v| v[element].into()),
            Self::PerVertex(v) => v[vertex].into(),
        }
    }
}

/// Influences that [`Influence::normalized`] refuses, but whose meaning is clear, and whether
/// weights changed: a weight below 0 counts as 0, a joint without weight as any, and a vertex
/// without weights follows its first joint, as in three.js.
pub fn repair(raw: Influence, joint_count: usize) -> Option<(Influence, bool)> {
    if !raw.weights.iter().all(|w| w.is_finite()) {
        return None;
    }
    let mut out = Influence {
        joints: raw.joints,
        weights: raw.weights.map(|w| w.max(0.)),
    };
    for (joint, _) in out
        .joints
        .iter_mut()
        .zip(out.weights)
        .filter(|(joint, weight)| *weight == 0. && usize::from(**joint) >= joint_count)
    {
        *joint = 0;
    }
    if out.weights == [0.; 4] {
        out.weights[0] = 1.;
    }
    let changed = out.weights != raw.weights;
    Some((out.normalized(joint_count).ok()?, changed))
}

/// [`primitive_with_warnings`] for callers who do not ask what was changed.
pub fn primitive(
    p: &gltf::Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    binding: Binding,
    skin: Option<gltf::Skin<'_>>,
) -> Result<Primitive> {
    primitive_with_warnings(p, buffers, binding, skin, &mut Vec::new())
}

/// One triangle primitive of the mesh of a node.
pub fn primitive_with_warnings(
    p: &gltf::Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    binding: Binding,
    skin: Option<gltf::Skin<'_>>,
    warnings: &mut Vec<Warning>,
) -> Result<Primitive> {
    let n = p
        .get(&Semantic::Positions)
        .context("missing positions")?
        .count();
    let split = p.get(&Semantic::Normals).is_none();
    let mut corners = Vec::with_capacity(if split {
        p.indices().map_or(n, |a| a.count())
    } else {
        n
    });
    let g = crate::gltf::geometry(p, buffers, Some(&mut corners))?;
    // Deformation streams are read only where this primitive refers to them.
    let (first, last) = corners
        .iter()
        .fold((u32::MAX, 0), |(lo, hi), &i| (lo.min(i), hi.max(i)));
    let (skip, count) = (first as usize, (last - first) as usize + 1);
    let source = |i: usize| (corners[i] - first) as usize;
    let mut vertices: Vec<_> = g
        .vertices()
        .iter()
        .map(|v| SurfacePoint {
            position: v.position.into(),
            normal: v.normal.into(),
        })
        .collect();
    let reader = p.reader(|b| Some(&buffers[b.index()]));
    let mut influences = Vec::with_capacity(if skin.is_some() { vertices.len() } else { 0 });
    if let Some(s) = &skin {
        let joint_count = s.joints().len();
        let mut set = 0u32;
        type JointSet<'a> = (Vec<[u16; 4]>, Cow<'a, [[f32; 4]]>);
        let mut sets: Vec<JointSet<'_>> = Vec::new();
        while p.get(&Semantic::Joints(set)).is_some() || p.get(&Semantic::Weights(set)).is_some() {
            let j = p
                .get(&Semantic::Joints(set))
                .with_context(|| format!("missing JOINTS_{set}"))?;
            let w = p
                .get(&Semantic::Weights(set))
                .with_context(|| format!("missing WEIGHTS_{set}"))?;
            ensure!(
                j.count() == n
                    && w.count() == n
                    && j.dimensions() == Dim::Vec4
                    && w.dimensions() == Dim::Vec4
                    && matches!(j.data_type(), D::U8 | D::U16)
                    && (w.data_type() == D::F32
                        || (w.normalized() && matches!(w.data_type(), D::U8 | D::U16))),
                "invalid influences in set {set}"
            );
            check(&j, buffers)?;
            check(&w, buffers)?;
            let joints: Vec<_> = reader
                .read_joints(set)
                .context("invalid joints")?
                .into_u16()
                .skip(skip)
                .take(count)
                .collect();
            let weights = if w.data_type() == D::F32 {
                column::<[f32; 4]>(&w, buffers, skip, count)?
            } else {
                let packed = reader.read_weights(set).context("invalid weights")?;
                Cow::Owned(packed.into_f32().skip(skip).take(count).collect())
            };
            ensure!(
                joints.len() == count && weights.len() == count,
                "missing influences"
            );
            sets.push((joints, weights));
            set += 1;
        }
        ensure!(!sets.is_empty(), "missing JOINTS_0");
        // Elements between those of this primitive may belong to another skin, so
        // a bad one is an error only if a triangle draws it.
        let mut original = Vec::with_capacity(count);
        let mut bad = false;
        let mut push = |raw: Influence| {
            let normalized = raw.normalized(joint_count);
            bad |= normalized.is_err();
            original.push(normalized.unwrap_or(raw));
        };
        if let [(joints, weights)] = &sets[..] {
            for (&joints, &weights) in joints.iter().zip(weights.iter()) {
                push(Influence { joints, weights });
            }
        } else {
            // Auto top-4 influence pruning with duplicate-joint merging & exact renormalization.
            let mut merged: Vec<(u16, f32)> = Vec::with_capacity(sets.len() * 4);
            for v in 0..count {
                merged.clear();
                for (joints, weights) in &sets {
                    for (&joint, &weight) in joints[v].iter().zip(&weights[v]) {
                        if weight <= 0. || !weight.is_finite() {
                            continue;
                        }
                        if let Some(slot) = merged.iter_mut().find(|(j, _)| *j == joint) {
                            slot.1 += weight;
                        } else {
                            merged.push((joint, weight));
                        }
                    }
                }
                merged.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut joints = [0u16; 4];
                let mut weights = [0.0f32; 4];
                for (slot, &(j, w)) in merged.iter().take(4).enumerate() {
                    joints[slot] = j;
                    weights[slot] = w;
                }
                if merged.is_empty() {
                    (joints, weights) = (sets[0].0[v], sets[0].1[v]);
                }
                push(Influence { joints, weights });
            }
        }
        influences.extend((0..vertices.len()).map(|i| original[source(i)]));
        if bad {
            // Normalizing again changes no verdict: a bad element was kept raw.
            let mut changed = false;
            for influence in &mut influences {
                if influence.normalized(joint_count).is_err() {
                    let (repaired, lost) = repair(*influence, joint_count).context(
                        "a vertex has a weight that is no number or a joint outside its skin",
                    )?;
                    *influence = repaired;
                    changed |= lost;
                }
            }
            if changed {
                warnings.push(Warning::new(
                    WarningKind::Animation,
                    format!("primitive {}", p.index()),
                    "skin weights below 0 count as 0, and vertices without weights follow their \
                     first joint",
                ));
            }
        }
    }
    let target_count = p.morph_targets().len();
    // Fewer than another primitive of the mesh has is fine: they take the first weights.
    ensure!(target_count <= binding.count, "inconsistent morph count");
    // Missing base normals split each triangle into three independent corners.
    // Rebuild the face at unit morph weight in that same order.
    let face_offsets = |moved: Option<&[[f32; 3]]>| -> Vec<[f32; 3]> {
        let mut offsets = Vec::with_capacity(vertices.len());
        for (face, base) in vertices.as_chunks::<3>().0.iter().enumerate() {
            let [a, b, c] = std::array::from_fn(|i| {
                let delta = moved.map_or([0.; 3], |m| m[source(face * 3 + i)]);
                base[i].position + Vec3::from(delta)
            });
            let normal = (b - a).cross(c - a).normalize_or(base[0].normal);
            offsets.extend(base.iter().map(|point| (normal - point.normal).to_array()));
        }
        offsets
    };
    let mut targets = Vec::with_capacity(target_count);
    for target in p.morph_targets() {
        let read = |accessor: Option<gltf::Accessor<'_>>| {
            let Some(a) = accessor else { return Ok(None) };
            ensure!(
                a.count() == n
                    && a.dimensions() == Dim::Vec3
                    && matches!(a.data_type(), D::F32 | D::I8 | D::I16),
                "invalid morph data"
            );
            let values = crate::gltf::quantized::vectors::<3>(&a, buffers, skip, count)?;
            // The whole range is quicker to scan, but only drawn elements count.
            let finite = |v: &[f32]| v.iter().all(|v| v.is_finite());
            ensure!(
                finite(values.as_flattened())
                    || (0..vertices.len()).all(|i| finite(&values[source(i)])),
                "invalid morph deltas"
            );
            Ok(Some(values))
        };
        let positions = read(target.positions())?;
        let normals = if split && target.normals().is_none() {
            Offsets::PerVertex(face_offsets(positions.as_deref()))
        } else {
            Offsets::PerElement(read(target.normals())?)
        };
        targets.push((Offsets::PerElement(positions), normals));
    }
    let mut indices = g.indices().to_vec();
    let mut uvs = g.uvs().map(<[[f32; 2]]>::to_vec).unwrap_or_default();
    // The key holds every stream that is stored. Corners of one flat face are
    // equal here only if every morph target keeps them equal.
    let mut weld = Weld::new(vertices.len()).stream(g.vertices())?;
    if !uvs.is_empty() {
        weld = weld.stream(&uvs)?;
    }
    if skin.is_some() {
        weld = weld
            .stream_by(&influences, |i| i.joints)?
            .stream_by(&influences, |i| i.weights)?;
    }
    if target_count != 0 {
        weld = weld.narrow();
    }
    for offsets in targets.iter().flat_map(|(p, n)| [p, n]) {
        weld = match offsets {
            Offsets::PerVertex(v) => weld.stream(v)?,
            Offsets::PerElement(Some(v)) => {
                weld.stream_by(&corners, |&element| v[(element - first) as usize])?
            }
            Offsets::PerElement(None) => weld,
        };
    }
    let kept = weld.run(&mut indices);
    let stored = kept.as_ref().map_or(vertices.len(), Vec::len);
    let mut deltas = Vec::with_capacity(
        stored
            .checked_mul(target_count)
            .context("oversized morph data")?,
    );
    for (positions, normals) in &targets {
        deltas.extend((0..stored).map(|i| {
            let vertex = kept.as_ref().map_or(i, |k| k[i] as usize);
            SurfacePoint {
                position: positions.at(vertex, source(vertex)),
                normal: normals.at(vertex, source(vertex)),
            }
        }));
    }
    if let Some(kept) = &kept {
        gather(&mut vertices, kept);
        gather(&mut influences, kept);
        gather(&mut uvs, kept);
    }
    Ok(Primitive {
        node: binding.node,
        envelope: None,
        skin: skin.map(|s| s.index() as u32),
        weight_offset: binding.offset,
        morphs: MorphTargets {
            vertices: stored,
            deltas,
        },
        vertices,
        indices,
        influences,
        uvs,
        material: p.material().index().map(|_| {
            let m = p.material();
            let pbr = m.pbr_metallic_roughness();
            PrimitiveMaterial {
                name: m.name().unwrap_or_default().into(),
                base_color: pbr.base_color_factor(),
                roughness: pbr.roughness_factor().clamp(0.0, 1.0),
                metalness: pbr.metallic_factor().clamp(0.0, 1.0),
                emissive: {
                    let strength = m.emissive_strength().unwrap_or(1.0);
                    m.emissive_factor().map(|c| c * strength)
                },
                double_sided: m.double_sided(),
            }
        }),
    })
}
