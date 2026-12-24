//! Offline glTF/GLB → .vanim. Keep helper nodes, including animated ancestors
//! outside a skin, and map palette entries independently of traversal order.
//! The animation stream stores positions, normals, optional UVs and optional V4
//! primitive materials (`PrimitiveMaterial`), but omits tangents and tangent deltas.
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

pub fn import(bytes: &[u8], root: Option<&Path>) -> Result<AnimationAsset> {
    let (doc, buffers) = crate::gltf::document(bytes, root)?;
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
        let (t, q, s) = node.transform().decomposed();
        joints.push(Joint {
            name: node.name().unwrap_or_default().into(),
            parent,
            rest: Local {
                translation: t.into(),
                rotation: crate::gltf::node_rotation(q)?,
                scale: s.into(),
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
                ensure!(
                    defaults.len() == binding.count && defaults.iter().all(|v| v.is_finite()),
                    "invalid default weights"
                );
                weights.extend_from_slice(defaults);
            } else {
                weights.resize(weights.len() + binding.count, 0.);
            }
            for p in mesh.primitives() {
                meshes.push(primitive(&p, &buffers, binding, node.skin())?);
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
        let inverse_bind = if let Some(a) = skin.inverse_bind_matrices() {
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
        ensure!(
            inverse_bind.iter().all(|m| m.is_finite()),
            "nonfinite inverse bind"
        );
        skins.push(Skin {
            joints,
            inverse_bind,
        });
    }
    let mut clips = Vec::with_capacity(doc.animations().len());
    for anim in doc.animations() {
        let mut tracks = Vec::with_capacity(anim.channels().count());
        for channel in anim.channels() {
            let binding = bindings[channel.target().node().index()];
            append_channel(channel, binding, &buffers, &mut tracks)?;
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
        Property::MorphTargetWeights => {
            numeric && output.dimensions() == Dim::Scalar && binding.count > 0
        }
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
            let weights: Vec<_> = it.into_f32().collect();
            ensure!(
                weights.len().is_multiple_of(binding.count),
                "invalid morph channel"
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
                tracks.push(AnimationTrack::compress(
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
    tracks.push(AnimationTrack::compress(
        channel,
        binding.node,
        kind,
        &times,
        &values,
    )?);
    Ok(())
}

pub fn primitive(
    p: &gltf::Primitive<'_>,
    buffers: &[Cow<'_, [u8]>],
    binding: Binding,
    skin: Option<gltf::Skin<'_>>,
) -> Result<Primitive> {
    let n = p
        .get(&Semantic::Positions)
        .context("missing positions")?
        .count();
    let mut corners = Vec::with_capacity(if p.get(&Semantic::Normals).is_some() {
        0
    } else {
        p.indices().map_or(n, |a| a.count())
    });
    let g = crate::gltf::geometry(p, buffers, Some(&mut corners))?;
    let source = |i: usize| corners.get(i).map_or(i, |&v| v as usize);
    let vertices: Vec<_> = g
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
        let count = s.joints().len();
        let mut set = 0u32;
        type JointSet = (Vec<[u16; 4]>, Vec<[f32; 4]>);
        let mut sets: Vec<JointSet> = Vec::new();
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
            let joints: Vec<_> = reader
                .read_joints(set)
                .context("invalid joints")?
                .into_u16()
                .collect();
            let weights: Vec<_> = reader
                .read_weights(set)
                .context("invalid weights")?
                .into_f32()
                .collect();
            ensure!(
                joints.len() == n && weights.len() == n,
                "missing influences"
            );
            sets.push((joints, weights));
            set += 1;
        }
        ensure!(!sets.is_empty(), "missing JOINTS_0");
        let mut original = Vec::with_capacity(n);
        if sets.len() == 1 {
            let (joints, weights) = &sets[0];
            for (&j, &w) in joints.iter().zip(weights) {
                original.push(
                    Influence {
                        joints: j,
                        weights: w,
                    }
                    .normalized(count)?,
                );
            }
        } else {
            // Auto top-4 influence pruning with duplicate-joint merging & exact renormalization.
            let mut merged: Vec<(u16, f32)> = Vec::with_capacity(sets.len() * 4);
            for v in 0..n {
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
                original.push(Influence { joints, weights }.normalized(count)?);
            }
        }
        influences.extend((0..vertices.len()).map(|i| original[source(i)]));
    }
    let target_count = p.morph_targets().len();
    ensure!(
        target_count == 0 || target_count == binding.count,
        "inconsistent morph count"
    );
    let mut deltas = Vec::with_capacity(
        vertices
            .len()
            .checked_mul(target_count)
            .context("oversized morph data")?,
    );
    for target in p.morph_targets() {
        let start = deltas.len();
        deltas.resize(start + vertices.len(), SurfacePoint::default());
        for (is_normal, accessor) in [(false, target.positions()), (true, target.normals())] {
            let Some(a) = accessor else { continue };
            ensure!(
                a.count() == n && a.data_type() == D::F32 && a.dimensions() == Dim::Vec3,
                "invalid morph data"
            );
            let values: Vec<_> =
                gltf::accessor::Iter::<[f32; 3]>::new(a, |b| Some(&buffers[b.index()]))
                    .context("invalid morph accessor")?
                    .map(Vec3::from)
                    .collect();
            ensure!(
                values.len() == n && values.iter().all(|v| v.is_finite()),
                "invalid morph deltas"
            );
            for (i, d) in deltas[start..].iter_mut().enumerate() {
                if is_normal {
                    d.normal = values[source(i)]
                } else {
                    d.position = values[source(i)]
                }
            }
        }
        // Missing base normals split each triangle into three independent
        // corners. Rebuild the face at unit morph weight in that same order.
        if !corners.is_empty() && target.normals().is_none() {
            for (base, delta) in vertices
                .as_chunks::<3>()
                .0
                .iter()
                .zip(deltas[start..].as_chunks_mut::<3>().0)
            {
                let [a, b, c] = std::array::from_fn(|i| base[i].position + delta[i].position);
                let normal = (b - a).cross(c - a).normalize_or(base[0].normal);
                for (point, offset) in base.iter().zip(delta) {
                    offset.normal = normal - point.normal;
                }
            }
        }
    }
    Ok(Primitive {
        node: binding.node,
        envelope: None,
        skin: skin.map(|s| s.index() as u32),
        weight_offset: binding.offset,
        morphs: MorphTargets {
            vertices: vertices.len(),
            deltas,
        },
        vertices,
        indices: g.indices().to_vec(),
        influences,
        uvs: g.uvs().map(<[[f32; 2]]>::to_vec).unwrap_or_default(),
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
