//! Transforms of glTF nodes.
use crate::{Warning, WarningKind};
use anyhow::{Result, ensure};
use gltf::{Node, scene::Transform};
use vela::glam::{Mat3, Quat, Vec3, Vec4};

pub fn node_rotation(q: [f32; 4]) -> Result<Quat> {
    let q = Quat::from_array(q);
    ensure!(
        (q.length_squared() - 1.).abs() <= 0.016,
        "invalid node rotation"
    );
    Ok(q.normalize())
}

/// Translation, rotation and scale of a node.
pub fn node_transform(n: &Node<'_>) -> Result<(Vec3, Quat, Vec3)> {
    let transform = n.transform();
    if let Transform::Matrix { matrix } = &transform {
        let axes = [0, 1, 2].map(|i| Vec3::from_slice(&matrix[i]));
        if is_flat(axes) {
            let (rotation, scale) = decompose(axes)?;
            return Ok((Vec3::from_slice(&matrix[3]), rotation, scale));
        }
    }
    let (translation, rotation, scale) = transform.decomposed();
    Ok((translation.into(), node_rotation(rotation)?, scale.into()))
}

/// [`node_transform`] that scales a rotation of another length than one, with a warning. A rotation
/// of length 0 turns nothing.
pub fn node_transform_with_warnings(
    n: &Node<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<(Vec3, Quat, Vec3)> {
    if let Transform::Decomposed {
        translation,
        rotation,
        scale,
    } = n.transform()
        && node_rotation(rotation).is_err()
    {
        let q = Vec4::from_array(rotation);
        ensure!(
            q.is_finite(),
            "node rotation that is no finite number: {rotation:?}"
        );
        warnings.push(Warning::new(
            WarningKind::Node,
            format!("node {}", n.index()),
            format!("rotation of length {} instead of 1", q.length()),
        ));
        let q = q.try_normalize().map_or(Quat::IDENTITY, Quat::from_vec4);
        return Ok((translation.into(), q, scale.into()));
    }
    node_transform(n)
}

/// Whether an axis is too short to divide by its length.
pub fn is_flat(axes: [Vec3; 3]) -> bool {
    axes.iter().any(|a| !a.length_squared().is_normal())
}

/// Rotation and scale with `rotation * scale == axes`, for any orthogonal axes.
///
/// An axis of length zero has no direction. It gets one perpendicular to the
/// others and the scale zero, so the product is still exactly the matrix. A
/// reflection negates the scale of X, which keeps the -Z that lights look along.
pub fn decompose(axes: [Vec3; 3]) -> Result<(Quat, Vec3)> {
    let mut scale = axes.map(|a| {
        // Squares of short axes underflow, so measure relative to the longest side.
        let side = a.abs().max_element();
        if side > 0. {
            (a / side).length() * side
        } else {
            0.
        }
    });
    ensure!(
        axes.iter().all(|a| a.is_finite()) && scale.iter().all(|s| s.is_finite()),
        "non-finite node matrix"
    );
    let unit = |i: usize| (scale[i] > 0.).then(|| (axes[i] / scale[i]).normalize());
    let [x, y, z] = match [unit(0), unit(1), unit(2)] {
        [Some(x), Some(y), Some(z)] => {
            if x.cross(y).dot(z) < 0. {
                scale[0] = -scale[0];
                [-x, y, z]
            } else {
                [x, y, z]
            }
        }
        [None, Some(y), Some(z)] => [y.cross(z), y, z],
        [Some(x), None, Some(z)] => [x, z.cross(x), z],
        [Some(x), Some(y), None] => [x, y, x.cross(y)],
        [Some(x), None, None] => {
            let y = x.any_orthonormal_vector();
            [x, y, x.cross(y)]
        }
        [None, Some(y), None] => {
            let z = y.any_orthonormal_vector();
            [y.cross(z), y, z]
        }
        [None, None, Some(z)] => {
            let x = z.any_orthonormal_vector();
            [x, z.cross(x), z]
        }
        [None, None, None] => Vec3::AXES,
    };
    let rotation = Quat::from_mat3(&Mat3::from_cols(x, y, z));
    Ok((node_rotation(rotation.to_array())?, scale.into()))
}
