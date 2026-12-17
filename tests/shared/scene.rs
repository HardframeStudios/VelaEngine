//! Scene helpers used by the `cpu` and the `threads` binary.
use vela::prelude::*;

/// Deterministic values in `[-1, 1)` for the kernel and table contracts.
pub fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) * (1.0 / 8388608.0) - 1.0
}

/// What a view must contain, recomputed from the scene without any retained state.
pub fn reference_view(
    scene: &Scene,
    list: &RenderList,
) -> Option<Vec<(Object, vela::view::Instance)>> {
    let [x, y, z, w] = list
        .view_projection()
        .transpose()
        .to_cols_array_2d()
        .map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    let mut rows = Vec::new();
    for (id, mesh) in scene.iter::<Mesh>() {
        let world = scene.world_matrix(id)?;
        if scene.is_visible(id)
            && world.is_finite()
            && world.matrix3.determinant() != 0.
            && vela::view::in_frustum(mesh.bounds().transformed(world), &planes)
        {
            rows.push((id, vela::view::Instance::new(world, mesh.material)));
        }
    }
    Some(rows)
}

pub fn hills(n: u32) -> anyhow::Result<Geometry> {
    Ok(Geometry::surface(n, n, |u, v| {
        let (x, z) = ((u - 0.5) * 40., (v - 0.5) * 40.);
        Vertex::new(Vec3::new(x, (x * 0.4).sin() + (z * 0.3).cos(), z), Vec3::Y)
    })?)
}
