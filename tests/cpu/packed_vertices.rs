use vela::{
    cloud::f32_to_f16,
    geometry::{
        GeometryError,
        packed::{pack_normals, pack_positions, pack_uvs},
    },
};

#[test]
fn blocks_and_tails_match_scalar_encoding() -> Result<(), GeometryError> {
    let values: [[f32; 3]; 19] = std::array::from_fn(|i| {
        let x = (i as f32 - 9.) * 0.25;
        [x, -x, x * 0.375]
    });
    let uv = [
        [-0., 0.],
        [1.0004883, 1.0014648],
        [65504., -65520.],
        [2_f32.powi(-24), 2_f32.powi(-25)],
        [-0.25, 8.5],
    ];
    let pairs: [_; 19] = std::array::from_fn(|i| uv[i % uv.len()]);
    for len in 0..=values.len() {
        let mut p = [[9; 4]; 21];
        let mut n = [[9; 4]; 21];
        let mut t = [[9; 2]; 21];
        let src = &values[..len];
        pack_positions(&mut p[1..1 + len], src, [-1., -2., 0.], [2., 4., 0.])?;
        pack_normals(&mut n[1..1 + len], src)?;
        pack_uvs(&mut t[1..1 + len], &pairs[..len])?;
        for (i, &[x, y, z]) in src.iter().enumerate() {
            assert_eq!(
                p[i + 1],
                [
                    ((x + 1.) * 32767.5).round() as u16,
                    ((y + 2.) * 16383.75).round() as u16,
                    0,
                    0
                ]
            );
            let snorm = |v: f32| (v.clamp(-1., 1.) * 127.).round() as i8;
            assert_eq!(n[i + 1], [snorm(x), snorm(y), snorm(z), 0]);
            assert_eq!(t[i + 1], pairs[i].map(f32_to_f16));
        }
        for i in [0, len + 1] {
            assert_eq!((p[i], n[i], t[i]), ([9; 4], [9; 4], [9; 2]));
        }
    }
    Ok(())
}

#[test]
fn invalid_inputs_leave_output_untouched() {
    let mut p = [[7; 4]; 8];
    let mut n = [[7; 4]; 8];
    let mut t = [[7; 2]; 8];
    let points = [[1.; 3]; 8];
    for extent in [-1., f32::NAN, f32::INFINITY, f32::MIN_POSITIVE] {
        assert_eq!(
            pack_positions(&mut p, &points, [0.; 3], [extent; 3]),
            Err(GeometryError::InvalidDimension)
        );
    }
    assert!(pack_positions(&mut p, &points, [f32::NAN; 3], [1.; 3]).is_err());
    assert!(pack_positions(&mut p, &points[..7], [0.; 3], [1.; 3]).is_err());
    assert!(pack_normals(&mut n, &points[..7]).is_err());
    assert!(pack_uvs(&mut t, &[[0.; 2]; 9]).is_err());
    assert_eq!((p, n, t), ([[7; 4]; 8], [[7; 4]; 8], [[7; 2]; 8]));
}
