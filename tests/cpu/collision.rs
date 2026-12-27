#![cfg(feature = "collision")]
use anyhow::{Context, Result};
use vela::{collision::Sphere, geometry::Vertex, prelude::*};

#[test]
fn transformed_mesh_rejects_box_false_positives_and_preserves_triangle_ids() -> Result<()> {
    let mesh = Geometry::new(
        [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X * 4.]
            .map(|p| Vertex::new(p, Vec3::Z))
            .into(),
        vec![3, 3, 3, 0, 1, 2],
    )?;
    let world =
        Affine3A::from_scale_rotation_translation(Vec3::new(2., 3., 0.25), Quat::IDENTITY, Vec3::Z);
    let geometries = [
        #[cfg(feature = "virtual-geometry")]
        mesh.clustered(1)?,
        mesh,
    ];
    for geometry in geometries {
        let sphere = Sphere {
            center: Vec3::new(0.5, 0.5, 1.25),
            radius: 0.5,
        };
        let hit = geometry
            .contact_sphere(world, sphere)
            .context("expected triangle contact")?;
        assert_eq!(hit.triangle, 1);
        assert!(hit.point.abs_diff_eq(Vec3::new(0.5, 0.5, 1.), 1e-5));
        assert!(hit.contact.normal.abs_diff_eq(Vec3::Z, 1e-5));
        assert!((hit.contact.depth - 0.25).abs() < 1e-5);
        assert!(
            geometry
                .contact_sphere(
                    world,
                    Sphere {
                        center: Vec3::new(2., 3., 1.),
                        ..sphere
                    }
                )
                .is_none()
        );
        assert!(
            geometry
                .contact_sphere(
                    world,
                    Sphere {
                        center: Vec3::new(8., 0., 1.),
                        ..sphere
                    }
                )
                .is_none()
        );
    }
    Ok(())
}
