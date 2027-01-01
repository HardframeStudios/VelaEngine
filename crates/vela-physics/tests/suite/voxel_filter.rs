use glam::{Vec3, Vec3A};
use vela_physics::{Aabb, Collider, Filter, PlanePatchCache, Shape, SpatialWorld};

#[test]
pub fn voxel_cache_synced_queries_follow_filter_changes() {
    let mut world = SpatialWorld::new(Vec::default());
    world.dynamic.push(Collider::new(
        1,
        Shape::Box(Aabb {
            center: Vec3::new(0., -0.1, 0.),
            half: Vec3::new(1., 0.1, 1.),
        }),
    ));
    let p = Vec3::new(0., 0.05, 0.);
    let mut cache = PlanePatchCache::default();
    let all = Filter::default();
    let ignore = Filter {
        ignore: Some(1),
        ..all
    };
    let none = Filter { layers: 0, ..all };
    for (sync, query) in [
        (all, all),
        (all, ignore),
        (all, none),
        (ignore, all),
        (none, all),
    ] {
        cache.sync_dynamic(&world, sync);
        let expected = query.accepts(&world.dynamic[0]);
        let support = cache.support_for_sphere_synced(&world, query, Vec3A::from(p), 0.1, 0.55);
        assert_eq!(support.is_some(), expected);
        let hits = cache.resolve_sphere_synced(&world, query, p, p, 0.1).hits;
        assert_eq!(hits > 0, expected);
    }
}
