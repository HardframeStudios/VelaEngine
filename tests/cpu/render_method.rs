//! Unit invariants for `RenderMethod`, typed `RenderMethodConfig`, and real-time cycling.
#![cfg(any(feature = "csm", feature = "hdr"))]

use vela::lighting::{HybridQuality, RenderMethod, RenderMethodConfig};

#[test]
fn render_method_roundtrips_keys_and_cycles_cleanly() {
    let all = RenderMethod::all_available();
    assert!(all.contains(&RenderMethod::ForwardLdr));
    assert!(all.contains(&RenderMethod::VisibilityPrepass));
    assert_eq!(RenderMethod::default(), RenderMethod::VisibilityPrepass);

    for (i, &method) in all.iter().enumerate() {
        assert_eq!(RenderMethod::from_key(method.key()), Some(method));
        assert!(!method.label().is_empty());
        assert_eq!(method.next(), all[(i + 1) % all.len()]);
        assert_eq!(method.prev(), all[(i + all.len() - 1) % all.len()]);
        assert_eq!(method.next().prev(), method);
    }

    assert_eq!(
        RenderMethod::from_key("default"),
        Some(RenderMethod::VisibilityPrepass)
    );
    assert_eq!(
        RenderMethod::from_key("ldr"),
        Some(RenderMethod::ForwardLdr)
    );
    assert_eq!(RenderMethod::from_key("nonexistent-method"), None);
    assert!(!RenderMethod::ForwardLdr.uses_hdr_pipeline());
    assert!(RenderMethod::VisibilityPrepass.uses_hdr_pipeline());
}

#[test]
fn render_method_config_defaults_are_sane() {
    let cfg = RenderMethodConfig::default();
    assert!(cfg.forward_plus.depth_prepass);
    assert_eq!(cfg.forward_plus.msaa_samples, 1);
    assert!(cfg.deferred_tiled.use_25d_mask);
    assert!(cfg.deferred_tiled.max_tile_lights > 0);
    assert!(cfg.vis_compute.split_fast_opaque);
    assert!(cfg.coarse_vrs.normal_dot_threshold > 0.9);
    assert!(cfg.sw_raster.max_cluster_pixels > 0.0);
    assert!(cfg.true_vis.analytic_derivatives);
    assert_eq!(cfg.hybrid.quality, HybridQuality::Balanced);
    assert!(cfg.hybrid.min_sw_dag_tiles > 0);
    assert!(cfg.hybrid.min_sw_flat_clusters > 0);
}
