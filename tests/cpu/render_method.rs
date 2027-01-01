//! Unit invariants for `RenderMethod`, typed `RenderMethodConfig`, and real-time cycling.
#![cfg(any(feature = "csm", feature = "hdr"))]

use vela::lighting::{
    ForwardPlusConfig, HybridConfig, HybridResolve, HybridTuning, RenderMethod, RenderMethodConfig,
    RenderMethodStats,
};

#[test]
fn render_method_roundtrips_keys_and_cycles_cleanly() {
    let all = RenderMethod::all_available();
    assert!(all.contains(&RenderMethod::Hybrid));
    assert_eq!(RenderMethod::default(), RenderMethod::Hybrid);

    #[cfg(feature = "render-forward-plus")]
    {
        assert!(all.contains(&RenderMethod::ForwardPlus));
        assert_eq!(all.len(), 2);
    }
    #[cfg(not(feature = "render-forward-plus"))]
    {
        assert_eq!(all, &[RenderMethod::Hybrid]);
    }

    for (i, &method) in all.iter().enumerate() {
        assert_eq!(RenderMethod::from_key(method.key()), Some(method));
        assert!(!method.label().is_empty());
        assert!(method.uses_hdr_pipeline());
        assert_eq!(method.next(), all[(i + 1) % all.len()]);
        assert_eq!(method.prev(), all[(i + all.len() - 1) % all.len()]);
        assert_eq!(method.next().prev(), method);
    }

    assert_eq!(RenderMethod::Hybrid.key(), "hybrid");
    for alias in ["hybrid", "hybrid-exact", "exact", "default"] {
        assert_eq!(RenderMethod::from_key(alias), Some(RenderMethod::Hybrid));
    }
    let _ = RenderMethod::Hybrid.needs_hdr_scratch();

    #[cfg(feature = "render-forward-plus")]
    {
        assert_eq!(RenderMethod::ForwardPlus.key(), "forward-plus");
        assert!(RenderMethod::ForwardPlus.needs_hdr_scratch());
        for alias in ["forward-plus", "forward+", "fp", "forward_plus"] {
            assert_eq!(
                RenderMethod::from_key(alias),
                Some(RenderMethod::ForwardPlus)
            );
        }
    }
    #[cfg(not(feature = "render-forward-plus"))]
    {
        assert_eq!(RenderMethod::from_key("forward-plus"), None);
    }

    assert_eq!(RenderMethod::from_key("nonexistent-method"), None);
}

#[test]
fn render_method_config_defaults_are_sane() {
    let cfg = RenderMethodConfig::default();
    assert_eq!(cfg.hybrid, HybridConfig::default());
    assert_eq!(cfg.forward_plus, ForwardPlusConfig::default());
    assert!(cfg.forward_plus.z_prepass);
    assert_eq!(cfg.forward_plus.msaa_samples, 1);
    assert_eq!(cfg.hybrid.tuning, HybridTuning::Auto);
    assert_eq!(cfg.hybrid.resolve, HybridResolve::Auto);
    assert!(!cfg.hybrid.enable_solid_hsr);
    assert!(cfg.hybrid.ssr_roughness_cutoff > 0.0 && cfg.hybrid.ssr_roughness_cutoff <= 1.0);

    let resolves = [
        HybridResolve::Auto,
        HybridResolve::Fragment,
        HybridResolve::Compute,
    ];
    assert_eq!(HybridResolve::default(), resolves[0]);
    assert_ne!(resolves[1], resolves[2]);

    let tunings = [
        HybridTuning::Auto,
        HybridTuning::Tiled,
        HybridTuning::Discrete,
    ];
    assert_eq!(HybridTuning::default(), tunings[0]);
    assert_ne!(tunings[1], tunings[2]);

    let stats = RenderMethodStats::default();
    assert_eq!(stats.method, RenderMethod::Hybrid);
    assert!(!stats.used_hdr_scratch);
    assert!(!stats.used_tile_compute);
    assert!(!stats.used_solid_hsr);
    assert_eq!(stats.msaa_samples, 0);
    assert_eq!(stats.gbuffer_bytes_per_px, 0);
}
