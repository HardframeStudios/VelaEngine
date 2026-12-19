use crate::support;
use anyhow::{Context, Result};
use vela::{
    fluid::Liquid,
    gpu::{liquid::LiquidPass, wgpu as w},
    prelude::*,
};

#[test]
fn retiring_the_last_spray_preserves_the_bulk_layer() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let mut pass = LiquidPass::new(
        &device,
        w::TextureFormat::Rgba8UnormSrgb,
        w::Extent3d::default(),
        3,
    )
    .context("liquid pass")?;
    let view = RenderList::new();
    let mut bulk = Liquid::new(1, 0.5).context("bulk")?;
    let mut spray = Liquid::new(2, 0.1).context("spray")?;
    bulk.ball(Vec3::NEG_Z, 0., Vec3::ZERO, 0);
    for p in [Vec3::ZERO, Vec3::X * 0.1] {
        spray.ball(p, 0., Vec3::ZERO, 1);
    }
    spray.refresh_neighbors();
    assert_eq!(spray.pairs.len(), 1);
    assert!(pass.upload_layers(&queue, &view, &[&spray, &bulk]));
    assert_eq!(pass.instances.len(), 3);

    // Partial compaction still requires fresh pairs; a fully retired layer does not.
    spray.parcels.truncate(1);
    assert!(!pass.upload_layers(&queue, &view, &[&bulk, &spray]));
    assert!(pass.instances.is_empty());
    spray.parcels.clear();
    for layers in [[&spray, &bulk], [&bulk, &spray]] {
        assert!(pass.upload_layers(&queue, &view, &layers));
        assert_eq!(pass.instances.len(), 1);
    }
    Ok(())
}
