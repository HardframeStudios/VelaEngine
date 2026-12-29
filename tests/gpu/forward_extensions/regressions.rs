use super::*;

#[test]
fn fixed_projection_and_material_coverage() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;

    let (mut scene, cam) = shadow_scene()?;

    let format = w::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(&device, format, 256);
    renderer.enable_shadow_cache(ShadowCache::new());
    let color = support::target(&device, format, [128, 128]);
    let view = color.create_view(&Default::default());
    renderer.render(&queue, &mut scene, cam, &view)?;
    let fixed =
        vela::gpu::compute_auto_shadow_frustum(&renderer.list, Vec3::new(3.0, 6.0, 3.0), 7.0, 256)
            .ok_or_else(|| anyhow::anyhow!("missing light frustum"))?;
    renderer.enable_shadow_cache(ShadowCache::new().with_fixed_light_vp(fixed.view_projection));
    renderer.render(&queue, &mut scene, cam, &view)?;
    let first = support::read_pixels(&device, &queue, &color)?;
    renderer.render(&queue, &mut scene, cam, &view)?;
    let second = support::read_pixels(&device, &queue, &color)?;
    assert_eq!(
        renderer.shadow_list.view_projection(),
        fixed.view_projection
    );
    assert_eq!(changed_pixels(&first, &second), 0);
    assert!(renderer.shadow_cache.is_some_and(
        |cache| cache.hits == 1 && (cache.texel_per_w - fixed.texel_per_w).abs() < 1e-6
    ));
    #[cfg(all(feature = "pbr-glass", feature = "texture-rgba8"))]
    {
        use vela::{
            gpu::pbr::PbrPipelines,
            texture::{AlphaMode, MaterialTable, PbrMaterial},
        };
        renderer.enable_shadow_cache(ShadowCache::new());
        renderer.render(&queue, &mut scene, cam, &view)?;
        let glass = PbrMaterial {
            alpha: AlphaMode::Glass,
            opacity: 0.2,
            ..Default::default()
        };
        let table = MaterialTable::new(
            white_maps(&device, &queue)?,
            [PbrMaterial::default(), glass],
        );
        renderer.attach_materials(table, PbrPipelines::new(&device, format))?;
        let mut diffs = [0; 2];
        for (index, diff) in diffs.iter_mut().enumerate() {
            if index == 1 {
                let pbr = renderer
                    .pbr
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing PBR"))?;
                assert!(pbr.set_material(&queue, 1, PbrMaterial::default()));
            }
            renderer.render(&queue, &mut scene, cam, &view)?;
            let cached = support::read_pixels(&device, &queue, &color)?;
            renderer.bump_shadow_caster_revision();
            renderer.render(&queue, &mut scene, cam, &view)?;
            *diff = changed_pixels(&cached, &support::read_pixels(&device, &queue, &color)?);
        }
        assert_eq!(diffs, [0, 0]);
    }
    Ok(())
}

fn changed_pixels(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .filter(|(p, q)| p != q)
        .count()
}
