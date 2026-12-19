use crate::support;
use anyhow::{Context, Result};
use vela::{devtools::Inspector, wgpu as w};

#[test]
fn surface_readback_handles_padding_swizzle_and_simd_tail() -> Result<()> {
    let Some(lease) = support::lease() else {
        return Ok(());
    };
    let (device, queue, _pipelines) = lease.open()?;
    let inspector = Inspector::new(1);
    let hub = inspector.hub();
    let size = w::Extent3d {
        width: 641,
        height: 2,
        depth_or_array_layers: 1,
    };
    let input: Vec<u8> = (0..641 * 2).flat_map(|i| [i as u8, 11, 23, 255]).collect();
    for format in [
        w::TextureFormat::Bgra8UnormSrgb,
        w::TextureFormat::Rgba8UnormSrgb,
    ] {
        let texture = device.create_texture(&w::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::COPY_SRC | w::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &input,
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(641 * 4),
                rows_per_image: None,
            },
            size,
        );
        let mut stream = hub.media.subscribe(1, 0)?;
        inspector.capture_surface(&device, &queue, &texture);
        let frame = stream.next_frame()?;
        let image = frame.image.as_ref().context("pixels")?;
        assert_eq!(image.rgb.len(), 641 * 2 * 3);
        for (i, &pixel) in image.rgb.as_chunks::<3>().0.iter().enumerate() {
            let expected = if format == w::TextureFormat::Bgra8UnormSrgb {
                [23, 11, i as u8]
            } else {
                [i as u8, 11, 23]
            };
            assert_eq!(pixel, expected);
        }
        assert_eq!(support::lock(&inspector.staging).len(), 1);
    }
    Ok(())
}
