use std::io::Write;
use vela::gpu::wgpu as w;

/// Blocking capture at the end of a run. Requires an RGBA8 sRGB COPY_SRC texture.
pub fn save(
    device: &w::Device,
    queue: &w::Queue,
    color: &w::Texture,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let size = color.size();
    let (width, height) = (size.width, size.height);
    let mut encoder = device.create_command_encoder(&Default::default());
    let align = w::COPY_BYTES_PER_ROW_ALIGNMENT;
    let stride = (width * 4).next_multiple_of(align);
    let readback = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: stride as u64 * height as u64,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        color.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &readback,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        size,
    );
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(w::MapMode::Read, move |r| send.send(r).unwrap());
    device.poll(w::PollType::wait_indefinitely())?;
    recv.recv()??;
    let bytes = readback.slice(..).get_mapped_range()?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(out, "P6\n{width} {height}\n255\n")?;
    for row in bytes.chunks_exact(stride as usize) {
        for px in row[..width as usize * 4].as_chunks::<4>().0 {
            out.write_all(&px[..3])?
        }
    }
    out.flush()?;
    drop(bytes);
    readback.unmap();
    println!("wrote {path}");
    Ok(())
}
