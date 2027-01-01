//! Binary stdio for the optional Garden post effect. Only the worker loads
//! native libraries. One fixed RGBA8 input and one RGBA16F output per job.
use crate::Model;
use anyhow::{Result, ensure};
use half::f16;
use std::io::{self, BufRead, Read, Write};

pub const WIDTH: usize = 320;
pub const HEIGHT: usize = 180;
pub const PIXELS: usize = WIDTH * HEIGHT;

pub fn stream(mut model: Model) -> Result<()> {
    let (out, _) = crate::tensor(model.session.outputs())?;
    ensure!(
        model.shape == out && *out == [1, 3, HEIGHT as i64, WIDTH as i64],
        "SCI requires FP16 RGB [1,3,180,320] input and illumination output"
    );
    let mut source = vec![[0u8; 4]; PIXELS];
    let mut input = vec![f16::ZERO; PIXELS * 3];
    let mut image = vec![[f16::ONE; 4]; PIXELS];
    let table: [_; 256] = std::array::from_fn(|i| f16::from_f32(i as f32 / 255.0));
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    // Do the first prediction and validate the endpoints before acknowledging.
    model.predict(&input)?;
    writer.write_all(b"SCI1")?;
    writer.flush()?;
    while !reader.fill_buf()?.is_empty() {
        reader.read_exact(bytemuck::cast_slice_mut(&mut source))?;
        for (c, plane) in input.as_chunks_mut::<PIXELS>().0.iter_mut().enumerate() {
            for (dst, rgba) in plane.iter_mut().zip(&source) {
                *dst = table[usize::from(rgba[c])];
            }
        }
        let outputs = model.predict(&input)?;
        let (_, light) = outputs[0].try_extract_tensor::<f16>()?;
        for (c, plane) in light.as_chunks::<PIXELS>().0.iter().enumerate() {
            for (rgba, value) in image.iter_mut().zip(plane) {
                rgba[c] = *value;
            }
        }
        writer.write_all(bytemuck::cast_slice(&image))?;
        writer.flush()?;
    }
    Ok(())
}
