//! Keep terrain features resident. Advection only moves four source planes,
//! never rendered pixels. The host receives packed RGBA8 voxels, not FP16.
#[path = "../../../examples/shared/weather/protocol.rs"]
pub mod protocol;
pub mod transport;

use crate::{Case, Model};
use anyhow::{Context, Result, ensure};
use half::{f16, slice::HalfFloatSliceExt};
use protocol::{COMMAND, INPUTS, Layout, MOVING, OFFSETS, Update};
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
    time::Instant,
};

/// Integer translations on a torus. A row needs at most two contiguous copies.
pub fn advect(src: &[f16], dst: &mut [f16], side: usize, offset: [i32; 2]) {
    let [x, z] = offset.map(|v| v.rem_euclid(side as i32) as usize);
    for (row, into) in dst.chunks_exact_mut(side).enumerate() {
        let start = ((row + z) % side) * side;
        let (left, right) = src[start..start + side].split_at(x);
        into[..right.len()].copy_from_slice(right);
        into[right.len()..].copy_from_slice(left);
    }
}

/// The four rows of scratch space fit in L1 even at high resolution.
pub fn pack(values: &[f16], rgba: &mut [u8], rows: &mut [f32], side: usize) -> Result<()> {
    let pixels = side
        .checked_mul(side)
        .context("weather side length overflow")?;
    let stride = pixels
        .checked_mul(4)
        .context("weather layer stride overflow")?;
    ensure!(
        side > 0
            && values.len() == rgba.len()
            && values.len().is_multiple_of(stride)
            && rows.len() >= 4 * side,
        "wrong weather result size"
    );
    for (planes, layer) in values
        .chunks_exact(stride)
        .zip(rgba.chunks_exact_mut(stride))
    {
        for (y, output) in layer.chunks_exact_mut(4 * side).enumerate() {
            for (src, row) in planes.chunks_exact(pixels).zip(rows.chunks_exact_mut(side)) {
                src[y * side..(y + 1) * side].convert_to_f32_slice(row);
            }
            ensure!(
                rows[..4 * side].iter().all(|v| v.is_finite()),
                "non-finite weather output on row {y}"
            );
            let (r, rest) = rows.split_at(side);
            let (g, rest) = rest.split_at(side);
            let (b, a) = rest.split_at(side);
            for (x, pixel) in output.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *pixel = [r[x], g[x], b[x], a[x]].map(|v| (v * 255.0 + 0.5) as u8);
            }
        }
    }
    Ok(())
}

pub fn stream(mut model: Model, case: &Case, env: &ort::environment::Environment) -> Result<()> {
    let preset = case.weather_preset.context("missing weather preset")?;
    let [1, channels, height, width] = *model.shape else {
        anyhow::bail!("expected one weather image");
    };
    let layout = Layout::new(preset, u32::try_from(width)?)?;
    let (out, _) = crate::tensor(model.session.outputs())?;
    ensure!(
        channels == INPUTS as i64
            && height == width
            && *out == [1, i64::from(layout.layers * 4), height, width],
        "wrong weather model shape"
    );
    let mut lighting = case
        .transport
        .as_ref()
        .map(|path| transport::Transport::new(env, case, path, layout))
        .transpose()?;
    let layout = if let Some(pass) = &lighting {
        layout.with_transport(pass.ambient, pass.fog.is_some())?
    } else {
        layout
    };
    let side = layout.side as usize;
    let pixels = side * side;
    let mut input = vec![f16::ZERO; pixels * INPUTS];
    let mut file = File::open(&case.input)?;
    ensure!(
        file.metadata()?.len() == size_of_val(&*input) as u64,
        "wrong weather input size"
    );
    file.read_exact(bytemuck::cast_slice_mut(&mut input))?;
    if let Some(pass) = &mut lighting {
        pass.set_ground(&input[..pixels]);
    }
    let origin = input[MOVING * pixels..(MOVING + OFFSETS) * pixels].to_vec();
    let mut image = vec![0; layout.bytes()];
    let mut rows = vec![0.0; 4 * side];
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    let endpoint = case.selection.endpoint.as_ref().map(|d| d.kind.as_str());
    let target = match (case.selection.coreml_cpu, endpoint) {
        (true, _) | (_, None | Some("CPU")) => protocol::CPU,
        (_, Some("NPU")) => protocol::NPU,
        (_, Some("GPU")) => protocol::GPU,
        _ => anyhow::bail!("unsupported weather target: {endpoint:?}"),
    };
    writer.write_all(&target)?;
    writer.write_all(layout.header().as_flattened())?;
    // The client needs the layout before it can send the first transport view.
    writer.flush()?;
    loop {
        let started = Instant::now();
        let outputs = model.predict(&input)?;
        let mut model_ms = started.elapsed().as_secs_f64() * 1e3;
        let (_, values) = outputs[0].try_extract_tensor::<f16>()?;
        // Keep the first session's preallocated FP16 output alive across
        // camera and lighting updates. Never round-trip it through RGBA8.
        let mut update = Update::Full;
        loop {
            if let Some(pass) = &mut lighting {
                pass.gather(values, &mut reader, update)?;
                let (materials, transport) = image.split_at_mut(8 * pixels);
                if update == Update::Full {
                    pack(&values[..materials.len()], materials, &mut rows, side)?;
                }
                model_ms += pass.predict(transport, &mut rows, update)?;
            } else {
                pack(values, &mut image, &mut rows, side)?;
            }
            writer.write_all(&model_ms.to_le_bytes())?;
            writer.write_all(&image[update.bytes(layout)])?;
            writer.flush()?;
            if reader.fill_buf()?.is_empty() {
                return Ok(());
            }
            if !layout.split {
                break;
            }
            update = Update::read(&mut reader)?;
            if update == Update::Full {
                break;
            }
            model_ms = 0.;
        }
        drop(outputs);
        let mut words = [[0; 4]; COMMAND / 4];
        reader.read_exact(words.as_flattened_mut())?;
        let (offsets, climate) = words.split_at(OFFSETS * 2);
        let (drifting, scalars) = input[MOVING * pixels..].split_at_mut(OFFSETS * pixels);
        for ((src, dst), xy) in origin
            .chunks_exact(pixels)
            .zip(drifting.chunks_exact_mut(pixels))
            .zip(offsets.as_chunks::<2>().0)
        {
            advect(src, dst, side, xy.map(i32::from_le_bytes));
        }
        for (plane, &word) in scalars.chunks_exact_mut(pixels).zip(climate) {
            let value = f32::from_le_bytes(word);
            ensure!((0.0..=1.0).contains(&value), "invalid weather control");
            plane.fill(f16::from_f32(value));
        }
    }
}
