//! Paired GPU measurements for the lighting examples.
use anyhow::Result;
use vela::devtools::{Value, json};

pub const TURNS: u32 = 8;
pub const WARMUP: u32 = 12;

/// Each pair gets the same number of measured draws in both modes. Poll even the
/// warmup draws so their timestamps cannot leak into the measured samples.
pub fn measure_pair<D>(
    demo: &mut D,
    frames: u32,
    mut switch: impl FnMut(&mut D, bool) -> Result<()>,
    mut draw: impl FnMut(&mut D) -> Result<[Option<f64>; 3]>,
) -> Result<[Value; 2]> {
    let mut samples: [[Vec<f64>; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::with_capacity(frames as usize)));
    for turn in 0..TURNS.min(frames) {
        let count = frames / TURNS + u32::from(turn < frames % TURNS);
        for (enabled, mode) in [false, true].into_iter().zip(&mut samples) {
            switch(demo, enabled)?;
            for _ in 0..WARMUP {
                draw(demo)?;
            }
            for _ in 0..count {
                for (list, ms) in mode.iter_mut().zip(draw(demo)?) {
                    list.extend(ms);
                }
            }
        }
    }
    Ok(samples.map(|mode| {
        let [prepass, lighting, total] = mode.map(|mut list| {
            list.sort_unstable_by(f64::total_cmp);
            list.get(list.len() / 2).copied()
        });
        json!({ "prepass_ms": prepass, "lighting_ms": lighting, "gpu_ms": total })
    }))
}
