//! cargo run --release --example garden
mod common;
use common::*;
use vela::{prelude::*, software::ShadowMap};
fn main() -> Result<()> {
    let mut garden = Garden::new()?;
    garden.step(std::time::Duration::ZERO, 960, 600)?;
    let mut shadow = ShadowMap::new(SHADOW)?;
    shadow.update(&garden.shadows);
    let mut canvas = Canvas::new(960, 600)?;
    canvas.render_lit(&garden.view, garden.light, CLEAR, Some(&shadow));
    canvas.write_ppm(std::fs::File::create("garden.ppm")?)?;
    println!(
        "garden.ppm: {:?}, {} draws",
        garden.view.stats(),
        garden.view.batches().len()
    );
    Ok(())
}
