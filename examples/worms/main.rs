//! cargo run --release --example worms
//! Move to lure, click to scatter, right-drag to orbit, wheel to zoom.
//! A resumes the tour, Space pauses, H toggles the HUD, R resets.
//! --frames 120 --burst 60 --no-hud --output '/tmp/worms-{frame}.ppm'
#[path = "../garden_sim/report.rs"]
pub mod report;

use anyhow::Result;
use vela::{crawlers::Habitat, glam::Vec3A, physics::crawlers::Block};

fn main() -> Result<()> {
    let dock = Block::new([-3.45, -0.65], [1.26, 1.35], 1.05);
    let pier = Block::new([2.8, -1.2], [0.52; 2], 2.16);
    let scene = Habitat {
        blocks: vec![
            dock,
            pier,
            Block::new([5.4, 2.65], [0.96, 0.64], 0.62),
            Block::new([-0.35, -4.4], [1.7, 0.56], 1.52),
        ],
        route: vec![
            Vec3A::ZERO,
            dock.top(),
            Vec3A::new(-0.5, 0., -2.3),
            pier.top(),
            Vec3A::new(3.4, 0., 0.6),
            Vec3A::new(-0.9, 0., 1.65),
        ],
        ..Default::default()
    };
    let title = "Vela / Worms   ·   Containment";
    if let Some(run) = scene.run(title, [1600, 900], std::env::args().skip(1))? {
        report::save_section(report::SaveRequest {
            info: &run.info,
            resolution: run.resolution,
            key: "worms",
            payload: run.payload,
            explicit_path: None,
            save_auto: true,
        })?;
    }
    Ok(())
}
