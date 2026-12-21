//! Lightweight non-blocking Vela DevTools + MCP metrics publisher for `examples/atom.rs`.
use crate::lattice::Crystal;
use vela::{
    devtools::{LiveBridge, LiveTarget},
    gpu::CloudStats,
    prelude::*,
};

pub struct AtomSnapshot<'a> {
    pub scene: &'a Scene,
    pub time: Time,
    pub camera: Object,
    pub view: &'a RenderList,
    pub crystal: &'a Crystal,
    pub logical_particles: u64,
    pub physics_step: u64,
    pub stats: CloudStats,
    pub gpu_ms: Option<f64>,
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

pub fn publish(bridge: &mut LiveBridge, paused: bool, snap: &AtomSnapshot<'_>) {
    let target = LiveTarget {
        scene: snap.scene,
        time: snap.time,
        camera: snap.camera,
        view: snap.view,
        paused,
    };
    bridge.publish(&target, |frame| {
        frame.sample.wall_ms = snap.wall_ms;
        frame.sample.render_ms = snap.gpu_ms.unwrap_or(snap.cpu_ms);
        frame.sample.extract_ms = snap.cpu_ms;
        frame
            .metric("Application", "Atom · FCC crystal + QAVR v3")
            .metric("Backend", "Vela QAVR v3 (wgpu)")
            .metric("Isotope", snap.crystal.element.isotope)
            .metric("Physical atoms", snap.crystal.positions.len())
            .metric("Lattice step", snap.crystal.steps)
            .metric("Temperature (K)", snap.crystal.temperature())
            .metric("Energy (meV/atom)", snap.crystal.energy_mev_per_atom())
            .metric("Logical particles", snap.logical_particles)
            .metric("Cloud step", snap.physics_step)
            .metric("Visible atom instances", snap.stats.instances_visible)
            .metric("Scheduled particles (LOD)", snap.stats.particles_scheduled)
            .metric("Macro ray-sphere quads", snap.stats.macro_spheres)
            .metric("Compute micro-splats", snap.stats.micro_splats)
            .metric("Indirect work tiles", snap.stats.work_tiles);
        if let Some(ms) = snap.gpu_ms {
            frame.metric("GPU pass ms", ms);
        }
    });
}
