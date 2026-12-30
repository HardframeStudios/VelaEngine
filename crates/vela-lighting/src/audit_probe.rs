//! Audit-only GPU probes (branch `agent/audit-vg-gpu`): extra timestamp slots and a one-shot
//! readback of every cluster slot's 48-word `ctrl` block. Off unless `VELA_AUDIT_TIMERS` /
//! `VELA_AUDIT_COUNTS` is set.

use crate::gpu_cull::ClusterSlotBuffers;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use wgpu as w;

pub fn timers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_TIMERS").is_some())
}

pub fn gaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_GAPS").is_some())
}

/// Empty compute pass carrying only a begin or end timestamp of `slot`.
pub fn gap_mark(
    timers: &mut Option<crate::gpu_timers::StageTimers>,
    encoder: &mut w::CommandEncoder,
    slot: usize,
    begin: bool,
) {
    if !gaps_on() {
        return;
    }
    let ts = timers.as_mut().and_then(|t| {
        if begin {
            t.compute_begin_only(slot)
        } else {
            t.compute_end_only(slot)
        }
    });
    let _pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
        label: Some("vela audit gap mark"),
        timestamp_writes: ts,
    });
}

/// `VELA_AUDIT_FAR_EVERY=N`: movable layers of cascades 2 and 3 are culled and rasterized
/// only every N-th frame (they keep the previous content otherwise).
pub fn far_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VELA_AUDIT_FAR_EVERY")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(1)
            .max(1)
    })
}

pub fn skip_far(cascade: usize) -> bool {
    let n = far_every();
    // Stagger: cascade 2 on even phases, cascade 3 on odd phases.
    n > 1 && cascade >= 2 && !(FRAME.load(Ordering::Relaxed) + cascade as u64).is_multiple_of(n)
}

pub fn dump_path() -> Option<&'static str> {
    static P: OnceLock<Option<String>> = OnceLock::new();
    P.get_or_init(|| std::env::var("VELA_AUDIT_DUMP").ok())
        .as_deref()
}

static DUMP_READY: AtomicBool = AtomicBool::new(false);
static DUMP: Mutex<Option<w::Buffer>> = Mutex::new(None);

/// Copy all 4 layers of the active (movable) shadow array at [`CAPTURE_FRAME`].
pub fn dump_capture(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    frame: u64,
    texture: &w::Texture,
    size: u32,
) {
    if dump_path().is_none() || frame != CAPTURE_FRAME {
        return;
    }
    let Ok(mut slot) = DUMP.lock() else {
        return;
    };
    let bytes = u64::from(size) * u64::from(size) * 4 * 4;
    let buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela audit shadow dump"),
        size: bytes,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        w::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: w::Origin3d::ZERO,
            aspect: w::TextureAspect::DepthOnly,
        },
        w::TexelCopyBufferInfo {
            buffer: &buf,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(size),
            },
        },
        w::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 4,
        },
    );
    encoder.map_buffer_on_submit(&buf, w::MapMode::Read, .., |r| {
        DUMP_READY.store(r.is_ok(), Ordering::Release);
    });
    *slot = Some(buf);
}

fn dump_write() {
    if !DUMP_READY.swap(false, Ordering::AcqRel) {
        return;
    }
    let (Some(path), Ok(mut slot)) = (dump_path(), DUMP.lock()) else {
        return;
    };
    if let Some(buf) = slot.take() {
        if let Ok(view) = buf.get_mapped_range(..) {
            match std::fs::write(path, &*view) {
                Ok(()) => eprintln!("audit-dump wrote {} bytes to {path}", view.len()),
                Err(e) => eprintln!("audit-dump failed: {e}"),
            }
        }
        buf.unmap();
    }
}

pub fn counts_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_COUNTS").is_some())
}

/// Frame at which the one-shot `ctrl` readback is captured (after the benchmark warm-up).
pub const CAPTURE_FRAME: u64 = 60;
pub const CTRL_WORDS: usize = 48;

pub struct CountsState {
    pub staging: Option<w::Buffer>,
    pub labels: Vec<String>,
}

static FRAME: AtomicU64 = AtomicU64::new(0);
static READY: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<CountsState> = Mutex::new(CountsState {
    staging: None,
    labels: Vec::new(),
});

/// Call once per frame before encoding: prints a completed readback.
pub fn counts_begin_frame() -> u64 {
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    dump_write();
    if !READY.swap(false, Ordering::AcqRel) {
        return frame;
    }
    let Ok(mut st) = STATE.lock() else {
        return frame;
    };
    if let Some(buf) = st.staging.take() {
        if let Ok(view) = buf.get_mapped_range(..) {
            let words: &[u32] = bytemuck::cast_slice(&view);
            for (i, label) in st.labels.iter().enumerate() {
                let c = &words[i * CTRL_WORDS..(i + 1) * CTRL_WORDS];
                eprintln!(
                    "audit-ctrl {label} early_vis={} late_vis={} early_idx={} late_idx={} cand_groups={} dag_reject={} tile_reject={} late_groups={} stats[early_drawn,late_drawn,cand,cut]=[{},{},{},{}]",
                    c[14],
                    c[26],
                    c[8],
                    c[20],
                    c[27],
                    c[31],
                    c[35],
                    c[43],
                    c[36],
                    c[37],
                    c[38],
                    c[39]
                );
            }
        }
        buf.unmap();
    }
    st.labels.clear();
    frame
}

/// Copy the `ctrl` block of every active slot into one staging buffer at [`CAPTURE_FRAME`].
pub fn counts_capture(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    frame: u64,
    slots: &[(String, &ClusterSlotBuffers)],
) {
    if !counts_on() || frame != CAPTURE_FRAME || slots.is_empty() {
        return;
    }
    let Ok(mut st) = STATE.lock() else {
        return;
    };
    let bytes = (slots.len() * CTRL_WORDS * 4) as u64;
    let staging = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela audit ctrl readback"),
        size: bytes,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    st.labels.clear();
    for (i, (label, slot)) in slots.iter().enumerate() {
        encoder.copy_buffer_to_buffer(
            &slot.ctrl_buf,
            0,
            &staging,
            (i * CTRL_WORDS * 4) as u64,
            (CTRL_WORDS * 4) as u64,
        );
        st.labels.push(format!(
            "{label} clusters={} dag_tiles={} dag_jobs={} vis_cap={} indices_cap={}",
            slot.active_clusters,
            slot.active_dag_tiles,
            slot.active_dag_jobs,
            slot.vis_cap,
            slot.indices_cap
        ));
    }
    encoder.map_buffer_on_submit(&staging, w::MapMode::Read, .., |r| {
        READY.store(r.is_ok(), Ordering::Release);
    });
    st.staging = Some(staging);
}
