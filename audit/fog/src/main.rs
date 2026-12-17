//! Vela volumetric fog audit probes. `cargo run --release -- <probe>|all`.

mod handoff;
mod refmodel;
mod slices;
mod sun;
mod temporal;

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".to_owned());
    let probes: [(&str, fn()); 12] = [
        ("leak", sun::run_leak),
        ("suntrans", sun::run_suntrans),
        ("msnorm", sun::run_msnorm),
        ("handoff", handoff::run_handoff),
        ("lfv", handoff::run_lfv),
        ("halfslice", slices::run_halfslice),
        ("convergence", slices::run_convergence),
        ("temporal", temporal::run_temporal),
        ("dynres", temporal::run_dynres),
        ("godrays", sun::run_godrays),
        ("nan", sun::run_nan),
        ("none", || {}),
    ];
    for (name, f) in probes {
        if which == "all" || which == name {
            f();
            println!();
        }
    }
}
