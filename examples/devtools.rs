//! cargo run --release --features devtools --example devtools
pub mod common;
#[path = "devtools/host.rs"]
pub mod host;

fn main() -> anyhow::Result<()> {
    host::run("Sun Garden", common::Garden::new()?)
}
