# Volumetric fog audit probes (branch agent/audit-fog, master 25465df)

CPU probes (f64 reference vs engine code / shader transcriptions):

    cd audit/fog && CARGO_TARGET_DIR=../../target cargo run --release -j 6 -- all
    # or one of: leak suntrans msnorm handoff lfv halfslice convergence temporal dynres

GPU probe (headless, volumetrics scene; preset index is 0-based: 4 = "5: Froxel", 5 = "6: All"):

    cargo build --release -j 6 --example audit_fog_gpu
    xvfb-run -a env -u WAYLAND_DISPLAY target/release/examples/audit_fog_gpu render 4 11 32 1280 720 out.ppm
    xvfb-run -a env -u WAYLAND_DISPLAY target/release/examples/audit_fog_gpu resize 5 1280 720 1280 480 16 shrunk.ppm fresh.ppm

Image stats: `python3 -I audit/fog/ppmstat.py a.ppm`, `python3 -I audit/fog/ppmdiff.py a.ppm b.ppm 6`.
