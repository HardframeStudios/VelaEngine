//! Positive control for the sanitizers: a real data race and a real overflow must be reported.
fn main() {
    let mut data = vec![0u64; 4];
    let p = data.as_mut_ptr() as usize;
    if std::env::args().nth(1).as_deref() == Some("race") {
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for t in 0..2u64 {
                let gate = &gate;
                s.spawn(move || {
                    gate.wait();
                    for i in 0..100_000u64 {
                        // SAFETY: deliberately unsound.
                        unsafe { std::hint::black_box(p as *mut u64).write(i * t) }
                    }
                });
            }
        });
    } else {
        // SAFETY: deliberately unsound.
        println!("{}", unsafe { (p as *const u64).add(4).read() });
    }
    println!("{data:?}");
}
