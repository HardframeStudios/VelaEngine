use super::*;
use std::hint::black_box;
use vela::devtools::{json, serde_json};

pub fn measure(mut f: impl FnMut()) -> [u64; 2] {
    for _ in 0..16 {
        f();
    }
    let mut samples = [0; 301];
    for ns in &mut samples {
        let start = Instant::now();
        f();
        *ns = start.elapsed().as_nanos() as u64;
    }
    samples.sort_unstable();
    [samples[150], samples[285]]
}
pub fn run(save: bool) -> Result<()> {
    let mut mixer = Mixer::new(48000, 64);
    let bank = Bank::measured(48000, mixer.bus.sinc);
    let clip = Clip::new(
        48000,
        (0..48000)
            .map(|i| [(i as f32 * 0.03).sin() * 0.01; 2])
            .collect::<Vec<_>>(),
    );
    let mut block = [[0.; 2]; 256];
    let mut wet = block;
    let mut results = Vec::with_capacity(18 + usize::from(cfg!(feature = "audio-occlusion")));
    let mut app = vela::runtime::App::new();
    let [p50, p95] = measure(|| {
        for _ in 0..1024 {
            black_box(app.step(black_box(std::time::Duration::from_millis(17))));
        }
    });
    results.push(("runtime steps", 1024, p50, p95));
    for (name, audible, limit) in [
        ("spatial", 256, None),
        ("spatial, 240 muted", 16, Some(16)),
        ("spatial, 16 winners", 256, Some(16)),
        ("sends, 16 winners", 256, Some(16)),
    ] {
        let sends = name == "sends, 16 winners";
        let mut spatial = Mixer::new(48000, 256);
        spatial.budget = limit.map(vela::audio::VoiceBudget::new);
        for i in 0..256 {
            let mut v = Voice::new(clip.clone())
                .repeat()
                .at(Vec3::new(i as f32 * 0.1, 0., -2.));
            if i >= audible {
                v.gain = 0.;
            }
            if sends {
                v.send = vela::audio::SendGain::new(0.71, 0.43);
            }
            spatial.voices.push(v);
        }
        let [p50, p95] = measure(|| {
            if sends {
                spatial.render_with_sends(black_box(&mut block), black_box(&mut wet));
                black_box(&wet);
            } else {
                spatial.render(black_box(&mut block));
            }
            black_box(&block);
        });
        if let Some(budget) = &spatial.budget {
            ensure!(budget.stats.audible == 16 && budget.stats.virtualized == 240);
        }
        results.push((name, 256, p50, p95));
    }
    for (name, count) in [("resident", 64), ("doppler", 16), ("hrtf", 8)] {
        mixer.voices.clear();
        for i in 0..count {
            let mut v = Voice::new(clip.clone()).repeat();
            v.cursor = (i * 651) as f64;
            if name != "resident" {
                v = v.at(Vec3::new(i as f32 - 4., 1., -2.));
            }
            if name == "hrtf" {
                v.binaural = Some(Binaural::new(bank.clone()));
            } else if let Some(e) = &mut v.emitter {
                e.velocity = Vec3::Z * 30.;
            }
            mixer.voices.push(v);
        }
        let [p50, p95] = measure(|| {
            mixer.render(black_box(&mut block));
            black_box(&block);
        });
        results.push((name, count, p50, p95));
    }
    for (name, pitch, cursor) in [
        ("24:1 decimation", 24., 0.),
        ("5:2 decimation", 2.5, 0.),
        ("fractional unity", 1., 0.25),
        ("96 to 44.1 kHz", 1., 0.),
    ] {
        mixer.voices.clear();
        let mut voice = Voice::new(clip.clone()).repeat();
        voice.pitch = pitch;
        voice.seek(cursor);
        if name == "96 to 44.1 kHz" {
            voice.clip.rate = 96000;
            mixer.bus.rate = 44100;
        }
        mixer.voices.push(voice);
        let [p50, p95] = measure(|| {
            mixer.render(black_box(&mut block));
            black_box(&block);
        });
        results.push((name, 1, p50, p95));
    }
    mixer.bus.rate = 48000;
    for (name, headphones) in [("moving speakers", false), ("moving hrtf", true)] {
        mixer.voices.clear();
        for _ in 0..8 {
            let mut v = Voice::new(clip.clone()).repeat().at(Vec3::X);
            if headphones {
                v.binaural = Some(Binaural::new(bank.clone()));
            }
            mixer.voices.push(v);
        }
        let mut angle = 0_f32;
        let [p50, p95] = measure(|| {
            angle += 0.1;
            mixer.bus.listener.rotation = vela::glam::Quat::from_rotation_y(angle);
            mixer.render(black_box(&mut block));
            black_box(&block);
        });
        results.push((name, 8, p50, p95));
    }
    #[cfg(feature = "audio-occlusion")]
    {
        mixer.voices.clear();
        for _ in 0..8 {
            let mut v = Voice::new(clip.clone()).repeat().at(Vec3::X);
            v.transmission = 0.25;
            mixer.voices.push(v);
        }
        let [p50, p95] = measure(|| {
            mixer.render(black_box(&mut block));
            black_box(&block);
        });
        results.push(("obstructed speakers", 8, p50, p95));
    }
    let mut reverb = Reverb::new(48000, Default::default()).context("reverb")?;
    let [p50, p95] = measure(|| {
        block.copy_from_slice(&clip.frames[..256]);
        reverb.process(black_box(&mut block));
        black_box(&block);
    });
    results.push(("stereo room return", 1, p50, p95));
    let mut room = Room::new(W, H, DX, 343.).context("room")?;
    let [p50, p95] = measure(|| {
        room.step([42, 42], 0.01);
        black_box(&room.pressure);
    });
    results.push(("room step", W * H, p50, p95));
    let mut lab = Lab::new(48000, None, [false; 3], Walls::default(), Monitor::Probe)?;
    lab.layout();
    let [p50, p95] = measure(|| {
        lab.room.step(lab.source, 0.01);
        black_box(&lab.room.pressure);
    });
    results.push(("mixed wall step", W * H, p50, p95));
    let mut image = vec![0; SIZE[0] * SIZE[1]];
    let mut ui = Default::default();
    let [p50, p95] = measure(|| {
        view::draw(&lab, &mut ui, 950, 60., true, black_box(&mut image));
        black_box(&image);
    });
    results.push(("draw", image.len(), p50, p95));
    let source = report::probe_source();
    let cpu = report::probe_cpu();
    let mut md = format!(
        "# Audio / {cpu}\n\n{} · {}{} · 48 kHz, 256 stereo frames per block, 301 runs. Room: one 288 x 144 step. Draw: full display at tick 950, excluding presentation.\n\n| Work | Voices, cells or pixels | p50 ns | p95 ns |\n|---|---:|---:|---:|\n",
        source.date,
        source.commit_full,
        if source.dirty { " (dirty)" } else { "" }
    );
    for (name, n, p50, p95) in &results {
        md.push_str(&format!("| {name} | {n} | {p50} | {p95} |\n"));
    }
    println!("{md}");
    if save {
        let stem = format!(
            "benchmarks/{}_{}_{}-audio",
            source.date,
            source.commit_tag,
            report::slugify(&cpu)
        );
        let rows = results
            .iter()
            .map(|&(name, n, p50, p95)| json!({"name":name,"count":n,"p50_ns":p50,"p95_ns":p95}))
            .collect::<Vec<_>>();
        let text = serde_json::to_string_pretty(&json!({
            "cpu": cpu,
            "date": source.date,
            "commit": source.commit_full,
            "rate": 48000,
            "block": 256,
            "runs": 301,
            "audio": rows
        }))?;
        report::publish(&format!("{stem}.json"), Some(&format!("{stem}.md")), |_| {
            Ok((text, Some(md)))
        })?;
    }
    Ok(())
}
