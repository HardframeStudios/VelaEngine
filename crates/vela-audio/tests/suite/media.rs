#[cfg(feature = "archive")]
#[test]
fn archive_roundtrip_and_reject_truncated_or_nonfinite() -> std::io::Result<()> {
    use vela_audio::Clip;
    let clip = Clip::new(44100, [[0.25, 0.], [1., -0.5]]);
    let mut data = Vec::with_capacity(32);
    clip.write(&mut data)?;
    let decoded = Clip::from_archive(&data)?;
    assert_eq!(decoded.rate, 44100);
    assert_eq!(clip.frames, decoded.frames);
    for n in 0..data.len() {
        assert!(Clip::from_archive(&data[..n]).is_err());
    }
    data[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Clip::from_archive(&data).is_err());
    let hot = Clip::mono(24000, &[f32::MAX; 2]);
    assert_eq!(
        hot.resampled(48000).err().map(|e| e.kind()),
        Some(std::io::ErrorKind::InvalidData)
    );
    assert!(Clip::mono(48000, &[f32::NAN]).resampled(48000).is_err());
    assert!(Clip::mono(1, &[0.; 6000]).resampled(768000).is_err());
    #[cfg(target_pointer_width = "32")]
    assert!(Clip::mono(1, &[0.; 350]).resampled(768000).is_err());
    Ok(())
}
#[cfg(feature = "stream")]
#[test]
fn starvation_preserves_other_voices_and_resumes() {
    use vela_audio::stream::Music;
    let (mut tx, mut music) = Music::channel(1);
    let mut block = [[1.; 2]; 2];
    music.mix(&mut block, 1.);
    assert_eq!(music.underruns, 1);
    assert!(tx.push([0.5, -0.5]).is_ok());
    assert!(tx.push([0.; 2]).is_err());
    drop(tx);
    music.gain = f32::NAN;
    music.mix(&mut block, 0.5);
    assert_eq!(block, [[1.; 2]; 2]);
    assert_eq!(music.reader.slots(), 1);
    music.gain = 1.;
    music.mix(&mut block, 0.5);
    assert_eq!(block, [[1.25, 0.75], [1.; 2]]);
    assert!(music.finished());
}
#[cfg(feature = "stream")]
#[test]
fn stream_gain_follows_pcm_through_wrap_and_starvation() {
    let (mut tx, mut music) = vela_audio::stream::Music::channel(71);
    assert!(tx.push_entire_slice(&[[1.; 2]; 43]).is_ok());
    music.mix(&mut [[0.; 2]; 43], 1.);
    let mut block = [[0.; 2]; 128];
    for part in block.chunks_mut(67) {
        music.mix(&mut [[0.; 2]], 0.);
        assert!(tx.push_entire_slice(&[[1.; 2]; 67][..part.len()]).is_ok());
        music.mix(part, 0.);
    }
    for (i, frame) in block.iter().enumerate() {
        assert_eq!(*frame, [(127 - i) as f32 / 128.; 2]);
    }
}

#[cfg(feature = "stream")]
#[test]
fn stopped_mixer_preserves_queued_and_resident_audio() {
    use vela_audio::{Clip, Mixer, Voice, stream::Music};
    let mut mix = Mixer::new(0, 1);
    let (mut tx, music) = Music::channel(1);
    assert!(tx.push([1.; 2]).is_ok());
    mix.music.push(music);
    mix.voices.push(Voice::new(Clip::mono(48000, &[0.25])));
    let mut block = [[1.; 2]; 2];
    mix.render(&mut block);
    assert_eq!(block, [[0.; 2]; 2]);
    assert_eq!(mix.music[0].reader.slots(), 1);
    assert_eq!(mix.music[0].underruns, 0);
    assert_eq!(mix.voices[0].cursor, 0.);
    mix.bus.rate = 48000;
    mix.render(&mut block[..1]);
    assert_eq!(block[0], [1.25; 2]);
    assert_eq!(mix.music[0].reader.slots(), 0);
}

#[cfg(any(
    feature = "wav",
    feature = "opus",
    feature = "vorbis",
    feature = "flac"
))]
#[test]
fn full_queue_retry_scales_with_playback_time() {
    use std::time::Duration;
    use vela_audio::decode::Decoder;
    assert_eq!(Decoder::retry_delay(48000, 32), Duration::from_nanos(83333));
    assert_eq!(Decoder::retry_delay(96000, 32), Duration::from_nanos(41667));
    assert_eq!(Decoder::retry_delay(48000, 4096), Duration::from_millis(1));
}

#[cfg(feature = "wav")]
#[test]
fn streaming_rejects_overflow_before_publishing() -> std::io::Result<()> {
    use std::io::{Cursor, Error, ErrorKind};
    use vela_audio::decode::Decoder;
    // Mono IEEE float WAV, two finite samples at 24 kHz.
    let mut wav = Vec::with_capacity(52);
    wav.extend_from_slice(b"RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x03\0\x01\0");
    wav.extend_from_slice(&24000u32.to_le_bytes());
    wav.extend_from_slice(&96000u32.to_le_bytes());
    wav.extend_from_slice(b"\x04\0\x20\0data\x08\0\0\0");
    wav.extend_from_slice(&f32::MAX.to_le_bytes().repeat(2));
    let decoder = Decoder::new(Box::new(Cursor::new(wav)))?;
    let (mut music, worker) = decoder.stream(48000, 8)?;
    let result = worker.join().map_err(|_| Error::other("worker"))?;
    assert!(matches!(result, Err(e) if e.kind() == ErrorKind::InvalidData));
    assert_eq!(music.reader.pop(), Ok([f32::MAX; 2]));
    assert!(music.finished());
    Ok(())
}

#[cfg(feature = "wav")]
#[test]
fn resampled_stream_matches_clip_across_packets() -> std::io::Result<()> {
    use std::io::{Cursor, Error};
    use vela_audio::{Mixer, Voice, decode::Decoder};
    let count = 6300u32;
    let mut bytes = Vec::with_capacity(44 + 2 * count as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + 2 * count).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    bytes.extend_from_slice(&24000u32.to_le_bytes());
    bytes.extend_from_slice(&48000u32.to_le_bytes());
    bytes.extend_from_slice(b"\x02\0\x10\0data");
    bytes.extend_from_slice(&(2 * count).to_le_bytes());
    for i in 0..count {
        bytes.extend_from_slice(&((i as f32 * 0.3).sin().mul_add(16000., 0.) as i16).to_le_bytes());
    }
    let open = || Decoder::new(Box::new(Cursor::new(bytes.clone())));
    for capacity in [0, usize::MAX, isize::MAX as usize / 8 + 1] {
        assert!(
            matches!(open()?.stream(48000, capacity), Err(e) if e.kind() == std::io::ErrorKind::InvalidInput)
        );
    }
    // Force a format error on the next read. The complete native-rate first
    // packet must already be visible, even though advance() failed.
    let mut interrupted = open()?;
    let ready = interrupted.packet.len();
    interrupted.rate = 48000;
    let (track, worker) = interrupted.stream(48000, ready)?;
    assert!(worker.join().map_err(|_| Error::other("worker"))?.is_err());
    assert_eq!(track.reader.slots(), ready);

    let clip = open()?.clip()?;
    for rate in [48000, 24000, 11025, 8000, 1000] {
        let mut mix = Mixer::new(rate, 1);
        mix.voices.push(Voice::new(clip.clone()));
        let mut expected = vec![[0.; 2]; (count * rate).div_ceil(24000) as usize];
        mix.render(&mut expected);
        let (mut track, worker) = open()?.stream(rate, expected.len() + 1)?;
        worker.join().map_err(|_| Error::other("worker"))??;
        assert_eq!(track.reader.slots(), expected.len());
        let mut actual = vec![[0.; 2]; expected.len()];
        track.mix(&mut actual, 1.);
        assert!(track.finished());
        assert!(
            actual
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .all(|(x, y)| (x - y).abs() < 1e-6)
        );
    }
    Ok(())
}

#[cfg(feature = "flac")]
#[test]
fn flac_requires_contiguous_blocks_and_the_declared_total() -> std::io::Result<()> {
    use std::io::Cursor;
    use vela_audio::decode::Decoder;

    // Four 1024-sample silent blocks, 11 bytes each, following STREAMINFO.
    let good = *include_bytes!("blocks.flac");
    let decode = |data| Decoder::new(Box::new(Cursor::new(data))).and_then(Decoder::clip);
    let mut unknown = good;
    unknown[22..26].fill(0);
    for mut data in [good, unknown] {
        assert_eq!(decode(data)?.frames.len(), 4096);
        data[63] ^= 1; // CRC of the second block; the demuxer skips to block three.
        assert!(decode(data).is_err());
    }
    for total in [4095_u32, 4097] {
        let mut data = good;
        data[22..26].copy_from_slice(&total.to_be_bytes());
        assert!(decode(data).is_err());
    }
    Ok(())
}

#[cfg(feature = "opus")]
#[test]
fn opus_pre_skip_and_padding() -> std::io::Result<()> {
    // One code-3 aggregate: 48 CBR CELT frames of 2.5 ms, pre-skip
    // 120, EOS granule 4920. The final 840 samples are padding.
    let long = include_bytes!("aggregate.opus");
    let clip = vela_audio::decode::Decoder::new(Box::new(std::io::Cursor::new(long.as_slice())))?
        .clip()?;
    assert_eq!(clip.frames.len(), 4800);
    // 50 ms of 650 Hz generated at 48 kHz, encoded with 20 ms Opus packets.
    let tone = include_bytes!("tone.opus");
    let clip = vela_audio::decode::Decoder::new(Box::new(std::io::Cursor::new(tone.as_slice())))?
        .clip()?;
    assert_eq!((clip.rate, clip.frames.len()), (48000, 2400));
    assert!(clip.frames[..32].iter().any(|pair| pair[0].abs() > 0.03));
    Ok(())
}

#[cfg(feature = "opus")]
#[test]
fn seekable_and_forward_opus_use_completed_page_granules() -> std::io::Result<()> {
    use std::io::{Cursor, Error, Read};
    use symphonia::core::{
        checksum::Crc32,
        io::{Monitor, ReadOnlySource},
    };
    use vela_audio::decode::Decoder;

    struct Fragments(Cursor<Vec<u8>>);
    impl Read for Fragments {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(7);
            self.0.read(&mut buf[..n])
        }
    }
    let forward = |data| Decoder::new(Box::new(ReadOnlySource::new(Fragments(Cursor::new(data)))));
    let aggregate = include_bytes!("aggregate.opus");
    let expected = Decoder::new(Box::new(Cursor::new(aggregate.as_slice())))?.clip()?;
    assert_eq!(expected.frames.len(), 4800);
    for prefix in [b"".as_slice(), b"!", b"noiseO"] {
        let bytes = [prefix, aggregate.as_slice()].concat();
        assert_eq!(forward(bytes)?.clip()?.frames, expected.frames);
    }
    let chain = [aggregate.as_slice(), include_bytes!("tone.opus")].concat();
    let (music, worker) = forward(chain)?.stream(48000, 10000)?;
    worker.join().map_err(|_| Error::other("worker"))??;
    assert_eq!(music.reader.slots(), 4800 + 2400);

    // Repeat the same aggregate three times. The second packet straddles
    // pages, and the last page completes two packets. The initial timestamp
    // is nonzero, so the absolute final granule alone is not a length.
    let (headers, page) = aggregate.split_at(137);
    let packet = &page[29..];
    let mut data = Vec::with_capacity(1600);
    data.extend_from_slice(headers);
    let append = |data: &mut Vec<u8>, seq: u32, flags, gp: u64, lacing: &[u8], payload: &[u8]| {
        let start = data.len();
        data.extend_from_slice(&page[..26]);
        data[start + 5] = flags;
        data[start + 6..start + 14].copy_from_slice(&gp.to_le_bytes());
        data[start + 18..start + 22].copy_from_slice(&seq.to_le_bytes());
        data[start + 22..start + 26].fill(0);
        data.push(lacing.len() as u8);
        data.extend_from_slice(lacing);
        data.extend_from_slice(payload);
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&data[start..]);
        data[start + 22..start + 26].copy_from_slice(&crc.crc().to_le_bytes());
    };
    append(
        &mut data,
        2,
        0,
        9760,
        &[255, 179, 255],
        &[packet, &packet[..255]].concat(),
    );
    append(
        &mut data,
        3,
        5,
        9760 + 5760 + 4920,
        &[179, 255, 179],
        &[&packet[255..], packet].concat(),
    );
    let seekable = Decoder::new(Box::new(Cursor::new(data.clone())))?.clip()?;
    assert_eq!(seekable.frames.len(), 3 * 5760 - 120 - 840);
    assert_eq!(forward(data)?.clip()?.frames, seekable.frames);

    // Even a page with no completed packet consumes a sequence number.
    let mut split = Vec::with_capacity(640);
    split.extend_from_slice(headers);
    append(&mut split, 2, 0, u64::MAX, &[255], &packet[..255]);
    append(&mut split, 3, 5, 4920, &[179], &packet[255..]);
    assert_eq!(forward(split)?.clip()?.frames, expected.frames);
    Ok(())
}

#[cfg(feature = "opus")]
#[test]
fn opus_rejects_damaged_pages_and_impossible_granules() -> std::io::Result<()> {
    use std::io::Cursor;
    use symphonia::core::{
        checksum::Crc32,
        io::{Monitor, ReadOnlySource},
    };
    use vela_audio::decode::Decoder;

    let (headers, page) = include_bytes!("aggregate.opus").split_at(137);
    let make = |seq: u32, flags, gp: u64| {
        let mut data = page.to_vec();
        data[5] = flags;
        data[6..14].copy_from_slice(&gp.to_le_bytes());
        data[18..22].copy_from_slice(&seq.to_le_bytes());
        data[22..26].fill(0);
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&data);
        data[22..26].copy_from_slice(&crc.crc().to_le_bytes());
        data
    };
    let first = make(2, 0, 5760);
    let decode = |data| Decoder::new(Box::new(Cursor::new(data))).and_then(Decoder::clip);
    let forward = |data| {
        Decoder::new(Box::new(ReadOnlySource::new(Cursor::new(data)))).and_then(Decoder::clip)
    };
    let valid = [headers, &first, &make(3, 4, 10680)].concat();
    assert_eq!(decode(valid.clone())?.frames.len(), 10560);
    assert_eq!(forward(valid)?.frames.len(), 10560);

    // Corrupt lacing swallows the next capture byte in the observer, while
    // the demuxer can recover the final page. Never guess the trim length.
    let mut damaged = make(3, 0, 11520);
    damaged[28] += 1;
    for bad in [
        [headers, &first, &damaged, &make(4, 4, 10680)].concat(),
        [headers, &first, &make(4, 4, 10680)].concat(),
        [headers, &first, &make(2, 4, 10680)].concat(),
        [headers, &make(3, 4, 4920)].concat(),
        [headers, &first, &make(3, 4, 5000)].concat(),
        [headers, &first, &make(3, 4, 13000)].concat(),
        [headers, &first, &make(3, 0, 10680), &make(4, 4, 15600)].concat(),
        [headers, &first].concat(),
    ] {
        for next in [b"".as_slice(), include_bytes!("tone.opus").as_slice()] {
            let data = [bad.as_slice(), next].concat();
            assert!(decode(data.clone()).is_err());
            assert!(forward(data).is_err());
        }
    }
    Ok(())
}

#[cfg(feature = "opus")]
#[test]
fn chained_opus_resets_codec_and_pre_skip_for_each_link() -> std::io::Result<()> {
    use std::io::{Cursor, Error};
    use vela_audio::decode::Decoder;
    // Second link: 50 ms of 880 Hz, 5 ms low-delay packets, 120 rather
    // than 312 frames of pre-skip, and a different Ogg serial number.
    let links = [
        include_bytes!("tone.opus").as_slice(),
        include_bytes!("lowdelay.opus").as_slice(),
    ];
    let mut expected = Vec::with_capacity(4800);
    for link in links {
        let clip = Decoder::new(Box::new(Cursor::new(link)))?.clip()?;
        assert_eq!(clip.frames.len(), 2400);
        expected.extend_from_slice(&clip.frames);
    }
    for end in [20, 47, 60, links[1].len() - 1] {
        let partial = [links[0], &links[1][..end]].concat();
        let seekable = Cursor::new(partial.clone());
        let forward = symphonia::core::io::ReadOnlySource::new(Cursor::new(partial));
        assert!(
            Decoder::new(Box::new(seekable))
                .and_then(Decoder::clip)
                .is_err()
        );
        assert!(
            Decoder::new(Box::new(forward))
                .and_then(Decoder::clip)
                .is_err()
        );
    }
    let chain = || Decoder::new(Box::new(Cursor::new(links.concat())));
    assert_eq!(&*chain()?.clip()?.frames, expected);
    // Room for both untrimmed links so a trim regression cannot block join.
    let (mut music, worker) = chain()?.stream(48000, 8192)?;
    worker.join().map_err(|_| Error::other("worker"))??;
    assert_eq!(music.reader.slots(), expected.len());
    let mut actual = vec![[0.; 2]; expected.len()];
    music.mix(&mut actual, 1.);
    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(all(feature = "archive", feature = "archive-qoa"))]
#[test]
fn vaud_v2_i16_qoa_roundtrip_simd_parity_and_bench() -> std::io::Result<()> {
    use std::time::Instant;
    use vela_audio::{
        Clip,
        archive::{
            VaudChannels, VaudEncoding, VaudOptions, decode_i16_le_bytes_to_frames,
            decode_i16_to_frames, decode_i16_to_frames_scalar,
        },
        qoa::{decode_qoa_payload, decode_qoa_payload_scalar},
    };

    // 1. Exact SIMD vs scalar parity across unaligned lengths and tails (mono + stereo).
    for len in [1usize, 3, 7, 8, 9, 15, 16, 17, 31, 63, 129, 5130] {
        let mut mono_i16 = Vec::with_capacity(len);
        let mut stereo_i16 = Vec::with_capacity(len * 2);
        for i in 0..len {
            let v = ((i as i32 * 3571) % 65535 - 32768) as i16;
            mono_i16.push(v);
            stereo_i16.push(v);
            stereo_i16.push(v.saturating_neg());
        }
        let mut simd_m = vec![[0.; 2]; len];
        let mut scal_m = vec![[0.; 2]; len];
        decode_i16_to_frames(&mono_i16, 1, &mut simd_m);
        decode_i16_to_frames_scalar(&mono_i16, 1, &mut scal_m);
        assert_eq!(simd_m, scal_m, "mono i16 SIMD mismatch len={len}");

        let mut simd_s = vec![[0.; 2]; len];
        let mut scal_s = vec![[0.; 2]; len];
        decode_i16_to_frames(&stereo_i16, 2, &mut simd_s);
        decode_i16_to_frames_scalar(&stereo_i16, 2, &mut scal_s);
        assert_eq!(simd_s, scal_s, "stereo i16 SIMD mismatch len={len}");

        let mut raw_m = Vec::with_capacity(len * 2);
        for &v in &mono_i16 {
            raw_m.extend_from_slice(&v.to_le_bytes());
        }
        let mut bytes_m = vec![[0.; 2]; len];
        decode_i16_le_bytes_to_frames(&raw_m, 1, &mut bytes_m);
        assert_eq!(bytes_m, scal_m, "mono le-bytes SIMD mismatch len={len}");
    }

    // 2. Roundtrip VAUD v2 F32, I16, and QOA (mono auto + stereo) + truncation rejection.
    let n = 48_000usize;
    let mut mono_samples = Vec::with_capacity(n);
    let mut st = 0x1234_5678u32;
    for i in 0..n {
        let t = i as f32 / 24_000.0;
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = ((st >> 8) as f32 / 16_777_216.0 - 0.5) * 0.04;
        let tone = (t * 220.0 * core::f32::consts::TAU).sin() * 0.45
            + (t * 587.33 * core::f32::consts::TAU).sin() * 0.25;
        mono_samples.push((tone + noise).clamp(-0.98, 0.98));
    }
    let clip = Clip::mono(24_000, &mono_samples);

    let mut v1 = Vec::new();
    clip.write(&mut v1)?;
    let mut v2_i16 = Vec::new();
    clip.write_v2(&mut v2_i16, VaudOptions::default())?;
    let mut v2_qoa = Vec::new();
    clip.write_v2(
        &mut v2_qoa,
        VaudOptions {
            encoding: VaudEncoding::Qoa,
            channels: VaudChannels::Auto,
        },
    )?;

    assert_eq!(v2_i16.len(), 16 + n * 2);
    assert!(
        v2_qoa.len() * 4 < v2_i16.len(),
        "QOA should beat 4:1 vs i16"
    );

    let dec_i16 = Clip::from_archive(&v2_i16)?;
    let dec_qoa = Clip::from_archive(&v2_qoa)?;
    assert_eq!(dec_i16.rate, 24_000);
    assert_eq!(dec_qoa.rate, 24_000);
    assert_eq!(dec_i16.frames.len(), n);
    assert_eq!(dec_qoa.frames.len(), n);

    let mut qoa_simd = vec![[0.; 2]; n];
    let mut qoa_scal = vec![[0.; 2]; n];
    decode_qoa_payload(&v2_qoa[16..], n, 1, &mut qoa_simd)?;
    decode_qoa_payload_scalar(&v2_qoa[16..], n, 1, &mut qoa_scal)?;
    assert_eq!(
        qoa_simd, qoa_scal,
        "QOA NEON/SIMD must match scalar bit-for-bit"
    );

    let mut sig_p = 0.0f64;
    let mut err_p = 0.0f64;
    for (a, b) in clip.frames.iter().zip(dec_qoa.frames.iter()) {
        let s = f64::from(a[0]);
        let e = s - f64::from(b[0]);
        sig_p += s * s;
        err_p += e * e;
    }
    let snr_db = 10.0 * (sig_p / err_p.max(1e-18)).log10();
    assert!(snr_db > 38.0, "QOA SNR too low: {snr_db:.2} dB");

    let stereo_frames: Vec<[f32; 2]> = (0..4096)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            [
                (t * 440.0 * core::f32::consts::TAU).sin() * 0.6,
                (t * 660.0 * core::f32::consts::TAU).cos() * 0.5,
            ]
        })
        .collect();
    let stereo_clip = Clip::new(48_000, stereo_frames);
    let mut st_qoa = Vec::new();
    stereo_clip.write_v2(
        &mut st_qoa,
        VaudOptions {
            encoding: VaudEncoding::Qoa,
            channels: VaudChannels::Auto,
        },
    )?;
    assert_eq!(st_qoa[5], 2, "stereo auto-detection");
    let dec_st = Clip::from_archive(&st_qoa)?;
    assert_eq!(dec_st.frames.len(), 4096);

    assert!(Clip::from_archive(&v2_i16[..v2_i16.len() - 1]).is_err());
    assert!(Clip::from_archive(&v2_qoa[..v2_qoa.len() - 1]).is_err());

    let bench_iters = 100usize;
    let mut out = vec![[0.; 2]; n];
    let i16_slice: Vec<i16> = (0..n).map(|i| (i * 193) as i16).collect();

    let t0 = Instant::now();
    for _ in 0..bench_iters {
        decode_i16_to_frames_scalar(&i16_slice, 1, &mut out);
        std::hint::black_box(&out);
    }
    let dt_i16_scalar = t0.elapsed().as_secs_f64() * 1000.0 / bench_iters as f64;

    let t1 = Instant::now();
    for _ in 0..bench_iters {
        decode_i16_le_bytes_to_frames(&v2_i16[16..], 1, &mut out);
        std::hint::black_box(&out);
    }
    let dt_i16_simd = t1.elapsed().as_secs_f64() * 1000.0 / bench_iters as f64;

    let t2 = Instant::now();
    for _ in 0..bench_iters {
        decode_qoa_payload_scalar(&v2_qoa[16..], n, 1, &mut out)?;
        std::hint::black_box(&out);
    }
    let dt_qoa_scalar = t2.elapsed().as_secs_f64() * 1000.0 / bench_iters as f64;

    let t3 = Instant::now();
    for _ in 0..bench_iters {
        decode_qoa_payload(&v2_qoa[16..], n, 1, &mut out)?;
        std::hint::black_box(&out);
    }
    let dt_qoa_simd = t3.elapsed().as_secs_f64() * 1000.0 / bench_iters as f64;

    println!(
        "VAUD v2 POC (48k mono frames = 2.0s @ 24kHz):\n         - Size: v1_f32={} B | v2_i16={} B ({:.2}x smaller) | v2_qoa={} B ({:.2}x smaller vs v1, {:.2}x vs i16, SNR={:.1} dB)\n         - i16->f32 decode: scalar={:.4} ms | SIMD={:.4} ms ({:.2}x speedup)\n         - QOA decode     : scalar={:.4} ms | SIMD={:.4} ms ({:.2}x speedup)",
        v1.len(),
        v2_i16.len(),
        v1.len() as f64 / v2_i16.len() as f64,
        v2_qoa.len(),
        v1.len() as f64 / v2_qoa.len() as f64,
        v2_i16.len() as f64 / v2_qoa.len() as f64,
        snr_db,
        dt_i16_scalar,
        dt_i16_simd,
        dt_i16_scalar / dt_i16_simd.max(1e-9),
        dt_qoa_scalar,
        dt_qoa_simd,
        dt_qoa_scalar / dt_qoa_simd.max(1e-9),
    );
    Ok(())
}

#[cfg(all(
    feature = "efx",
    feature = "archive-qoa",
    feature = "hrtf",
    feature = "voices"
))]
#[test]
fn efx_limiter_biquad_sends_stop_fade_hrtf_toggle_compact_mono_and_qoa_stream()
-> std::io::Result<()> {
    use std::io::Cursor;
    use vela_audio::{
        AudioCommand, AudioRenderer, Clip, Playback, SendGain,
        archive::{VaudChannels, VaudEncoding, VaudOptions},
        efx::{BiquadFilter, BiquadKind, SoftLimiter},
        hrtf::Bank,
        qoa::QoaStream,
        resample::SHARED,
    };

    // 1. SoftLimiter SIMD vs scalar parity + smooth ceiling
    let limiter = SoftLimiter::default();
    let mut frames: Vec<[f32; 2]> = (0..67)
        .map(|i| {
            let v = (i as f32 - 33.0) * 0.08;
            [v, -v * 1.3]
        })
        .collect();
    let mut scalar = frames.clone();
    limiter.process(&mut frames);
    for f in &mut scalar {
        f[0] = limiter.process_sample(f[0]);
        f[1] = limiter.process_sample(f[1]);
    }
    for (a, b) in frames.iter().zip(&scalar) {
        assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5);
        assert!(a[0].abs() <= limiter.ceiling + 1e-6 && a[1].abs() <= limiter.ceiling + 1e-6);
    }

    // 2. BiquadFilter LowPass passes DC and attenuates high frequency, SIMD matches scalar
    let mut lpf_simd = BiquadFilter::new(
        BiquadKind::LowPass,
        48_000,
        800.0,
        core::f32::consts::FRAC_1_SQRT_2,
    );
    let mut lpf_scal = lpf_simd;
    let mut hi: Vec<[f32; 2]> = (0..256)
        .map(|i| {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            [s, s]
        })
        .collect();
    let mut hi_scal = hi.clone();
    lpf_simd.process(&mut hi);
    for f in &mut hi_scal {
        *f = lpf_scal.process_frame(*f);
    }
    for (a, b) in hi.iter().zip(&hi_scal) {
        assert!((a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5);
    }
    let tail_peak = hi[128..].iter().map(|f| f[0].abs()).fold(0.0f32, f32::max);
    assert!(
        tail_peak < 0.05,
        "800 Hz LPF must attenuate 24 kHz Nyquist, got {tail_peak}"
    );

    // 3. Bank::try_measured non-panicking validation + runtime AudioCommand::Hrtf(bool)
    assert!(Bank::try_measured(0, &SHARED).is_none());
    assert!(Bank::try_measured(1_000_000, &SHARED).is_none());
    let bank = Bank::try_measured(48_000, &SHARED)
        .ok_or_else(|| std::io::Error::other("expected valid 48 kHz HRTF bank"))?;

    // 4. Compact mono Clip + VAUD v2 QOA streaming decoder parity + mono-preserving resampled()
    let mono_src: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.05).sin() * 0.6).collect();
    let clip_stereo = Clip::mono(48_000, &mono_src);
    let mut bytes = Vec::new();
    clip_stereo.write_v2(
        &mut bytes,
        VaudOptions {
            encoding: VaudEncoding::Qoa,
            channels: VaudChannels::Mono,
        },
    )?;
    let compact = Clip::from_archive_compact(&bytes)?;
    assert!(compact.is_compact_mono());
    assert_eq!(compact.channels(), 1);
    assert_eq!(compact.frame_count(), 2048);
    assert!(compact.frames.is_empty());
    let resampled_mono = compact.resampled(24_000)?;
    assert!(resampled_mono.is_compact_mono());
    assert_eq!(resampled_mono.frame_count(), 1024);

    let full_dec = Clip::from_archive(&bytes)?;
    let mut stream = QoaStream::open(Cursor::new(&bytes))?;
    let mut streamed = vec![[0.0f32; 2]; 2048];
    let mut got = 0;
    while got < streamed.len() {
        let n = stream.read_frames(&mut streamed[got..got.saturating_add(73).min(2048)])?;
        if n == 0 {
            break;
        }
        got += n;
    }
    assert_eq!(got, 2048);
    assert_eq!(streamed, &*full_dec.frames);

    // 5. SendGain dry/reverb routing + StopFade click-free ramp + runtime Hrtf toggle
    let tone = Clip::mono_compact(48_000, vec![0.5f32; 4096]);
    let (mut ctrl, renderer) = AudioRenderer::channel(48_000, [tone], 4, 4, 16);
    let mut renderer = renderer.with_hrtf(bank);
    let dry_h = ctrl
        .play(
            0,
            Playback {
                send: SendGain::new(1.0, 0.0),
                ..Default::default()
            },
        )
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    let wet_h = ctrl
        .play(
            0,
            Playback {
                send: SendGain::new(0.25, 0.75),
                ..Default::default()
            },
        )
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    let mut dry = [[0.0f32; 2]; 128];
    let mut wet = [[0.0f32; 2]; 128];
    renderer.render_with_sends(&mut dry, &mut wet);
    assert!(dry[10][0] > 0.5 && wet[10][0] > 0.3);

    // StopFade over 2 ms (96 frames at 48 kHz) must ramp smoothly down to 0 and finish
    ctrl.send(AudioCommand::Hrtf(false))
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    ctrl.stop_fade(dry_h, 0.002)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    ctrl.stop(wet_h)
        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    let mut out = [[0.0f32; 2]; 256];
    renderer.render(&mut out);
    assert!(!renderer.mixer.bus.hrtf_enabled);
    assert!(out[0][0] > out[64][0] && out[255][0].abs() < 1e-6);
    assert!(renderer.voice(dry_h).is_none());
    Ok(())
}

#[cfg(feature = "stream")]
#[test]
fn music_pause_and_resume_declick_smoothly_without_allocating() {
    use super::render::CALLS;
    use vela_audio::{Ramps, stream::Music};

    let (mut tx, mut music) = Music::channel(2048);
    assert!(tx.push_entire_slice(&[[0.5, -0.5]; 1536]).is_ok());

    let mut warm = [[0.; 2]; 64];
    let before = CALLS.get();
    music.mix(&mut warm, 1.);
    assert_eq!(warm[63], [0.5, -0.5]);

    // Pause while playing at full amplitude: must fade smoothly to 0 over Ramps::FRAMES (128).
    music.paused = true;
    let mut paused_out = [[0.; 2]; 256];
    for chunk in paused_out.chunks_mut(64) {
        music.mix(chunk, 1.);
    }
    let mut prev = warm[63];
    let max_step = 0.5 / Ramps::FRAMES as f32 + 1e-5;
    for &frame in &paused_out {
        assert!((frame[0] - prev[0]).abs() <= max_step);
        assert!((frame[1] - prev[1]).abs() <= max_step);
        prev = frame;
    }
    assert_eq!(paused_out[127], [0.; 2]);
    assert_eq!(paused_out[255], [0.; 2]);
    assert_eq!(music.underruns, 0);
    let slots_while_paused = music.reader.slots();
    let mut extra_paused = [[0.; 2]; 64];
    music.mix(&mut extra_paused, 1.);
    assert_eq!(extra_paused, [[0.; 2]; 64]);
    assert_eq!(
        music.reader.slots(),
        slots_while_paused,
        "fully faded paused music must stop draining PCM"
    );

    // Resume: must ramp smoothly back up from 0 to [0.5, -0.5] with bounded step.
    music.paused = false;
    let mut resumed = [[0.; 2]; 192];
    for chunk in resumed.chunks_mut(48) {
        music.mix(chunk, 1.);
    }
    prev = [0.; 2];
    for &frame in &resumed {
        assert!((frame[0] - prev[0]).abs() <= max_step);
        assert!((frame[1] - prev[1]).abs() <= max_step);
        prev = frame;
    }
    assert_eq!(resumed[127], [0.5, -0.5]);
    assert_eq!(resumed[191], [0.5, -0.5]);

    // Mid-ramp pause interrupted by immediate resume must also stay click-free.
    music.paused = true;
    let mut mid = [[0.; 2]; 32];
    music.mix(&mut mid, 1.);
    music.paused = false;
    let mut recover = [[0.; 2]; 160];
    music.mix(&mut recover, 1.);
    prev = resumed[191];
    for &frame in mid.iter().chain(&recover) {
        assert!((frame[0] - prev[0]).abs() <= max_step);
        assert!((frame[1] - prev[1]).abs() <= max_step);
        prev = frame;
    }
    assert_eq!(recover[159], [0.5, -0.5]);
    assert_eq!(before, CALLS.get());
}

#[test]
fn send_gain_changes_declick_smoothly_without_allocating() {
    use super::render::CALLS;
    use vela_audio::{Clip, Mixer, Ramps, SendGain, Voice};

    let clip = Clip::mono(48_000, &[1.; 512]);
    let render = |chunk_size: usize| {
        let mut mix = Mixer::new(48_000, 1);
        let mut voice = Voice::new(clip.clone()).repeat();
        voice.send = SendGain::new(1., 0.);
        mix.voices.push(voice);

        let mut warm_dry = [[0.; 2]; 32];
        let mut warm_wet = [[0.; 2]; 32];
        mix.render_with_sends(&mut warm_dry, &mut warm_wet);
        assert_eq!(warm_dry[31], [1.; 2]);
        assert_eq!(warm_wet[31], [0.; 2]);

        mix.voices[0].send = SendGain::new(0., 1.);
        let mut dry = [[0.; 2]; 256];
        let mut wet = [[0.; 2]; 256];
        let before = CALLS.get();
        for (d, w) in dry[..40]
            .chunks_mut(chunk_size)
            .zip(wet[..40].chunks_mut(chunk_size))
        {
            mix.render_with_sends(d, w);
        }
        // Interrupt the send ramp mid-flight and steer to a new split.
        mix.voices[0].send = SendGain::new(0.75, 0.25);
        for (d, w) in dry[40..]
            .chunks_mut(chunk_size)
            .zip(wet[40..].chunks_mut(chunk_size))
        {
            mix.render_with_sends(d, w);
        }
        assert_eq!(before, CALLS.get());
        (dry, wet)
    };

    let reference = render(256);
    for size in [64, 17, 1] {
        assert_eq!(render(size), reference);
    }
    let (dry, wet) = reference;
    let max_step = 1. / Ramps::FRAMES as f32 + 1e-5;
    let mut prev_d = [1.; 2];
    let mut prev_w = [0.; 2];
    for (&d, &w) in dry.iter().zip(&wet) {
        assert!((d[0] - prev_d[0]).abs() <= max_step);
        assert!((w[0] - prev_w[0]).abs() <= max_step);
        prev_d = d;
        prev_w = w;
    }
    assert_eq!(dry[255], [0.75; 2]);
    assert_eq!(wet[255], [0.25; 2]);
}
