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
    music.mix(&mut block, 0.5);
    assert_eq!(block, [[1.25, 0.75], [1.; 2]]);
    assert!(music.finished());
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
    let clip = Decoder::new(Box::new(Cursor::new(bytes.clone())))?.clip()?;
    let mut mix = Mixer::new(48000, 1);
    mix.voices.push(Voice::new(clip));
    let mut expected = vec![[0.; 2]; count as usize * 2];
    mix.render(&mut expected);
    let (mut track, worker) =
        Decoder::new(Box::new(Cursor::new(bytes)))?.stream(48000, expected.len() + 1)?;
    worker.join().map_err(|_| Error::other("worker"))??;
    let mut actual = vec![[0.; 2]; expected.len()];
    track.mix(&mut actual, 1.);
    assert!(track.finished());
    assert_eq!(actual, expected);
    Ok(())
}

#[cfg(feature = "opus")]
#[test]
fn opus_pre_skip_and_padding() -> std::io::Result<()> {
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
