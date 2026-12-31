//! Native demo pipe and cadence contracts, without a graphics device or ORT.
#[path = "../../examples/shared/weather/protocol.rs"]
pub mod protocol;
#[path = "../../examples/shared/weather/schedule.rs"]
pub mod schedule;

use protocol::{Layout, Update, View};
use schedule::{Banks, Schedule};

#[test]
fn weather_packets_keep_their_layer_offsets() -> anyhow::Result<()> {
    for side in [256, 512] {
        let base = Layout::new(2, side)?;
        for ambient in [false, true] {
            for split in [false, true] {
                let layout = base.with_transport(ambient, split)?;
                let header = layout.header();
                let decoded = Layout::read(&mut header.as_flattened(), 2)?;
                assert_eq!(decoded.header(), header);
                assert_eq!(decoded.split, split);
                assert_eq!(decoded.ambient, ambient);
                let stride = (side * side * 4) as usize;
                assert_eq!(Update::Full.bytes(decoded), 0..layout.bytes());
                assert_eq!(Update::Relight.bytes(decoded), 2 * stride..layout.bytes());
                assert_eq!(Update::Fog.bytes(decoded), 4 * stride..5 * stride);
            }
        }
    }
    for kind in [Update::Full, Update::Relight, Update::Fog] {
        assert_eq!(Update::read(&mut &[kind as u8][..])?, kind);
    }
    assert!(Update::read(&mut &[3_u8][..]).is_err());
    assert!(Update::read(&mut &[][..]).is_err());
    Ok(())
}

#[test]
fn paused_weather_tracks_the_view_and_blends_on_receipt() -> anyhow::Result<()> {
    use Update::{Fog, Full, Relight};
    let base = Layout::new(2, 256)?;
    for (layout, moved, relit) in [
        (base, None, None),
        (base.with_transport(false, false)?, Some(Full), Some(Full)),
        (base.with_transport(true, true)?, Some(Fog), Some(Relight)),
    ] {
        let mut eye = View::default();
        let mut clock = Schedule::new(8, layout.split.then_some(2), eye);
        eye[0] = 1_f32.to_le_bytes();
        assert_eq!(clock.request(1., None, layout, eye, false), None);
        assert_eq!(clock.request(2., None, layout, eye, true), moved);
        assert!(!clock.refresh_fields);
        assert_eq!(clock.request(3., None, layout, eye, true), None);
        eye[6] = 0.75_f32.to_le_bytes();
        assert_eq!(clock.request(4., None, layout, eye, true), relit);
        assert!(!clock.refresh_fields);
        assert_eq!(clock.fields.next, clock.fields.period);
        assert_eq!(clock.request(5., Some(0.05), layout, eye, true), None);
        assert_eq!(clock.request(6., Some(0.5), layout, eye, true), Some(Full));
        assert!(clock.refresh_fields);

        // A late prediction must still start the blend at zero.
        let mut banks = Banks::default();
        banks.advance(layout, &clock, 7.);
        for bank in [banks.fields, banks.lighting, banks.fog] {
            assert_eq!(bank.params(7., 0)[2], 0.);
            assert_eq!(bank.params(7. + 0.5 * bank.period, 0)[2], 0.5);
            assert_eq!(bank.params(8., 0)[2], 1.);
        }
    }
    Ok(())
}

#[test]
fn camera_and_sun_do_not_restart_unchanged_layers() -> anyhow::Result<()> {
    let layout = Layout::new(2, 512)?.with_transport(true, true)?;
    let mut view = View::default();
    let mut clock = Schedule::new(8, Some(2), view);
    let mut banks = Banks::default();
    assert_eq!(clock.request(0.125, Some(0.125), layout, view, true), None);
    view[0] = 1_f32.to_le_bytes();
    assert_eq!(clock.request(0.25, Some(0.25), layout, view, false), None);
    assert_eq!(
        clock.request(0.375, Some(0.375), layout, view, true),
        Some(Update::Fog)
    );
    banks.advance(layout, &clock, 0.375);
    assert_eq!([0, 2, 4, 5].map(|i| banks.destination(i)), [0, 0, 6, 0]);
    assert_eq!(
        clock.request(0.5, Some(0.5), layout, view, true),
        Some(Update::Full)
    );
    banks.advance(layout, &clock, 0.5);
    assert_eq!([0, 2, 4, 5].map(|i| banks.destination(i)), [6, 6, 0, 6]);
    assert_eq!(banks.fog.params(0.625, 0)[2], 0.25);
    view[0] = 2_f32.to_le_bytes();
    view[6] = 0.5_f32.to_le_bytes();
    assert_eq!(
        clock.request(0.625, Some(0.625), layout, view, true),
        Some(Update::Relight)
    );
    banks.advance(layout, &clock, 0.625);
    assert_eq!([0, 2, 4, 5].map(|i| banks.destination(i)), [6, 0, 6, 0]);
    assert_eq!(banks.fields.params(0.75, 0)[2], 0.5);
    assert_eq!(banks.lighting.params(0.75, 0)[2], 1.0);
    assert_eq!(
        clock.request(8.01, Some(8.01), layout, view, true),
        Some(Update::Full)
    );
    assert_eq!(clock.request(8.02, Some(8.02), layout, view, true), None);
    // Without a slow cadence the original streams must only ever send Full.
    let layout = Layout::new(2, 512)?.with_transport(true, false)?;
    let mut coupled = Schedule::new(8, None, view);
    for i in 1..=8 {
        view[0] = (i as f32).to_le_bytes();
        let time = f64::from(i) / 8.;
        assert_eq!(
            coupled.request(time, Some(time), layout, view, true),
            Some(Update::Full)
        );
    }
    Ok(())
}
