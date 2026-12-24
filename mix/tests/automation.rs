use pult_mix::{parse, plan, render_with_threads, Audio, Mix};
use pult_registry::FACTORY;
use std::path::Path;

fn read(text: &str) -> Result<Mix, String> {
    parse(text, &(FACTORY.ids)(), Path::new("."), &|_| unreachable!())
}

#[test]
fn routes_follow_absolute_curves() {
    let mut mix = read(
        "track a file=a
        auto fader 0.01:-12 0.03:0
        auto pan 0.01:-100 0.03:100
        send wet -3
        auto send.wet 0.01:0 0.03:-12
        send dry -3 pre
        auto send.dry 0.01:-12 0.03:0
        track wet out=none
        track dry out=none
        save a wet dry
        stem direct a
        master
        auto fader 0:-6 0.02:0",
    )
    .unwrap();
    assert!(mix.set("a.fader", "1", Path::new(".")).is_err());
    let p = plan(&mix, FACTORY).unwrap();
    assert_eq!(p["master"]["automation"]["fader"][0][1], -6.);
    let render = |threads| {
        render_with_threads(
            &mix,
            FACTORY,
            &mut |_| {
                Ok(Audio {
                    sr: 48000,
                    ch: vec![vec![0.5; 2400]],
                })
            },
            threads,
        )
        .unwrap()
    };
    let r = render(1);
    assert_eq!(r.master, render(4).master);
    assert_eq!(r.stems[0].1, r.pre);
    let saved = |name| &r.tracks.iter().find(|t| t.0 == name).unwrap().1;
    assert_eq!(saved("a"), &r.pre);
    let g = |db: f64| 10f64.powf(db / 20.);
    for i in 0..2400 {
        let x = ((i as f64 - 480.) / 960.).clamp(0., 1.);
        let base = 0.5 * g(-12. * (1. - x));
        for c in 0..2 {
            let direct = base * (if c == 0 { 2. - 2. * x } else { 2. * x }).min(1.);
            let check = |actual: f32, expected: f64| assert!((actual as f64 - expected).abs() < 1e-7);
            check(r.pre[c][i], direct);
            check(saved("wet")[c][i], direct * g(-12. * x));
            check(saved("dry")[c][i], base);
            check(r.master[c][i], direct * g(-6. * (1. - i as f64 / 960.).max(0.)));
        }
    }
}

#[test]
fn bad_curves_fail_before_loading_files() {
    for bad in [
        "pan 0:101",
        "pan 1:0 0:1",
        "pan 0:0 0:1",
        "fader -1:3",
        "fader NaN:1",
        "fader 0:inf",
        "fader 0:1\nauto fader 1:2",
        "send.missing 0:0",
        "key.a 0:0",
        "comp.style 0:1",
        "eq.b1.range 0:-3",
        "eq.b1.slope 0:12",
        "comp.thr 0:5",
        "limiter.lookahead 0:1",
        "unknown.mix 0:2",
        "pan 2",
    ] {
        let text = format!("track a file=a\ncomp\nlimiter\nauto {bad}");
        assert!(read(&text).and_then(|m| plan(&m, FACTORY)).is_err(), "{bad}");
    }
}

#[test]
fn key_curve_matches_post_fader_control_and_master_fx_starts_at_first_point() {
    let run = |control: &str, master: &str| {
        let mix = read(&format!(
            "track kick file=a out=none
            {control}
            track bass file=b
            comp style=clean key=ext thr=-36 ratio=5 attack=1
            master
            {master}"
        ))
        .unwrap();
        render_with_threads(
            &mix,
            FACTORY,
            &mut |_| {
                Ok(Audio {
                    sr: 48000,
                    ch: vec![vec![0.2; 12000]],
                })
            },
            2,
        )
        .unwrap()
        .master
    };
    let reference = run("send bass 0 key\nauto fader 0:-150 0.1:0", "comp style=clean ratio=1 makeup=-6");
    let automated = run(
        "send bass -20 key pre\nauto key.bass 0:-150 0.1:0",
        "comp style=clean ratio=1\nauto comp.makeup 1:-6",
    );
    assert_eq!(reference, automated);
    assert!(automated[0][10000] < automated[0][0] * 0.5);
}

#[test]
fn eq_band_gain_glides_under_automation() {
    // A 1 kHz tone through a bell at 1 kHz whose gain is automated 0 -> -12 dB: the level falls
    // by 12 dB and no sample steps (the band glides).
    let mix = read(
        "track a file=a
        eq b1: on=1 shape=bell freq=1000 q=1
        auto eq.b1.gain 0.05:0 0.15:-12",
    )
    .unwrap();
    let n = 14400;
    let tone: Vec<f32> = (0..n).map(|i| (0.25 * (2. * std::f64::consts::PI * 1000. * i as f64 / 48000.).sin()) as f32).collect();
    let out = render_with_threads(&mix, FACTORY, &mut |_| Ok(Audio { sr: 48000, ch: vec![tone.clone()] }), 1).unwrap().master;
    let rms = |a: usize, b: usize| (out[0][a..b].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / (b - a) as f64).sqrt();
    let drop_db = 20. * (rms(12000, 14400) / rms(0, 2400)).log10();
    assert!((drop_db + 12.).abs() < 0.3, "drop {drop_db}");
    let step = out[0].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0f32, f32::max);
    // A 1 kHz sine at 0.25 moves at most 0.033 per sample at 48 kHz.
    assert!(step < 0.035, "step {step}");
}

#[test]
fn eq_out_glides_under_automation() {
    // The eq's output gain automated 0 -> -6 dB on a 1 kHz tone: -6 dB at the end, no step.
    let mix = read(
        "track a file=a
        eq
        auto eq.out 0.05:0 0.15:-6",
    )
    .unwrap();
    let n = 14400;
    let tone: Vec<f32> = (0..n).map(|i| (0.25 * (2. * std::f64::consts::PI * 1000. * i as f64 / 48000.).sin()) as f32).collect();
    let out = render_with_threads(&mix, FACTORY, &mut |_| Ok(Audio { sr: 48000, ch: vec![tone.clone()] }), 1).unwrap().master;
    let rms = |a: usize, b: usize| (out[0][a..b].iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / (b - a) as f64).sqrt();
    let drop_db = 20. * (rms(12000, 14400) / rms(0, 2400)).log10();
    assert!((drop_db + 6.).abs() < 0.1, "drop {drop_db}");
    let step = out[0].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0f32, f32::max);
    assert!(step < 0.035, "step {step}");
}
