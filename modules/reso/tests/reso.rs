//! What a resonance suppressor promises: it turns down what sticks out, where it listens, by a
//! bounded amount, and leaves a sound with nothing sticking out alone.
use pult_core::Module;
use pult_reso::Reso;
use pult_testkit::{apply, run, set_defaults, signal};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn reso(settings: &[(&str, &str)]) -> Reso {
    let mut m = Reso::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(SR, 1);
    m
}

/// Pink-ish noise (white noise through a -3 dB/oct tilt made of first-order sections), RMS ~ -26 dBFS.
fn pink(seconds: f64, seed: u32) -> Vec<f32> {
    let white = signal::noise((SR * seconds) as usize, seed, 1.0);
    let (mut b0, mut b1, mut b2) = (0.0f64, 0.0f64, 0.0f64);
    white
        .iter()
        .map(|&w| {
            let w = w as f64;
            b0 = 0.99765 * b0 + w * 0.0990460;
            b1 = 0.96300 * b1 + w * 0.2965164;
            b2 = 0.57000 * b2 + w * 1.0526913;
            ((b0 + b1 + b2 + w * 0.1848) * 0.035) as f32
        })
        .collect()
}

/// The same noise with a resonance: a band around `freq` (about a sixth of an octave wide) lifted
/// by `gain_db`, made by adding a band-passed copy.
fn with_resonance(x: &[f32], freq: f64, gain_db: f64) -> Vec<f32> {
    let c = pult_dsp::biquad::Coefs::peak(freq, 6.0, gain_db, SR);
    let mut f = pult_dsp::biquad::Biquad::default();
    x.iter().map(|&v| f.process(&c, v as f64) as f32).collect()
}

/// Level (dB) of `x` in a band around `freq`, by a Goertzel-like sum over nearby frequencies.
fn band_db(x: &[f32], freq: f64) -> f64 {
    let x = &x[x.len() / 4..];
    let mut power = 0.0;
    for k in -8..=8 {
        let f = freq * 2f64.powf(k as f64 / 96.0);
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let (s, c) = (2.0 * PI * f * i as f64 / SR).sin_cos();
            re += v as f64 * c;
            im += v as f64 * s;
        }
        power += (re * re + im * im) / (x.len() as f64).powi(2);
    }
    10.0 * power.log10()
}

fn change_db(m: &mut Reso, x: &[f32], freq: f64) -> f64 {
    let y = run(m, &[x.to_vec()], &[512]);
    let lat = m.latency();
    band_db(&y[0][lat..], freq) - band_db(&x[..x.len() - lat], freq)
}

#[test]
fn a_resonance_is_turned_down_and_the_rest_is_left_alone() {
    let x = with_resonance(&pink(4.0, 1), 3000.0, 20.0);
    let mut m = reso(&[]);
    let at_peak = change_db(&mut m, &x, 3000.0);
    let mut m = reso(&[]);
    let away = change_db(&mut m, &x, 900.0);
    let mut m = reso(&[]);
    let above = change_db(&mut m, &x, 7000.0);
    assert!(at_peak < -1.5, "the 20 dB resonance at 3 kHz changed by {at_peak:.2} dB");
    assert!(away.abs() < 0.7 && above.abs() < 1.2, "away from it: {away:.2} dB at 900 Hz, {above:.2} dB at 7 kHz");
    let r = m.report();
    assert!(r["bands_db"]["3k-6k"].as_f64().unwrap() > r["bands_db"]["300-1k"].as_f64().unwrap(), "{r}");
}

#[test]
fn noise_with_nothing_sticking_out_is_hardly_touched() {
    let x = pink(4.0, 2);
    let mut m = reso(&[]);
    run(&mut m, &[x], &[512]);
    let r = m.report();
    assert!(r["reduction"]["mean_db"].as_f64().unwrap() < 0.6, "{r}");
    assert!(r["removed_db"].as_f64().unwrap() < -22.0, "{r}");
}

#[test]
fn depth_max_and_mix_do_what_they_say() {
    let x = with_resonance(&pink(4.0, 3), 3000.0, 18.0);
    let at = |settings: &[(&str, &str)]| change_db(&mut reso(settings), &x, 3000.0);
    let (shallow, normal, deep) = (at(&[("depth", "-6")]), at(&[]), at(&[("depth", "8")]));
    assert!(shallow > normal + 0.5 && normal > deep + 1.0, "depth -6 / 0 / +8: {shallow:.2} / {normal:.2} / {deep:.2} dB");
    let capped = at(&[("depth", "8"), ("max", "2")]);
    assert!(capped > -2.3 && capped > deep + 0.5, "max 2 dB: {capped:.2} dB (uncapped {deep:.2})");
    assert!(at(&[("max", "0")]).abs() < 0.01, "max 0 is off");
    // mix 50 %: the amplitude gain is half way between 1 and the full gain
    let half = at(&[("depth", "8"), ("mix", "50")]);
    let expect = 20.0 * ((1.0 + 10f64.powf(deep / 20.0)) / 2.0).log10();
    assert!((half - expect).abs() < 0.4, "mix 50: {half:.2} dB, expected about {expect:.2}");
}

#[test]
fn it_listens_where_it_is_told_to() {
    // a resonance at 1 kHz: caught with the default low limit (450 Hz), left alone when the limit
    // is an octave above it
    let x = with_resonance(&pink(4.0, 4), 1000.0, 22.0);
    let inside = change_db(&mut reso(&[("depth", "6")]), &x, 1000.0);
    let outside = change_db(&mut reso(&[("depth", "6"), ("lo", "2000")]), &x, 1000.0);
    assert!(outside.abs() < 0.5, "an octave under the low limit: {outside:.2} dB");
    assert!(inside < outside - 0.8, "inside the limits: {inside:.2} dB");
    // a sensitivity bell makes it react more around its frequency
    let x = with_resonance(&pink(4.0, 5), 1500.0, 20.0);
    let plain = change_db(&mut reso(&[]), &x, 1500.0);
    let keen = change_db(&mut reso(&[("b2.freq", "1500"), ("b2.gain", "9")]), &x, 1500.0);
    assert!(keen < plain - 0.8, "bell +9 at 1.5 kHz: {keen:.2} dB against {plain:.2}");
}

#[test]
fn delta_is_exactly_what_was_removed() {
    let x = with_resonance(&pink(2.0, 6), 3000.0, 18.0);
    let mut a = reso(&[("depth", "6")]);
    let mut b = reso(&[("depth", "6"), ("delta", "on")]);
    let wet = run(&mut a, &[x.clone()], &[512]);
    let delta = run(&mut b, &[x.clone()], &[512]);
    let lat = a.latency();
    let worst = (lat + 4096..x.len()).map(|i| (wet[0][i] + delta[0][i] - x[i - lat]).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-6, "processed + delta differs from the delayed input by {worst:e}");
    assert!(delta[0].iter().any(|v| v.abs() > 1e-3), "delta is silent");
}

#[test]
fn a_reduction_lets_go_after_the_release_time() {
    // 1 s with the resonance, then the plain noise: the 3 kHz band comes back
    let plain = pink(3.0, 7);
    let mut x = with_resonance(&plain, 3000.0, 18.0);
    let n = SR as usize;
    x[n..].copy_from_slice(&plain[n..]);
    let slow = |release: &str| {
        let mut m = reso(&[("release", release)]);
        let y = run(&mut m, &[x.clone()], &[512]);
        let lat = m.latency();
        // level of the output against the input in the 150 ms right after the resonance stops
        let seg = n + 2400..n + 9600;
        band_db(&y[0][lat..][seg.clone()], 3000.0) - band_db(&x[seg], 3000.0)
    };
    let (fast, held) = (slow("20"), slow("800"));
    assert!(fast > -0.6, "release 20 ms: still {fast:.2} dB down 50-200 ms later");
    assert!(held < fast - 0.7, "release 800 ms: {held:.2} dB against {fast:.2} with 20 ms");
}

#[test]
fn the_window_is_the_same_length_in_time_at_every_rate() {
    for (sr, latency) in [(44100.0, 1879), (48000.0, 2047), (88200.0, 3763), (96000.0, 4095)] {
        let mut m = Reso::new();
        set_defaults(&mut m);
        m.prepare(sr, 1);
        assert_eq!(m.latency(), latency, "{sr} Hz");
    }
}

#[test]
fn defaults_on_the_programme_signal_regression() {
    // the report at the defaults on the shared programme signal (values of 2026-12-10, when the
    // module nulled against the numpy model at -94 dB): a change in the constants or the
    // arithmetic shows up here
    let mut m = reso(&[]);
    run(&mut m, &[signal::programme(SR, 4.0, -12.0)], &[512]);
    let r = m.report();
    println!("{r}");
    let near = |path: &[&str], want: f64, tol: f64| {
        let got = path.iter().fold(r.clone(), |v, k| v[*k].clone()).as_f64().unwrap();
        assert!((got - want).abs() <= tol, "{path:?}: {got}, expected {want} +- {tol}");
    };
    near(&["reduction", "mean_db"], REGRESSION[0], 0.03);
    near(&["reduction", "p95_db"], REGRESSION[1], 0.15);
    near(&["active_pct"], REGRESSION[2], 0.5);
    near(&["removed_db"], REGRESSION[3], 0.2);
}

const REGRESSION: [f64; 4] = [0.31, 0.15, 1.8, -19.3];
