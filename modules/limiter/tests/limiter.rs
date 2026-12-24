//! What a limiter promises: the ceiling, by an independent meter; and what it must not do.
use pult_core::Module;
use pult_dsp::truepeak::true_peak;
use pult_limiter::Limiter;
use pult_testkit::{apply, peak, run, set_defaults, signal};
use std::f64::consts::PI;

fn limiter(settings: &[(&str, &str)], sr: f64, channels: usize) -> Limiter {
    let mut m = Limiter::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

/// 16 points per sample, 32 taps: much finer than the limiter's own detector.
fn tp_db(x: &[f32]) -> f64 {
    20.0 * true_peak(x, 16, 32).log10()
}

/// (name, signal, how far over the ceiling the 16x meter may read, dB). Programme and tones: the
/// ceiling is the ceiling. Squares, clicks and full-band noise have no single "true" peak (the
/// longer the meter's kernel, the more it reads), so they get the measured spread, as a guard
/// against regressions. Every signal ends with silence: the limiter must see it end.
fn nasty(sr: f64) -> Vec<(&'static str, Vec<f32>, f64)> {
    let n = sr as usize;
    let mut v: Vec<(&'static str, Vec<f32>, f64)> = vec![
        ("programme +12 dB", signal::programme(sr, 3.0, 12.0), 0.02),
        // samples at +-0.707 of a full-scale sine: the classic +3 dB inter-sample peak, gated on and off
        ("fs/4 at 45 degrees", (0..2 * n).map(|i| if (i / 3000) % 2 == 0 { (1.4 * (2.0 * PI * 0.25 * i as f64 + PI / 4.0).sin()) as f32 } else { 0.0 }).collect(), 0.02),
        ("high sine sweep", (0..2 * n).map(|i| { let t = i as f64 / sr; (2.0 * (2.0 * PI * (8000.0 * t + 3000.0 * t * t)).sin()) as f32 }).collect(), 0.35),
        ("square", (0..n).map(|i| if (i / 50) % 2 == 0 { 1.0 } else { -1.0 }).collect(), 0.15),
        ("clicks", (0..n).map(|i| if i % 4001 == 0 { 3.0 } else if i % 4001 == 1 { -3.0 } else { 0.0 }).collect(), 0.2),
        ("noise +6 dB", signal::noise(2 * n, 11, 2.0), 1.2),
    ];
    for s in v.iter_mut() {
        s.1.extend(std::iter::repeat(0.0).take(4000));
    }
    v
}

#[test]
fn true_peak_stays_under_the_ceiling() {
    for sr in [44100.0, 48000.0, 96000.0] {
        for (ceiling, settings) in [(-1.0, vec![("ceiling", "-1")]), (-0.1, vec![("ceiling", "-0.1"), ("gain", "6"), ("lookahead", "0.3"), ("release", "5"), ("slow", "0")])] {
            for (name, x, tolerance) in nasty(sr) {
                let mut m = limiter(&settings, sr, 1);
                let y = run(&mut m, &[x], &[512]);
                let tp = tp_db(&y[0]);
                assert!(tp <= ceiling + tolerance, "{sr} Hz, {name}, ceiling {ceiling}: true peak {tp:.3} dBTP");
                // the sample peak never passes the ceiling, whatever the signal
                assert!(20.0 * (peak(&y[0]) as f64).log10() <= ceiling + 1e-4, "{sr} Hz, {name}: sample peak over the ceiling");
            }
        }
    }
}

#[test]
fn sample_peak_is_exact_without_true_peak() {
    for (name, x, _) in nasty(48000.0) {
        let mut m = limiter(&[("truepeak", "off"), ("ceiling", "-3"), ("gain", "9")], 48000.0, 1);
        let y = run(&mut m, &[x], &[512]);
        let limit = 10f32.powf(-3.0 / 20.0);
        assert!(peak(&y[0]) <= limit * 1.000001, "{name}: sample peak {} over {limit} ({:.4} dB)", peak(&y[0]), 20.0 * (peak(&y[0]) / limit).log10());
    }
}

#[test]
fn stereo_ceiling_holds_for_every_link() {
    let sr = 48000.0;
    let (mut l, mut r) = (signal::programme(sr, 2.0, 9.0), signal::programme(sr, 2.0, -20.0));
    r.reverse();
    l.extend(std::iter::repeat(0.0).take(4000));
    r.extend(std::iter::repeat(0.0).take(4000));
    for link in ["0", "50", "100"] {
        let mut m = limiter(&[("link", link)], sr, 2);
        let y = run(&mut m, &[l.clone(), r.clone()], &[512]);
        for ch in &y {
            assert!(tp_db(ch) <= -1.0 + 0.02, "link {link}: {:.3} dBTP", tp_db(ch));
        }
        // the quiet channel: fully linked it is turned down with the loud one, unlinked it is left alone
        let lat = m.latency();
        // (gain 0: below the ceiling the limiter is unity, whatever the ceiling)
        let moved = r.iter().zip(&y[1][lat..]).any(|(a, b)| (a - b).abs() > 1e-4);
        assert_eq!(moved, link != "0", "link {link}");
    }
}

#[test]
fn a_steady_tone_over_the_ceiling() {
    // 1 kHz, 3 dB over the ceiling (whole periods: no leakage). Returns (level of the
    // fundamental re the ceiling, THD), both in dB, once the gain has settled.
    let sr = 48000.0;
    let measure = |settings: &[(&str, &str)]| {
        let x = signal::sine(sr, 1000.0, 3.0, 10f64.powf(2.0 / 20.0));
        let mut m = limiter(settings, sr, 1);
        let y = run(&mut m, &[x], &[512]);
        let tail = &y[0][2 * sr as usize..];
        let n = tail.len();
        let bin = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &v) in tail.iter().enumerate() {
                let (s, c) = (2.0 * PI * f * i as f64 / sr).sin_cos();
                re += v as f64 * c;
                im += v as f64 * s;
            }
            2.0 * (re * re + im * im).sqrt() / n as f64
        };
        let fundamental = bin(1000.0);
        let harmonics: f64 = (2..=9).map(|h| bin(1000.0 * h as f64).powi(2)).sum::<f64>().sqrt();
        (20.0 * fundamental.log10() + 1.0, 20.0 * (harmonics / fundamental).log10())
    };
    // clean character: the gain settles, the output is a pure sine at the ceiling
    let (level, thd) = measure(&[("lookahead", "1.5"), ("release", "60"), ("slow", "500")]);
    assert!(level.abs() < 0.05 && thd < -80.0, "clean: level {level:.2} dB, THD {thd:.1} dB");
    // fast character (the defaults): the slow stage carries most, the rest is shaved every cycle.
    // Bounds from the measurement of 2026-12-10 (+0.07 dB, -38.9 dB; Pro-L 2: +0.14 dB, -30.8 dB)
    let (level, thd) = measure(&[]);
    assert!(level > -0.05 && level < 0.2 && thd < -35.0, "fast: level {level:.2} dB, THD {thd:.1} dB");
}

#[test]
fn the_report_tells_what_happened() {
    let sr = 48000.0;
    // quiet programme: nothing to do
    let mut m = limiter(&[], sr, 1);
    run(&mut m, &[signal::programme(sr, 2.0, -12.0)], &[512]);
    let r = m.report();
    assert_eq!(r["gain_reduction"]["active_pct"], 0.0);
    assert_eq!(r["gain_reduction"]["max_db"], 0.0);
    // 8 dB over: clearly working, and never more reduction than the overshoot
    let mut m = limiter(&[("gain", "8"), ("ceiling", "0")], sr, 1);
    let x = signal::programme(sr, 4.0, 0.0);
    let over_db = 20.0 * true_peak(&x, 16, 32).log10() + 8.0;
    run(&mut m, &[x], &[512]);
    let r = m.report();
    let gr = &r["gain_reduction"];
    assert!(gr["active_pct"].as_f64().unwrap() > 5.0, "{gr}");
    let max = gr["max_db"].as_f64().unwrap();
    assert!(max > over_db - 1.0 && max < over_db + 0.3, "max reduction {max} dB for a peak {over_db:.2} dB over");
    assert!(gr["median_db"].as_f64().unwrap() <= gr["p95_db"].as_f64().unwrap());
    assert!(r["over_ceiling_pct"].as_f64().unwrap() > 0.0);
}

#[test]
fn single_peaks_release_fast_sustained_level_goes_to_the_slow_stage() {
    let sr = 48000.0;
    // one click 12 dB over: 100 ms later the gain is back within 1 dB
    let mut x = vec![0.05f32; sr as usize];
    x[1000] = 4.0;
    // (the clean character: the fast stage has a release of its own)
    let clean = [("ceiling", "0"), ("lookahead", "1.5"), ("release", "60"), ("slow", "500")];
    let mut m = limiter(&clean, sr, 1);
    let y = run(&mut m, &[x.clone()], &[512]);
    let lat = m.latency();
    let gain_at = |i: usize| 20.0 * (y[0][i + lat] as f64 / x[i] as f64).abs().log10();
    assert!(gain_at(1000) < -11.9, "the click itself: {:.2} dB", gain_at(1000));
    // release is a time constant in dB: about a third left after one, a few % after three
    assert!(gain_at(1000 + 2880) > -5.5 && gain_at(1000 + 2880) < -3.5, "60 ms (one release time) after a click: {:.2} dB", gain_at(1000 + 2880));
    assert!(gain_at(1000 + 14400) > -0.5, "300 ms after a click: {:.2} dB", gain_at(1000 + 14400));
    assert!(gain_at(900) > -0.01, "2 ms before the click the gain must still be up: {:.3} dB", gain_at(900));
    // the fast character (the defaults): back up within a millisecond
    let mut m = limiter(&[("ceiling", "0")], sr, 1);
    let y = run(&mut m, &[x.clone()], &[512]);
    let lat = m.latency();
    let gain_at = |i: usize| 20.0 * (y[0][i + lat] as f64 / x[i] as f64).abs().log10();
    assert!(gain_at(1000) < -11.9, "the click itself: {:.2} dB", gain_at(1000));
    assert!(gain_at(1000 + 48) > -0.5, "1 ms after a click: {:.2} dB", gain_at(1000 + 48));
    assert!(gain_at(1000 - 24) > -0.01, "0.5 ms before the click: {:.3} dB", gain_at(1000 - 24));
    // a sustained tone 6 dB over: in the clean character the slow stage carries nearly all of
    // it, in the fast one more than half
    let mut m = limiter(&clean, sr, 1);
    run(&mut m, &[signal::sine(sr, 220.0, 3.0, 2.0)], &[512]);
    let r = m.report();
    assert!(r["slow_stage_db"].as_f64().unwrap() > 4.5, "{r}");
    let mut m = limiter(&[("ceiling", "0")], sr, 1);
    run(&mut m, &[signal::sine(sr, 220.0, 3.0, 2.0)], &[512]);
    let r = m.report();
    assert!(r["slow_stage_db"].as_f64().unwrap() > 3.0, "{r}");
    // with slow=0 nothing goes there
    let mut m = limiter(&[("ceiling", "0"), ("slow", "0")], sr, 1);
    run(&mut m, &[signal::sine(sr, 220.0, 3.0, 2.0)], &[512]);
    assert_eq!(m.report()["slow_stage_db"], 0.0);
}

#[test]
fn non_finite_input_is_silenced_before_the_chain_and_reported() {
    // the session's guard, checked here because it needs a real module behind it
    let sr = 48000.0;
    let mut s = pult_core::Session::single(Box::new(Limiter::new()));
    s.prepare(sr, 1);
    let mut x = signal::programme(sr, 1.0, 6.0);
    x[1000] = f32::NAN;
    x[2000] = f32::INFINITY;
    let clean_tail = pult_testkit::run_session(&mut s, &[x.clone()], 256);
    assert!(clean_tail[0].iter().all(|v| v.is_finite()));
    let r = s.report();
    assert!(r["problem"].as_str().unwrap().starts_with("2 non-finite samples"), "{}", r["problem"]);
    // and the limiter still limits afterwards: nothing latched
    assert!(r["slots"][0]["did"]["gain_reduction"]["max_db"].as_f64().unwrap() > 1.0, "{r}");
    assert!(peak(&clean_tail[0][4000..]) <= 10f32.powf(-1.0 / 20.0) * 1.0001);
}

#[test]
fn a_lookahead_change_that_moves_no_sample_does_not_interrupt_the_audio() {
    // 1.00 and 1.01 ms are both 48 samples at 48 kHz: setting one after the other must not clear
    // the delay line (a hole of silence in running audio)
    let sr = 48000.0;
    let x = signal::sine(sr, 440.0, 1.0, 0.25);
    let mut m = limiter(&[("lookahead", "1")], sr, 1);
    let lat = m.latency();
    let mut y = x.clone();
    let (a, b) = y.split_at_mut(24000);
    m.process(&mut [a]);
    apply(&mut m, &[("lookahead", "1.01")]);
    assert_eq!(m.latency(), lat);
    m.process(&mut [b]);
    assert!(x[..x.len() - lat].iter().zip(&y[lat..]).all(|(p, q)| p == q), "the audio was interrupted");
}

/// Pro-L 2 with Gain 0 / Output Level -1 (a trim that only catches peaks) is gain=-1 ceiling=-1:
/// under the ceiling the output is the input 1 dB down, and a peak over it still stops at it.
#[test]
fn negative_gain_is_a_trim_before_the_limiter() {
    let sr = 48_000.0;
    let quiet: Vec<f32> = (0..24_000).map(|i| (0.5 * (2.0 * PI * 440.0 * i as f64 / sr).sin()) as f32).collect();
    let mut m = limiter(&[("gain", "-1"), ("ceiling", "-1")], sr, 1);
    let lat = m.latency();
    let y = run(&mut m, &[quiet.clone()], &[512]);
    let g = 10f64.powf(-1.0 / 20.0);
    for i in 2000..20_000 {
        assert!((y[0][i + lat] as f64 - g * quiet[i] as f64).abs() < 1e-6, "sample {i}");
    }
    assert_eq!(m.report()["gain_reduction"]["max_db"].as_f64().unwrap_or(0.0), 0.0);
    let mut loud = signal::programme(sr, 2.0, 6.0);
    loud.extend(std::iter::repeat(0.0).take(4000));
    let mut m = limiter(&[("gain", "-1"), ("ceiling", "-1")], sr, 1);
    let y = run(&mut m, &[loud], &[512]);
    assert!(tp_db(&y[0]) <= -1.0 + 0.02, "true peak {:.2} dB", tp_db(&y[0]));
}
