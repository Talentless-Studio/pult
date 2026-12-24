//! What a saturator promises: harmonics where Saturn 2 puts them, odd vs even per style, no
//! aliasing above a stated floor, an exact mix law and output gain, no DC.
use pult_core::Module;
use pult_sat::Sat;
use pult_testkit::{apply, run, set_defaults};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn sat(settings: &[(&str, &str)]) -> Sat {
    sat_at(SR, settings)
}

fn sat_at(sr: f64, settings: &[(&str, &str)]) -> Sat {
    let mut m = Sat::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

/// Complex amplitude (re, im) of the component at `freq` over the last `n` samples at rate `sr`.
fn dft(y: &[f32], freq: f64, n: usize, sr: f64) -> (f64, f64) {
    let y = &y[y.len() - n..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let (s, c) = (2.0 * PI * freq * i as f64 / sr).sin_cos();
        re += v as f64 * c;
        im -= v as f64 * s;
    }
    (2.0 * re / n as f64, 2.0 * im / n as f64)
}

/// Wet over dry at `freq` (dB, degrees): a -40 dBFS sine, drive 0, mix 100 vs mix 0, at rate `sr`.
fn wet_over_dry(style: &str, sr: f64, freq: f64) -> (f64, f64) {
    let a = 0.01;
    let x: Vec<f32> = (0..(1.5 * sr) as usize).map(|i| (a * (2.0 * PI * freq * i as f64 / sr).sin()) as f32).collect();
    let render = |mix: &str| run(&mut sat_at(sr, &[("style", style), ("drive", "0"), ("mix", mix), ("wet", "0")]), &[x.clone()], &[512])[0].clone();
    let n = (0.5 * sr) as usize;
    let (w, d) = (dft(&render("100"), freq, n, sr), dft(&render("0"), freq, n, sr));
    let r = ((w.0 * d.0 + w.1 * d.1), (w.1 * d.0 - w.0 * d.1));
    let m2 = d.0 * d.0 + d.1 * d.1;
    (10.0 * ((r.0 * r.0 + r.1 * r.1) / (m2 * m2)).log10(), r.1.atan2(r.0).to_degrees())
}

const RATES: [f64; 6] = [44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0];
/// whole cycles in 0.5 s at every rate
const BANDS: [f64; 8] = [50.0, 100.0, 1000.0, 4000.0, 8000.0, 12500.0, 16000.0, 18000.0];

#[test]
fn style_eq_is_the_same_at_every_rate() {
    // the 48 kHz response was fitted to Saturn; every other rate has its own table fitted to it
    // (tools/satfit.py rates; residuals in NOTES.md), with the delay the module takes out of the
    // wet path. Here: 0.3 dB and 12 degrees to 8 kHz, 0.4 dB and 20 degrees to 18 kHz (44.1 kHz has
    // no latency to spare: its phase leads by up to 17 degrees at 12.5-16 kHz), and
    // nothing above -35 dB past 24 kHz (no ultrasonic resonance feeding the shaper).
    for (si, style) in ["tape", "tube"].iter().enumerate() {
        for sr in RATES {
            for f in BANDS {
                let (want, want_deg) = Sat::eq_response(si, 48000.0, f);
                let (got, deg) = Sat::eq_response(si, sr, f);
                let ddeg = (deg - want_deg + 540.0).rem_euclid(360.0) - 180.0;
                let (tol, tol_deg) = if f > 8000.0 { (0.4, 20.0) } else { (0.3, 12.0) };
                assert!((got - want).abs() <= tol && ddeg.abs() <= tol_deg, "{style} EQ at {sr} Hz, {f} Hz: {got:+.2} dB {deg:+.1} deg, at 48 kHz {want:+.2} dB {want_deg:+.1} deg");
            }
            let mut f = 24000.0;
            while f < 0.49 * sr {
                let (db, _) = Sat::eq_response(si, sr, f);
                assert!(db < -35.0, "{style} EQ at {sr} Hz: {db:+.1} dB at {f:.0} Hz");
                f *= 1.02;
            }
        }
    }
}

#[test]
fn wet_is_the_eq_lined_up_with_the_dry_at_every_rate() {
    // measured through the whole module: wet / dry at low level is exactly the designed EQ (so the
    // wet path is delayed by exactly the latency, like the dry one, and nothing else colours it)
    for (si, style) in ["tape", "tube"].iter().enumerate() {
        for sr in RATES {
            for f in [100.0, 1000.0, 4000.0, 8000.0] {
                let (db, deg) = wet_over_dry(style, sr, f);
                let (want_db, want_deg) = Sat::eq_response(si, sr, f);
                let ddeg = (deg - want_deg + 540.0).rem_euclid(360.0) - 180.0;
                assert!((db - want_db).abs() < 0.05 && ddeg.abs() < 1.0, "{style} at {sr} Hz, {f} Hz: wet/dry {db:+.3} dB {deg:+.2} deg, EQ {want_db:+.3} dB {want_deg:+.2} deg");
            }
        }
    }
}


/// A sine at `db` dBFS, `seconds` long, whole cycles at 48 kHz for 1 kHz and 5 kHz.
fn sine(freq: f64, db: f64, seconds: f64) -> Vec<f32> {
    let a = 10f64.powf(db / 20.0);
    (0..(SR * seconds) as usize).map(|i| (a * (2.0 * PI * freq * i as f64 / SR).sin()) as f32).collect()
}

/// Amplitude of the component at `freq` over the last `n` samples (a whole number of its cycles).
fn amp(y: &[f32], freq: f64, n: usize) -> f64 {
    let y = &y[y.len() - n..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let (s, c) = (2.0 * PI * freq * i as f64 / SR).sin_cos();
        re += v as f64 * c;
        im += v as f64 * s;
    }
    2.0 * (re * re + im * im).sqrt() / n as f64
}

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-15).log10()
}

/// (H2, H3) in dBc of a 1 kHz tone at `level` dBFS, all wet, no wet trim.
fn h23(style: &str, drive: f64, level: f64) -> (f64, f64) {
    let d = format!("{drive}");
    let mut m = sat(&[("style", style), ("drive", &d), ("mix", "100"), ("wet", "0")]);
    let y = run(&mut m, &[sine(1000.0, level, 0.6)], &[512]);
    let n = 24000;
    let f0 = amp(&y[0], 1000.0, n);
    (db(amp(&y[0], 2000.0, n) / f0), db(amp(&y[0], 3000.0, n) / f0))
}

/// Saturn 2 at 1 kHz (dynamics 0), measured 2026-12-10 (NOTES.md): (style, drive dB = Saturn %
/// mapped, level dBFS, H2 dBc or None for "below -100", H3 dBc). Tolerance: H3 2.5 dB, tube H2 4 dB (the fit errors, NOTES.md).
const SATURN: &[(&str, f64, f64, Option<f64>, f64)] = &[
    ("tape", 0.0, -24.0, None, -69.7),
    ("tape", 0.0, -12.0, None, -45.7),
    ("tape", 0.0, -6.0, None, -33.7),
    ("tape", 0.0, 0.0, None, -22.0),
    ("tape", 1.78, -12.0, None, -44.4), // the chain's drive (6 %)
    ("tape", 5.92, -12.0, None, -40.0), // 20 %
    ("tape", 14.80, -24.0, None, -49.3), // 50 %
    ("tape", 14.80, -12.0, None, -24.2),
    ("tube", 0.0, -24.0, Some(-45.0), -73.0),
    ("tube", 0.0, -12.0, Some(-33.3), -48.9),
    ("tube", 4.66, -24.0, Some(-39.5), -72.6), // 20 %
    ("tube", 11.64, -24.0, Some(-32.0), -72.6), // 50 %
    ("tube", 11.64, -12.0, Some(-22.2), -33.3),
];

#[test]
fn harmonics_match_saturn() {
    for &(style, drive, level, h2, h3) in SATURN {
        let (m2, m3) = h23(style, drive, level);
        assert!((m3 - h3).abs() <= 2.5, "{style} drive {drive} at {level} dBFS: H3 {m3:.1} dBc, Saturn {h3:.1}");
        match h2 {
            Some(h2) => assert!((m2 - h2).abs() <= 4.0, "{style} drive {drive} at {level} dBFS: H2 {m2:.1} dBc, Saturn {h2:.1}"),
            None => assert!(m2 < -100.0, "{style} drive {drive} at {level} dBFS: H2 {m2:.1} dBc, Saturn has none"),
        }
    }
}

#[test]
fn tape_is_odd_tube_is_even() {
    for level in [-30.0, -18.0, -6.0, 0.0, 6.0] {
        for drive in [0.0, 6.0, 20.0] {
            let (h2, h3) = h23("tape", drive, level);
            assert!(h2 < -100.0, "tape drive {drive} at {level}: H2 {h2:.1} dBc (must be symmetric)");
            assert!(h3 > -110.0, "tape drive {drive} at {level}: no H3 ({h3:.1})");
        }
    }
    // tube: the 2nd harmonic leads at low and moderate levels and grows 1 dB per dB of drive
    for level in [-30.0, -18.0] {
        let (h2, h3) = h23("tube", 0.0, level);
        assert!(h2 > h3 + 10.0, "tube at {level}: H2 {h2:.1}, H3 {h3:.1}");
    }
    let (a, _) = h23("tube", 0.0, -30.0);
    let (b, _) = h23("tube", 10.0, -30.0);
    assert!((b - a - 10.0).abs() < 1.0, "tube: 10 dB more drive moved H2 by {:.2} dB", b - a);
}

/// Phase of the component at `freq` over the last `n` samples, radians.
fn phase(y: &[f32], freq: f64, n: usize) -> f64 {
    let y = &y[y.len() - n..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let (s, c) = (2.0 * PI * freq * i as f64 / SR).sin_cos();
        re += v as f64 * c;
        im -= v as f64 * s;
    }
    im.atan2(re)
}

#[test]
fn tube_squashes_the_positive_half() {
    // Saturn's tube: H2 at 180 degrees to the doubled fundamental (measured -177 at 1 kHz, the EQ's
    // phase), DC below zero. The H2 level cannot tell the sign; on speech the wrong sign nulled at
    // -16.5 dB against Saturn instead of -29.8 (NOTES.md).
    let mut m = sat(&[("style", "tube"), ("drive", "11.64"), ("mix", "100"), ("wet", "0")]);
    let y = run(&mut m, &[sine(1000.0, -12.0, 0.6)], &[512]);
    let d = (phase(&y[0], 2000.0, 24000) - 2.0 * phase(&y[0], 1000.0, 24000)).to_degrees();
    let d = (d + 540.0).rem_euclid(360.0) - 180.0;
    assert!(d.abs() > 170.0, "tube H2 at {d:.1} degrees to the doubled fundamental, Saturn -177");
    let early: f64 = y[0][480..1440].iter().map(|&v| v as f64).sum::<f64>() / 960.0;
    assert!(early < -1e-3, "tube DC in the first 30 ms: {early:e}, Saturn's is negative");
}

#[test]
fn aliasing_stays_under_the_floor() {
    // 5 kHz, the hardest case: tape at Saturn's 100 % (a near-square wave) and tube at 100 %, 0 dBFS.
    // Every harmonic of 5 kHz folds onto a multiple of 1 kHz that is not a multiple of 5 kHz.
    // A near-square wave at 8x keeps its 1/n harmonics past 192 kHz: about -30 dBc folds back
    // (Saturn with HQ off, its default: -12 dBc; HQ Superb: -67). The chain setting stays at -61.
    // Measured table: tests/explore.rs, NOTES.md.
    for (style, drive, floor) in [("tape", "29.6", -27.0), ("tube", "23.3", -27.0), ("tape", "1.78", -58.0)] {
        let mut m = sat(&[("style", style), ("drive", drive), ("mix", "100"), ("wet", "0")]);
        let y = run(&mut m, &[sine(5000.0, 0.0, 0.5)], &[512]);
        let n = 9600;
        let f0 = amp(&y[0], 5000.0, n);
        let alias: f64 = (1..24).filter(|k| k % 5 != 0).map(|k| amp(&y[0], 1000.0 * k as f64, n).powi(2)).sum::<f64>().sqrt();
        let a = db(alias / f0);
        assert!(a < floor, "{style} drive {drive}: aliases at {a:.1} dBc (floor {floor})");
    }
}

#[test]
fn mix_is_linear_and_in_phase() {
    let x = vec![pult_testkit::signal::programme(SR, 1.0, -3.0)];
    let render = |mix: &str| run(&mut sat(&[("style", "tube"), ("drive", "10"), ("mix", mix), ("wet", "0")]), &x, &[512])[0].clone();
    let (dry, wet, half) = (render("0"), render("100"), render("50"));
    let mut err = 0.0f64;
    for i in 0..dry.len() {
        err = err.max((half[i] as f64 - 0.5 * (dry[i] as f64 + wet[i] as f64)).abs());
    }
    assert!(err < 1e-6, "mix 50 differs from the average of mix 0 and mix 100 by {err:e}");
}

#[test]
fn output_gain_is_exact() {
    let x = vec![pult_testkit::signal::programme(SR, 1.0, -6.0)];
    let a = run(&mut sat(&[("drive", "8"), ("out", "0")]), &x, &[512])[0].clone();
    let b = run(&mut sat(&[("drive", "8"), ("out", "-6.02")]), &x, &[512])[0].clone();
    let k = 10f64.powf(-6.02 / 20.0);
    let err = a.iter().zip(&b).fold(0.0f64, |m, (p, q)| m.max((*p as f64 * k - *q as f64).abs()));
    assert!(err < 1e-6, "out=-6.02 is not exactly the output turned down ({err:e})");
}

#[test]
fn no_dc() {
    // tube hard at 100 Hz makes DC in its even term: the wet path's DC blocker takes it out
    for style in ["tube", "tape"] {
        let mut m = sat(&[("style", style), ("drive", "23"), ("mix", "100"), ("wet", "0")]);
        let y = run(&mut m, &[sine(100.0, -3.0, 3.0)], &[512]);
        let tail = &y[0][y[0].len() - 48000..];
        let mean = tail.iter().map(|&v| v as f64).sum::<f64>() / tail.len() as f64;
        assert!(db(mean.abs()) < -80.0, "{style}: DC at {:.1} dBFS", db(mean.abs()));
    }
}

#[test]
fn static_curve_is_the_fitted_model() {
    // values of tools/satfit.py's model (wet(), same constants) at a few points
    for (style, drive, u, want) in [(0usize, 0.0, 0.5, 0.47391), (0, 0.0, 1.5, 0.96657), (0, 14.8, 0.3, 0.24737), (1, 0.0, -0.5, -0.51596), (1, 11.64, 0.3, 0.25908)] {
        let got = Sat::static_curve(style, drive, u);
        assert!((got - want).abs() < 2e-4, "style {style} drive {drive} u {u}: {got:.5}, model {want:.5}");
    }
}

#[test]
fn report_tells_how_hard() {
    let x = vec![pult_testkit::signal::programme(SR, 2.0, -6.0)];
    let mut light = sat(&[]);
    run(&mut light, &x, &[512]);
    let mut hard = sat(&[("drive", "20"), ("mix", "100"), ("wet", "0")]);
    run(&mut hard, &x, &[512]);
    let (l, h) = (light.report(), hard.report());
    let f = |r: &serde_json::Value, k: &str| r[k].as_f64().unwrap();
    assert!(f(&h, "harmonics_db") > f(&l, "harmonics_db") + 10.0, "light {l}\nhard {h}");
    assert!(f(&h, "nonlinear_pct") > f(&l, "nonlinear_pct"), "light {l}\nhard {h}");
    assert!(f(&l, "harmonics_in_output_db") < f(&l, "harmonics_db") - 10.0, "mix 20 % and -1 dB must put the harmonics further down in the output: {l}");
    assert!(h["level_re_onset"]["p95_db"].as_f64().unwrap() > l["level_re_onset"]["p95_db"].as_f64().unwrap() + 10.0);
}

#[test]
fn report_numbers_are_right() {
    let f = |r: &serde_json::Value, k: &str| r[k].as_f64().unwrap();
    // tape, drive 0, 1 kHz at -12 dBFS: the only added content is H3 (-45.6 dBc, h23 above) and
    // a little H5: harmonics_db is their level under the wet signal
    let mut m = sat(&[("drive", "0"), ("mix", "100"), ("wet", "0")]);
    run(&mut m, &[sine(1000.0, -12.0, 1.0)], &[512]);
    let r = m.report();
    let (_, h3) = h23("tape", 0.0, -12.0);
    assert!((f(&r, "harmonics_db") - h3).abs() < 0.5, "harmonics_db {} vs H3 {h3:.1}: {r}", f(&r, "harmonics_db"));
    // the level re onset: the sine's peak after the EQ against the reported onset
    let eq = Sat::eq_response(0, SR, 1000.0).0;
    let want = -12.0 + eq - f(&r, "onset_dbfs");
    let p50 = r["level_re_onset"]["p50_db"].as_f64().unwrap();
    assert!((p50 - want).abs() < 0.2, "level_re_onset p50 {p50} vs {want:.2}: {r}");
    assert!((f(&r, "nonlinear_pct") - if want > 0.0 { 100.0 } else { 0.0 }).abs() < 1.0, "{r}");
    // tube, drive 0, 100 Hz at -24 dBFS: H2 (about -45 dBc) and nothing else; the DC blocker's
    // phase shift at 100 Hz (about -36 dB if counted) must not show as harmonics
    let mut m = sat(&[("style", "tube"), ("drive", "0"), ("mix", "100"), ("wet", "0")]);
    let y = run(&mut m, &[sine(100.0, -24.0, 2.0)], &[512]);
    let r = m.report();
    let n = 48000;
    let h2 = db(amp(&y[0], 200.0, n) / amp(&y[0], 100.0, n));
    assert!((f(&r, "harmonics_db") - h2).abs() < 1.0, "tube harmonics_db {} vs H2 {h2:.1}: {r}", f(&r, "harmonics_db"));
    // the tube's onset counts its even part: at the reported onset H2 is about -46 dBc (1 % of
    // bend in one half-wave), not -33 as when only the odd part counted
    let on = f(&r, "onset_dbfs") - Sat::eq_response(1, SR, 1000.0).0;
    let (h2_on, _) = h23("tube", 0.0, on);
    assert!(h2_on < -40.0, "tube at its reported onset ({on:.1} dBFS in): H2 {h2_on:.1} dBc");
}

#[test]
fn drive_changes_glide_without_overshoot() {
    // drive 0 -> 20 dB at low level: the small-signal wet gain must move monotonically from one
    // value to the other (g and c glide in dB), never above the end value
    let mut m = sat(&[("drive", "0"), ("mix", "100"), ("wet", "0")]);
    let a = 1e-3;
    let x: Vec<f32> = (0..48000).map(|i| (a * (2.0 * PI * 1000.0 * i as f64 / SR).sin()) as f32).collect();
    let mut y = x.clone();
    let half = 24000;
    {
        let (p, q) = y.split_at_mut(half);
        m.process(&mut [p]);
        m.set(1, 20.0);
        m.process(&mut [q]);
    }
    // peak per cycle (48 samples), from the change on
    let peaks: Vec<f64> = y[half..].chunks(48).map(|c| c.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64))).collect();
    let end = *peaks.last().unwrap();
    let max = peaks.iter().cloned().fold(0.0, f64::max);
    assert!(max <= end * 1.01, "wet small-signal level overshoots after a drive step: max {:.2} dB over the end value", db(max / end));
}

#[test]
fn style_change_is_smooth() {
    // tape -> tube -> tape on a running 200 Hz tone at -12 dBFS. Each change is placed where the
    // two styles' outputs differ most; the output must cross over to the other style gradually
    // (20 ms), not in one sample, and both EQs and the DC blocker stay live (no frozen state).
    let x = sine(200.0, -12.0, 1.5);
    let settings = |style: &'static str| [("style", style), ("drive", "6"), ("mix", "100"), ("wet", "0")];
    let tape = run(&mut sat(&settings("tape")), &[x.clone()], &[512])[0].clone();
    let tube = run(&mut sat(&settings("tube")), &[x.clone()], &[512])[0].clone();
    let d = |i: usize| (tube[i] - tape[i]) as f64;
    let at = |from: usize| (from..from + 240).max_by(|&i, &j| d(i).abs().total_cmp(&d(j).abs())).unwrap();
    let (at1, at2) = (at(24000), at(48000));
    let mut m = sat(&settings("tape"));
    let mut y = x.clone();
    {
        let (a, rest) = y.split_at_mut(at1);
        let (b, c) = rest.split_at_mut(at2 - at1);
        m.process(&mut [a]);
        m.set(0, 1.0);
        m.process(&mut [b]);
        m.set(0, 0.0);
        m.process(&mut [c]);
    }
    for (at, from) in [(at1, &tape), (at2, &tube)] {
        let e = |i: usize| (y[i] - from[i]) as f64;
        let jump = (at..at + 2880).map(|i| (e(i) - e(i - 1)).abs()).fold(0.0, f64::max);
        assert!(jump < 0.1 * d(at).abs(), "style change at sample {at}: the output moves {jump:.4} in one sample, the styles differ by {:.4} there", d(at).abs());
    }
    // after returning to tape: the mean over the last 0.25 s is the tape's (zero), not a decaying DC
    let tail = &y[y.len() - 12000..];
    let mean = tail.iter().map(|&v| v as f64).sum::<f64>() / tail.len() as f64;
    assert!(mean.abs() < 1e-4, "DC after switching back to tape: {mean:e}");
}

#[test]
fn curves_never_fold_back() {
    // the tube's square term outgrows its knee past t ~ 3.7 (reached at drive 23.3 from about
    // -11 dBFS): the curve is held flat from its peak, so more input never means less output
    for (style, drive) in [(0usize, 36.0), (1, 23.3), (1, 36.0)] {
        let mut prev = f64::NEG_INFINITY;
        for i in 0..=8000 {
            let u = -2.0 + 4.0 * i as f64 / 8000.0;
            let v = Sat::static_curve(style, drive, u);
            assert!(v >= prev - 1e-12, "style {style} drive {drive}: the curve falls at u = {u:.4} ({prev:.5} -> {v:.5})");
            prev = v;
        }
    }
}
