//! The stereo module's own tests: the exact identities of the matrix, the side cut's response at
//! every rate, the width law as measured on Ozone 11 Imager, glides without clicks, listen,
//! balance, one channel, the report.
use pult_core::Module;
use pult_stereo::{width_gains, Stereo};
use pult_testkit::{apply, run, signal};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn make(settings: &[(&str, &str)], sr: f64, channels: usize) -> Stereo {
    let mut m = Stereo::new();
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

fn render(settings: &[(&str, &str)], x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut m = make(settings, SR, x.len());
    run(&mut m, x, &[512])
}

fn noise(seed: u32, n: usize, amp: f32) -> Vec<f32> {
    signal::noise(n, seed, amp)
}

/// Two different signals on the two channels: mid and side both present.
fn wide(n: usize) -> Vec<Vec<f32>> {
    vec![noise(3, n, 0.3), noise(4, n, 0.2)]
}

fn ms(x: &[Vec<f32>]) -> (Vec<f64>, Vec<f64>) {
    let m = x[0].iter().zip(&x[1]).map(|(&l, &r)| 0.5 * (l as f64 + r as f64)).collect();
    let s = x[0].iter().zip(&x[1]).map(|(&l, &r)| 0.5 * (l as f64 - r as f64)).collect();
    (m, s)
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let e: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let p: f64 = b.iter().map(|y| y * y).sum();
    10.0 * (e / p.max(1e-30)).log10()
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

#[test]
fn defaults_are_a_bit_exact_pass() {
    let n = 48000;
    let mut x = wide(n);
    // values a matrix could round: tiny next to huge, denormal, negative zero
    x[0][10] = 1e-30;
    x[1][10] = 1.0;
    x[0][11] = 3.0e-39;
    x[1][11] = -0.0;
    x[0][12] = 0.999_999_9;
    x[1][12] = -0.999_999_9;
    let y = render(&[], &x);
    assert!(y[0] == x[0] && y[1] == x[1], "the defaults change the signal");
    let y = render(&[("mid", "0"), ("side", "0"), ("width", "100"), ("side_cut", "20"), ("listen", "stereo"), ("balance", "0")], &x);
    assert!(y[0] == x[0] && y[1] == x[1], "neutral settings written out change the signal");
}

#[test]
fn width_zero_is_mono() {
    let x = wide(48000);
    let y = render(&[("width", "0")], &x);
    assert!(y[0] == y[1], "width 0: left and right differ");
    let (m, _) = ms(&x);
    let out: Vec<f64> = y[0].iter().map(|&v| v as f64).collect();
    assert!(rel_err(&out, &m) < -140.0, "width 0: the output is not (L+R)/2 ({:.1} dB)", rel_err(&out, &m));
}

#[test]
fn mid_and_side_gains_on_pure_mid_and_pure_side() {
    let n = 48000;
    let a = noise(7, n, 0.3);
    let pure_mid = vec![a.clone(), a.clone()];
    let pure_side = vec![a.clone(), a.iter().map(|v| -v).collect()];
    for (mid, side) in [("6", "-12"), ("-9.5", "4"), ("-60", "0"), ("0", "-60"), ("12", "12")] {
        let gm = if mid == "-60" { 0.0 } else { 10f64.powf(mid.parse::<f64>().unwrap() / 20.0) };
        let gs = if side == "-60" { 0.0 } else { 10f64.powf(side.parse::<f64>().unwrap() / 20.0) };
        let set = [("mid", mid), ("side", side)];
        // pure mid: only `mid` acts, the side stays exactly zero
        let y = render(&set, &pure_mid);
        let (m, s) = ms(&y);
        assert!(s.iter().all(|&v| v == 0.0), "mid={mid} side={side}: a pure mid signal gets a side");
        let want: Vec<f64> = a.iter().map(|&v| v as f64 * gm).collect();
        if gm == 0.0 {
            assert!(m.iter().all(|&v| v == 0.0), "mid=-60 is not silence");
        } else {
            assert!(rel_err(&m, &want) < -140.0, "mid={mid}: pure mid comes out at the wrong level ({:.1} dB)", rel_err(&m, &want));
        }
        // pure side: only `side` acts, the mid stays exactly zero
        let y = render(&set, &pure_side);
        let (m, s) = ms(&y);
        assert!(m.iter().all(|&v| v == 0.0), "mid={mid} side={side}: a pure side signal gets a mid");
        let want: Vec<f64> = a.iter().map(|&v| v as f64 * gs).collect();
        if gs == 0.0 {
            assert!(s.iter().all(|&v| v == 0.0), "side=-60 is not silence");
        } else {
            assert!(rel_err(&s, &want) < -140.0, "side={side}: pure side comes out at the wrong level ({:.1} dB)", rel_err(&s, &want));
        }
    }
}

#[test]
fn width_scales_the_side_as_ozone_imager() {
    // Ozone 11 Imager, single band, measured with tools/probe_imager.py (NOTES.md, "Width law"):
    // its Width -100..+100 = width 0..200 here; the mid stays, the side is scaled by width / 100.
    for (width, side_db) in [(0.0, f64::NEG_INFINITY), (50.0, -6.0206), (100.0, 0.0), (150.0, 3.5218), (200.0, 6.0206)] {
        let (wm, ws) = width_gains(width);
        assert_eq!(wm, 1.0, "width {width}: the mid moved");
        assert!((db(ws) - side_db).abs() < 1e-3 || (ws == 0.0 && side_db.is_infinite()), "width {width}: side {:.3} dB, Ozone {side_db:.3}", db(ws));
    }
    // and the module applies it: width 150 on a wide signal = side x 1.5, mid untouched
    let x = wide(48000);
    let y = render(&[("width", "150")], &x);
    let ((m0, s0), (m1, s1)) = (ms(&x), ms(&y));
    let s_want: Vec<f64> = s0.iter().map(|v| v * 1.5).collect();
    assert!(rel_err(&m1, &m0) < -140.0 && rel_err(&s1, &s_want) < -140.0);
}

/// Steady-state level (dB re the input) of what comes out of `channel` / of the mid / of the side
/// for a sine at `f` fed as `input` = "side" (pure side), "mid" (pure mid) or "left" (hard left).
fn sine_response(set: &[(&str, &str)], input: &str, f: f64, sr: f64) -> (f64, f64, f64, f64) {
    let n = (sr * 1.5) as usize;
    let a: Vec<f32> = (0..n).map(|i| (0.5 * (2.0 * PI * f * i as f64 / sr).sin()) as f32).collect();
    let z = vec![0.0f32; n];
    let x = match input {
        "side" => vec![a.clone(), a.iter().map(|v| -v).collect()],
        "mid" => vec![a.clone(), a.clone()],
        _ => vec![a.clone(), z],
    };
    let mut m = make(set, sr, 2);
    let y = run(&mut m, &x, &[512]);
    let (mid, side) = ms(&y);
    let rms = |v: &[f64]| (v[n / 2..].iter().map(|v| v * v).sum::<f64>() / (n - n / 2) as f64).sqrt();
    let rms32 = |v: &[f32]| rms(&v.iter().map(|&x| x as f64).collect::<Vec<_>>());
    let reference = 0.5 / 2f64.sqrt();
    (db(rms32(&y[0]) / reference), db(rms32(&y[1]) / reference), db(rms(&mid) / reference), db(rms(&side) / reference))
}

#[test]
fn side_cut_minimum_is_a_butterworth_high_pass_at_every_rate() {
    for sr in [44100.0, 48000.0, 96000.0] {
        for (slope, order) in [("12", 2), ("24", 4), ("48", 8)] {
            for (f, fc) in [(150.0, 150.0), (75.0, 150.0), (37.5, 150.0), (600.0, 150.0), (2400.0, 150.0), (40.0, 80.0), (900.0, 600.0)] {
                let want = -10.0 * (1.0 + (fc / f as f64).powi(2 * order)).log10();
                let (_, _, _, got) = sine_response(&[("side_cut", &format!("{fc}")), ("side_slope", slope)], "side", f, sr);
                let tol = if want < -40.0 { 1.0 } else { 0.05 };
                assert!((got - want).abs() < tol, "{sr} Hz, {slope} dB/oct, cut {fc}: side at {f} Hz is {got:.2} dB, Butterworth {want:.2}");
            }
        }
    }
}

#[test]
fn side_cut_matched_is_linkwitz_riley_and_keeps_the_mid_level() {
    for sr in [44100.0, 48000.0, 96000.0] {
        for (slope, n) in [("12", 1), ("24", 2), ("48", 4)] {
            let set = [("side_cut", "150"), ("side_slope", slope), ("side_phase", "matched")];
            for f in [150.0, 75.0, 300.0, 1200.0, 40.0] {
                let want = -20.0 * (1.0 + (150.0 / f as f64).powi(2 * n)).log10();
                let (_, _, _, got) = sine_response(&set, "side", f, sr);
                let tol = if want < -40.0 { 1.0 } else { 0.05 };
                assert!((got - want).abs() < tol, "{sr} Hz, matched {slope}: side at {f} Hz is {got:.2} dB, Linkwitz-Riley {want:.2}");
                // the mid goes through an all-pass: its level does not move
                let (_, _, mid, _) = sine_response(&set, "mid", f, sr);
                // (0.02: the RMS over a window that is not a whole number of periods)
                assert!(mid.abs() < 0.02, "{sr} Hz, matched {slope}: the mid at {f} Hz changes by {mid:.3} dB");
            }
        }
    }
}

#[test]
fn side_cut_image_above_the_cut() {
    // a source hard left, an octave and more above a 150 Hz cut: how much of it the right
    // channel gets. Minimum phase turns the side alone (the numbers in HELP and NOTES); matched
    // turns mid and side alike and leaves only the low-passed side, the mono part, on the right.
    let leak = |slope: &str, phase: &str, f: f64| {
        let (l, r, _, _) = sine_response(&[("side_cut", "150"), ("side_slope", slope), ("side_phase", phase)], "left", f, SR);
        r - l
    };
    for (slope, at2, at4, at10) in [("12", -8.0, -14.8, -23.0), ("24", -1.8, -9.3, -17.6), ("48", 12.0, -2.5, -11.6)] {
        for (ratio, want) in [(2.0, at2), (4.0, at4), (10.0, at10)] {
            let got = leak(slope, "minimum", 150.0 * ratio);
            assert!((got - want).abs() < 0.3, "minimum {slope}: hard left at {ratio} x the cut reaches the right at {got:.1} dB, HELP says {want}");
        }
    }
    for (slope, n) in [("12", 1), ("24", 2), ("48", 4)] {
        for ratio in [2.0f64, 4.0, 10.0] {
            // the right gets LP(L / 2) (LR low-pass), the left keeps about all of it
            let want = -20.0 * (1.0 + ratio.powi(2 * n)).log10() - 6.02;
            let got = leak(slope, "matched", 150.0 * ratio);
            assert!((got - want).abs() < 1.0, "matched {slope}: hard left at {ratio} x the cut reaches the right at {got:.1} dB, expected {want:.1}");
        }
    }
}

#[test]
fn side_cut_leaves_the_mid_untouched() {
    let x = wide(96000);
    let plain = render(&[("mid", "-3"), ("side", "2")], &x);
    let cut = render(&[("mid", "-3"), ("side", "2"), ("side_cut", "300"), ("side_slope", "48")], &x);
    let ((m0, s0), (m1, s1)) = (ms(&plain), ms(&cut));
    assert!(rel_err(&m1, &m0) < -140.0, "the side cut changes the mid ({:.1} dB)", rel_err(&m1, &m0));
    assert!(rel_err(&s1, &s0) > -40.0, "the side cut does nothing to the side");
    // and a pure-mid input goes through exactly as without the cut
    let a = noise(9, 48000, 0.3);
    let pure_mid = vec![a.clone(), a];
    assert!(render(&[("side_cut", "300")], &pure_mid) == render(&[], &pure_mid), "a pure mid signal is changed by the side cut");
}

#[test]
fn one_channel_is_the_mid() {
    let a = noise(11, 48000, 0.3);
    for set in [vec![("mid", "-4.5")], vec![("mid", "-4.5"), ("side", "-60"), ("width", "0"), ("side_cut", "500"), ("balance", "-70")]] {
        let mono = render(&set, &[a.clone()]);
        let want: Vec<f32> = a.iter().map(|&v| (v as f64 * 10f64.powf(-4.5 / 20.0)) as f32).collect();
        assert!(mono[0] == want, "one channel with {set:?} is not x * mid");
        // the same as each channel of a stereo signal with identical channels (balance aside)
        let set_no_bal: Vec<_> = set.iter().filter(|(k, _)| *k != "balance").cloned().collect();
        let dual = render(&set_no_bal, &[a.clone(), a.clone()]);
        assert!(dual[0] == mono[0] && dual[1] == mono[0], "one channel differs from dual mono with {set_no_bal:?}");
    }
    let silent = render(&[("listen", "side")], &[a.clone()]);
    assert!(silent[0].iter().all(|&v| v == 0.0), "listen=side on one channel is not silence");
    let mid = render(&[("listen", "mid"), ("mid", "-4.5")], &[a.clone()]);
    assert!(mid == render(&[("mid", "-4.5")], &[a]), "listen=mid on one channel changes it");
}

#[test]
fn listen_mid_and_side() {
    let x = wide(48000);
    let set = [("mid", "-2"), ("side", "5"), ("width", "80")];
    let (m, s) = ms(&render(&set, &x));
    let y = render(&[set[0], set[1], set[2], ("listen", "mid")], &x);
    assert!(y[0] == y[1], "listen=mid: the sides differ");
    let out: Vec<f64> = y[0].iter().map(|&v| v as f64).collect();
    assert!(rel_err(&out, &m) < -130.0, "listen=mid is not the processed mid ({:.1} dB)", rel_err(&out, &m));
    let y = render(&[set[0], set[1], set[2], ("listen", "side")], &x);
    assert!(y[0] == y[1], "listen=side: the sides differ");
    let out: Vec<f64> = y[0].iter().map(|&v| v as f64).collect();
    assert!(rel_err(&out, &s) < -130.0, "listen=side is not the processed side ({:.1} dB)", rel_err(&out, &s));
}

#[test]
fn balance_is_reapers_stereo_balance() {
    let x = wide(48000);
    for (bal, gl, gr) in [(50.0, 0.5, 1.0), (-25.0, 1.0, 0.75), (100.0, 0.0, 1.0), (-100.0, 1.0, 0.0)] {
        let y = render(&[("balance", &format!("{bal}"))], &x);
        for (c, g) in [(0usize, gl), (1, gr)] {
            let want: Vec<f64> = x[c].iter().map(|&v| v as f64 * g).collect();
            let got: Vec<f64> = y[c].iter().map(|&v| v as f64).collect();
            if g == 0.0 {
                assert!(got.iter().all(|&v| v == 0.0), "balance {bal}: channel {c} not silent");
            } else {
                assert!(rel_err(&got, &want) < -140.0, "balance {bal}: channel {c} gain wrong");
            }
        }
    }
}

#[test]
fn settings_made_before_audio_apply_at_once() {
    // an offline render starts right: no glide from the defaults on the first samples
    let x = wide(4800);
    let mut m = Stereo::new();
    apply(&mut m, &[("mid", "-6"), ("side", "-60"), ("side_cut", "200"), ("listen", "mid"), ("balance", "30")]);
    m.prepare(SR, 2);
    let y = run(&mut m, &x, &[64]);
    let g = 10f64.powf(-6.0 / 20.0);
    let want = 0.5 * (x[0][0] as f64 + x[1][0] as f64) * g;
    assert!((y[1][0] as f64 - want).abs() < 1e-7, "first sample {} instead of {want}", y[1][0]);
    assert!((y[0][0] as f64 - want * 0.7).abs() < 1e-7, "balance not applied at once");
}

/// The largest jump of the second difference of the output: a click shows up there; a 60 Hz
/// sine has 4e-5 of it at 48 kHz.
fn click(y: &[f32]) -> f64 {
    y.windows(3).map(|w| (w[2] as f64 - 2.0 * w[1] as f64 + w[0] as f64).abs()).fold(0.0, f64::max)
}

#[test]
fn every_change_glides_without_a_click() {
    let n = 48000;
    // low sines on mid and side, so a click is not hidden by the signal's own steps
    let mid: Vec<f64> = (0..n).map(|i| 0.4 * (2.0 * PI * 60.0 * i as f64 / SR).sin()).collect();
    let side: Vec<f64> = (0..n).map(|i| 0.3 * (2.0 * PI * 45.0 * i as f64 / SR).sin()).collect();
    let x = vec![mid.iter().zip(&side).map(|(m, s)| (m + s) as f32).collect::<Vec<f32>>(), mid.iter().zip(&side).map(|(m, s)| (m - s) as f32).collect()];
    let steady = render(&[], &x);
    let base = click(&steady[0]).max(click(&steady[1]));
    let changes: &[(&str, &str, &str)] = &[
        ("mid", "0", "-60"),
        ("mid", "-60", "12"),
        ("side", "0", "-60"),
        ("side", "-60", "12"),
        ("width", "100", "0"),
        ("width", "0", "200"),
        ("side_cut", "20", "300"),
        ("side_cut", "300", "20"),
        ("side_cut", "80", "600"),
        ("side_slope", "12", "48"),
        ("side_phase", "minimum", "matched"),
        ("side_phase", "matched", "minimum"),
        ("listen", "stereo", "side"),
        ("listen", "mid", "side"),
        ("balance", "0", "-100"),
    ];
    for &(id, from, to) in changes {
        let mut m = make(&[(id, from), ("side_cut", if id == "side_cut" { from } else { "150" })], SR, 2);
        let specs = m.params();
        let index = specs.iter().position(|s| s.id == id).unwrap();
        let mut y = x.clone();
        // near the crests of both sines (60 Hz: a quarter period after 0.5 s), where a step shows
        let half = n / 2 + 200;
        {
            let (a, b) = y.split_at_mut(1);
            m.process(&mut [&mut a[0][..half], &mut b[0][..half]]);
            m.set(index, specs[index].parse(to).unwrap());
            m.process(&mut [&mut a[0][half..], &mut b[0][half..]]);
        }
        let c = click(&y[0][half - 10..half + 4800]).max(click(&y[1][half - 10..half + 4800]));
        assert!(c < base + 3e-3, "{id} {from} -> {to}: second difference {c:.2e} (steady {base:.2e}): a click");
        // and it arrives: 0.2 s later the new value is in force
        let mut settled = make(&[(id, to), ("side_cut", if id == "side_cut" { to } else { "150" })], SR, 2);
        let z = run(&mut settled, &x, &[512]);
        let tail = n - 4800..n;
        for c in 0..2 {
            let d: f64 = tail.clone().map(|i| (y[c][i] - z[c][i]).abs() as f64).fold(0.0, f64::max);
            assert!(d < 1e-4, "{id} {from} -> {to}: 0.4 s after the change the output is {d:.1e} off the new setting");
        }
    }
}

#[test]
fn report_reads_the_picture() {
    let n = 96000;
    let x = wide(n);
    let mut m = make(&[("width", "200")], SR, 2);
    run(&mut m, &x, &[512]);
    let r = m.report();
    let (mi, si) = ms(&x);
    let lvl = |v: &[f64]| 10.0 * (v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64).log10();
    assert!((r["in"]["mid_db"].as_f64().unwrap() - lvl(&mi)).abs() < 0.01, "{r}");
    assert!((r["in"]["side_db"].as_f64().unwrap() - lvl(&si)).abs() < 0.01, "{r}");
    assert!((r["in"]["side_vs_mid_db"].as_f64().unwrap() - (lvl(&si) - lvl(&mi))).abs() < 0.01, "{r}");
    // width 200 doubles the side: +6.02 dB of side against mid
    assert!((r["width_change_db"].as_f64().unwrap() - 6.02).abs() < 0.02, "{r}");
    assert!(r["side_cut"].is_null(), "{r}");
    // correlation: two independent noises are near 0 in
    assert!(r["in"]["correlation"].as_f64().unwrap().abs() < 0.05, "{r}");
    // a mono output: correlation 1, no side
    let mut m = make(&[("width", "0")], SR, 2);
    run(&mut m, &x, &[512]);
    let r = m.report();
    assert_eq!(r["out"]["correlation"].as_f64().unwrap(), 1.0, "{r}");
    assert!(r["out"]["side_db"].is_null() && r["width_change_db"].is_null(), "{r}");
    // the side cut: a 50 Hz side (faded in) under a 200 Hz 24 dB/oct cut loses 48.2 dB
    let a: Vec<f32> = (0..n).map(|i| {
        let fade = (i as f64 / 4800.0).min(1.0);
        (0.5 * fade * fade * (2.0 * PI * 50.0 * i as f64 / SR).sin()) as f32
    }).collect();
    let pure_side = vec![a.clone(), a.iter().map(|v| -v).collect()];
    let mut m = make(&[("side_cut", "200"), ("side_slope", "24"), ("side_phase", "minimum")], SR, 2);
    run(&mut m, &pure_side, &[512]);
    let r = m.report();
    let change = r["side_cut"]["side_change_db"].as_f64().unwrap();
    assert!((change + 48.2).abs() < 1.5, "{r}");
    assert_eq!(r["side_cut"]["active_pct"].as_f64().unwrap(), 100.0, "{r}");
    assert!((r["width_change_db"].as_f64().is_none()), "a pure side has no mid: {r}");
}

#[test]
fn the_automatable_ids_are_floats() {
    // `pult mix` automates stereo.mid, stereo.side and stereo.width (mix/src/automation.rs):
    // they must stay continuous parameters with these ids
    let m = Stereo::new();
    let specs = m.params();
    for id in ["mid", "side", "width"] {
        let s = specs.iter().find(|s| s.id == id).unwrap_or_else(|| panic!("no parameter {id}"));
        assert!(matches!(s.kind, pult_core::Kind::Float { .. }), "{id} is not a float");
    }
}
