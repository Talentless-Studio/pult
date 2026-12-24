//! DeEss's own tests: what it must do beyond the shared contract.
use pult_deess::Deess;
use pult_testkit::{apply, run, Module};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn deess(settings: &[(&str, &str)], channels: usize) -> Deess {
    let mut m = Deess::new();
    apply(&mut m, settings);
    m.prepare(SR, channels);
    m
}

fn tone(f: f64, n: usize, db: f64) -> Vec<f64> {
    let a = 10f64.powf(db / 20.0);
    (0..n).map(|i| a * (2.0 * PI * f * i as f64 / SR).sin()).collect()
}

/// A sibilant-like signal: 5 sines 8.0..10.4 kHz, 600 Hz apart (Schroeder phases, so the crest
/// factor is low and every 1.7 ms beat reaches the peak), scaled to `peak_db` dBFS sample peak.
fn hiss(n: usize, peak_db: f64) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for k in 0..5 {
        let f = 8000.0 + 600.0 * k as f64;
        let ph = PI * (k * k) as f64 / 5.0;
        for (i, v) in x.iter_mut().enumerate() {
            *v += (2.0 * PI * f * i as f64 / SR + ph).sin();
        }
    }
    let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let a = 10f64.powf(peak_db / 20.0) / peak;
    x.iter().map(|v| v * a).collect()
}

/// A dark vowel: harmonics of 140 Hz up to 4 kHz, falling 6 dB/oct.
fn vowel(n: usize, peak_db: f64) -> Vec<f64> {
    let mut x = vec![0.0; n];
    let mut k = 1;
    while 140.0 * k as f64 <= 4000.0 {
        let f = 140.0 * k as f64;
        let ph = ((k * 3301 + 5) % 1000) as f64 / 1000.0 * 2.0 * PI;
        for (i, v) in x.iter_mut().enumerate() {
            *v += (200.0 / f).min(1.0) * (2.0 * PI * f * i as f64 / SR + ph).sin();
        }
        k += 1;
    }
    let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let a = 10f64.powf(peak_db / 20.0) / peak;
    x.iter().map(|v| v * a).collect()
}

fn f32s(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Amplitude of the component at `f` in x[a..b] (Hann window).
fn amp(x: &[f32], f: f64, a: usize, b: usize) -> f64 {
    let n = b - a;
    let (mut re, mut im, mut wsum) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
        let ph = 2.0 * PI * f * (a + i) as f64 / SR;
        re += x[a + i] as f64 * w * ph.cos();
        im += x[a + i] as f64 * w * ph.sin();
        wsum += w;
    }
    2.0 * (re * re + im * im).sqrt() / wsum
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

#[test]
fn quiet_or_dark_signals_come_out_exactly() {
    // a vowel at -6 dBFS and hiss under the threshold: the split sums back to the input bit for bit
    for (what, x) in [("vowel", vowel(48000, -6.0)), ("quiet hiss", hiss(48000, -40.0))] {
        let mut m = deess(&[("thr", "-30"), ("range", "12")], 1);
        let lat = m.latency();
        let mut input = f32s(&x);
        input.extend(std::iter::repeat(0.0).take(lat));
        let y = run(&mut m, &[input.clone()], &[512]);
        assert!(y[0][lat..] == input[..input.len() - lat], "{what}: the output is not the input delayed by {lat}");
        assert_eq!(m.report()["reduction"]["max_db"], 0.0, "{what}");
    }
}

#[test]
fn a_sibilant_is_reduced_by_the_range_and_no_more() {
    // hiss peaking at -1 dBFS: the detector is past 0 dBFS, so the full range applies
    for range in [3.0, 6.0, 12.0] {
        let x = hiss(24000, -1.0);
        let mut m = deess(&[("thr", "-22"), ("range", &range.to_string())], 1);
        let lat = m.latency();
        let mut input = f32s(&x);
        input.extend(std::iter::repeat(0.0).take(lat));
        let y = run(&mut m, &[input.clone()], &[256]);
        // settled part: band level out vs in (8-11 kHz: H > 0.95 there, so ~ the gain itself)
        let (a, b) = (6000, 20000);
        let g = db(rms(&y[0][a + lat..b + lat]) / rms(&input[a..b]));
        assert!(g <= 0.0 && g >= -range - 0.01, "range {range}: band changed by {g:.2} dB");
        assert!(g < -0.85 * range, "range {range}: only {g:.2} dB off a sibilant at -1 dBFS");
        let max = m.report()["reduction"]["max_db"].as_f64().unwrap();
        assert!(max <= range + 0.01, "range {range}: report says {max} dB");
    }
}

#[test]
fn split_band_is_a_zero_phase_shelf() {
    // a 10 kHz tone holds the reduction down; quiet tones below show the shape
    // 1 - (1 - g) H(f), H = (f/fc)^2 / (1 + (f/fc)^2), fc = lo / 4 (Pro-DS, measured to 0.05 dB)
    let n = 48000;
    let trig = tone(10000.0, n, -3.0);
    let probes = [500.0, 1000.0, 1750.0, 3000.0];
    let mut x = trig.clone();
    for f in probes {
        for (v, t) in x.iter_mut().zip(tone(f, n, -60.0)) {
            *v += t;
        }
    }
    let mut m = deess(&[("thr", "-22"), ("range", "12")], 1);
    let lat = m.latency();
    let mut input = f32s(&x);
    input.extend(std::iter::repeat(0.0).take(lat));
    let y = run(&mut m, &[input.clone()], &[1024]);
    let (a, b) = (20000, 44000);
    let gain = |f: f64| amp(&y[0], f, a + lat, b + lat) / amp(&input, f, a, b);
    let h = |f: f64| {
        let u = (f / 1750.0).powi(2);
        u / (1.0 + u)
    };
    // the gain of the band, from the trigger tone itself
    let g = 1.0 - (1.0 - gain(10000.0)) / h(10000.0);
    assert!(db(g) < -3.0, "the trigger tone was not reduced ({:.2} dB)", db(g));
    for f in probes {
        let want = db(1.0 - (1.0 - g) * h(f));
        let got = db(gain(f));
        assert!((got - want).abs() < 0.05, "{f} Hz: {got:.3} dB, the shelf says {want:.3}");
    }
    // wide: everything goes down by the same amount
    let mut w = deess(&[("thr", "-22"), ("range", "12"), ("mode", "wide")], 1);
    let y = run(&mut w, &[input.clone()], &[1024]);
    let g10 = db(amp(&y[0], 10000.0, a + lat, b + lat) / amp(&input, 10000.0, a, b));
    let g1 = db(amp(&y[0], 1000.0, a + lat, b + lat) / amp(&input, 1000.0, a, b));
    assert!(g10 < -3.0 && (g10 - g1).abs() < 0.01, "wide: 10 kHz {g10:.2} dB, 1 kHz {g1:.2} dB");
}

/// Reduction (dB) of an 8 kHz tone around a step from -40 to -6 dBFS, read per ms.
fn step_response(lookahead: &str) -> (Vec<f64>, usize) {
    let (pre, on, post) = (24000, 9600, 24000);
    let mut x = tone(8000.0, pre + on + post, 0.0);
    for (i, v) in x.iter_mut().enumerate() {
        *v *= if (pre..pre + on).contains(&i) { 10f64.powf(-6.0 / 20.0) } else { 0.01 };
    }
    let mut m = deess(&[("range", "12"), ("mode", "wide"), ("lookahead", lookahead)], 1);
    let lat = m.latency();
    let mut input = f32s(&x);
    input.extend(std::iter::repeat(0.0).take(lat));
    let y = run(&mut m, &[input.clone()], &[333]);
    // wide mode: the gain is output / input wherever the input is not near a zero crossing
    let gain_at = |i: usize| -> f64 {
        let (a, b) = (i.saturating_sub(12), i + 12);
        let peak_in = input[a..b].iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
        let peak_out = y[0][a + lat..b + lat].iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
        db(peak_out / peak_in)
    };
    let curve = (0..(pre + on + post) / 48 - 1).map(|ms| gain_at(ms * 48 + 24)).collect();
    (curve, pre / 48)
}

#[test]
fn timing_matches_the_reference() {
    // Pro-DS (12 ms look-ahead): a third of the way down 6 ms before the step, 85 % at the step,
    // all of it by +10 ms; back within ~20 ms after the end
    let (c, at) = step_response("12");
    let full = c[at + 100];
    assert!(full < -6.0, "steady reduction only {full:.2} dB");
    let frac = |ms: i64| c[(at as i64 + ms) as usize] / full;
    assert!(frac(-15) < 0.02, "already {:.2} of the way down 15 ms early", frac(-15));
    assert!((0.15..0.55).contains(&frac(-6)), "6 ms before the step: {:.2} of the way down", frac(-6));
    assert!(frac(0) > 0.7, "at the step: {:.2} of the way down", frac(0));
    assert!(frac(10) > 0.97, "10 ms after the step: {:.2}", frac(10));
    let end = at + 200;
    assert!(c[end + 25] / full < 0.05, "25 ms after the end still {:.2} of the reduction", c[end + 25] / full);
    // without look-ahead nothing happens before the step
    let (c0, at0) = step_response("0");
    assert!(c0[at0 - 1].abs() < 0.01, "no look-ahead, but {:.2} dB before the step", c0[at0 - 1]);
    assert!(c0[at0 + 15] / c0[at0 + 100] > 0.8, "no look-ahead: slow attack");
}

#[test]
fn a_loud_vowel_under_the_hiss_stops_it() {
    // the same hiss alone and under a vowel ~15 dB louder (RMS): Single Vocal leaves the second alone
    let n = 24000;
    let h = hiss(n, -25.0);
    let v = vowel(n, -3.0);
    let level = |x: &[f64]| 10.0 * (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).log10();
    assert!(level(&v) - level(&h) > 13.0, "test signal: the vowel must be ~15 dB louder than the hiss");
    let mixed: Vec<f64> = h.iter().zip(&v).map(|(a, b)| a + b).collect();
    let run_one = |x: &[f64]| {
        let mut m = deess(&[("thr", "-30"), ("range", "10")], 1);
        run(&mut m, &[f32s(x)], &[512]);
        m.report()["reduction"]["max_db"].as_f64().unwrap()
    };
    let alone = run_one(&h);
    let under = run_one(&mixed);
    assert!(alone > 3.0, "the hiss alone is reduced by only {alone} dB");
    assert!(under < 0.05, "under a loud vowel the hiss is still reduced by {under} dB");
}

#[test]
fn stereo_gets_one_gain_and_listen_works() {
    let n = 24000;
    let left = f32s(&hiss(n, -2.0));
    let right = f32s(&vowel(n, -12.0));
    let mut m = deess(&[("range", "8"), ("mode", "wide")], 2);
    let lat = m.latency();
    let y = run(&mut m, &[left.clone(), right.clone()], &[500]);
    let (a, b) = (8000, 20000);
    let gl = db(rms(&y[0][a + lat..b + lat]) / rms(&left[a..b]));
    let gr = db(rms(&y[1][a + lat..b + lat]) / rms(&right[a..b]));
    assert!(gl < -2.0 && (gl - gr).abs() < 0.05, "left {gl:.2} dB, right {gr:.2} dB");
    // listen=removed is exactly what the normal output lacks
    let x = f32s(&hiss(n, -2.0));
    let normal = run(&mut deess(&[("range", "8")], 1), &[x.clone()], &[500]);
    let removed = run(&mut deess(&[("range", "8"), ("listen", "removed")], 1), &[x.clone()], &[500]);
    for i in lat..n {
        let d = (x[i - lat] as f64 - normal[0][i] as f64) - removed[0][i] as f64;
        assert!(d.abs() < 1e-6, "sample {i}: removed + output != input ({d:e})");
    }
}

#[test]
fn the_report_tells_voiced_time_and_band_loss() {
    // 1 s: 0.3 s pause, 0.4 s vowel, 0.1 s hiss, 0.2 s pause
    let mut x = vec![0.0; 14400];
    x.extend(vowel(19200, -10.0));
    x.extend(hiss(4800, -3.0));
    x.extend(vec![0.0; 9600]);
    let mut m = deess(&[("range", "6")], 1);
    run(&mut m, &[f32s(&x)], &[512]);
    let r = m.report();
    let time = r["voiced"]["time_pct"].as_f64().unwrap();
    let active = r["voiced"]["active_pct"].as_f64().unwrap();
    let loss = r["band_loss_db"].as_f64().unwrap();
    assert!((45.0..60.0).contains(&time), "voiced {time} % of the run (0.5 s of 1 s, plus the tail)");
    assert!((10.0..30.0).contains(&active), "active {active} % of the voiced time (the hiss is 0.1 of 0.5 s)");
    // the hiss carries the band's energy: the band loses about what the hiss loses
    assert!(loss > 3.0 && loss <= 6.0, "band loss {loss} dB");
}

// ---- the fitted detector, pinned (each number moves if a constant moves by a few tenths of a dB) --

/// Reduction (dB, positive) of the component at `f` over x[a..b], one fresh module.
fn reduction(settings: &[(&str, &str)], x: &[f64], f: f64, a: usize, b: usize) -> f64 {
    let mut m = deess(settings, 1);
    let lat = m.latency();
    let mut input = f32s(x);
    input.extend(std::iter::repeat(0.0).take(lat));
    let y = run(&mut m, &[input.clone()], &[512]);
    -db(amp(&y[0], f, a + lat, b + lat) / amp(&input, f, a, b))
}

const WIDE20: [(&str, &str); 3] = [("mode", "wide"), ("range", "20"), ("thr", "-22")];

#[test]
fn a_steady_tone_is_reduced_as_pro_ds_reduces_it() {
    // Pro-DS (NOTES, wide band, range 20, thr -22, 8 kHz sine): nothing up to -20 dBFS, 7.4 dB
    // at -18, then +0.91 dB per dB. Ours as fitted: 7.75 at -18 (the jump in = the ON point),
    // 11.39 at -14 (the amount law and DET_OFFSET_DB).
    let at = |l: f64| reduction(&WIDE20, &tone(8000.0, 24000, l), 8000.0, 12000, 24000);
    let (r20, r19, r18, r14) = (at(-20.0), at(-19.0), at(-18.0), at(-14.0));
    assert!(r20.abs() < 1e-9 && r19.abs() < 1e-9, "on too early: {r20:.2} / {r19:.2} dB at -20 / -19 dBFS");
    assert!((r18 - 7.75).abs() < 0.1, "-18 dBFS: {r18:.2} dB (fitted 7.75, Pro-DS 7.4)");
    assert!((r14 - 11.39).abs() < 0.1, "-14 dBFS: {r14:.2} dB (fitted 11.39, Pro-DS 11.0)");
    let slope = (r14 - r18) / 4.0;
    assert!((slope - 20.0 / 22.0).abs() < 0.01, "{slope:.3} dB per dB (range / -thr = 0.909)");
}

#[test]
fn hysteresis_holds_a_sibilant_between_on_and_off() {
    // the tone starts at -14 dBFS (on), then holds at `l`: between OFF and ON it stays on, below
    // OFF it lets go; from silence the same level never switches on
    let held = |l: f64| {
        let a = 10f64.powf((l + 14.0) / 20.0);
        let x: Vec<f64> = tone(8000.0, 36000, -14.0).iter().enumerate().map(|(i, v)| if i < 12000 { *v } else { v * a }).collect();
        reduction(&WIDE20, &x, 8000.0, 24000, 36000)
    };
    let fresh = reduction(&WIDE20, &tone(8000.0, 24000, -22.0), 8000.0, 12000, 24000);
    let (h22, h25, h26) = (held(-22.0), held(-25.0), held(-26.0));
    assert!(fresh.abs() < 1e-9, "-22 dBFS from silence: {fresh:.2} dB, must stay off");
    assert!((h22 - 4.12).abs() < 0.1, "held at -22 dBFS: {h22:.2} dB (fitted 4.12)");
    assert!((h25 - 1.39).abs() < 0.1, "held at -25 dBFS: {h25:.2} dB (fitted 1.39, just above OFF)");
    assert!(h26.abs() < 1e-9, "held at -26 dBFS: {h26:.2} dB, must be off (under OFF)");
}

#[test]
fn the_relative_rule_backs_off_under_a_vowel() {
    // hiss at -10 dBFS peak with a vowel under it, range 10, thr -30: the louder the vowel against
    // the band, the less is taken off (Single Vocal); fitted values
    let s = [("mode", "wide"), ("range", "10"), ("thr", "-30")];
    let h = hiss(24000, -10.0);
    let with = |vp: Option<f64>| {
        let x: Vec<f64> = match vp {
            Some(p) => h.iter().zip(vowel(24000, p)).map(|(a, b)| a + b).collect(),
            None => h.clone(),
        };
        reduction(&s, &x, 9200.0, 12000, 24000)
    };
    for (vp, want) in [(None, 8.56), (Some(-10.0), 7.85), (Some(-6.0), 5.06), (Some(-3.0), 2.07)] {
        let got = with(vp);
        assert!((got - want).abs() < 0.15, "vowel at {vp:?} dBFS: {got:.2} dB (fitted {want})");
    }
}

#[test]
fn listen_band_is_the_side_chain_band_delayed_by_the_latency() {
    let mut m = deess(&[("listen", "band")], 1);
    let lat = m.latency();
    // an impulse: nothing before `lat`, the band's response from `lat` on
    let mut x = vec![0.0f32; 4000];
    x[100] = 0.5;
    let y = run(&mut m, &[x], &[256]);
    assert!(y[0][..100 + lat].iter().all(|&v| v == 0.0), "band output before the delayed impulse");
    assert!(y[0][100 + lat] != 0.0, "no band output at the delayed impulse");
    // tones: 10 kHz passes (HP 7 kHz 24 dB/oct, LP 14 kHz 12 dB/oct: -0.6 dB at 48 kHz), 1 kHz does not
    let band = |f: f64| {
        let mut m = deess(&[("listen", "band")], 1);
        let x = f32s(&tone(f, 24000, -20.0));
        let y = run(&mut m, &[x.clone()], &[512]);
        db(amp(&y[0], f, 12000, 24000) / amp(&x, f, 12000 - lat, 24000 - lat))
    };
    let (b10k, b1k) = (band(10000.0), band(1000.0));
    assert!((-0.9..-0.3).contains(&b10k), "10 kHz in the band: {b10k:.2} dB");
    assert!(b1k < -70.0, "1 kHz in the band: {b1k:.1} dB");
}

#[test]
fn a_short_lookahead_leaves_the_kernel_latency() {
    // under 3.67 ms (at 48 kHz) the latency is the split kernel's half length: 176 samples
    for la in ["0", "2", "3.6"] {
        let mut m = deess(&[("lookahead", la), ("thr", "-30"), ("range", "12")], 1);
        assert_eq!(m.latency(), 176, "lookahead {la} ms");
        let lat = m.latency();
        let mut input = f32s(&vowel(24000, -6.0));
        input.extend(std::iter::repeat(0.0).take(lat));
        let y = run(&mut m, &[input.clone()], &[333]);
        assert!(y[0][lat..] == input[..input.len() - lat], "lookahead {la} ms: not the input delayed by {lat}");
    }
    assert_eq!(deess(&[("lookahead", "4")], 1).latency(), 192);
}

/// Renders `x` with `before`, switching to `after` at sample `at` (blocks of 64).
fn switched(before: &[(&str, &str)], after: &[(&str, &str)], x: &[f64], at: usize) -> Vec<f32> {
    let mut m = deess(before, 1);
    let mut y = f32s(x);
    for (i, blk) in y.chunks_mut(64).enumerate() {
        if i * 64 == at {
            apply(&mut m, after);
        }
        m.process(&mut [blk]);
    }
    y
}

#[test]
fn mode_and_lo_changes_while_reducing_are_crossfaded() {
    // a loud 12 kHz tone over a vowel holds the reduction at exactly `range` (the detector is in
    // its clamp for either setting), so the two settings differ only in what goes down; switch at
    // 0.25 s, compare with the two settings rendered whole: just after the switch the output is
    // still (nearly) the old one, 50 ms later it is the new one
    let n = 24000;
    let x: Vec<f64> = tone(12000.0, n, -3.0).iter().zip(vowel(n, -20.0)).map(|(a, b)| a + b).collect();
    let at = 12032;
    for (a, b) in [
        (vec![("mode", "split"), ("range", "12"), ("thr", "-40")], vec![("mode", "wide")]),
        (vec![("lo", "7000"), ("range", "12"), ("thr", "-40")], vec![("lo", "2500")]),
    ] {
        let mut whole_b = a.clone();
        whole_b.extend(b.iter().cloned());
        let ya = switched(&a, &[], &x, usize::MAX);
        let yb = switched(&whole_b, &[], &x, usize::MAX);
        let yc = switched(&a, &b, &x, at);
        let span = |y: &[f32], s: usize| y[s..s + 48].to_vec();
        let dist = |p: &[f32], q: &[f32]| p.iter().zip(q).map(|(u, v)| (u - v).abs() as f64).fold(0.0, f64::max);
        // the departure from the old setting, in 1 ms windows, against its size 50 ms later: the
        // first window where it shows must be a small part of it (a swap would show in full)
        let late = at + 2400;
        let full = dist(&span(&yc, late), &span(&ya, late));
        assert!(full > 1e-3, "{b:?}: the two settings do not differ ({full:.2e})");
        let first = (0..50).map(|w| dist(&span(&yc, at + 48 * w), &span(&ya, at + 48 * w))).find(|&d| d > 0.02 * full).expect("the change never arrives");
        assert!(first < 0.3 * full, "{b:?}: jumps at the switch ({first:.2e} of {full:.2e})");
        let rest = dist(&span(&yc, late), &span(&yb, late));
        assert!(rest < 1e-4, "{b:?}: not the new setting 50 ms later ({rest:.2e})");
    }
}

#[test]
fn a_lookahead_change_that_moves_no_sample_changes_nothing() {
    let x = hiss(24000, -6.0);
    let plain = switched(&[("range", "8")], &[], &x, usize::MAX);
    let nudged = switched(&[("range", "8")], &[("lookahead", "12.01")], &x, 12032);
    assert!(plain == nudged, "12 -> 12.01 ms (the same 576 samples) changed the output");
}

#[test]
fn an_unusable_band_is_reported() {
    let problem = |s: &[(&str, &str)]| deess(s, 1).report().get("problem").map(|p| p.as_str().unwrap().to_string());
    assert_eq!(problem(&[]), None, "the defaults are fine");
    let empty = problem(&[("lo", "9000"), ("hi", "8000")]).expect("lo >= hi not reported");
    assert!(empty.contains("empty"), "{empty}");
    let narrow = problem(&[("lo", "9000"), ("hi", "10000")]).expect("a narrow band not reported");
    assert!(narrow.contains("narrow"), "{narrow}");
}
