//! The transient shaper's own tests: level independence, the attack and sustain laws fitted to
//! SPL Transient Designer Plus (NOTES.md), steady tones untouched, glides, link, mix, report.
use pult_testkit::{apply, Module};
use pult_transient::Transient;

const SR: f64 = 48000.0;

fn make(settings: &[(&str, &str)], sr: f64, channels: usize) -> Transient {
    let mut m = Transient::new();
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

fn run(m: &mut Transient, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut y: Vec<Vec<f32>> = x.to_vec();
    let n = y[0].len();
    let mut pos = 0;
    while pos < n {
        let len = 256.min(n - pos);
        let mut slices: Vec<&mut [f32]> = y.iter_mut().map(|c| &mut c[pos..pos + len]).collect();
        m.process(&mut slices);
        pos += len;
    }
    y
}

fn sine(freq: f64, n: usize, sr: f64) -> Vec<f64> {
    (0..n).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr).sin()).collect()
}

/// amplitude envelope of a piece of signal -> tone at `freq`; gain (dB) of y against x read over
/// one period centred on sample i
fn gain_at(x: &[f32], y: &[f32], i: usize, period: usize) -> f64 {
    let a = i.saturating_sub(period / 2);
    let b = (a + period).min(x.len());
    let (mut xx, mut xy) = (0.0f64, 0.0f64);
    for k in a..b {
        xx += (x[k] as f64).powi(2);
        xy += x[k] as f64 * y[k] as f64;
    }
    20.0 * (xy / xx).log10()
}

/// 1 kHz tone with an amplitude shape given in dBFS per segment: [(seconds, dBFS)], -200 = silence
fn shaped(segments: &[(f64, f64)], sr: f64) -> Vec<f32> {
    let n: usize = segments.iter().map(|(s, _)| (s * sr) as usize).sum();
    let tone = sine(1000.0, n, sr);
    let mut out = Vec::with_capacity(n);
    for &(s, db) in segments {
        let a = if db <= -199.0 { 0.0 } else { 10f64.powf(db / 20.0) };
        for _ in 0..(s * sr) as usize {
            out.push((tone[out.len()] * a) as f32);
        }
    }
    out
}

fn ms(t: f64) -> usize {
    (t * SR / 1000.0) as usize
}

#[test]
fn the_same_gesture_at_any_level() {
    // a hard onset, a 24 dB rise, a 20 dB fall: the gain curve must not depend on the level
    for settings in [[("attack", "10"), ("sustain", "0")], [("attack", "-8"), ("sustain", "12")], [("attack", "0"), ("sustain", "-12")]] {
        let mut curves = Vec::new();
        for level in [-60.0, -40.0, -6.0] {
            let x = shaped(&[(0.2, -200.0), (0.4, level - 24.0), (0.4, level), (0.6, level - 20.0)], SR);
            let y = run(&mut make(&settings, SR, 1), &[x.clone()]);
            let c: Vec<f64> = (ms(205.0)..x.len() - 48).step_by(48).map(|i| gain_at(&x, &y[0], i, 48)).collect();
            curves.push(c);
        }
        for c in &curves[..2] {
            let worst = c.iter().zip(&curves[2]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < 0.01, "{settings:?}: the gain curve at another level differs by {worst:.3} dB");
        }
    }
}

#[test]
fn attack_law() {
    // full attack on a hard onset (from silence) in the first millisecond, then the fitted decay
    // (NOTES.md; SPL TD Plus: 0.53 of its peak at 10 ms, 0.28 at 20 ms, 0.01 at 75 ms)
    let x = shaped(&[(0.2, -200.0), (0.5, -6.0)], SR);
    let y = run(&mut make(&[("attack", "10")], SR, 1), &[x.clone()]);
    let at = |t: f64| gain_at(&x, &y[0], ms(200.0 + t), 48);
    assert!((at(1.0) - 10.0).abs() < 0.3, "1 ms after a hard onset the gain is {:.2} dB, not the full 10", at(1.0));
    let (g10, g20, g75) = (at(10.0) / 10.0, at(20.0) / 10.0, at(75.0) / 10.0);
    assert!((0.39..0.49).contains(&g10), "share of the attack gain at 10 ms: {g10:.2}");
    assert!((0.17..0.26).contains(&g20), "share at 20 ms: {g20:.2}");
    assert!(g75.abs() < 0.03, "share at 75 ms: {g75:.3}");
    // jumps (SPL at -6 dBFS: 6 dB nothing, 12 dB 0.21 of a hard onset, 24 dB 0.62)
    let peak = |low: f64| {
        let x = shaped(&[(0.6, low), (0.3, -6.0)], SR);
        let y = run(&mut make(&[("attack", "10")], SR, 1), &[x.clone()]);
        (ms(600.0)..ms(700.0)).step_by(24).map(|i| gain_at(&x, &y[0], i, 48)).fold(f64::MIN, f64::max)
    };
    let (j6, j12, j24) = (peak(-12.0), peak(-18.0), peak(-30.0));
    assert!((0.2..0.8).contains(&j6), "a 6 dB jump gets {j6:.2} dB of 10");
    assert!((1.7..2.7).contains(&j12), "a 12 dB jump gets {j12:.2} dB of 10");
    assert!((5.0..6.0).contains(&j24), "a 24 dB jump gets {j24:.2} dB of 10");
}

#[test]
fn sustain_law() {
    // falls of 24 / 12 / 6 dB after a held tone: the tail is lifted, peaking ~40 ms after the fall
    // (SPL TD Plus at -6 dBFS: peak ~50 ms after, 0.63 / 0.31 / 0.15 x its knob law); the held
    // part, once settled, is untouched; an onset dips the other way
    let tail_peak = |drop: f64| {
        let x = shaped(&[(0.2, -200.0), (0.8, -6.0), (0.8, -6.0 - drop)], SR);
        let y = run(&mut make(&[("sustain", "12")], SR, 1), &[x.clone()]);
        let (mut best, mut at) = (f64::MIN, 0);
        for i in (ms(1000.0)..ms(1500.0)).step_by(24) {
            let g = gain_at(&x, &y[0], i, 48);
            if g > best {
                best = g;
                at = i;
            }
        }
        let held = gain_at(&x, &y[0], ms(950.0), 48);
        let dip = (ms(200.0)..ms(300.0)).step_by(24).map(|i| gain_at(&x, &y[0], i, 48)).fold(f64::MAX, f64::min);
        let late = gain_at(&x, &y[0], ms(1500.0), 48);
        (best, (at - ms(1000.0)) as f64 / 48.0, held, dip, late)
    };
    let (p24, t24, held, dip, late) = tail_peak(24.0);
    assert!((11.5..12.5).contains(&p24), "a 24 dB fall: the tail gets {p24:.2} dB of 12");
    assert!((35.0..48.0).contains(&t24), "a 24 dB fall: the tail's gain peaks {t24:.1} ms after it");
    assert!((1.5..2.6).contains(&late), "a 24 dB fall: {late:.2} dB left 0.5 s after it");
    assert!(held.abs() < 0.01, "a held tone is changed by {held:.3} dB");
    assert!((-7.9..-6.9).contains(&dip), "an onset from silence dips by {dip:.2} dB with sustain +12 (0.62 x)");
    let (p12, ..) = tail_peak(12.0);
    let (p6, ..) = tail_peak(6.0);
    assert!((5.5..6.5).contains(&p12), "a 12 dB fall gets {p12:.2} dB of 12");
    assert!((2.6..3.3).contains(&p6), "a 6 dB fall gets {p6:.2} dB of 12");
}

#[test]
fn steady_tones_pass_unchanged() {
    // no ripple on held notes from 20 Hz up, at every rate: the gain after settling is 0 and the
    // tone is not modulated
    let mut worst_all = f64::MIN; // worst margin against the bar
    for sr in [44100.0, 48000.0, 96000.0] {
        for freq in [20.0, 50.0, 100.0, 1000.0, 10000.0, 18000.0] {
            let n = (1.5 * sr) as usize;
            let x: Vec<f32> = sine(freq, n, sr).iter().map(|v| (v * 0.5) as f32).collect();
            for settings in [[("attack", "24"), ("sustain", "24")], [("attack", "-24"), ("sustain", "-24")]] {
                let y = run(&mut make(&settings, sr, 1), &[x.clone()]);
                let tail = (sr as usize)..n;
                let worst = tail.clone().map(|i| ((y[0][i] - x[i]) as f64).abs()).fold(0.0, f64::max);
                let db = 20.0 * (worst / 0.5).log10();
                // AM sidebands of what is left of the detector's ripple, at +-24 (SPL's sustain stage:
                // THD -33 dB on 100 Hz): measured -46 dB at 20 Hz (near the quadrature band's
                // 15 Hz edge), -58 dB at 50 Hz, -66 dB at 100 Hz, below -99 dB from 1 kHz
                let bar = if freq < 30.0 {
                    -44.0
                } else if freq < 80.0 {
                    -56.0
                } else if freq < 500.0 {
                    -64.0
                } else {
                    -95.0
                };
                worst_all = worst_all.max(db - bar);
            }
        }
    }
    assert!(worst_all < 0.0, "a held tone changes by {worst_all:.1} dB more than allowed (see the bars)");
}

#[test]
fn parameters_glide() {
    // attack and sustain moved while a hit sounds: the gain moves smoothly (no step)
    let x = shaped(&[(0.2, -200.0), (0.3, -6.0), (0.3, -30.0)], SR);
    let mut m = make(&[("attack", "0"), ("sustain", "0")], SR, 1);
    let specs = m.params();
    let ia = specs.iter().position(|s| s.id == "attack").unwrap();
    let is = specs.iter().position(|s| s.id == "sustain").unwrap();
    let mut y = x.clone();
    for (k, chunk) in y.chunks_mut(64).enumerate() {
        if k * 64 == ms(201.0) / 64 * 64 {
            m.set(ia, 24.0);
        }
        if k * 64 == ms(520.0) / 64 * 64 {
            m.set(is, 24.0);
        }
        m.process(&mut [chunk]);
    }
    // per-sample gain from the ratio where the input is not near a zero crossing
    let mut prev: Option<f64> = None;
    let mut worst = 0.0f64;
    for i in ms(200.0)..x.len() {
        if (x[i] as f64).abs() < 0.2 * 10f64.powf(-30.0 / 20.0) {
            prev = None;
            continue;
        }
        let g = 20.0 * ((y[i] / x[i]) as f64).log10();
        if let Some(p) = prev {
            worst = worst.max((g - p).abs());
        }
        prev = Some(g);
    }
    assert!(worst < 0.1, "the gain jumps by {worst:.3} dB between samples");
}

#[test]
fn link_and_mix() {
    // left: hits; right: a steady tone at the same peak level
    let n = (1.5 * SR) as usize;
    let hits: Vec<f32> = (0..n).map(|i| {
        let t = i as f64 / SR;
        (0.5 * (-(t % 0.5) / 0.04).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32
    }).collect();
    let steady: Vec<f32> = sine(700.0, n, SR).iter().map(|v| (0.5 * v) as f32).collect();
    let x = vec![hits.clone(), steady.clone()];
    let onset = ms(1000.5);
    // unlinked: the left gets the attack, the right stays as it is
    let y = run(&mut make(&[("attack", "12"), ("link", "0")], SR, 2), &x);
    assert!(gain_at(&x[0], &y[0], onset, 48) > 8.0, "unlinked: the hit is lifted by only {:.2} dB", gain_at(&x[0], &y[0], onset, 48));
    assert!(gain_at(&x[1], &y[1], onset, 48).abs() < 0.05, "unlinked: the steady channel moves");
    // linked: one gain for both channels, read from the louder one
    let y = run(&mut make(&[("attack", "12"), ("link", "100")], SR, 2), &x);
    for i in (ms(10.0)..n).step_by(97) {
        let (gl, gr) = (gain_at(&x[0], &y[0], i, 48), gain_at(&x[1], &y[1], i, 48));
        if (x[0][i] as f64).abs() > 1e-3 {
            assert!((gl - gr).abs() < 0.05, "linked: left {gl:.2} dB, right {gr:.2} dB at sample {i}");
        }
    }
    // mix 0 = the input, bit for bit; output gain is a plain gain
    let y = run(&mut make(&[("attack", "12"), ("sustain", "-12"), ("mix", "0")], SR, 2), &x);
    assert!(y == x, "mix 0 is not the input");
    let y = run(&mut make(&[("gain", "-6")], SR, 2), &x);
    let g = gain_at(&x[1], &y[1], ms(700.0), 48);
    assert!((g + 6.0).abs() < 0.001, "gain -6 gives {g:.3} dB");
}

#[test]
fn report_says_what_it_did() {
    // four hits per second at -12 dBFS: about four hits per second, the attack boosts, the
    // sustain cuts
    let n = (3.0 * SR) as usize;
    let x: Vec<f32> = (0..n).map(|i| {
        let t = i as f64 / SR;
        (0.25 * (-(t % 0.25) / 0.03).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()) as f32
    }).collect();
    let mut m = make(&[("attack", "6"), ("sustain", "-6")], SR, 1);
    run(&mut m, &[x.clone()]);
    let r = m.report();
    let hits = r["hits_per_s"].as_f64().unwrap();
    assert!((3.5..4.5).contains(&hits), "hits_per_s {hits} for 4 hits per second");
    assert_eq!(r["attack"]["cut_pct"].as_f64().unwrap(), 0.0, "{r}");
    assert!(r["attack"]["boost_pct"].as_f64().unwrap() > 2.0, "{r}");
    // sustain -6: the tails are cut, the onsets dip the other way (shorter)
    assert!(r["sustain"]["cut_pct"].as_f64().unwrap() > 3.0 * r["sustain"]["boost_pct"].as_f64().unwrap(), "{r}");
    assert!(r["attack"]["max_db"].as_f64().unwrap() > 5.0, "{r}");
    assert!(r["boost"]["max_db"].as_f64().unwrap() > 4.0, "{r}");
    assert!(r["cut"]["max_db"].as_f64().unwrap() > 2.0, "{r}");
    // a held tone: nothing to do, the report says so
    let mut m = make(&[("attack", "6"), ("sustain", "-6")], SR, 1);
    let x: Vec<f32> = sine(1000.0, n, SR).iter().map(|v| (0.25 * v) as f32).collect();
    run(&mut m, &[x]);
    m.clear_report();
    let x: Vec<f32> = sine(1000.0, n, SR).iter().map(|v| (0.25 * v) as f32).collect();
    // continue the same tone: phase-continuous enough for a held note after the settle
    run(&mut m, &[x]);
    let r = m.report();
    assert!(r["hits_per_s"].as_f64().unwrap() < 0.5, "{r}");
}
