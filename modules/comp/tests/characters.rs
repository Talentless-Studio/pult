//! The fet (1176, Waves CLA-76) and la2a (LA-2A, Waves CLA-2A) characters: their static curves,
//! ballistics and colour, pinned near the Waves readings in NOTES.md ("Phase 2"). A pin is our
//! own number with a tight tolerance (so a moved constant fails here); the comment next to it
//! gives what Waves measured on the same probe, and why ours differs where it does by more than
//! a few tenths of a dB.
use pult_comp::Comp;
use pult_core::Module;
use pult_testkit::{apply, run, set_defaults};
use std::f64::consts::PI;

const SR: f64 = 48000.0;
/// CLA-76 Input -27 / Output -27 / Attack 6 / Release 6 / 4:1 (the manual's table)
const FET_CHAIN: [(&str, &str); 7] =
    [("style", "fet"), ("thr", "-21.77"), ("ratio", "5.89"), ("knee", "4.71"), ("attack", "0.42"), ("release", "880.8"), ("makeup", "-2.02")];
/// CLA-2A Compress / Peak Reduction 72 / Gain 40
const LA2A_CHAIN: [(&str, &str); 5] = [("style", "la2a"), ("thr", "-34.74"), ("ratio", "4.01"), ("knee", "6.52"), ("makeup", "8.4")];
const RATES: [f64; 3] = [44100.0, 96000.0, 192000.0];

fn comp_at(settings: &[(&str, &str)], sr: f64) -> Comp {
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

fn comp(settings: &[(&str, &str)]) -> Comp {
    comp_at(settings, SR)
}

fn with(base: &[(&'static str, &'static str)], extra: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut v = base.to_vec();
    v.extend_from_slice(extra);
    v
}

/// Phase-continuous sine of `f` Hz in level steps [(seconds, dBFS peak)].
fn tone(f: f64, parts: &[(f64, f64)], sr: f64) -> Vec<f32> {
    let mut out = Vec::new();
    let mut i = 0usize;
    for &(sec, level) in parts {
        let a = 10f64.powf(level / 20.0);
        for _ in 0..(sec * sr).round() as usize {
            out.push((a * (2.0 * PI * f * i as f64 / sr).sin()) as f32);
            i += 1;
        }
    }
    out
}

fn process(m: &mut Comp, x: &[f32]) -> Vec<f32> {
    run(m, &[x.to_vec()], &[4096]).remove(0)
}

/// Gain (dB) of y against x over [from, to) s: RMS ratio.
fn gain(x: &[f32], y: &[f32], from: f64, to: f64, sr: f64) -> f64 {
    let (a, b) = ((from * sr) as usize, (to * sr) as usize);
    let e = |s: &[f32]| s[a..b].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    10.0 * (e(y) / e(x)).log10()
}

/// Gain (dB) at the crests of x within [from, to) s (|x| over half its peak there): what
/// chprobe.py reads on a fast attack.
fn crest_gain(x: &[f32], y: &[f32], from: f64, to: f64, sr: f64) -> f64 {
    let (a, b) = ((from * sr) as usize, (to * sr) as usize);
    let pk = x[a..b].iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut g: Vec<f64> = (a..b).filter(|&i| x[i].abs() > 0.5 * pk).map(|i| 20.0 * (y[i] as f64 / x[i] as f64).log10()).collect();
    g.sort_by(|p, q| p.partial_cmp(q).unwrap());
    g[g.len() / 2]
}

/// Level (dB re `f`) of `k` x `f` in y[from..to] s (Hann window; `k` need not be whole).
fn harmonic(y: &[f32], f: f64, k: f64, from: f64, to: f64) -> f64 {
    let (a, b) = ((from * SR) as usize, (to * SR) as usize);
    let n = b - a;
    let amp = |h: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
            let ph = 2.0 * PI * f * h * (a + i) as f64 / SR;
            re += y[a + i] as f64 * w * ph.cos();
            im += y[a + i] as f64 * w * ph.sin();
        }
        (re * re + im * im).sqrt()
    };
    20.0 * (amp(k) / amp(1.0)).log10()
}

fn near(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol, "{what}: {got:.3}, pinned {want:.3} +- {tol}");
}

#[test]
fn fet_static_curve_is_cla76_at_the_chain_setting() {
    // 1 kHz steady levels; CLA-76 (Input -27, Output -27, 4:1) measured -2.02 dB below the
    // threshold, a plain knee thr -21.77 / 5.89:1 / knee 4.71 within 0.13 dB on its staircase
    // (NOTES.md), and -9.91 dB of reduction (-11.93 dB gain) at -10 dBFS after 1 s (chprobe)
    for (level, want) in [(-40.0, -2.015), (-30.0, -2.005), (-20.0, -3.682), (-10.0, -11.967), (-4.0, -16.943)] {
        let x = tone(1000.0, &[(2.0, level)], SR);
        let y = process(&mut comp(&FET_CHAIN), &x);
        near(gain(&x, &y, 1.5, 2.0, SR), want, 0.1, &format!("fet at {level} dBFS"));
    }
}

/// fet: the reduction at the crests `ms` after a 3 kHz step from -40 to -10 dBFS (chprobe's fast
/// section), at `sr`.
fn fet_attack(set: &[(&str, &str)], ms: f64, sr: f64) -> f64 {
    let x = tone(3000.0, &[(1.0, -40.0), (0.2, -10.0)], sr);
    let y = process(&mut comp_at(set, sr), &x);
    crest_gain(&x, &y, 1.0 + ms * 1e-3 - 0.0002, 1.0 + ms * 1e-3 + 0.0002, sr) + 2.02
}

#[test]
fn fet_attack_is_sub_millisecond_and_follows_the_knob() {
    // CLA-76 at Attack 6 (attack 0.42 here): -6.44 dB after 1 ms, -8.0 after 5 ms, -9.76 after
    // 20 ms; at Attack 1 (4.20 here): -0.92 after 1 ms. Ours is 1.1 dB deeper at 1 ms and 1.2 dB
    // short at 20 ms: one fast detector plus a slow one (the last ~1.5 dB, 5.5 ms) is the fit's
    // compromise across the seven attack knobs and the takes' 2 ms frames, which agree within
    // 0.5 dB (NOTES.md); CLA-76's attack has a longer middle part than this model can make
    near(fet_attack(&FET_CHAIN, 1.0, SR), -7.56, 0.2, "attack 0.42 ms, 1 ms in");
    near(fet_attack(&FET_CHAIN, 5.0, SR), -8.53, 0.2, "attack 0.42 ms, 5 ms in");
    near(fet_attack(&FET_CHAIN, 20.0, SR), -8.59, 0.2, "attack 0.42 ms, 20 ms in");
    let slow = with(&FET_CHAIN, &[("attack", "4.2")]);
    near(fet_attack(&slow, 1.0, SR), -0.31, 0.2, "attack 4.2 ms, 1 ms in");
    assert!(fet_attack(&slow, 1.0, SR) > fet_attack(&FET_CHAIN, 1.0, SR) + 3.0);
}

/// fet: the reduction left `after` s after a 1 kHz burst to -10 dBFS of `burst` s, at `sr`.
fn fet_left(set: &[(&str, &str)], burst: f64, after: f64, sr: f64) -> f64 {
    let x = tone(1000.0, &[(1.0, -40.0), (burst, -10.0), (1.5, -40.0)], sr);
    let y = process(&mut comp_at(set, sr), &x);
    let t = 1.0 + burst + after;
    gain(&x, &y, t, t + 0.01, sr) + 2.02
}

#[test]
fn fet_release_is_the_knobs_time_and_program_dependent() {
    // CLA-76 (Release 6, 880.8 here), 1 kHz bursts to -10 dBFS: 300 ms after a 50 ms burst
    // about -2.7 dB are left, after a 1 s burst -4.4. Ours keeps 1.4 dB more after the short
    // burst: its slow detector reaches its level in ~13 ms, CLA-76's program dependence builds
    // over a longer time (a known gap, NOTES.md; the fit preferred the takes)
    near(fet_left(&FET_CHAIN, 0.05, 0.3, SR), -4.11, 0.2, "300 ms after a 50 ms burst");
    near(fet_left(&FET_CHAIN, 1.0, 0.3, SR), -4.42, 0.2, "300 ms after a 1 s burst");
    // the knob is the time the level read falls 20 dB after a steady level: at ratio 2, knee 0
    // and thr 20 dB under the burst, the reduction is (level - thr) / 2 and is back to 0 then
    for rel in ["500", "880.8", "2000"] {
        let set = [("style", "fet"), ("thr", "-30"), ("ratio", "2"), ("knee", "0"), ("release", rel)];
        let x = tone(1000.0, &[(1.0, -10.0), (8.0, -60.0)], SR);
        let y = process(&mut comp(&set), &x);
        let g0 = gain(&x, &y, 0.9, 1.0, SR);
        let r: f64 = rel.parse().unwrap();
        let at = |t: f64| gain(&x, &y, 1.0 + t * 1e-3, 1.0 + t * 1e-3 + 0.01, SR);
        // the 10 dB of reduction: about half left at half the time, (almost) none at the time
        // (on a sine the slow detector reads ~0.5 dB under the steady-level figure: +-0.3 dB)
        assert!(g0 < -9.5, "release {rel}: the burst is reduced ({g0:.2} dB)");
        assert!(at(0.5 * r) < -3.0, "release {rel}: {:.2} dB at half the time", at(0.5 * r));
        assert!(at(r).abs() < 0.3, "release {rel}: {:.3} dB left at the stated time", at(r));
    }
}

#[test]
fn fet_release_has_its_floor() {
    // the slow detector's own release: below 418 ms the knob changes nothing (HELP says so)
    let a = process(&mut comp(&with(&FET_CHAIN, &[("release", "100")])), &tone(1000.0, &[(0.5, -10.0), (1.0, -40.0)], SR));
    let b = process(&mut comp(&with(&FET_CHAIN, &[("release", "417")])), &tone(1000.0, &[(0.5, -10.0), (1.0, -40.0)], SR));
    assert_eq!(a, b);
}

#[test]
fn la2a_static_curve_and_detector_tone_are_cla2a() {
    // CLA-2A (Compress, Peak Reduction 72, Gain 40): +8.4 dB below the threshold; its detector
    // hears 5-8 kHz louder: at -30 dBFS the reduction is 3.63 dB at 1 kHz, 8.47 at 5 kHz, and
    // 18.70 at -10 dBFS 1 kHz (fprobe; ours 4.09 / 8.04 / 19.03)
    for (f, level, want) in [(1000.0, -50.0, 8.382), (1000.0, -30.0, 4.312), (5000.0, -30.0, 0.364), (1000.0, -10.0, -10.632)] {
        let x = tone(f, &[(4.0, level)], SR);
        let y = process(&mut comp(&LA2A_CHAIN), &x);
        near(gain(&x, &y, 3.5, 4.0, SR), want, 0.1, &format!("la2a {f} Hz at {level} dBFS"));
    }
}

/// la2a: the reduction `after` s after 1 s of 1 kHz at -10 dBFS, at `sr`.
fn la2a_left(after: f64, sr: f64) -> f64 {
    let x = tone(1000.0, &[(1.0, -40.0), (1.0, -10.0), (5.0, -40.0)], sr);
    let y = process(&mut comp_at(&LA2A_CHAIN, sr), &x);
    gain(&x, &y, 2.0 + after, 2.01 + after, sr) - 8.4
}

#[test]
fn la2a_release_is_two_part_and_ignores_the_time_knobs() {
    // CLA-2A gives back about half of the reduction in the first 100 ms, the rest over seconds:
    // -18.74 at the end, about -9.2 100 ms later, -1.45 after 1 s, -0.46 after 4 s (chprobe)
    near(la2a_left(-0.02, SR), -19.03, 0.2, "the reduction at the end of the burst");
    near(la2a_left(0.1, SR), -8.80, 0.2, "100 ms later");
    near(la2a_left(1.0, SR), -1.54, 0.2, "1 s later");
    near(la2a_left(4.0, SR), -0.55, 0.1, "4 s later");
    let x = tone(1000.0, &[(1.0, -40.0), (1.0, -10.0), (2.0, -40.0)], SR);
    let y = process(&mut comp(&LA2A_CHAIN), &x);
    let other = with(&LA2A_CHAIN, &[("attack", "1"), ("release", "2000")]);
    assert_eq!(process(&mut comp(&other), &x), y, "la2a ignores attack and release");
}

#[test]
fn ballistics_agree_across_rates() {
    for sr in RATES {
        near(fet_attack(&FET_CHAIN, 1.0, sr), fet_attack(&FET_CHAIN, 1.0, SR), 0.25, &format!("fet 1 ms into the attack at {sr} Hz"));
        near(fet_attack(&FET_CHAIN, 5.0, sr), fet_attack(&FET_CHAIN, 5.0, SR), 0.1, &format!("fet 5 ms into the attack at {sr} Hz"));
        near(fet_left(&FET_CHAIN, 1.0, 0.3, sr), fet_left(&FET_CHAIN, 1.0, 0.3, SR), 0.1, &format!("fet release at {sr} Hz"));
        near(la2a_left(0.1, sr), la2a_left(0.1, SR), 0.1, &format!("la2a release at {sr} Hz"));
    }
}

#[test]
fn the_colour_is_the_units_harmonics() {
    // fet with the compression off (CLA-76 "Comp Off"): H2 / H3 of 1 kHz at -22 dBFS (the
    // threshold): CLA-76 -51.9 / -61.2 dB. At -10 dBFS CLA-76 has -40.4 / -49.9: our H3 is
    // 4.5 dB lower there, because CLA-76's H3 bends up towards its hard clipping (-26 dB at
    // -4 dBFS), which the shaper (fitted from -40 to -16 dBFS) does not model
    let off = with(&FET_CHAIN, &[("ratio", "1")]);
    for (level, h2, h3) in [(-22.0, -51.9, -61.6), (-10.0, -40.2, -54.4)] {
        let x = tone(1000.0, &[(1.0, level)], SR);
        let y = process(&mut comp(&off), &x);
        near(harmonic(&y, 1000.0, 2.0, 0.5, 1.0), h2, 0.3, &format!("fet H2 at {level}"));
        near(harmonic(&y, 1000.0, 3.0, 0.5, 1.0), h3, 0.3, &format!("fet H3 at {level}"));
    }
    // la2a at Peak Reduction 0 (ratio 1), Gain 40: CLA-2A H2 / H3 -65.0 / -70.4 at -34 dBFS in,
    // -48.8 / -58.0 dB at -10 dBFS in
    for (level, h2, h3) in [(-34.0, -65.0, -70.8), (-10.0, -49.1, -58.9)] {
        let x = tone(1000.0, &[(1.0, level)], SR);
        let y = process(&mut comp(&[("style", "la2a"), ("ratio", "1"), ("makeup", "8.4")]), &x);
        near(harmonic(&y, 1000.0, 2.0, 0.5, 1.0), h2, 0.3, &format!("la2a H2 at {level}"));
        near(harmonic(&y, 1000.0, 3.0, 0.5, 1.0), h3, 0.3, &format!("la2a H3 at {level}"));
    }
    // the other styles add nothing
    let x = tone(1000.0, &[(1.0, -10.0)], SR);
    let y = process(&mut comp(&[("style", "clean"), ("ratio", "1")]), &x);
    assert!(harmonic(&y, 1000.0, 2.0, 0.5, 1.0) < -120.0);
}

#[test]
fn colour_db_reports_the_harmonics() {
    // the report's colour_db is the energy of the harmonics against the signal's: on a steady
    // tone, H2..H5 summed (the shaper's part in phase with the signal is not counted)
    for (set, level) in [(with(&FET_CHAIN, &[("ratio", "1")]), -10.0), (vec![("style", "la2a"), ("ratio", "1"), ("makeup", "8.4")], -10.0)] {
        let x = tone(1000.0, &[(1.0, level)], SR);
        let mut m = comp(&set);
        let y = process(&mut m, &x);
        let e: f64 = (2..=7).map(|k| 10f64.powf(harmonic(&y, 1000.0, k as f64, 0.5, 1.0) / 10.0)).sum();
        let got = m.report()["colour_db"].as_f64().unwrap();
        near(got, 10.0 * e.log10(), 0.5, &format!("{:?} colour_db against H2..H7", set[0]));
    }
}

#[test]
fn fet_colour_follows_the_input_not_the_ratio_button() {
    // CLA-76's ratio buttons move the threshold (8:1 is thr -19.88 against -21.77 at 4:1, same
    // Input), not the amplifier: below the threshold the colour is the same
    let x = tone(1000.0, &[(1.0, -40.0)], SR);
    let b4 = process(&mut comp(&FET_CHAIN), &x);
    let b8 = process(&mut comp(&with(&FET_CHAIN, &[("thr", "-19.88"), ("ratio", "9.10"), ("knee", "3.14")])), &x);
    near(harmonic(&b8, 1000.0, 2.0, 0.5, 1.0), harmonic(&b4, 1000.0, 2.0, 0.5, 1.0), 0.05, "H2 at 8:1 vs 4:1");
}

#[test]
fn the_colour_does_not_alias_audibly() {
    // no oversampling, no latency: the shaper is anti-aliased by its antiderivative (ADAA). Its
    // odd harmonics fold: H5 of 9 kHz (45 kHz) and H3 of 15 kHz (45 kHz) land at 3 kHz, the most
    // audible place. fet at the chain setting, -10 dBFS in (12 dB over its threshold), and la2a
    // at Gain 40 with the compression off (-1.6 dBFS out: its loudest colour). Measured: fet
    // -91.1 / -73.8, la2a -94.5 / -71.8 dB re the tone (without ADAA -75 / -60, -66.5 / -58.5)
    for (set, what) in [(FET_CHAIN.to_vec(), "fet"), (vec![("style", "la2a"), ("ratio", "1"), ("makeup", "8.4")], "la2a")] {
        for (f, k, level, limit) in [(9000.0, 3000.0 / 9000.0, -10.0, -88.0), (15000.0, 3000.0 / 15000.0, -10.0, -70.0)] {
            let x = tone(f, &[(1.0, level)], SR);
            let y = process(&mut comp(&set), &x);
            let a = harmonic(&y, f, k, 0.5, 1.0);
            assert!(a < limit, "{what}: {f} Hz folds to 3 kHz at {a:.1} dB re the tone (limit {limit})");
        }
    }
}

#[test]
fn rates_agree_for_the_new_styles() {
    // the detector bell (la2a) and the colour's high-pass (fet) are set in Hz at every rate. The
    // bell is a bilinear design: near Nyquist it cramps differently at each rate, so its effect
    // on the reduction of a 15 kHz tone differs by about a dB (voice has little energy there)
    for (set, f, level, tol) in [
        (&LA2A_CHAIN[..], 6000.0, -30.0, 0.25),
        (&LA2A_CHAIN[..], 10000.0, -30.0, 0.5),
        (&LA2A_CHAIN[..], 15000.0, -30.0, 1.6),
        (&LA2A_CHAIN[..], 1000.0, -20.0, 0.1),
        (&FET_CHAIN[..], 1000.0, -10.0, 0.05),
        (&FET_CHAIN[..], 100.0, -10.0, 0.05),
    ] {
        let g = |sr: f64| {
            let x = tone(f, &[(3.0, level)], sr);
            let y = process(&mut comp_at(set, sr), &x);
            gain(&x, &y, 2.5, 3.0, sr)
        };
        let g48 = g(SR);
        for sr in RATES {
            near(g(sr), g48, tol, &format!("{f} Hz at {level} dBFS, {sr} Hz vs 48 kHz"));
        }
    }
}

#[test]
fn switching_into_fet_does_not_click() {
    // la2a after a loud second still holds ~9 dB of reduction 100 ms into a quiet part; fet's
    // gain stages are instant, so the switch must glide from the gain applied, not jump
    // (the review's case: the la2a chain setting, 1 kHz at -10 dBFS for 1 s, then -40 dBFS, and
    // only `style` changes 100 ms later: it was -8.8 dB -> -0.5 dB in one sample)
    let mut m = comp(&LA2A_CHAIN);
    let x = tone(1000.0, &[(1.0, -10.0), (0.1, -40.0)], SR);
    let a = process(&mut m, &x);
    apply(&mut m, &[("style", "fet")]);
    // the tone restarts at phase 0 here, so compare gains (RMS over whole periods), not samples
    let x2 = tone(1000.0, &[(0.3, -40.0)], SR);
    let b = process(&mut m, &x2);
    let g_before = gain(&x, &a, 1.099, 1.1, SR) - 8.4;
    let g_first = gain(&x2, &b, 0.0, 0.001, SR) - 8.4;
    assert!(g_before < -8.0, "la2a still reduces: {g_before:.2} dB");
    assert!((g_first - g_before).abs() < 0.5, "the first ms after the switch: {g_first:.2} dB against {g_before:.2} before");
    // and it gets to fet's own reduction within the glide (no sample-to-sample step on the way)
    let fresh = process(&mut comp(&with(&LA2A_CHAIN, &[("style", "fet")])), &x2);
    near(gain(&x2, &b, 0.2, 0.3, SR), gain(&x2, &fresh, 0.2, 0.3, SR), 0.05, "fet's gain 200 ms after the switch");
    let steps = b.windows(2).map(|w| (w[1] - w[0]).abs() as f64).fold(0.0, f64::max);
    let tone_step = x2.windows(2).map(|w| (w[1] - w[0]).abs() as f64).fold(0.0, f64::max) * 10f64.powf(8.4 / 20.0);
    assert!(steps <= tone_step * 1.05, "a step of {steps:.5} where the tone itself moves {tone_step:.5} per sample");
}

#[test]
fn switching_to_and_from_the_new_styles_leaves_nothing_behind() {
    // compress hard in la2a / fet, switch to clean at ratio 1, then silence and a quiet tone:
    // the output must be the input exactly once idle (no stale opto cell, colour or detector)
    for from in ["la2a", "fet"] {
        let mut m = comp(&[("style", from), ("thr", "-40"), ("ratio", "8")]);
        process(&mut m, &tone(1000.0, &[(1.0, -6.0)], SR));
        apply(&mut m, &[("style", "clean"), ("ratio", "1")]);
        process(&mut m, &vec![0.0; (3.0 * SR) as usize]);
        let quiet = tone(1000.0, &[(0.5, -30.0)], SR);
        assert_eq!(process(&mut m, &quiet), quiet, "{from} -> clean ratio 1");
    }
    // and into la2a from opto compressing: no jump bigger than the music's own
    let mut m = comp(&[("style", "opto"), ("thr", "-30"), ("ratio", "4")]);
    let x = tone(1000.0, &[(1.0, -10.0)], SR);
    let a = process(&mut m, &x);
    apply(&mut m, &[("style", "la2a")]);
    let b = process(&mut m, &x);
    let step = (b[0] as f64 - a[a.len() - 1] as f64).abs();
    assert!(step < 0.05, "a click at the switch: {step}");
}
