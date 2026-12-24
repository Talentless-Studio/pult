//! What a compressor promises: its static curve, its make-up and mix, its stereo link, and the
//! ballistics fitted to Pro-C 2 (the reference numbers are cprobe readings of Pro-C 2 renders,
//! see NOTES.md).
use pult_comp::{auto_gain_db, curve_db, style, Comp};
use pult_core::Module;
use pult_testkit::{apply, run, set_defaults, signal};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn comp(settings: &[(&str, &str)], channels: usize) -> Comp {
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(SR, channels);
    m
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

/// 1 kHz sine at `level_db` peak, phase-continuous level steps: [(seconds, dB)].
fn steps(parts: &[(f64, f64)]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut i = 0usize;
    for &(sec, level) in parts {
        let a = 10f64.powf(level / 20.0);
        for _ in 0..(sec * SR) as usize {
            out.push((a * (2.0 * PI * 1000.0 * i as f64 / SR).sin()) as f32);
            i += 1;
        }
    }
    out
}

/// Gain in dB of y against x over [from, to) seconds (RMS ratio: fine for steady sines).
fn gain(x: &[f32], y: &[f32], from: f64, to: f64) -> f64 {
    let (a, b) = ((from * SR) as usize, (to * SR) as usize);
    let e = |s: &[f32]| s[a..b].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
    10.0 * (e(y) / e(x)).log10()
}

#[test]
fn static_curve_is_the_formula_on_a_steady_level() {
    // DC: the detector reads it exactly (no ripple), so the steady gain is the curve itself
    for (si, name) in ["opto", "vocal", "clean"].iter().enumerate() {
        let st = style(si);
        for (thr, ratio, knee) in [(-22.0, 2.0, 18.0), (-30.0, 4.0, 0.0), (-40.0, 10.0, 36.0)] {
            for level in [-50.0, -35.0, -25.0, -22.0, -15.0, -6.0, 0.0] {
                let set = [("style", *name), ("thr", &format!("{thr}")), ("ratio", &format!("{ratio}")), ("knee", &format!("{knee}")), ("autogain", "off")];
                let mut m = comp(&set, 1);
                let a = 10f64.powf(level / 20.0) as f32;
                let y = run(&mut m, &[vec![a; (20.0 * SR) as usize]], &[4096]);
                let got = db(*y[0].last().unwrap() as f64 / a as f64);
                // on a steady level the slow detector (if any) reads it `sd_off` higher
                let det = level + if st.sd_on { st.sd_off.max(0.0) } else { 0.0 };
                let want = curve_db(st, det + st.lvl_off, thr, ratio, knee);
                assert!((got - want).abs() < 0.01, "{name} thr {thr} ratio {ratio} knee {knee} at {level} dBFS: {got:.3} dB, the curve says {want:.3}");
            }
        }
    }
}

#[test]
fn ratio_and_knee_shape_the_curve() {
    let st = style(2);
    let c = |l: f64, r: f64, k: f64| curve_db(st, l, -30.0, r, k);
    // above the knee: slope 1/ratio - 1
    assert!(((c(-10.0, 4.0, 6.0) - c(-0.0, 4.0, 6.0)) - 7.5).abs() < 1e-9);
    // under the knee: nothing; the knee joins both lines
    assert_eq!(c(-60.0, 4.0, 18.0), 0.0);
    let kw = 18.0 * st.knee_k + st.knee_0;
    assert!((c(-30.0 + kw / 2.0, 4.0, 18.0) - (-0.75 * kw / 2.0)).abs() < 1e-9);
    assert!(c(-30.0 - kw / 2.0, 4.0, 18.0).abs() < 1e-12);
    // the vocal curve ignores ratio and knee (as Pro-C 2 does) and compresses below the threshold
    let v = style(1);
    assert_eq!(curve_db(v, -20.0, -30.0, 2.0, 0.0), curve_db(v, -20.0, -30.0, 10.0, 36.0));
    assert!(curve_db(v, -40.0, -30.0, 2.0, 0.0) < -0.5);
}

#[test]
fn makeup_and_mix_are_exact() {
    let x = signal::programme(SR, 2.0, -12.0);
    // ratio 1: no compression; makeup is a plain gain
    let mut m = comp(&[("ratio", "1"), ("makeup", "6")], 1);
    let y = run(&mut m, &[x.clone()], &[256]);
    let g = 10f64.powf(6.0 / 20.0);
    for (a, b) in x.iter().zip(&y[0]) {
        assert!(((*a as f64) * g - *b as f64).abs() <= 1e-6 * (*a as f64).abs().max(1e-6), "{a} -> {b}");
    }
    // mix 0: the dry signal, bit-exact, whatever the compressor does
    let mut m = comp(&[("thr", "-40"), ("ratio", "8"), ("makeup", "6"), ("mix", "0")], 1);
    assert_eq!(run(&mut m, &[x.clone()], &[256])[0], x);
    // mix 50 with no compression: half dry, half wet (with makeup)
    let mut m = comp(&[("ratio", "1"), ("makeup", "6"), ("mix", "50")], 1);
    let y = run(&mut m, &[x.clone()], &[256]);
    for (a, b) in x.iter().zip(&y[0]) {
        let want = *a as f64 * (0.5 * g + 0.5);
        assert!((want - *b as f64).abs() <= 1e-6 * want.abs().max(1e-6));
    }
    // mix 50 with compression: exactly the average of mix 0 and mix 100
    let set = |mix: &'static str| [("thr", "-30"), ("ratio", "4"), ("mix", mix)];
    let wet = run(&mut comp(&set("100"), 1), &[x.clone()], &[256]);
    let half = run(&mut comp(&set("50"), 1), &[x.clone()], &[256]);
    for i in 0..x.len() {
        let want = 0.5 * x[i] as f64 + 0.5 * wet[0][i] as f64;
        assert!((want - half[0][i] as f64).abs() < 1e-6, "sample {i}");
    }
}

#[test]
fn autogain_is_pro_c_2s() {
    // Pro-C 2 renders: thr -40 ratio 4: +4.36 dB (opto and clean); thr -22 ratio 2: +1.61 (opto) /
    // +1.65 (clean); vocal: thr -22 +5.83, thr -30 +7.95, thr -40 +10.54
    for (st, thr, ratio, want) in [(0, -40.0, 4.0, 4.36), (2, -40.0, 4.0, 4.36), (0, -22.0, 2.0, 1.61), (2, -22.0, 2.0, 1.65), (2, -10.0, 2.0, 0.74), (2, -22.0, 8.0, 2.85), (1, -22.0, 2.0, 5.83), (1, -30.0, 4.0, 7.95), (1, -40.0, 2.0, 10.54)] {
        let got = auto_gain_db(style(st), thr, ratio);
        assert!((got - want).abs() < 0.08, "style {st} thr {thr} ratio {ratio}: {got:.2} dB, Pro-C 2 {want}");
    }
    // and it is applied: ratio 1 below the threshold is a plain gain of the auto gain
    let x = signal::sine(SR, 1000.0, 1.0, 0.001);
    let mut m = comp(&[("thr", "-40"), ("ratio", "4"), ("autogain", "on")], 1);
    let y = run(&mut m, &[x.clone()], &[256]);
    assert!((gain(&x, &y[0], 0.5, 1.0) - m.auto_gain()).abs() < 0.01);
    assert!((m.auto_gain() - auto_gain_db(style(0), -40.0, 4.0)).abs() < 1e-12);
}

#[test]
fn stereo_link() {
    // left loud, right quiet (under the threshold)
    let l = steps(&[(1.0, -6.0)]);
    let r: Vec<f32> = steps(&[(1.0, -50.0)]);
    let set = |link: &'static str| [("thr", "-30"), ("ratio", "4"), ("autogain", "off"), ("link", link)];
    let y = run(&mut comp(&set("100"), 2), &[l.clone(), r.clone()], &[512]);
    let (gl, gr) = (gain(&l, &y[0], 0.5, 1.0), gain(&r, &y[1], 0.5, 1.0));
    assert!(gl < -10.0 && (gl - gr).abs() < 1e-6, "linked: {gl:.2} / {gr:.2}");
    let y = run(&mut comp(&set("0"), 2), &[l.clone(), r.clone()], &[512]);
    let (gl0, gr0) = (gain(&l, &y[0], 0.5, 1.0), gain(&r, &y[1], 0.5, 1.0));
    assert!((gl0 - gl).abs() < 1e-6, "the loud channel gets the same reduction");
    assert!(gr0.abs() < 1e-9, "unlinked: the quiet channel is untouched ({gr0})");
    let y = run(&mut comp(&set("50"), 2), &[l.clone(), r.clone()], &[512]);
    let gr50 = gain(&r, &y[1], 0.5, 1.0);
    assert!(gr50 < -1.0 && gr50 > gl, "half linked: {gr50:.2}");
}

/// Pro-C 2's gain (dB) on a 1 kHz burst from -40 to -10 dBFS (2 s, then back to -40), thr -30,
/// 4:1, hard knee, at three attack / release pairs per style (cprobe readings of Pro-C 2 renders,
/// cases a5 / hard / a50 in tools/fit.py). Attack readings at +1, 3, 10, 30, 100 ms after the step
/// up, release readings at +30, 100, 300 ms after the step down.
const BALLISTICS: [(&str, &str, &str, [f64; 5], [f64; 3]); 9] = [
    ("opto", "5", "100", [-3.42, -7.72, -12.15, -13.71, -14.31], [-9.57, -1.86, -0.00]),
    ("opto", "20", "250", [-1.12, -3.09, -7.59, -12.08, -14.11], [-12.46, -8.02, -0.72]),
    ("opto", "50", "500", [-0.48, -1.39, -4.03, -8.59, -13.06], [-13.56, -11.12, -5.49]),
    ("clean", "5", "100", [-3.88, -8.39, -12.24, -13.15, -13.22], [-8.81, -4.10, -0.75]),
    ("clean", "20", "250", [-1.17, -3.19, -7.73, -11.96, -13.31], [-10.84, -6.66, -1.85]),
    ("clean", "50", "500", [-0.49, -1.41, -4.07, -8.59, -12.66], [-11.86, -8.84, -3.85]),
    ("vocal", "5", "100", [-3.85, -7.08, -13.97, -17.31, -19.00], [-19.45, -13.34, -3.62]),
    ("vocal", "20", "250", [-2.44, -3.36, -6.27, -12.05, -17.22], [-19.21, -13.71, -3.84]),
    ("vocal", "50", "500", [-2.12, -2.49, -3.76, -6.98, -13.78], [-18.93, -14.12, -4.27]),
];

/// Our gain on the same burst at the same times.
fn our_ballistics(name: &str, att: &str, rel: &str) -> ([f64; 5], [f64; 3]) {
    let x = steps(&[(1.0, -40.0), (2.0, -10.0), (3.0, -40.0)]);
    let mut m = comp(&[("style", name), ("thr", "-30"), ("ratio", "4"), ("knee", "0"), ("attack", att), ("release", rel), ("autogain", "off")], 1);
    let y = run(&mut m, &[x.clone()], &[512]);
    let at = |t: f64| gain(&x, &y[0], t - 0.0005, t + 0.0005);
    ([0.001, 0.003, 0.010, 0.030, 0.100].map(|t| at(1.0 + t)), [0.030, 0.100, 0.300].map(|t| at(3.0 + t)))
}

/// The fitted ballistics follow Pro-C 2 and scale with `attack` and `release` as Pro-C 2's do.
/// Tolerances are what the final fit reaches, per style (attack readings / release readings):
/// the fit weighs speech takes as much as the probe, and the end of a release on a steady sine is
/// where the model and Pro-C 2 differ most. They are tight enough that a module whose ballistics
/// ignored the knobs would fail: Pro-C 2's readings between neighbouring settings differ by more.
#[test]
fn ballistics_follow_pro_c_2_and_scale_with_the_knobs() {
    let tol = |name: &str| match name {
        "opto" => (TOL_OPTO.0, TOL_OPTO.1),
        "clean" => (TOL_CLEAN.0, TOL_CLEAN.1),
        _ => (TOL_VOCAL.0, TOL_VOCAL.1),
    };
    let mut worst = String::new();
    for (name, att, rel, want_a, want_r) in BALLISTICS {
        let (got_a, got_r) = our_ballistics(name, att, rel);
        let (ta, tr) = tol(name);
        for (k, (g, w)) in got_a.iter().zip(want_a).enumerate() {
            eprintln!("{name} a{att} r{rel}: attack reading {k}: {g:.2} dB, Pro-C 2 {w}");
            if (g - w).abs() >= ta {
                worst += &format!("{name} a{att}: attack reading {k}: {g:.2} dB, Pro-C 2 {w} (tolerance {ta})\n");
            }
        }
        for (k, (g, w)) in got_r.iter().zip(want_r).enumerate() {
            eprintln!("{name} a{att} r{rel}: release reading {k}: {g:.2} dB, Pro-C 2 {w}");
            if (g - w).abs() >= tr {
                worst += &format!("{name} r{rel}: release reading {k}: {g:.2} dB, Pro-C 2 {w} (tolerance {tr})\n");
            }
        }
    }
    assert!(worst.is_empty(), "{worst}");
    // the knobs move what they should: faster attack = more reduction 3 ms in, longer release =
    // more reduction left 100 ms after (in every style but vocal, whose release is automatic)
    for name in ["opto", "clean", "vocal"] {
        let (a5, r100) = our_ballistics(name, "5", "100");
        let (a50, r500) = our_ballistics(name, "50", "500");
        assert!(a5[1] < a50[1] - 1.0, "{name}: attack 5 vs 50 at +3 ms: {:.2} / {:.2}", a5[1], a50[1]);
        if name != "vocal" {
            assert!(r500[1] < r100[1] - 2.0, "{name}: release 100 vs 500 at +100 ms: {:.2} / {:.2}", r100[1], r500[1]);
        }
    }
}

const TOL_OPTO: (f64, f64) = (1.1, 1.3);
const TOL_CLEAN: (f64, f64) = (0.75, 2.75);
const TOL_VOCAL: (f64, f64) = (0.65, 2.4);

/// Pro-C 2's static curve (dB of gain at the end of 1 s steps of a 1 kHz sine), thr -30, 4:1,
/// knee 0 and 36 (cases hard and k36): the knee widens the curve as Pro-C 2's does.
#[test]
fn knee_shapes_the_curve_like_pro_c_2() {
    let levels = [-40.0, -36.0, -30.0, -24.0, -20.0, -10.0];
    let cases: [(&str, &str, [f64; 6]); 4] = [
        ("opto", "0", [0.0, 0.0, -0.0, -4.1, -7.06, -14.53]),
        ("opto", "36", [-0.33, -1.09, -3.0, -5.69, -7.89, -14.59]),
        ("clean", "0", [0.0, 0.0, -0.0, -3.37, -6.16, -13.47]),
        ("clean", "36", [-0.12, -0.57, -2.19, -4.8, -7.0, -13.86]),
    ];
    let mut bad = String::new();
    for (name, knee, want) in cases {
        let parts: Vec<(f64, f64)> = levels.iter().map(|l| (1.0, *l)).collect();
        let x = steps(&parts);
        let mut m = comp(&[("style", name), ("thr", "-30"), ("ratio", "4"), ("knee", knee), ("attack", "20"), ("release", "250"), ("autogain", "off")], 1);
        let y = run(&mut m, &[x.clone()], &[512]);
        for (k, w) in want.iter().enumerate() {
            let g = gain(&x, &y[0], k as f64 + 0.875, k as f64 + 0.975);
            eprintln!("{name} knee {knee} at {} dBFS: {g:.2} dB, Pro-C 2 {w}", levels[k]);
            if (g - w).abs() >= KNEE_TOL {
                bad += &format!("{name} knee {knee} at {} dBFS: {g:.2} dB, Pro-C 2 {w}\n", levels[k]);
            }
        }
    }
    assert!(bad.is_empty(), "{bad}");
}

const KNEE_TOL: f64 = 0.7;

/// Process `x` (mono) in blocks of 256, calling `change` once before the block that starts at
/// sample `at`.
fn run_with_change(m: &mut Comp, x: &[f32], at: usize, change: &dyn Fn(&mut Comp)) -> Vec<f32> {
    let mut y = x.to_vec();
    let mut i = 0;
    while i < y.len() {
        if i == at {
            change(m);
        }
        // blocks of 256, cut at `at`
        let end = (i + 256).min(y.len());
        let end = if i < at && at < end { at } else { end };
        m.process(&mut [&mut y[i..end]]);
        i = end;
    }
    y
}

fn set_text(m: &mut Comp, id: &str, value: &str) {
    apply(m, &[(id, value)]);
}

/// A change of thr, ratio, knee, style or link while compressing glides the gain (no step);
/// the same settings made before the audio starts apply at once (renders stay bit-identical).
#[test]
fn parameter_changes_do_not_click() {
    // DC at -10 dBFS: y / x is the gain itself, sample by sample
    let a = 10f64.powf(-10.0 / 20.0) as f32;
    let x = vec![a; (2.0 * SR) as usize];
    let at = SR as usize; // 1 s in, the gain has settled
    let base = [("thr", "-40"), ("ratio", "2"), ("autogain", "off")];
    // (style, thr, the change)
    let changes: [(&str, &str, &str, &str); 6] = [("opto", "-40", "thr", "-20"), ("opto", "-40", "ratio", "8"), ("opto", "-10", "knee", "72"), ("opto", "-40", "style", "clean"), ("vocal", "-40", "style", "opto"), ("clean", "-40", "thr", "-20")];
    for (style, thr, id, value) in changes {
        let mut m = comp(&[("thr", thr), base[1], base[2], ("style", style)], 1);
        let y = run_with_change(&mut m, &x, at, &|m| set_text(m, id, value));
        let g: Vec<f64> = y.iter().map(|v| db(*v as f64 / a as f64)).collect();
        let jump = (at - 2..at + (0.2 * SR) as usize).map(|i| (g[i + 1] - g[i]).abs()).fold(0.0, f64::max);
        let moved = (g[at + (0.5 * SR) as usize] - g[at - 1]).abs();
        assert!(moved > 0.2, "{style}, {id}={value}: the change has to do something ({moved:.2} dB)");
        assert!(jump < 0.1, "{style}, {id}={value}: the gain jumps {jump:.3} dB in one sample");
    }
    // settings made before any audio: no glide, the same output as a fresh module with them
    let mut m = comp(&base, 1);
    set_text(&mut m, "thr", "-20");
    let fresh = run(&mut comp(&[base[0], base[1], base[2], ("thr", "-20")], 1), &[x.clone()], &[256]);
    let mut m2 = comp(&base, 1);
    let _ = run(&mut m2, &[x.clone()], &[256]);
    m2.reset();
    set_text(&mut m2, "thr", "-20");
    assert_eq!(run(&mut m, &[x.clone()], &[256]), fresh);
    assert_eq!(run(&mut m2, &[x.clone()], &[256]), fresh, "after reset too");
}

/// Switching style while compressing leaves nothing of the old style behind: once the signal
/// drops under the threshold the output is the input again, bit-exact (the idle snap).
#[test]
fn style_switch_leaves_no_stale_state() {
    // (vocal itself never lets go completely: its curve works far under the threshold)
    for (from, to) in [("vocal", "clean"), ("opto", "clean"), ("vocal", "opto"), ("clean", "opto")] {
        let x = steps(&[(1.0, -6.0), (3.0, -80.0)]);
        let mut m = comp(&[("style", from), ("thr", "-30"), ("ratio", "4"), ("autogain", "off")], 1);
        let y = run_with_change(&mut m, &x, (0.5 * SR) as usize, &|m| set_text(m, "style", to));
        let tail = (3.5 * SR) as usize;
        assert_eq!(&y[tail..], &x[tail..], "{from} -> {to}: not back to unity");
    }
}

/// Dual mono at any link == mono (the link mix of two equal levels is the level, exactly).
#[test]
fn dual_mono_is_mono_at_any_link() {
    let x = signal::programme(SR, 2.0, -6.0);
    for link in ["0", "30", "50", "73", "100"] {
        let set = [("thr", "-30"), ("ratio", "4"), ("link", link)];
        let mono = run(&mut comp(&set, 1), &[x.clone()], &[256]);
        let dual = run(&mut comp(&set, 2), &[x.clone(), x.clone()], &[256]);
        assert_eq!(dual[0], mono[0], "link {link}");
        assert_eq!(dual[1], mono[0], "link {link}");
    }
}

/// Regression for the fitted constants at the main voice-chain setting: the report on the
/// testkit programme signal. These numbers move only when a style's constants or the signal
/// flow change, and then the A/B table in NOTES.md (lead take: null -38.7 dB, -0.09 LU against
/// Pro-C 2) has to be measured again before they are updated.
#[test]
fn main_setting_regression() {
    let x = signal::programme(SR, 10.0, -6.0);
    let cases: [(&str, &str, [f64; 3]); 3] = [
        ("opto", "-22", REG_OPTO),
        ("clean", "-22", REG_CLEAN),
        ("vocal", "-12", REG_VOCAL),
    ];
    let mut bad = String::new();
    for (name, thr, want) in cases {
        let mut m = comp(&[("style", name), ("thr", thr), ("ratio", "2"), ("knee", "18"), ("attack", "20"), ("release", "250"), ("autogain", "off")], 1);
        let y = run(&mut m, &[x.clone()], &[256]);
        let r = m.report();
        let gr = &r["gain_reduction"];
        let got = [gr["median_db"].as_f64().unwrap(), gr["p95_db"].as_f64().unwrap(), gain(&x, &y[0], 0.0, 10.0)];
        eprintln!("{name}: median {:.3}, p95 {:.3}, overall gain {:.4}", got[0], got[1], got[2]);
        if got.iter().zip(want).any(|(g, w)| (g - w).abs() >= 0.02) {
            bad += &format!("{name}: {got:?}, was {want:?}\n");
        }
    }
    assert!(bad.is_empty(), "{bad}");
}

const REG_OPTO: [f64; 3] = [3.78, 5.58, -4.3666];
const REG_CLEAN: [f64; 3] = [3.18, 5.13, -4.1003];
const REG_VOCAL: [f64; 3] = [3.33, 4.88, -3.9164];

/// key=ext: the signal is turned down by the KEY's level, not its own. A quiet tone under a
/// loud key is reduced by what the curve says for the key's level; the same tone under a silent
/// key, or with nothing connected, passes untouched, and the report names the case.
#[test]
fn the_key_input_ducks_the_signal() {
    use pult_testkit::run_keyed;
    let quiet = signal::sine(SR, 1000.0, 2.0, 0.01); // -40 dBFS: far under the threshold on its own
    let n = quiet.len();
    let loud: Vec<f32> = signal::sine(SR, 300.0, 2.0, 0.5).iter().enumerate().map(|(i, v)| if i >= n / 2 { *v } else { 0.0 }).collect();
    let set = [("style", "clean"), ("thr", "-30"), ("ratio", "4"), ("knee", "0"), ("attack", "5"), ("release", "50"), ("key", "ext")];
    let mut m = comp(&set, 1);
    let y = run_keyed(&mut m, &[quiet.clone()], Some(&[loud.clone()]), &[256]);
    assert!(gain(&quiet, &y[0], 0.2, 0.45).abs() < 0.01, "silent key: the signal must pass");
    // the key peaks at -6 dBFS, 24 dB over the threshold: the signal gets exactly the gain the
    // same compressor gives the key itself when it listens to its own input (about -16 dB)
    let own_set = [("style", "clean"), ("thr", "-30"), ("ratio", "4"), ("knee", "0"), ("attack", "5"), ("release", "50")];
    let on_key = run(&mut comp(&own_set, 1), &[loud.clone()], &[256]);
    let want = gain(&loud, &on_key[0], 1.5, 2.0);
    let g = gain(&quiet, &y[0], 1.5, 2.0);
    assert!(want < -14.0 && (g - want).abs() < 0.05, "loud key: {g:.2} dB, the key itself gets {want:.2}");
    let r = m.report();
    assert_eq!(r["key"], "ext");
    assert!(r["gain_reduction"]["max_db"].as_f64().unwrap() > 14.0);
    // listening to itself, the quiet signal is left alone
    let own = run(&mut comp(&own_set, 1), &[quiet.clone()], &[256]);
    assert!(gain(&quiet, &own[0], 1.5, 2.0).abs() < 0.01);
    // nothing connected: no reduction, and the report says the key is missing
    let mut m = comp(&set, 1);
    let y = run_keyed(&mut m, &[quiet.clone()], None, &[256]);
    assert!(gain(&quiet, &y[0], 1.5, 2.0).abs() < 0.01);
    assert_eq!(m.report()["key"], "missing");
}
