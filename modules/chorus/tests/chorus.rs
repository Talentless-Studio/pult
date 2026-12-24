//! The chorus's own tests: the JS Chorus law (literal values from its renders), width, the mono
//! fold, the level laws (voices, mix), feedback, clicks on changes, the report.
use pult_chorus::{lagrange, pitch_swing_cents, Chorus};
use pult_testkit::{apply, diff_db, run, set_defaults, signal, Module};
use serde_json::Value;

fn chorus(settings: &[(&str, &str)], sr: f64, channels: usize) -> Chorus {
    let mut m = Chorus::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

/// Centroid (in samples) of the output around `at`, over +-`half` samples.
fn centroid(y: &[f32], at: usize, half: usize) -> f64 {
    let (mut s, mut w) = (0.0, 0.0);
    for i in at.saturating_sub(half)..(at + half).min(y.len()) {
        s += i as f64 * y[i] as f64;
        w += y[i] as f64;
    }
    s / w
}

/// The delay (ms) a voice applies to a click that comes out at `t_out` seconds, when the voice is
/// expected near `expect_ms`.
fn click_delay(settings: &[(&str, &str)], sr: f64, channel: usize, t_out: f64, expect_ms: f64) -> f64 {
    let n = ((t_out + 0.1) * sr) as usize;
    let t0 = ((t_out - expect_ms / 1000.0) * sr).round() as usize;
    let mut x = vec![vec![0.0f32; n]; 2];
    x[0][t0] = 0.5;
    x[1][t0] = 0.5;
    let y = run(&mut chorus(settings, sr, 2), &x, &[256]);
    let at = t0 + (expect_ms / 1000.0 * sr).round() as usize;
    (centroid(&y[channel], at, 6) - t0 as f64) / sr * 1000.0
}

const JS_DEFAULT: [(&str, &str); 6] = [("voices", "1"), ("delay", "5.25"), ("depth", "5.145"), ("rate", "0.5"), ("width", "0"), ("mix", "100")];

/// REAPER's JS "Chorus" (guitar/chorus) at its defaults (length 15 ms, 1 voice, 0.5 Hz, fudge 0.7),
/// wet only: its delay read from the phase of a 1 kHz sine in its render (tools/probe.py), at
/// these output times (s, ms). The mapped settings must give the same delays.
const JS_DELAYS: [(f64, f64); 6] = [(0.25, 1.6117), (0.6, 0.3569), (1.3, 9.4126), (2.0, 5.2496), (3.7, 9.4122), (7.9, 6.8396)];

#[test]
fn one_voice_follows_the_js_chorus_law_at_every_rate() {
    for sr in [44100.0, 48000.0, 96000.0] {
        for (t, js) in JS_DELAYS {
            let d = click_delay(&JS_DEFAULT, sr, 0, t, js);
            assert!((d - js).abs() < 0.003, "{sr} Hz, t {t} s: the voice delays by {d:.4} ms, the JS Chorus by {js}");
        }
    }
}

#[test]
fn width_100_swings_the_right_voice_the_other_way() {
    let s = [("voices", "1"), ("delay", "8"), ("depth", "4"), ("rate", "0.5"), ("width", "100"), ("mix", "100")];
    for t in [0.3, 0.8, 1.6] {
        // the left voice follows 8 - 4 sin(pi t) (the JS law), the right one 8 + 4 sin(pi t)
        let swing = 4.0 * (std::f64::consts::PI * t).sin();
        let l = click_delay(&s, 48000.0, 0, t, 8.0 - swing);
        let r = click_delay(&s, 48000.0, 1, t, 8.0 + swing);
        assert!((l + r - 16.0).abs() < 0.01 && (r - l - 2.0 * swing).abs() < 0.02, "t {t}: left {l:.3} ms, right {r:.3} ms");
    }
}

#[test]
fn width_0_keeps_a_mono_input_mono() {
    let x = signal::programme(48000.0, 2.0, -6.0);
    let y = run(&mut chorus(&[("voices", "4"), ("width", "0"), ("feedback", "30"), ("mix", "50")], 48000.0, 2), &[x.clone(), x], &[512]);
    assert!(y[0] == y[1], "width 0 on identical channels gives different sides ({:.1} dB)", diff_db(&y[0], &y[1]));
}

fn report_of(settings: &[(&str, &str)], x: &[Vec<f32>]) -> Value {
    let mut m = chorus(settings, 48000.0, x.len());
    run(&mut m, x, &[512]);
    m.report()
}

#[test]
fn width_spreads_a_mono_input() {
    let n = signal::noise(96000, 3, 0.1);
    let x = vec![n.clone(), n];
    let narrow = report_of(&[("width", "0"), ("mix", "100")], &x);
    let wide = report_of(&[("width", "100"), ("mix", "100")], &x);
    assert_eq!(narrow["wet_correlation"].as_f64().unwrap(), 1.0);
    assert_eq!(narrow["wet_mono_fold_db"].as_f64().unwrap(), 0.0);
    let (c, f) = (wide["wet_correlation"].as_f64().unwrap(), wide["wet_mono_fold_db"].as_f64().unwrap());
    // white noise through two voices whose delays differ by up to 2.1 ms: unrelated sides
    assert!(c.abs() < 0.2 && (f + 3.0).abs() < 1.0, "width 100: correlation {c}, mono fold {f} dB");
    // as wide with many voices (the right side's centres reversed)
    for v in ["4", "8"] {
        let r = report_of(&[("voices", v), ("width", "100"), ("mix", "100")], &x);
        let c = r["wet_correlation"].as_f64().unwrap();
        assert!(c.abs() < 0.2, "{v} voices, width 100: correlation {c}");
    }
    // and the report's numbers are the output's: measure them independently
    let y = run(&mut chorus(&[("width", "100"), ("mix", "100")], 48000.0, 2), &x, &[512]);
    let (ll, rr, lr) = y[0].iter().zip(&y[1]).fold((0.0, 0.0, 0.0), |a, (l, r)| (a.0 + (*l as f64).powi(2), a.1 + (*r as f64).powi(2), a.2 + *l as f64 * *r as f64));
    assert!((lr / (ll * rr).sqrt() - c).abs() < 0.002, "report says {c}, the output {}", lr / (ll * rr).sqrt());
}

#[test]
fn one_channel_is_the_stereo_version_folded_to_mono() {
    let x = signal::programme(48000.0, 2.0, -6.0);
    let s = [("voices", "3"), ("width", "80"), ("feedback", "45"), ("depth", "3"), ("mix", "70")];
    let mono = run(&mut chorus(&s, 48000.0, 1), &[x.clone()], &[512]);
    let stereo = run(&mut chorus(&s, 48000.0, 2), &[x.clone(), x], &[512]);
    let fold: Vec<f32> = stereo[0].iter().zip(&stereo[1]).map(|(l, r)| 0.5 * (l + r)).collect();
    let d = diff_db(&mono[0], &fold);
    assert!(d < -130.0, "one channel differs from the stereo fold-down by {d:.1} dB");
    // and the sides do differ (so the test means something)
    assert!(diff_db(&stereo[0], &stereo[1]) > -40.0);
}

/// White noise through two one-pole low-passes at 2 kHz: a level test signal whose top the 4-point
/// interpolation does not dull (white noise loses ~1 dB in any fractional delay).
fn soft_noise(n: usize, seed: u32) -> Vec<f32> {
    let a = (-std::f64::consts::TAU * 2000.0 / 48000.0).exp();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    signal::noise(n, seed, 0.3)
        .iter()
        .map(|&v| {
            s1 = (1.0 - a) * v as f64 + a * s1;
            s2 = (1.0 - a) * s1 + a * s2;
            s2 as f32
        })
        .collect()
}

fn level_db(y: &[f32]) -> f64 {
    10.0 * (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / y.len() as f64).log10()
}

#[test]
fn the_wet_keeps_its_level_whatever_the_voice_count() {
    let n = soft_noise(96000, 5);
    let base = level_db(&run(&mut chorus(&[("voices", "1"), ("mix", "100"), ("width", "0")], 48000.0, 1), &[n.clone()], &[512])[0][4800..]);
    for v in 2..=8 {
        let l = level_db(&run(&mut chorus(&[("voices", &v.to_string()), ("mix", "100"), ("width", "0")], 48000.0, 1), &[n.clone()], &[512])[0][4800..]);
        // 1/sqrt(N): unrelated voices keep the power; 1/N would lose 10 log10(N) (-9 dB at 8).
        // Measured: up to +1.8 dB at 8 voices (their delays overlap: partly coherent at the bottom)
        assert!((l - base).abs() < 2.5, "{v} voices: the wet is {:.2} dB from one voice's", l - base);
    }
}

#[test]
fn mix_is_equal_power_and_mix_0_is_the_dry_exactly() {
    let mut x = vec![0.0f32; 4800];
    x[100] = 0.5;
    for (mix, dry) in [("0", 1.0f64), ("30", (0.3 * std::f64::consts::FRAC_PI_2).cos()), ("50", std::f64::consts::FRAC_1_SQRT_2), ("100", 0.0)] {
        let y = run(&mut chorus(&[("mix", mix)], 48000.0, 1), &[x.clone()], &[64]);
        // the voices are 7.5 ms or more late: sample 100 is the dry alone
        assert!((y[0][100] as f64 - 0.5 * dry).abs() < 1e-7, "mix {mix}: dry {} instead of {}", y[0][100] / 0.5, dry);
    }
    let p = signal::programme(48000.0, 2.0, -6.0);
    let y = run(&mut chorus(&[("mix", "0"), ("voices", "5"), ("feedback", "60")], 48000.0, 1), &[p.clone()], &[333]);
    assert!(y[0] == p, "mix 0 changes the signal");
    // the report: the wet's level against the input at mix 30 on noise = sin(27 deg) = -6.86 dB
    let n = soft_noise(96000, 9);
    let r = report_of(&[("mix", "30")], &[n.clone(), n]);
    let w = r["wet_vs_input_db"].as_f64().unwrap();
    assert!((w + 6.86).abs() < 0.3, "wet_vs_input_db {w} at mix 30");
}

#[test]
fn feedback_rings_and_dies_away() {
    for fb in ["90", "-90"] {
        let s = [("voices", "8"), ("feedback", fb), ("delay", "3"), ("depth", "1"), ("rate", "2"), ("mix", "100")];
        let mut m = chorus(&s, 48000.0, 2);
        let tail = m.report()["tail_s"].as_f64().unwrap();
        let n = (tail * 48000.0) as usize + 48000;
        let mut x = vec![vec![0.0f32; n]; 2];
        x[0][10] = 1.0;
        x[1][10] = 1.0;
        let y = run(&mut m, &x, &[512]);
        let peak = y[0].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        // the repeats are there: 20-30 ms after the click, where without feedback the voices
        // (2..4 ms) have long passed and the output is exactly 0. Measured: -90 % rings far less
        // (-41.8 dB there) than +90 %: its resonances sit where the 8 voices' delays disagree
        let later = y[0][10 + 960..10 + 1440].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(later > peak * 1e-3, "feedback {fb}: {:.1} dB re the peak 20-30 ms after the click", 20.0 * (later / peak).log10());
        // ... and gone by tail_s (60 dB down)
        let after = y[0][(tail * 48000.0) as usize + 480..].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(after < peak * 1e-3, "feedback {fb}: still {:.1} dB re the peak after tail_s = {tail} s", 20.0 * (after / peak).log10());
        assert_eq!(m.report()["loop_clamped_pct"].as_f64().unwrap(), 0.0);
    }
}

/// Largest |second difference| of the output: a click (a jump) shows up as a value far above a
/// smooth signal's (w^2 x amplitude).
fn roughness(y: &[f32]) -> f64 {
    y.windows(3).map(|w| (w[0] as f64 - 2.0 * w[1] as f64 + w[2] as f64).abs()).fold(0.0, f64::max)
}

#[test]
fn changes_glide_without_clicks() {
    let sr = 48000.0;
    let n = (4.0 * sr) as usize;
    let x: Vec<f32> = (0..n).map(|i| (0.5 * (std::f64::consts::TAU * 150.0 * i as f64 / sr).sin()) as f32).collect();
    let base = [("voices", "2"), ("mix", "100"), ("delay", "12"), ("depth", "1.5")];
    let steady = roughness(&run(&mut chorus(&base, sr, 2), &[x.clone(), x.clone()], &[256])[0][4800..]);
    let changes: [&[(&str, &str)]; 8] = [
        &[("voices", "5")],
        &[("voices", "1")],
        &[("delay", "35")],
        &[("depth", "8")],
        &[("rate", "6")],
        &[("width", "0")],
        &[("feedback", "50")],
        &[("mix", "20"), ("out", "-12")],
    ];
    for (k, change) in changes.iter().enumerate() {
        let mut m = chorus(&base, sr, 2);
        let mut y = vec![x.clone(), x.clone()];
        let cut = (1.0 * sr) as usize;
        {
            let (a, b) = y.split_at_mut(1);
            m.process(&mut [&mut a[0][..cut], &mut b[0][..cut]]);
        }
        apply(&mut m, change);
        {
            let (a, b) = y.split_at_mut(1);
            m.process(&mut [&mut a[0][cut..], &mut b[0][cut..]]);
        }
        for c in 0..2 {
            let r = roughness(&y[c][cut - 10..cut + (0.5 * sr) as usize]);
            assert!(r < 4.0 * steady, "change {k} {change:?}, channel {c}: second difference {r:.2e} against {steady:.2e} steady");
        }
    }
    // control: a jump in the signal itself is caught by this measure
    let mut jump = x[..4800].to_vec();
    jump[2400] += 0.05;
    assert!(roughness(&jump) > 4.0 * steady);
}

#[test]
fn report_numbers() {
    let n = signal::noise(48000, 3, 0.1);
    let r = report_of(&[("delay", "4"), ("depth", "9"), ("rate", "0.6")], &[n.clone(), n.clone()]);
    // two voices at 4 ms x (1 -+ 0.25) = 3 and 5 ms; depth limited to 3 - 0.1 ms
    assert_eq!(r["depth_limited"], Value::Bool(true));
    assert_eq!(r["centres_ms"], serde_json::json!({"left": [3.0, 5.0], "right": [5.0, 3.0]}));
    assert_eq!(r["depth_used_ms"].as_f64().unwrap(), 2.9);
    assert_eq!(r["delay_range_ms"], serde_json::json!([0.1, 7.9]));
    let r = report_of(&[], &[n.clone(), n.clone()]);
    assert_eq!(r["depth_limited"], Value::Bool(false));
    // the defaults: 0.6 Hz x 1.5 ms -> 2 pi x 0.0009 = 0.565 % speed swing, 9.82 cents down
    let c = r["pitch_swing_cents"].as_f64().unwrap();
    assert!((c - 9.82).abs() < 0.01, "pitch swing {c} cents");
    // the longest delay: 12 x 1.25 + 1.5 = 16.5 ms
    assert!((r["tail_s"].as_f64().unwrap() - 0.0165).abs() <= 0.00051, "tail_s {}", r["tail_s"]);
    assert!(r["out_mono_fold_db"].as_f64().unwrap() < 0.0 && r["out_mono_fold_db"].as_f64().unwrap() > -1.0);
    let mono = report_of(&[], &[n]);
    assert!(mono["out_mono_fold_db"].is_null() && mono["channels"].as_str().unwrap().starts_with("mono"));
    // a swing so fast that the voice runs backwards
    assert!(pitch_swing_cents(10.0, 20.0).is_none());
}

#[test]
fn the_pitch_swing_is_what_the_voice_does() {
    // measure the voice's pitch independently: a 1 kHz sine, wet only, zero crossings per period
    let sr = 96000.0;
    let n = (3.0 * sr) as usize;
    let x: Vec<f32> = (0..n).map(|i| (0.5 * (std::f64::consts::TAU * 1000.0 * i as f64 / sr).sin()) as f32).collect();
    let s = [("voices", "1"), ("width", "0"), ("mix", "100"), ("rate", "1"), ("depth", "4"), ("delay", "8")];
    let mut m = chorus(&s, sr, 1);
    let y = run(&mut m, &[x], &[512]);
    let ups: Vec<f64> = (1..n).filter(|&i| y[0][i - 1] < 0.0 && y[0][i] >= 0.0).map(|i| i as f64 - y[0][i] as f64 / (y[0][i] - y[0][i - 1]) as f64).collect();
    let periods: Vec<f64> = ups.windows(2).skip(200).map(|w| w[1] - w[0]).collect();
    let longest = periods.iter().cloned().fold(0.0, f64::max);
    let measured = 1200.0 * (longest / (sr / 1000.0)).log2();
    let reported = m.report()["pitch_swing_cents"].as_f64().unwrap();
    assert!((measured - reported).abs() < 0.5, "the voice drops {measured:.2} cents, the report says {reported}");
}

#[test]
fn lagrange_weights_are_exact_for_lines_and_stay_under_unity_gain() {
    for k in 0..=20 {
        let t = k as f64 / 20.0;
        let w = lagrange(t);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // a ramp x[j] = j at taps -1, 0, 1, 2 is read at t
        assert!((-w[0] + w[2] + 2.0 * w[3] - t).abs() < 1e-12);
        // magnitude at 0.45 fs (the worst) never above 1
        let om = std::f64::consts::TAU * 0.45;
        let (re, im) = (0..4).fold((0.0, 0.0), |a, i| (a.0 + w[i] * (om * (i as f64 - 1.0)).cos(), a.1 - w[i] * (om * (i as f64 - 1.0)).sin()));
        assert!((re * re + im * im).sqrt() <= 1.0 + 1e-12);
    }
}

#[test]
fn staggered_centres_keep_the_wet_free_of_a_static_comb() {
    // 4 voices at one centre add up as J0(w x depth) at the bottom: -12 dB at 250 Hz at 12 / 1.5 ms
    // on the lead (NOTES.md). Spread over 12 ms x (1 -+ 0.25), noise through the wet keeps every
    // third octave 160 Hz - 4 kHz within 3 dB of the input's.
    let sr = 48000.0;
    let n = soft_noise(4 * 48000, 11);
    let y = run(&mut chorus(&[("voices", "4"), ("mix", "100"), ("width", "0")], sr, 1), &[n.clone()], &[512]);
    for k in 0..15 {
        let fc = 160.0 * 2f64.powf(k as f64 / 3.0);
        let band = |x: &[f32]| {
            // power through a band-pass (RBJ, Q 4.3 = a third octave)
            let c = pult_dsp::biquad::Coefs::bandpass(fc, 4.3, sr);
            let mut b = pult_dsp::biquad::Biquad::default();
            x[4800..].iter().map(|v| b.process(&c, *v as f64).powi(2)).sum::<f64>()
        };
        let d = 10.0 * (band(&y[0]) / band(&n)).log10();
        assert!(d.abs() < 3.0, "{fc:.0} Hz: the wet is {d:+.1} dB from the input");
    }
}
