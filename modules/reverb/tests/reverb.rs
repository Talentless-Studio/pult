//! What the reverb promises beyond the module contract: the decay per band and the onset fitted to
//! Pro-R 2 (reference numbers are Pro-R 2 impulse responses, see NOTES.md), the mix law, mono and
//! stereo behaviour, ducking, time variance (modulation) and the report.
use pult_core::Module;
use pult_dsp::biquad::{Biquad, Coefs};
use pult_reverb::{Reverb, Tuning};
use std::f64::consts::PI;
use pult_testkit::{apply, run, set_defaults, signal};

const SR: f64 = 48000.0;
const MAIN: [(&str, &str); 5] = [("decay", "0.59"), ("predelay", "15"), ("distance", "30"), ("bright", "-25"), ("mix", "100")];

fn reverb(settings: &[(&str, &str)], sr: f64, channels: usize) -> Reverb {
    let mut m = Reverb::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

fn with(base: &[(&'static str, &'static str)], more: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut v = base.to_vec();
    v.extend_from_slice(more);
    v
}

fn impulse(sr: f64, seconds: f64, at: f64) -> Vec<f32> {
    let mut x = vec![0.0f32; (seconds * sr) as usize];
    x[(at * sr) as usize] = 1.0;
    x
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|v| (*v as f64).powi(2)).sum()
}

fn db_pow(x: f64) -> f64 {
    10.0 * x.log10()
}

/// T30 (s) of an impulse response in the octave band at `fc` (two band-pass sections, Schroeder
/// backward integral, line fit from -5 to -35 dB).
fn t30(ir: &[f32], fc: f64, sr: f64) -> f64 {
    let c = Coefs::bandpass(fc, 1.41, sr);
    let (mut a, mut b) = (Biquad::default(), Biquad::default());
    let y: Vec<f64> = ir.iter().map(|v| b.process(&c, a.process(&c, *v as f64))).collect();
    let mut sch = vec![0.0; y.len()];
    let mut acc = 0.0;
    for i in (0..y.len()).rev() {
        acc += y[i] * y[i];
        sch[i] = acc;
    }
    let total = sch[0];
    let pts: Vec<(f64, f64)> = sch.iter().enumerate().map(|(i, e)| (i as f64 / sr, db_pow(e / total))).filter(|(_, d)| *d <= -5.0 && *d >= -35.0).collect();
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let slope = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / pts.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    -60.0 / slope
}

fn ir(settings: &[(&str, &str)], sr: f64, seconds: f64) -> Vec<Vec<f32>> {
    let mut m = reverb(settings, sr, 2);
    let x = impulse(sr, seconds, 0.0);
    run(&mut m, &[x.clone(), x], &[512])
}

#[test]
fn decay_per_octave_is_pro_r_modern_at_the_main_setting() {
    // Pro-R 2 Modern, Space 700 ms, Distance 30, Brightness -25: T30 per octave (s)
    let pro_r = [(125.0, 0.74), (250.0, 0.72), (500.0, 0.64), (1000.0, 0.58), (2000.0, 0.52), (4000.0, 0.48), (8000.0, 0.44)];
    let y = ir(&MAIN, SR, 3.0);
    for (fc, want) in pro_r {
        let got = (t30(&y[0], fc, SR) + t30(&y[1], fc, SR)) / 2.0;
        assert!((got / want - 1.0).abs() < 0.12, "T30 at {fc} Hz: {got:.3} s, Pro-R {want:.3} s");
    }
}

#[test]
fn decay_per_octave_is_pro_r_plate_at_the_main_setting() {
    // Pro-R 2 Plate, Space 700 ms, Distance 30, Brightness -25
    let pro_r = [(250.0, 0.84), (500.0, 0.87), (1000.0, 0.84), (2000.0, 0.82), (4000.0, 0.82)];
    let y = ir(&[("style", "plate"), ("decay", "0.84"), ("predelay", "15"), ("distance", "30"), ("bright", "-25"), ("mix", "100")], SR, 3.0);
    for (fc, want) in pro_r {
        let got = (t30(&y[0], fc, SR) + t30(&y[1], fc, SR)) / 2.0;
        assert!((got / want - 1.0).abs() < 0.12, "T30 at {fc} Hz: {got:.3} s, Pro-R {want:.3} s");
    }
}

#[test]
fn decay_is_the_same_at_every_rate() {
    let at = |sr: f64| {
        let y = ir(&with(&MAIN, &[("decay", "1.2")]), sr, 3.0);
        [250.0, 1000.0, 4000.0].map(|fc| t30(&y[0], fc, sr))
    };
    let base = at(48000.0);
    for sr in [44100.0, 96000.0] {
        let got = at(sr);
        for (g, b) in got.iter().zip(base.iter()) {
            assert!((g / b - 1.0).abs() < 0.05, "{sr} Hz: T30 {g:.3} s against {b:.3} s at 48 kHz");
        }
    }
}

#[test]
fn report_decay_is_the_decay_knob_at_1k() {
    for (style, decay) in [("modern", 0.59), ("modern", 1.62), ("plate", 0.84), ("plate", 2.5)] {
        let d = format!("{decay}");
        let mut m = reverb(&[("style", style), ("decay", &d), ("distance", "30")], SR, 2);
        let x = signal::noise(4800, 1, 0.1);
        run(&mut m, &[x.clone(), x], &[512]);
        let r = m.report();
        let got = r["decay_s"]["1k"].as_f64().unwrap();
        assert!((got / decay - 1.0).abs() < 0.04, "{style}: report says {got} s at 1 kHz for decay {decay}");
        let lo = r["decay_s"]["125"].as_f64().unwrap();
        assert!(lo > got, "{style}: lows decay longer ({lo} against {got})");
    }
}

/// Time (ms) of the first sample within 40 dB of the response's peak.
fn onset_ms(x: &[f32], sr: f64) -> f64 {
    let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let i = x.iter().position(|v| v.abs() > peak * 0.01).unwrap();
    i as f64 / sr * 1000.0
}

#[test]
fn onset_follows_predelay_like_pro_r() {
    // Modern: the first reflection 6.65 ms (left) / 8.28 ms (right) after the predelay; Plate: at it
    for pre in [0.0, 15.0, 35.0] {
        let p = format!("{pre}");
        let y = ir(&with(&MAIN, &[("predelay", Box::leak(p.clone().into_boxed_str()))]), SR, 0.3);
        let (l, r) = (onset_ms(&y[0], SR), onset_ms(&y[1], SR));
        assert!((l - (pre + 6.65)).abs() < 0.1, "modern, predelay {pre}: left starts at {l:.2} ms");
        assert!((r - (pre + 8.28)).abs() < 0.1, "modern, predelay {pre}: right starts at {r:.2} ms");
        let y = ir(&[("style", "plate"), ("predelay", Box::leak(p.into_boxed_str())), ("mix", "100")], SR, 0.3);
        let l = onset_ms(&y[0], SR);
        assert!(l >= pre && l < pre + 1.0, "plate, predelay {pre}: starts at {l:.2} ms");
    }
}

#[test]
fn early_reflections_fade_with_distance() {
    // Pro-R 2 Modern: the first 20 ms hold most of the energy when near, little when far
    let first20 = |dist: &'static str| {
        let y = ir(&with(&MAIN, &[("distance", dist)]), SR, 2.0);
        let start = (0.015 * SR) as usize;
        let e20: f64 = y.iter().map(|c| energy(&c[start..start + (0.02 * SR) as usize])).sum();
        let all: f64 = y.iter().map(|c| energy(c)).sum();
        db_pow(e20 / all)
    };
    let (near, mid, far) = (first20("0"), first20("30"), first20("100"));
    assert!(near > mid && mid > far, "first 20 ms: {near:.1} / {mid:.1} / {far:.1} dB at distance 0 / 30 / 100");
    // Pro-R: -0.8, -2.8, -13.8 dB
    assert!((near + 0.8).abs() < 2.0 && (mid + 2.8).abs() < 2.0 && (far + 13.8).abs() < 4.0, "first 20 ms: {near:.1} / {mid:.1} / {far:.1} dB");
}

#[test]
fn mix_is_equal_power() {
    let x = signal::noise(48000, 7, 0.2);
    let x2 = signal::noise(48000, 8, 0.2);
    let wet = {
        let mut m = reverb(&with(&MAIN, &[("mix", "100")]), SR, 2);
        run(&mut m, &[x.clone(), x2.clone()], &[512])
    };
    for mix in [6.0f64, 25.0, 50.0] {
        let s = format!("{mix}");
        let mut m = reverb(&with(&MAIN, &[("mix", Box::leak(s.into_boxed_str()))]), SR, 2);
        let y = run(&mut m, &[x.clone(), x2.clone()], &[512]);
        let (d, w) = ((mix / 100.0 * std::f64::consts::FRAC_PI_2).cos(), (mix / 100.0 * std::f64::consts::FRAC_PI_2).sin());
        for (c, inp) in [&x, &x2].iter().enumerate() {
            let err: f64 = (0..inp.len()).map(|i| (y[c][i] as f64 - d * inp[i] as f64 - w * wet[c][i] as f64).powi(2)).sum();
            assert!(db_pow(err / energy(&y[c])) < -100.0, "mix {mix}: output is not cos x dry + sin x wet");
        }
    }
    // the dB the manual gives
    let wet_db = |m: f64| 20.0 * (m / 100.0 * std::f64::consts::FRAC_PI_2).sin().log10();
    assert!((wet_db(6.0) + 20.5).abs() < 0.05 && (wet_db(25.0) + 8.3).abs() < 0.05);
}

#[test]
fn mono_is_the_left_channel_of_stereo() {
    let x = signal::noise(24000, 3, 0.2);
    let mut mono = reverb(&with(&MAIN, &[("mix", "30")]), SR, 1);
    let ym = run(&mut mono, &[x.clone()], &[512]);
    let mut st = reverb(&with(&MAIN, &[("mix", "30")]), SR, 2);
    let ys = run(&mut st, &[x.clone(), x], &[512]);
    assert_eq!(ym[0], ys[0], "mono output is the left channel of the stereo render");
}

#[test]
fn stereo_width() {
    let x = signal::noise(48000, 4, 0.2);
    // mono source: the tail is decorrelated at width 100, mono at width 0
    let corr = |width: &'static str| {
        let mut m = reverb(&with(&MAIN, &[("width", width)]), SR, 2);
        let y = run(&mut m, &[x.clone(), x.clone()], &[512]);
        let lr: f64 = y[0].iter().zip(&y[1]).map(|(a, b)| *a as f64 * *b as f64).sum();
        lr / (energy(&y[0]) * energy(&y[1])).sqrt()
    };
    assert!(corr("100").abs() < 0.15, "width 100: L/R correlation {:.3}", corr("100"));
    assert!(corr("0") > 0.9999, "width 0: L/R correlation {:.5}", corr("0"));
    // a left-only source stays left at width 100 (the two halves of the tank do not mix)
    let mut m = reverb(&MAIN, SR, 2);
    let y = run(&mut m, &[x.clone(), vec![0.0; x.len()]], &[512]);
    assert!(db_pow(energy(&y[1]) / energy(&y[0])) < -100.0, "right channel of a left-only input");
}

#[test]
fn ducking_matches_pro_r() {
    // Pro-R 2 Ducking 4 dB, steady noise: -0.9 / -1.9 / -3.0 dB of wet at -30 / -20 / -10 dBFS RMS
    for (level, want) in [(-30.0, 0.92), (-20.0, 1.94), (-10.0, 3.02)] {
        let a = 10f64.powf(level / 20.0) * 3f64.sqrt(); // uniform noise: RMS = amplitude / sqrt 3
        let x = signal::noise(96000, 5, a as f32);
        let mut m = reverb(&with(&MAIN, &[("duck", "4")]), SR, 2);
        run(&mut m, &[x.clone(), x], &[512]);
        let got = m.report()["duck_db"]["mean"].as_f64().unwrap();
        assert!((got - want).abs() < 0.35, "{level} dBFS: ducked {got:.2} dB, Pro-R {want:.2}");
    }
    // duck 0 never ducks
    let x = signal::noise(48000, 5, 0.5);
    let mut m = reverb(&MAIN, SR, 2);
    run(&mut m, &[x.clone(), x], &[512]);
    assert_eq!(m.report()["duck_db"]["max"].as_f64().unwrap(), 0.0);
}

#[test]
fn the_tail_drifts_but_renders_repeat() {
    // the same impulse at two times gives two different tails (modulation), yet two renders agree
    let sr = SR;
    let mut x = vec![0.0f32; (5.0 * sr) as usize];
    x[(0.25 * sr) as usize] = 1.0;
    x[(2.5 * sr) as usize] = 1.0;
    let mut m = reverb(&with(&MAIN, &[("decay", "0.4")]), sr, 2);
    let y = run(&mut m, &[x.clone(), x.clone()], &[512]);
    let (a0, b0, n) = ((0.25 * sr) as usize, (2.5 * sr) as usize, (1.5 * sr) as usize);
    let late = (0.3 * sr) as usize;
    let a = &y[0][a0 + late..a0 + n];
    let b = &y[0][b0 + late..b0 + n];
    let d: Vec<f32> = a.iter().zip(b).map(|(p, q)| p - q).collect();
    let null = db_pow(energy(&d) / energy(a));
    assert!(null > -30.0, "the late tail of two impulses nulls to {null:.1} dB: no modulation?");
    let mut m2 = reverb(&with(&MAIN, &[("decay", "0.4")]), sr, 2);
    let y2 = run(&mut m2, &[x.clone(), x], &[64, 1000]);
    assert_eq!(y, y2, "two renders of the same input differ");
}

#[test]
fn changes_while_playing_do_not_click() {
    // a 150 Hz sine, wet only; change settings half-way: the largest second difference (what a
    // click is made of) stays near the steady signal's. A predelay change moves the read point (a
    // short pitch glide, like a tape delay), so it gets a looser bound.
    let sr = SR;
    let x = signal::sine(sr, 150.0, 3.0, 0.5);
    let d2 = |y: &[f32]| y.windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]).abs()).fold(0.0f32, f32::max);
    let changes: [(&[(&str, &str)], f32); 9] = [
        (&[("decay", "2.0")], 2.0),
        (&[("distance", "80")], 2.0),
        (&[("bright", "50")], 2.0),
        (&[("width", "0")], 2.0),
        (&[("highcut", "3000")], 2.0),
        (&[("lowcut", "200")], 2.0),
        // a style change glides the tank's line lengths too (a short pitch glide), and fades in the
        // plate's dense direct path (+4.7 dB) on an exponential glide that starts at full speed:
        // a kink in the slope (5.1 x measured), no step (the output stays continuous)
        (&[("style", "plate")], 6.0),
        (&[("style", "plate"), ("decay", "2.0"), ("distance", "80"), ("bright", "50")], 6.5),
        (&[("predelay", "120")], 15.0),
    ];
    for (change, bound) in changes {
        let mut m = reverb(&with(&MAIN, &[("decay", "1.0")]), sr, 2);
        let half = x.len() / 2;
        let y = run(&mut m, &[x[..half].to_vec(), x[..half].to_vec()], &[512]);
        let before = d2(&y[0][half / 2..]);
        apply(&mut m, change);
        let z = run(&mut m, &[x[half..].to_vec(), x[half..].to_vec()], &[512]);
        let mut joined = y[0][half - 2..].to_vec();
        joined.extend_from_slice(&z[0][..(0.5 * sr) as usize]);
        let after = d2(&joined);
        println!("{change:?}: {:.2} x", after / before);
        assert!(after < before * bound, "{change:?}: largest second difference {after:.5} after, {before:.5} before");
    }
}

#[test]
fn report_says_when_the_tail_was_cut() {
    let x = signal::noise(4800, 2, 0.3);
    let mut cut = x.clone();
    cut.extend(vec![0.0; (0.1 * SR) as usize]);
    let mut full = x;
    full.extend(vec![0.0; (3.0 * SR) as usize]);
    let mut m = reverb(&with(&MAIN, &[("mix", "20")]), SR, 2);
    run(&mut m, &[cut.clone(), cut], &[512]);
    assert_eq!(m.report()["tail_cut"], true);
    let mut m = reverb(&with(&MAIN, &[("mix", "20")]), SR, 2);
    run(&mut m, &[full.clone(), full], &[512]);
    let r = m.report();
    assert_eq!(r["tail_cut"], false, "{r}");
    // mix 20: wet against dry = 20 log tan(18 deg) plus the reverb's own level (about -9 dB at this setting)
    let wvd = r["wet_vs_dry_db"].as_f64().unwrap();
    assert!(wvd < -12.0 && wvd > -25.0, "wet_vs_dry_db {wvd}");
}

/// Third-octave levels (dB) of a response, both channels (pult_dsp's Ltas, exact FFT bands).
fn thirds(y: &[Vec<f32>], sr: f64) -> Vec<f64> {
    let mut l = pult_dsp::spectrum::Ltas::new(sr, 2);
    let mut a = y[0].clone();
    let mut b = y[1].clone();
    l.push_block(&[&mut a[..], &mut b[..]]);
    l.bands_db().iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

fn third(name: &str) -> usize {
    pult_dsp::spectrum::band_names().iter().position(|n| *n == name).unwrap()
}

#[test]
fn the_top_octave_is_the_same_at_every_rate() {
    // no highcut (the standard rate test runs with highcut 9000): the wet's 8, 10, 12.5 and 16 kHz
    // third-octaves against its 1 kHz, at 44.1 / 48 / 96 kHz; pink noise in, so every frame has tail
    for style in ["modern", "plate"] {
        let at = |sr: f64| {
            let mut m = reverb(&[("style", style), ("decay", "0.59"), ("distance", "30"), ("bright", "-25"), ("mix", "100")], sr, 2);
            let x = signal::noise((4.0 * sr) as usize, 9, 0.3);
            let y = run(&mut m, &[x.clone(), x.clone()], &[512]);
            let t = thirds(&y, sr);
            let tx = thirds(&[x.clone(), x], sr);
            let rel = |n: &str| (t[third(n)] - tx[third(n)]) - (t[third("1k")] - tx[third("1k")]);
            ["8k", "10k", "12.5k", "16k"].map(rel)
        };
        let base = at(48000.0);
        for sr in [44100.0, 96000.0] {
            let got = at(sr);
            println!("{style} {sr}: {got:.2?} against {base:.2?} at 48 kHz");
            for (k, (g, b)) in got.iter().zip(base.iter()).enumerate() {
                assert!((g - b).abs() < 0.75, "{style}, {sr} Hz: third-octave {k} {g:.2} dB against {b:.2} at 48 kHz");
            }
        }
    }
}

/// Frequency (Hz) of a tone near 1 kHz in `x[a..b]` at 48 kHz: the phase of each period's 1 kHz
/// component, a weighted line through it.
fn tone_freq(x: &[f32], a: usize, b: usize) -> f64 {
    let p = 48;
    let mut pts = vec![];
    let mut prev = 0.0;
    let mut unwrap = 0.0;
    for k in 0..(b - a) / p {
        let (mut re, mut im) = (0.0, 0.0);
        for j in 0..p {
            let i = a + k * p + j;
            let w = 2.0 * PI * 1000.0 * i as f64 / SR;
            re += x[i] as f64 * w.cos();
            im -= x[i] as f64 * w.sin();
        }
        let ph = im.atan2(re);
        if k > 0 {
            let mut d = ph - prev;
            while d > PI {
                d -= 2.0 * PI;
            }
            while d < -PI {
                d += 2.0 * PI;
            }
            unwrap += d;
        }
        prev = ph;
        pts.push((k as f64 * p as f64 / SR, unwrap, (re * re + im * im).sqrt()));
    }
    let wsum: f64 = pts.iter().map(|q| q.2).sum();
    let (mt, mp) = (pts.iter().map(|q| q.2 * q.0).sum::<f64>() / wsum, pts.iter().map(|q| q.2 * q.1).sum::<f64>() / wsum);
    let slope = pts.iter().map(|q| q.2 * (q.0 - mt) * (q.1 - mp)).sum::<f64>() / pts.iter().map(|q| q.2 * (q.0 - mt).powi(2)).sum::<f64>();
    1000.0 + slope / (2.0 * PI)
}

#[test]
fn a_decay_change_bends_a_ringing_tail_slowly() {
    // a 1 kHz tone into decay 2.0; the moment it stops the decay goes to 0.3 (the lines want to get
    // 2.4 x shorter, 1480 cents). The tail's pitch over the next 300 ms against the same tail with
    // no change, without the drift (mod_ms 0). Before: a 30 ms glide, the tail went up by hundreds
    // of cents.
    let pitch = |change: bool| {
        let mut t = Tuning::default();
        t.styles[0].mod_ms = 0.0;
        let mut m = Reverb::with_tuning(t);
        set_defaults(&mut m);
        apply(&mut m, &[("decay", "2"), ("predelay", "0"), ("mix", "100")]);
        m.prepare(SR, 2);
        let x = signal::sine(SR, 1000.0, 1.0, 0.3);
        let mut tone = run(&mut m, &[x.clone(), x], &[512]);
        if change {
            apply(&mut m, &[("decay", "0.3")]);
        }
        let z = vec![0.0f32; (0.4 * SR) as usize];
        let tail = run(&mut m, &[z.clone(), z], &[512]);
        tone[0].extend_from_slice(&tail[0]);
        let y = &tone[0];
        let s = SR as usize;
        [(s + s / 50, s + s / 10), (s + s / 10, s + s / 5), (s + s / 5, s + 3 * s / 10)].map(|(a, b)| 1200.0 * (tone_freq(y, a, b) / 1000.0).log2())
    };
    let (same, changed) = (pitch(false), pitch(true));
    println!("cents at 20-100 / 100-200 / 200-300 ms: no change {same:.2?}, decay 2.0 -> 0.3 {changed:.2?}");
    for (a, b) in same.iter().zip(changed.iter()) {
        // the size moves at 60 cents/s: a tail component 300 ms old is at most ~18 cents higher
        assert!(b - a < 25.0 && b - a > -5.0, "the tail bends by {:.1} cents", b - a);
    }
}

/// Wet level of an impulse response against the impulse, per channel (as tools/measure.py).
fn ir_level_db(y: &[Vec<f32>]) -> f64 {
    db_pow((energy(&y[0]) + energy(&y[1])) / 2.0)
}

/// 8 kHz against 1 kHz (third-octaves) of an impulse response, dB.
fn top_db(y: &[Vec<f32>]) -> f64 {
    let t = thirds(y, SR);
    t[third("8k")] - t[third("1k")]
}

#[test]
fn wet_level_and_top_follow_distance_and_brightness_like_pro_r() {
    // Pro-R 2 impulse responses (NOTES.md): wet level per channel, and 8 kHz - 1 kHz against the
    // main setting (distance 30, brightness -25), decay 0.59 / Space 700 ms
    let cases: [(&str, &[(&str, &str)], f64, f64); 11] = [
        ("modern", &[], -9.3, 0.0),
        ("modern", &[("bright", "-100")], -13.9, -8.3),
        ("modern", &[("bright", "-50")], -10.9, -2.8),
        ("modern", &[("bright", "0")], -7.9, 4.0),
        ("modern", &[("bright", "50")], -6.0, 7.9),
        ("modern", &[("distance", "0")], -3.4, 6.3),
        ("modern", &[("distance", "55")], -11.9, -4.0),
        ("modern", &[("distance", "100")], -15.1, -6.2),
        ("plate", &[("decay", "0.84")], -9.3, 0.0),
        ("plate", &[("decay", "0.84"), ("bright", "-100")], -17.0, -24.9),
        ("plate", &[("decay", "0.84"), ("bright", "50")], -5.1, 12.1),
    ];
    let mut main_top = [0.0; 2];
    for (style, more, level, top) in cases {
        let mut s = vec![("style", style), ("decay", "0.59"), ("predelay", "15"), ("distance", "30"), ("bright", "-25"), ("mix", "100")];
        s.extend_from_slice(more);
        let y = ir(&s, SR, 3.0);
        let k = usize::from(style == "plate");
        let (l, t) = (ir_level_db(&y), top_db(&y));
        if more.len() <= usize::from(style == "plate") {
            main_top[k] = t;
        }
        let t = t - main_top[k];
        println!("{style} {more:?}: level {l:.2} dB (Pro-R {level}), top {t:+.2} dB (Pro-R {top:+})");
        assert!((l - level).abs() < 0.75, "{style} {more:?}: wet level {l:.2} dB, Pro-R {level}");
        assert!((t - top).abs() < 1.0, "{style} {more:?}: 8 kHz - 1 kHz {t:+.2} dB against the main setting, Pro-R {top:+}");
    }
}

/// Abel-Huang normalized echo density of the left channel, 10 ms around `ms` after the onset.
fn echo_density(y: &[f32], onset: usize, ms: f64) -> f64 {
    let c = onset + (ms / 1000.0 * SR) as usize;
    let w = (0.010 * SR) as usize;
    let seg = &y[c - w / 2..c + w / 2];
    let sd = (seg.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / seg.len() as f64).sqrt();
    seg.iter().filter(|v| (**v as f64).abs() > sd).count() as f64 / seg.len() as f64 / 0.3173
}

#[test]
fn echo_density_builds_up_like_pro_r() {
    // Pro-R 2 (NOTES.md, main setting): modern .09 at 5 ms (single reflections), .47 at 50 ms,
    // .79 at 100 ms; plate .55 already at 5 ms
    for (style, want) in [("modern", [(5.0, 0.0, 0.3), (50.0, 0.35, 0.75), (100.0, 0.65, 1.1)]), ("plate", [(5.0, 0.4, 0.9), (50.0, 0.6, 1.3), (100.0, 0.7, 1.3)])] {
        let y = ir(&[("style", style), ("decay", "0.59"), ("predelay", "15"), ("mix", "100")], SR, 1.0);
        let peak = y[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let onset = y[0].iter().position(|v| v.abs() > peak * 0.01).unwrap();
        for (ms, lo, hi) in want {
            let d = echo_density(&y[0], onset, ms);
            println!("{style} {ms} ms: echo density {d:.2}");
            assert!(d >= lo && d <= hi, "{style}: echo density {d:.2} at {ms} ms, want {lo}..{hi}");
        }
    }
}

#[test]
fn the_mono_sum_has_no_holes() {
    // L+R of the wet (what a mono speaker plays): per third-octave, no comb holes. Uncorrelated
    // tails sum to +3 dB over the channels' mean, fully correlated ones to +6: the sum stays
    // within -3..+3 dB of the uncorrelated case (the plate's lows are partly correlated)
    for style in ["modern", "plate"] {
        let mut m = reverb(&[("style", style), ("decay", "0.59"), ("mix", "100")], SR, 2);
        let x = signal::noise((4.0 * SR) as usize, 3, 0.3);
        let y = run(&mut m, &[x.clone(), x], &[512]);
        let sum: Vec<f32> = y[0].iter().zip(y[1].iter()).map(|(a, b)| a + b).collect();
        let st = thirds(&y, SR);
        let mono = thirds(&[sum.clone(), sum], SR);
        let corr = y[0].iter().zip(y[1].iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() / (energy(&y[0]) * energy(&y[1])).sqrt();
        let mut worst: f64 = 0.0;
        for name in ["125", "250", "500", "1k", "2k", "4k", "8k"] {
            // stereo: the sum over both channels; mono: (L+R) twice, so +3 dB when uncorrelated
            let d = mono[third(name)] - st[third(name)] - 3.01;
            worst = worst.max(d.abs());
            assert!(d > -3.0 && d < 3.0, "{style}: the L+R sum at {name} Hz is {d:+.2} dB off an uncorrelated sum");
        }
        println!("{style}: L/R correlation {corr:+.3}, mono sum within {worst:.2} dB of uncorrelated");
        assert!(corr.abs() < if style == "plate" { 0.35 } else { 0.15 }, "{style}: L/R correlation {corr:.3}");
    }
}

#[test]
fn plate_distance_lengthens_the_decay_like_pro_r() {
    // Pro-R 2 Plate: distance 0 -> x0.93 of the decay at 30 %, 100 -> x1.03 (T30 at 1 kHz)
    let at = |d: &str| {
        let y = ir(&[("style", "plate"), ("decay", "1.2"), ("distance", d), ("mix", "100")], SR, 4.0);
        t30(&y[0], 1000.0, SR)
    };
    let base = at("30");
    for (d, want) in [("0", 0.929), ("100", 1.034)] {
        let r = at(d) / base;
        println!("plate distance {d}: decay x{r:.3} (Pro-R x{want})");
        assert!((r - want).abs() < 0.035, "plate distance {d}: decay x{r:.3}, Pro-R x{want}");
    }
}

#[test]
fn ducking_follows_its_documented_ballistics() {
    // the manual: level = mean square of the channels through a 5 ms one-pole; reduction = duck x
    // (level dB + 38) / 38 (none under -38 dBFS); it glides there with 12 ms (down) / 110 ms (up).
    // The wet with ducking against the same wet without is exactly the gain: compare with that
    // model sample by sample, on silence -> noise at -10 dBFS RMS -> silence.
    let n = |s: f64| (s * SR) as usize;
    let mut x = vec![0.0f32; n(0.2)];
    x.extend(signal::noise(n(0.4), 8, (10f64.powf(-0.5) * 3f64.sqrt()) as f32));
    x.extend(vec![0.0f32; n(0.6)]);
    let render = |duck: &str| {
        let mut m = reverb(&[("decay", "2"), ("predelay", "0"), ("duck", duck), ("mix", "100")], SR, 2);
        run(&mut m, &[x.clone(), x.clone()], &[512])
    };
    let (a, b) = (render("12"), render("0"));
    let tau = |s: f64| 1.0 - (-1.0 / (s * SR)).exp();
    let (det, att, rel) = (tau(0.005), tau(0.012), tau(0.110));
    let (mut env, mut red) = (0.0f64, 0.0f64);
    let mut worst: f64 = 0.0;
    let mut peak: f64 = 0.0;
    for i in 0..x.len() {
        let v = x[i] as f64;
        env += (v * v - env) * det;
        let target = if env > 0.0 { 12.0 * ((10.0 * env.log10() + 38.0) / 38.0).max(0.0) } else { 0.0 };
        red += (target - red) * if target > red { att } else { rel };
        peak = peak.max(red);
        if (b[0][i] as f64).abs() > 1e-4 {
            let got = -20.0 * ((a[0][i] / b[0][i]) as f64).log10();
            worst = worst.max((got - red).abs());
        }
    }
    println!("ducking: largest reduction {peak:.2} dB, model error {worst:.3} dB");
    assert!(peak > 8.0, "the model never ducked ({peak:.2} dB): test signal wrong");
    assert!(worst < 0.05, "ducking is off its documented ballistics by {worst:.3} dB");
}

#[test]
fn the_drift_has_the_documented_depth() {
    // a steady 1 kHz tone through the tank: without modulation the wet is exactly 1 kHz; the
    // drift moves it by a few cents (sd of 20 ms windows), the plate more than modern. A depth
    // 10 x off fails.
    for (style, lo, hi) in [("modern", 0.5, 6.0), ("plate", 1.5, 15.0)] {
        let sd = |depth_off: bool| {
            let mut t = Tuning::default();
            if depth_off {
                t.styles[0].mod_ms = 0.0;
                t.styles[1].mod_ms = 0.0;
            }
            let mut m = Reverb::with_tuning(t);
            set_defaults(&mut m);
            apply(&mut m, &[("style", style), ("decay", "1.2"), ("predelay", "0"), ("mix", "100")]);
            m.prepare(SR, 2);
            let x = signal::sine(SR, 1000.0, 3.0, 0.3);
            let y = run(&mut m, &[x.clone(), x], &[512]);
            let w = (0.02 * SR) as usize;
            let c: Vec<f64> = (0..50).map(|k| 1200.0 * (tone_freq(&y[0], (SR as usize) + k * w, (SR as usize) + (k + 1) * w) / 1000.0).log2()).collect();
            let mean = c.iter().sum::<f64>() / c.len() as f64;
            (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c.len() as f64).sqrt()
        };
        let (off, on) = (sd(true), sd(false));
        println!("{style}: pitch sd {on:.2} cents (without drift {off:.3})");
        assert!(off < 0.05, "{style}: a steady tone through an unmodulated tank wobbles by {off:.3} cents");
        assert!(on > lo && on < hi, "{style}: drift sd {on:.2} cents, want {lo}..{hi}");
    }
}

#[test]
fn report_decay_matches_the_measured_decay() {
    // the report's decay_s at 1 kHz against the T30 of the rendered impulse response
    for (style, decay) in [("modern", "0.59"), ("modern", "2.5"), ("plate", "0.84"), ("plate", "3")] {
        let mut m = reverb(&[("style", style), ("decay", decay), ("mix", "100")], SR, 2);
        let x = impulse(SR, 6.0, 0.0);
        let y = run(&mut m, &[x.clone(), x], &[512]);
        let said = m.report()["decay_s"]["1k"].as_f64().unwrap();
        let got = t30(&y[0], 1000.0, SR);
        println!("{style} decay {decay}: report {said:.3} s, measured T30 {got:.3} s");
        assert!((said / got - 1.0).abs() < 0.06, "{style} decay {decay}: report says {said:.3} s, the response decays in {got:.3} s");
    }
}
