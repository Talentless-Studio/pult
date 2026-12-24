//! The module's own tests. The reference numbers are the Waves Aphex Vintage Exciter's, measured
//! with tools/exprobe.py (48 kHz; NOTES.md): a constant that moves breaks one of these.
use pult_core::Module;
use pult_excite::{curve, mix_db_from_ax, Excite, ONSET_DBFS, SIDE_DB_AT_10K};
use std::f64::consts::PI;

fn make(sr: f64, settings: &[(&str, f64)]) -> Excite {
    let mut m = Excite::new();
    m.prepare(sr, 1);
    let specs = m.params();
    for (k, v) in settings {
        let i = specs.iter().position(|p| p.id == *k).unwrap_or_else(|| panic!("no parameter {k}"));
        m.set(i, specs[i].quantize(*v));
    }
    m.reset();
    m
}

/// Process `x` (mono), return the output with the latency removed (same length as `x`).
fn run(m: &mut Excite, x: &[f64]) -> Vec<f64> {
    let lat = m.latency();
    let mut buf: Vec<f32> = x.iter().map(|&v| v as f32).chain(std::iter::repeat(0.0).take(lat)).collect();
    for chunk in buf.chunks_mut(512) {
        m.process(&mut [chunk]);
    }
    buf[lat..].iter().map(|&v| v as f64).collect()
}

fn sine(sr: f64, f: f64, db: f64, seconds: f64) -> Vec<f64> {
    let a = 10f64.powf(db / 20.0);
    (0..(sr * seconds) as usize).map(|n| a * (2.0 * PI * f * n as f64 / sr).sin()).collect()
}

/// Complex amplitude of the component at `f` in `x` (Blackman-Harris window).
fn line(x: &[f64], sr: f64, f: f64) -> (f64, f64) {
    let n = x.len();
    let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let t = 2.0 * PI * i as f64 / (n - 1) as f64;
        let w = 0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
        let ph = 2.0 * PI * f * i as f64 / sr;
        re += v * w * ph.cos();
        im -= v * w * ph.sin();
        ws += w;
    }
    (2.0 * re / ws, 2.0 * im / ws)
}

fn db(a: (f64, f64)) -> f64 {
    10.0 * (a.0 * a.0 + a.1 * a.1).max(1e-40).log10()
}

fn deg(a: (f64, f64)) -> f64 {
    a.1.atan2(a.0).to_degrees()
}

fn wrap(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

struct Tone {
    gain_db: f64,
    deg: f64,
    h2: f64,
    h3: f64,
    h2_deg: f64,
}

/// A sine through the module: gain and phase of the fundamental against the input, H2 and H3 in
/// dBc, the phase of H2 against twice the fundamental's (as tools/exprobe.py reads them).
fn tone(settings: &[(&str, f64)], sr: f64, f: f64, level: f64) -> Tone {
    let mut m = make(sr, settings);
    let x = sine(sr, f, level, 0.4);
    let y = run(&mut m, &x);
    let (a, b) = ((0.1 * sr) as usize, (0.39 * sr) as usize);
    let (xi, yo) = (&x[a..b], &y[a..b]);
    let (i1, o1) = (line(xi, sr, f), line(yo, sr, f));
    let (o2, o3) = (line(yo, sr, 2.0 * f), line(yo, sr, 3.0 * f));
    Tone {
        gain_db: db(o1) - db(i1),
        deg: wrap(deg(o1) - deg(i1)),
        h2: db(o2) - db(o1),
        h3: db(o3) - db(o1),
        h2_deg: wrap(deg(o2) - 2.0 * deg(o1)),
    }
}

#[test]
fn side_chain_is_the_aphex_one() {
    // Mode AX at -50..-30 dBFS (Welch, three noise sections): dB, degrees
    let aphex = [(1000.0, -0.638, -156.7), (2000.0, 5.601, 109.4), (3000.0, 7.006, 73.3), (5000.0, 8.109, 41.4), (8000.0, 8.989, 18.3), (12000.0, 9.851, -6.2), (16000.0, 9.786, -35.9)];
    for (f, d, p) in aphex {
        let (md, mp) = Excite::side_response(48000.0, f);
        assert!((md - d).abs() < 0.2, "{f} Hz: {md:.2} dB, the Aphex {d:.2}");
        assert!(wrap(mp - p).abs() < 2.0, "{f} Hz: {mp:.1} deg, the Aphex {p:.1}");
    }
    let (d10, _) = Excite::side_response(48000.0, 10000.0);
    assert!((d10 - SIDE_DB_AT_10K).abs() < 0.005, "the level at 10 kHz moved: {d10:.3} dB");
}

#[test]
fn side_chain_is_the_same_at_every_rate() {
    for sr in [44100.0, 88200.0, 96000.0, 176400.0, 192000.0] {
        for f in [300.0, 500.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 4000.0, 8000.0, 12500.0, 16000.0] {
            let (a, pa) = Excite::side_response(48000.0, f);
            let (b, pb) = Excite::side_response(sr, f);
            assert!((a - b).abs() < 0.05, "{sr} Hz, {f} Hz: {b:.2} dB against {a:.2} at 48 kHz");
            assert!(wrap(pa - pb).abs() < 2.5, "{sr} Hz, {f} Hz: {pb:.1} deg against {pa:.1} at 48 kHz");
        }
    }
    // and through the whole module (the real path, tones): across the hole a heavy mix digs and
    // up to 20 kHz. 1047 / 1160 / 1285 / 1423 Hz are the partials of testkit's programme around
    // the 1.25k band, where the shared `rates_agree` read mix +8 0.98 dB apart at 44.1 kHz (-40
    // dBFS pass): through the module they agree within 0.06 dB, except 1160 Hz at the very bottom
    // of the notch (-38.8 dB: 0.3 / 0.6 dB there, under -55 dB as a vector), and the
    // session's analyser already reads the same INPUT band 0.16 dB apart at 44.1 kHz (-70.35
    // against -70.51 dB); in the output the band is 13 dB down and its neighbours' leakage weighs
    // that much more. A measurement effect, not the module.
    let s = [("mix", 8.09)];
    for f in [1000.0, 1047.0, 1100.0, 1150.0, 1160.0, 1250.0, 1285.0, 1400.0, 1423.0, 3000.0, 10000.0, 16000.0, 18000.0, 20000.0] {
        let base = tone(&s, 48000.0, f, -40.0);
        for sr in [44100.0, 96000.0] {
            let t = tone(&s, sr, f, -40.0);
            eprintln!("rates: {f} Hz at {sr}: {:+.3} dB {:+.2} deg, 48 kHz {:+.3} dB {:+.2} deg", t.gain_db, t.deg, base.gain_db, base.deg);
            // the difference as a vector against the input or the output, the larger: a level difference means little at
            // the bottom of the notch (-31.5 dB at 1150 Hz, where 0.1 dB is -60 dB of the input)
            let c = |g: f64, d: f64| (10f64.powf(g / 20.0) * d.to_radians().cos(), 10f64.powf(g / 20.0) * d.to_radians().sin());
            let (a, b) = (c(t.gain_db, t.deg), c(base.gain_db, base.deg));
            let diff = 20.0 * ((a.0 - b.0).hypot(a.1 - b.1) / b.0.hypot(b.1).max(1.0)).log10();
            // (-30: the high-pass is designed for the running rate by the bilinear transform, the
            // FIR was fitted with the 48 kHz one; their phases part above 10 kHz: 7.7 / 8.7 deg at
            // 10 kHz, 3.4 / 5.1 deg at 16 kHz for 48 / 96 kHz, a vector of -33 dB)
            // At 20 kHz: at 44.1 kHz the band is 0.36 dB lower than at 48 kHz (the FIR's
            // resampling kernel 0.16, the oversampler's half-band near that Nyquist the rest), at
            // 96 kHz 1.9 deg ahead (the high-pass): -25.
            let lim = if f > 19000.0 { -25.0 } else { -30.0 };
            assert!(diff < lim, "{sr} Hz: {f} Hz differs from 48 kHz by {diff:.1} dB of the input or output, the larger ({:.2} dB, {:.1} deg against {:.2}, {:.1})", t.gain_db, t.deg, base.gain_db, base.deg);
        }
    }
}

#[test]
fn ax_mix_maps_to_the_measured_band() {
    assert!((mix_db_from_ax(4.49) - (-13.27)).abs() < 0.01);
    assert!((mix_db_from_ax(5.0) - (-8.95)).abs() < 0.01);
    assert!((mix_db_from_ax(8.0) - 8.09).abs() < 0.01);
    assert_eq!(mix_db_from_ax(0.0), -60.0);
    // the Aphex in Mode Mix1, noise at -40 dBFS (ref renders against the probe): gain dB and
    // degrees at a frequency. Its dry path has +0.1..0.2 dB at 5-12 kHz that this module leaves
    // out (neutral stays exact), and in the hole at 1 kHz with AX 10 band and dry nearly cancel:
    // a 0.05 dB difference in the band becomes 0.3-0.4 dB there; 0.15 dB elsewhere.
    let cases = [
        (5.0, 1000.0, -1.00, -2.4),
        (5.0, 3000.0, 0.97, 14.1),
        (5.0, 6000.0, 2.24, 7.9),
        (8.0, 1000.0, -8.27, -51.9),
        (8.0, 3000.0, 7.68, 49.7),
        (8.0, 6000.0, 9.98, 22.5),
        (10.0, 1000.0, -3.64, -123.8),
        (10.0, 3000.0, 11.68, 58.8),
        (10.0, 6000.0, 13.77, 26.0),
    ];
    for (ax, f, g, p) in cases {
        let t = tone(&[("mix", mix_db_from_ax(ax))], 48000.0, f, -40.0);
        let tol = if f < 1500.0 && ax > 5.0 { 0.45 } else { 0.15 };
        assert!((t.gain_db - g).abs() < tol, "AX {ax}, {f} Hz: {:.2} dB, the Aphex {g:.2}", t.gain_db);
        let ptol = if f < 1500.0 && ax > 5.0 { 4.0 } else { 2.0 };
        assert!(wrap(t.deg - p).abs() < ptol, "AX {ax}, {f} Hz: {:.1} deg, the Aphex {p:.1}", t.deg);
    }
}

#[test]
fn harmonics_follow_the_aphex() {
    // Mode Mix1, AX Mix 5 (staircases, exprobe): frequency, input dBFS, H2 dBc, H3 dBc
    let mix = mix_db_from_ax(5.0);
    let aphex = [
        (1000.0, -45.0, -80.1, -94.7),
        (1000.0, -33.0, -65.6, -83.0),
        (1000.0, -24.0, -55.1, -74.8),
        (1000.0, -18.0, -48.6, -70.4),
        (1000.0, -12.0, -43.0, -71.7),
        (3000.0, -45.0, -65.4, -81.8),
        (3000.0, -30.0, -47.9, -68.0),
        (3000.0, -21.0, -38.7, -64.2),
        (3000.0, -15.0, -34.9, -56.3),
        (6000.0, -45.0, -63.6, -79.9),
        (6000.0, -33.0, -49.6, -68.8),
        (6000.0, -24.0, -40.0, -62.9),
        (6000.0, -18.0, -35.4, -65.2),
        (6000.0, -12.0, -36.2, -40.2),
    ];
    for (f, lvl, h2, h3) in aphex {
        let t = tone(&[("mix", mix)], 48000.0, f, lvl);
        // 6 kHz at -18 / -12 dBFS sits where H3 / H2 turn through a minimum: 2.5 dB there
        let (t2, t3) = if f > 5000.0 && lvl > -20.0 { (2.5, 2.5) } else { (1.5, 1.5) };
        assert!((t.h2 - h2).abs() < t2, "{f} Hz, {lvl} dBFS: H2 {:.1} dBc, the Aphex {h2:.1}", t.h2);
        assert!((t.h3 - h3).abs() < t3, "{f} Hz, {lvl} dBFS: H3 {:.1} dBc, the Aphex {h3:.1}", t.h3);
    }
    // above -12 dBFS at 3 kHz the band reaches the curve at -2 dBFS, where the fit (good to -3)
    // leaves the Aphex: its H2 dips into a null near +4 dBFS, the fit's earlier (NOTES.md); H3,
    // the larger one there, still agrees
    let t = tone(&[("mix", mix)], 48000.0, 3000.0, -9.0);
    assert!((t.h3 - (-36.7)).abs() < 1.5 && (t.h2 - (-38.6)).abs() < 6.0, "3 kHz, -9 dBFS: H2 {:.1}, H3 {:.1}", t.h2, t.h3);
    // the sign of the even term: the Aphex reads -62 degrees at 3 kHz (in Mode AX: 180)
    for lvl in [-45.0, -30.0, -15.0] {
        let t = tone(&[("mix", mix)], 48000.0, 3000.0, lvl);
        assert!(wrap(t.h2_deg - (-62.0)).abs() < 10.0, "{lvl} dBFS: H2 at {:.0} deg against 2 x H1, the Aphex -62", t.h2_deg);
    }
    // the level dependence of the fundamental (the curve compressing): 6 kHz, AX Mix 5
    for (lvl, g) in [(-45.0, 2.235), (-21.0, 2.27), (-9.0, 1.87), (-3.0, 1.271)] {
        let t = tone(&[("mix", mix)], 48000.0, 6000.0, lvl);
        assert!((t.gain_db - g).abs() < 0.25, "6 kHz at {lvl} dBFS: {:.2} dB, the Aphex {g:.2}", t.gain_db);
    }
}

/// A sine of peak `udb` dBFS straight through the curve: (fundamental change dB, H2 dBc, H3 dBc).
fn through_curve(udb: f64) -> (f64, f64, f64) {
    let a = 10f64.powf(udb / 20.0);
    let n = 1024;
    let y: Vec<f64> = (0..n).map(|i| curve(a * (2.0 * PI * i as f64 / n as f64).sin())).collect();
    let amp = |k: usize| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in y.iter().enumerate() {
            re += v * (2.0 * PI * (k * i) as f64 / n as f64).cos();
            im -= v * (2.0 * PI * (k * i) as f64 / n as f64).sin();
        }
        2.0 * (re * re + im * im).sqrt() / n as f64
    };
    let h1 = amp(1);
    (20.0 * (h1 / a).log10(), 20.0 * (amp(2) / h1).log10(), 20.0 * (amp(3) / h1).log10())
}

#[test]
fn curve_constants_are_the_fit() {
    // The Aphex's Mode AX staircases at 3 kHz on the curve's own axis (u = input + |S|, a sine's
    // peak, dBFS): u, change of the fundamental dB, H2 dBc, H3 dBc (tools/exfit.py curve). Each
    // of the six constants moved by 30 % breaks one of these: A, P, B the H2 rows, K the H3 rows
    // at low level, L and N the fundamental at the top.
    let rows = [
        (-35.0, -0.04, -49.8, -66.9),
        (-29.0, -0.02, -42.8, -61.2),
        (-23.0, 0.02, -35.9, -56.1),
        (-17.0, 0.07, -29.6, -52.3),
        (-11.0, 0.11, -24.5, -62.3),
        (-8.0, 0.03, -23.0, -44.4),
        (-5.0, -0.31, -22.9, -31.9),
        (-2.0, -1.13, -25.6, -23.8),
        (1.0, -2.54, -32.7, -18.6),
    ];
    for (u, dg, h2, h3) in rows {
        let (mdg, mh2, mh3) = through_curve(u);
        assert!((mdg - dg).abs() < 0.1, "u {u}: fundamental {mdg:+.2} dB, the Aphex {dg:+.2}");
        if u <= -5.0 {
            assert!((mh2 - h2).abs() < 1.0, "u {u}: H2 {mh2:.1} dBc, the Aphex {h2:.1}");
        }
        // (-11: H3 passes through a minimum there, both near -62)
        let t3 = if u <= -17.0 { 0.8 } else { 1.5 };
        assert!((mh3 - h3).abs() < t3, "u {u}: H3 {mh3:.1} dBc, the Aphex {h3:.1}");
    }
}

#[test]
fn onset_is_where_the_harmonics_reach_minus_40() {
    let a = 10f64.powf(ONSET_DBFS / 20.0);
    let n = 4096;
    let y: Vec<f64> = (0..n).map(|i| curve(a * (2.0 * PI * i as f64 / n as f64).sin())).collect();
    let amp = |k: usize| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in y.iter().enumerate() {
            re += v * (2.0 * PI * (k * i) as f64 / n as f64).cos();
            im -= v * (2.0 * PI * (k * i) as f64 / n as f64).sin();
        }
        (re * re + im * im).sqrt()
    };
    let h: f64 = (2..40).map(|k| amp(k).powi(2)).sum::<f64>().sqrt();
    let thd = 20.0 * (h / amp(1)).log10();
    assert!((thd + 40.0).abs() < 0.1, "harmonics at the onset: {thd:.2} dBc");
    // f'(0) = 1 and the curve is monotonic over the range it is driven in
    assert!((curve(1e-6) / 1e-6 - 1.0).abs() < 1e-3);
    let mut prev = curve(-8.0);
    for i in 1..=1600 {
        let v = curve(-8.0 + i as f64 * 0.01);
        assert!(v >= prev, "the curve falls at {:.2}", -8.0 + i as f64 * 0.01);
        prev = v;
    }
}

#[test]
fn drive_changes_the_harmonics_not_the_band() {
    let mix = mix_db_from_ax(5.0);
    let a = tone(&[("mix", mix)], 48000.0, 3000.0, -40.0);
    let b = tone(&[("mix", mix), ("drive", 12.0)], 48000.0, 3000.0, -40.0);
    assert!((a.gain_db - b.gain_db).abs() < 0.03, "the band moved with drive: {:.3} vs {:.3} dB", a.gain_db, b.gain_db);
    // H2 grows ~1.2 dB per dB at low level: 12 dB of drive, 12..16 dB more H2
    assert!((12.0..16.5).contains(&(b.h2 - a.h2)), "H2 rose {:.1} dB for 12 dB of drive", b.h2 - a.h2);
}

#[test]
fn aliasing_floor() {
    // a 6.1 kHz tone (not a divisor of the rate, so what folds back lands between its harmonics)
    // driven hard: every line that is not a harmonic below Nyquist, in dB under the fundamental.
    // The Aphex (Mode Mix1, AX 5, 6 kHz, its "rest") reads -45 dBc at -12 dBFS, -58 at 0 dBFS:
    // it does not oversample.
    let sr = 48000.0;
    let f0 = 6100.0;
    for (mix, drive, lvl, limit) in [(-8.95, 0.0, -12.0, -130.0), (-8.95, 0.0, 0.0, -130.0), (13.2, 12.0, 0.0, -110.0)] {
        let mut m = make(sr, &[("mix", mix), ("drive", drive)]);
        let x = sine(sr, f0, lvl, 0.6);
        let y = run(&mut m, &x);
        let seg = &y[(0.1 * sr) as usize..(0.1 * sr) as usize + 16384];
        let fund = db(line(seg, sr, f0));
        // the images of harmonics k = 4..40 folded into 0..sr/2
        let mut worst = (-300.0f64, 0.0);
        for k in 4..40 {
            let mut f = (k as f64 * f0) % sr;
            if f > sr / 2.0 {
                f = sr - f;
            }
            // (above 20 kHz: the oversampler's half-band leaves its transition band there, e.g. H4
            // at 24.4 kHz shows at 23.6 kHz, -53 dBc at -12 dBFS; nothing to hear)
            if (f / f0 - (f / f0).round()).abs() * f0 < 50.0 || f < 30.0 || f > 20000.0 {
                continue;
            }
            let l = db(line(seg, sr, f)) - fund;
            if l > worst.0 {
                worst = (l, f);
            }
        }
        eprintln!("aliasing: mix {mix} drive {drive}, {lvl} dBFS: worst image {:.1} dBc at {:.0} Hz", worst.0, worst.1);
        assert!(worst.0 < limit, "mix {mix} drive {drive}, {lvl} dBFS: an image at {:.0} Hz, {:.1} dBc", worst.1, worst.0);
    }
}

#[test]
fn no_dc() {
    let sr = 48000.0;
    let mut m = make(sr, &[("mix", 13.2), ("drive", 12.0)]);
    let x = sine(sr, 3000.0, -6.0, 2.0);
    let y = run(&mut m, &x);
    let tail = &y[(1.5 * sr) as usize..];
    let mean = tail.iter().sum::<f64>() / tail.len() as f64;
    assert!(mean.abs() < 1e-4, "DC {mean:e} under a 3 kHz tone at -6 dBFS");
    // and after the tone stops, nothing is left
    let mut m = make(sr, &[("mix", 13.2), ("drive", 12.0)]);
    let mut x = sine(sr, 3000.0, -6.0, 1.0);
    x.extend(std::iter::repeat(0.0).take((sr * 1.0) as usize));
    let y = run(&mut m, &x);
    let last = y[(1.9 * sr) as usize..].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    assert!(last < 1e-4, "{last:e} left 0.9 s after the tone");
}

#[test]
fn report_numbers_are_right() {
    // a programme-like signal: noise shaped like a voice (low-passed), plus a top
    let sr = 48000.0;
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut lp = 0.0;
    let x: Vec<f64> = (0..(sr * 3.0) as usize).map(|_| {
        let w = rnd();
        lp += 0.1 * (w - lp);
        0.2 * lp + 0.02 * w
    }).collect();
    let mix = mix_db_from_ax(6.0);
    let mut on = make(sr, &[("mix", mix), ("out", 2.5)]);
    let mut off = make(sr, &[("mix", -60.0), ("out", 2.5)]);
    let (yon, yoff) = (run(&mut on, &x), run(&mut off, &x));
    let r = on.report();
    let g = 10f64.powf(2.5 / 20.0);
    let band: f64 = yon.iter().zip(&yoff).map(|(a, b)| ((a - b) / g).powi(2)).sum();
    let input: f64 = x.iter().map(|v| v * v).sum();
    let band_db = 10.0 * (band / input).log10();
    let rep = r["band_db"].as_f64().unwrap();
    assert!((rep - band_db).abs() < 0.05, "band_db {rep}, measured {band_db:.2}");
    // the band is above 5 kHz mostly: band_top_db well above band_db; the top is lifted, the dip
    // is a dip (AX Mix 6 on a lead: about +5 dB at the top, -3 at 1.25 kHz)
    let (top, dip, ctop) = (r["band_top_db"].as_f64().unwrap(), r["change_dip_db"].as_f64().unwrap(), r["change_top_db"].as_f64().unwrap());
    assert!(top > band_db + 3.0, "band_top_db {top} against band_db {band_db:.1}");
    assert!(ctop > 2.0 && dip < -0.5, "change_top_db {ctop}, change_dip_db {dip}");
    // the report is before `out`: the same with out 0
    let mut on0 = make(sr, &[("mix", mix)]);
    run(&mut on0, &x);
    assert!((on0.report()["change_top_db"].as_f64().unwrap() - ctop).abs() < 0.01);
    // harmonics: quieter input, fewer harmonics, 1.2 dB per dB or so
    let xq: Vec<f64> = x.iter().map(|v| v * 0.25).collect();
    let mut q = make(sr, &[("mix", mix)]);
    run(&mut q, &xq);
    let (h_loud, h_quiet) = (r["harmonics_db"].as_f64().unwrap(), q.report()["harmonics_db"].as_f64().unwrap());
    assert!(h_loud - h_quiet > 10.0 && h_loud < -20.0, "harmonics {h_loud} dB loud, {h_quiet} dB 12 dB quieter");
    let onset = r["onset_dbfs"].as_f64().unwrap();
    assert!((onset - ONSET_DBFS).abs() < 0.006);
    let mut d = make(sr, &[("mix", mix), ("drive", 6.0)]);
    run(&mut d, &x);
    assert!((d.report()["onset_dbfs"].as_f64().unwrap() - (ONSET_DBFS - 6.0)).abs() < 0.006);
}

#[test]
fn the_manuals_ax_table_is_the_mapping() {
    let help = Excite::new().info().help;
    let row = |name: &str| -> Vec<f64> {
        let line = help.lines().find(|l| l.trim_start().starts_with(name)).unwrap();
        line.split_whitespace().skip(if name == "AX Mix" { 2 } else { 1 }).map(|v| v.parse().unwrap()).collect()
    };
    let (ax, mix) = (row("AX Mix"), row("mix   -"));
    assert_eq!(ax.len(), mix.len());
    for (a, m) in ax.iter().zip(&mix) {
        assert!((mix_db_from_ax(*a) - m).abs() < 0.06, "AX {a}: the manual says {m}, the mapping {:.2}", mix_db_from_ax(*a));
    }
}

#[test]
fn mix_and_out_glide_together() {
    // mix up and out down at once while a 10 kHz tone runs (the band dominates there): the output
    // must move from the old level to the new one without rising above both (two linear gains
    // gliding separately peaked 13 dB over the old level: the product rises before out falls)
    let sr = 48000.0;
    let mut m = make(sr, &[("mix", -30.0), ("out", 12.0)]);
    let specs = m.params();
    let idx = |id: &str| specs.iter().position(|p| p.id == id).unwrap();
    let x = sine(sr, 10000.0, -30.0, 1.0);
    let lat = m.latency();
    let mut buf: Vec<f32> = x.iter().map(|&v| v as f32).chain(std::iter::repeat(0.0).take(lat)).collect();
    let half = (0.5 * sr) as usize;
    let (a, b) = buf.split_at_mut(half);
    for chunk in a.chunks_mut(256) {
        m.process(&mut [chunk]);
    }
    m.set(idx("mix"), specs[idx("mix")].quantize(10.0));
    m.set(idx("out"), specs[idx("out")].quantize(-12.0));
    for chunk in b.chunks_mut(256) {
        m.process(&mut [chunk]);
    }
    let y = &buf[lat..];
    let peak = |s: &[f32]| 20.0 * s.iter().fold(0.0f32, |p, v| p.max(v.abs())).log10() as f64;
    let before = peak(&y[half - 4800..half]);
    let after = peak(&y[y.len() - 4800..]);
    let during = peak(&y[half..half + 9600]);
    assert!(during < before.max(after) + 0.3, "the glide peaks at {during:.1} dBFS: before {before:.1}, after {after:.1}");
    // and it does get there
    assert!((after - (before - 12.0 - 12.0 + 12.4)).abs() < 1.0, "after {after:.1} dBFS, before {before:.1}");
}

#[test]
fn report_harmonics_are_what_reaches_the_output() {
    let sr = 48000.0;
    // a 13 kHz tone: its harmonics (26, 39 kHz...) never reach a 48 kHz output. Counted after
    // 0.3 s: the start of a loud top makes a DC step through the even term that the 9.6 Hz
    // high-pass takes ~17 ms to remove, and that does reach the output (-46 dB over 1 s here)
    let mut m = make(sr, &[("mix", 8.09)]);
    let x: Vec<f32> = sine(sr, 13000.0, -10.0, 1.0).iter().map(|&v| v as f32).collect();
    let (a, b) = x.split_at((0.3 * sr) as usize);
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    m.process(&mut [&mut a[..]]);
    m.clear_report();
    m.process(&mut [&mut b[..]]);
    let h = m.report()["harmonics_db"].as_f64().unwrap();
    // (what is left, -81 dB: H2 at 26 kHz folded to 22 kHz by the decimator's transition band; the
    // sum inside the oversampler read -15 dB here, the fundamental's compression included)
    assert!(h < -75.0, "13 kHz at -10 dBFS reports harmonics at {h} dB");
    let mut probe = make(sr, &[("mix", 8.09)]);
    let y = run(&mut probe, &sine(sr, 13000.0, -10.0, 1.0));
    let seg = &y[(0.3 * sr) as usize..(0.95 * sr) as usize];
    let (f1, f22) = (db(line(seg, sr, 13000.0)), db(line(seg, sr, 48000.0 - 26000.0)));
    assert!(f22 - f1 < -75.0 && f22 - f1 > -90.0, "the image of H2 at 22 kHz: {:.1} dBc", f22 - f1);
    // a 3 kHz tone: harmonics_db is the output's H2..H7 power against the output's power
    let mut m = make(sr, &[("mix", 8.09)]);
    let x = sine(sr, 3000.0, -12.0, 1.0);
    let y = run(&mut m, &x);
    let seg = &y[(0.2 * sr) as usize..(0.95 * sr) as usize];
    let p = |k: usize| {
        let l = line(seg, sr, 3000.0 * k as f64);
        l.0 * l.0 + l.1 * l.1
    };
    let harm: f64 = (2..8).map(p).sum();
    let total: f64 = seg.iter().map(|v| v * v).sum::<f64>() / seg.len() as f64 * 2.0;
    let want = 10.0 * (harm / total).log10();
    let got = m.report()["harmonics_db"].as_f64().unwrap();
    assert!((got - want).abs() < 0.5, "harmonics_db {got}, the output's harmonics {want:.2} dB under it");
}

#[test]
fn report_levels_against_the_onset() {
    // a 2 kHz tone 6 dB over the onset (as the band reaches the curve) for 1 s, then 1 s of
    // silence: the band's level is +6 dB re onset while it sounds; it counts as sounding until its
    // envelope (20 ms release) falls under -90 dBFS, and as working until it falls 6 dB
    let sr = 48000.0;
    // (2 kHz: 24 samples a cycle, the detector's sample peaks are within 0.07 dB of the true one;
    // at 6 kHz they miss it by up to 0.7 dB)
    let (s6, _) = Excite::side_response(sr, 2000.0);
    let lvl = ONSET_DBFS + 6.0 - s6;
    for drive in [0.0, 6.0] {
        let mut m = make(sr, &[("mix", -8.95), ("drive", drive)]);
        let mut x = sine(sr, 2000.0, lvl - drive, 1.0);
        x.extend(std::iter::repeat(0.0).take(sr as usize));
        run(&mut m, &x);
        let r = m.report();
        let b = &r["band_level_re_onset"];
        let (p50, max) = (b["p50_db"].as_f64().unwrap(), b["max_db"].as_f64().unwrap());
        // (max: the side chain's start transient overshoots by 0.4 dB)
        assert!((p50 - 6.0).abs() < 0.1 && (max - 6.0).abs() < 0.5, "drive {drive}: p50 {p50}, max {max} dB re onset, 6 expected");
        let tau = 0.02;
        let sounding = 100.0 * (1.0 + tau * (ONSET_DBFS + 6.0 + 90.0) / 8.686) / 2.0;
        let working = 100.0 * (1.0 + tau * 6.0 / 8.686) / (1.0 + tau * (ONSET_DBFS + 6.0 + 90.0) / 8.686);
        let (sp, wp) = (r["sounding_pct"].as_f64().unwrap(), r["working_pct"].as_f64().unwrap());
        assert!((sp - sounding).abs() < 1.0, "drive {drive}: sounding_pct {sp}, expected {sounding:.1}");
        assert!((wp - working).abs() < 1.0, "drive {drive}: working_pct {wp}, expected {working:.1}");
    }
}
