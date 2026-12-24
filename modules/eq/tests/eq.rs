//! The EQ's own tests: shapes and slopes at every rate, Pro-Q 4 reference points, dynamics.
use pult_core::Module;
use pult_eq::design::{design, Shape};
use pult_eq::Eq;
use std::f64::consts::PI;

const RATES: [f64; 3] = [44100.0, 48000.0, 96000.0];

fn mag(shape: Shape, f0: f64, g: f64, q: f64, slope: usize, sr: f64, at: f64) -> f64 {
    design(shape, f0, g, q, slope, sr).magnitude_db(at, sr)
}

#[test]
fn every_shape_hits_its_gain_at_every_rate() {
    for sr in RATES {
        for &(f0, g) in &[(120.0, -4.0), (1000.0, 6.0), (5000.0, 12.0), (15000.0, -8.0)] {
            for q in [0.5, 1.0, 4.0] {
                let m = mag(Shape::Bell, f0, g, q, 12, sr, f0);
                assert!((m - g).abs() < 0.01, "{sr} bell {f0} {g} q{q}: {m:.3} at f0");
            }
        }
        for &(f0, g) in &[(200.0, -6.0), (1000.0, 2.0), (4500.0, 3.0)] {
            let ls = mag(Shape::LowShelf, f0, g, 1.0, 12, sr, f0 / 50.0);
            let hs = mag(Shape::HighShelf, f0, g, 1.0, 12, sr, (f0 * 3.0).min(0.45 * sr).max(f0 * 2.5));
            let ls0 = mag(Shape::LowShelf, f0, g, 1.0, 12, sr, f0);
            let hs0 = mag(Shape::HighShelf, f0, g, 1.0, 12, sr, f0);
            assert!((ls - g).abs() < 0.05, "{sr} lowshelf {f0} {g}: {ls:.3} far below");
            assert!((hs - g).abs() < 0.3, "{sr} highshelf {f0} {g}: {hs:.3} above");
            assert!((ls0 - g / 2.0).abs() < 0.05 && (hs0 - g / 2.0).abs() < 0.05, "{sr} shelves {f0}: {ls0:.3} / {hs0:.3} at f0");
        }
        for f0 in [80.0, 1000.0, 5000.0] {
            for slope in [12, 24, 48] {
                let lc = mag(Shape::LowCut, f0, 0.0, 1.0, slope, sr, f0);
                let hc = mag(Shape::HighCut, f0, 0.0, 1.0, slope, sr, f0);
                assert!((lc + 3.01).abs() < 0.15, "{sr} lowcut {f0} {slope}: {lc:.3} at f0");
                assert!((hc + 3.01).abs() < 0.15, "{sr} highcut {f0} {slope}: {hc:.3} at f0");
                if f0 * 4.0 < 0.45 * sr {
                    let pass = mag(Shape::LowCut, f0, 0.0, 1.0, slope, sr, f0 * 4.0);
                    assert!(pass.abs() < 0.05, "{sr} lowcut {f0} {slope}: {pass:.3} two octaves above");
                }
                assert!(mag(Shape::HighCut, f0, 0.0, 1.0, slope, sr, f0 / 8.0).abs() < 0.05);
            }
        }
        for f0 in [100.0, 1000.0, 8000.0] {
            let n = mag(Shape::Notch, f0, 0.0, 4.0, 12, sr, f0);
            assert!(n < -60.0, "{sr} notch {f0}: {n:.1} dB at f0");
        }
        // bell at 0 dB: the identity
        let c = design(Shape::Bell, 1000.0, 0.0, 1.0, 12, sr);
        assert_eq!(c.s[0], pult_dsp::biquad::Coefs::IDENTITY);
    }
}

#[test]
fn cut_slopes() {
    // three octaves below / above the corner: about slope x 3 dB down
    for sr in RATES {
        for slope in [6usize, 12, 18, 24, 36, 48] {
            let want = -(slope as f64) * 3.0;
            let lc = mag(Shape::LowCut, 800.0, 0.0, 1.0, slope, sr, 100.0);
            let hc = mag(Shape::HighCut, 1000.0, 0.0, 1.0, slope, sr, 8000.0);
            assert!((lc - want).abs() < 3.0, "{sr} lowcut {slope}: {lc:.1} vs {want}");
            assert!((hc - want).abs() < 3.0, "{sr} highcut {slope}: {hc:.1} vs {want}");
        }
    }
}

/// Pro-Q 4 (Zero Latency, 48 kHz), read off its impulse responses: (Hz, dB, degrees).
#[test]
fn matches_pro_q_reference_points() {
    let cases: [(Shape, f64, f64, f64, usize, &[(f64, f64, f64)]); 4] = [
        (Shape::Bell, 120.0, -4.0, 1.0, 12, &[(30.0, -0.5096, -8.721), (60.0, -1.8844, -13.056), (100.0, -3.7407, -6.440), (120.0, -4.0000, -0.001), (200.0, -2.5407, 12.590), (500.0, -0.4702, 8.422), (1000.0, -0.1188, 4.436), (3000.0, -0.0132, 1.484), (12000.0, -0.0008, 0.296)]),
        (Shape::LowCut, 80.0, 0.0, 1.0, 24, &[(30.0, -33.8684, -70.179), (60.0, -10.3768, -131.711), (100.0, -0.6789, 132.048), (120.0, -0.1706, 105.143), (200.0, -0.0049, 59.499), (1000.0, -0.0001, 11.601), (12000.0, 0.0, 0.760)]),
        (Shape::HighShelf, 4500.0, 2.0, 1.0, 12, &[(100.0, 0.0, 0.202), (1000.0, 0.0049, 2.112), (3000.0, 0.3315, 7.321), (4500.0, 1.0003, 9.046), (8000.0, 1.8183, 5.793), (12000.0, 1.9627, 3.155)]),
        (Shape::Bell, 5000.0, 12.0, 4.0, 12, &[(500.0, 0.0208, 3.147), (1000.0, 0.0877, 6.439), (3000.0, 1.4617, 24.572), (4500.0, 8.5270, 34.105), (8000.0, 1.6420, -23.906), (12000.0, 0.4508, -11.747)]),
    ];
    for (shape, f0, g, q, slope, pts) in cases {
        let c = design(shape, f0, g, q, slope, 48000.0);
        for &(f, db, deg) in pts {
            let (m, p) = c.response(f, 48000.0);
            let (m, mut p) = (20.0 * m.log10(), p.to_degrees());
            p = (p - deg + 540.0) % 360.0 - 180.0 + deg;
            assert!((m - db).abs() < 0.005, "{shape:?} {f0}: {f} Hz {m:.4} dB vs Pro-Q {db}");
            assert!((p - deg).abs() < 0.1, "{shape:?} {f0}: {f} Hz {p:.3} deg vs Pro-Q {deg}");
        }
    }
}

fn eq(settings: &[(&str, &str)], sr: f64) -> Eq {
    let mut m = Eq::new();
    pult_testkit::apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

/// Gain (dB) the module applies to a sine of `freq` at `db` dBFS: `secs` of the tone, read over
/// the last `window` s.
fn tone_gain(m: &mut Eq, freq: f64, db: f64, sr: f64, secs: f64, window: f64) -> f64 {
    let n = (secs * sr) as usize;
    let a = 10f64.powf(db / 20.0);
    let x: Vec<f32> = (0..n).map(|i| (a * (2.0 * PI * freq * i as f64 / sr).sin()) as f32).collect();
    let mut y = x.clone();
    m.process(&mut [&mut y[..]]);
    let k = (window * sr) as usize;
    let rms = |v: &[f32]| (v[n - k..].iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / k as f64).sqrt();
    20.0 * (rms(&y) / rms(&x)).log10()
}

#[test]
fn dynamic_depth_matches_pro_q() {
    // Pro-Q: bell 1 kHz q 1, range -12, threshold -30: a steady tone at -33/-30/-27/-24/-15 dBFS
    // is turned down by 0.26/1.35/3.29/6.04/12 dB
    for sr in RATES {
        for (db, want) in [(-33.0, -0.26), (-30.0, -1.35), (-27.0, -3.29), (-24.0, -6.04), (-15.0, -12.0)] {
            let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
            let g = tone_gain(&mut m, 1000.0, db, sr, 0.5, 0.1);
            assert!((g - want).abs() < 0.1, "{sr}: {db} dBFS -> {g:.2} dB, Pro-Q {want}");
        }
        // auto threshold: from silence the floor (-40 dBFS) holds; a tone at -45 dBFS gets
        // 6.99 dB of a -12 dB range (Pro-Q), one at -20 dBFS the full range
        for (db, want) in [(-45.0, -6.99), (-20.0, -12.0)] {
            let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12")], sr);
            let g = tone_gain(&mut m, 1000.0, db, sr, 0.5, 0.1);
            assert!((g - want).abs() < 0.1, "{sr} auto: {db} dBFS -> {g:.2} dB, Pro-Q {want}");
        }
        // upward
        let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "6"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
        let g = tone_gain(&mut m, 1000.0, -10.0, sr, 0.5, 0.1);
        assert!((g - 6.0).abs() < 0.05, "{sr} upward: {g:.2}");
        // two octaves away the band barely moves (the detector hears its own region only)
        let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
        let g = tone_gain(&mut m, 4000.0, -30.0, sr, 0.5, 0.1);
        assert!(g > -0.05, "{sr}: a -30 dBFS tone at 4 kHz moved the 1 kHz band ({g:.2} dB at 4 kHz)");
    }
}

#[test]
fn dynamic_timing_matches_pro_q() {
    // step -50 -> -10 dBFS at 1 kHz into bell 1k q1 range -12 thr -30 (Pro-Q at 50 %):
    // 5 ms after the step -9.8 dB, 10 ms -11.5; after the step back down: 100 ms -9.8, 300 ms -4.5,
    // 1 s -0.25
    let sr = 48000.0;
    let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
    let seg = |db: f64, secs: f64, start: usize| -> Vec<f32> {
        let a = 10f64.powf(db / 20.0);
        (0..(secs * sr) as usize).map(|i| (a * (2.0 * PI * 1000.0 * (start + i) as f64 / sr).sin()) as f32).collect()
    };
    let n1 = sr as usize;
    let mut x = seg(-50.0, 1.0, 0);
    x.extend(seg(-10.0, 1.0, n1));
    x.extend(seg(-50.0, 1.5, 2 * n1));
    let mut y = x.clone();
    m.process(&mut [&mut y[..]]);
    // gain over 1 ms windows (48 samples = 48 periods of... one period is 48 samples at 1 kHz)
    let gain_at = |t: f64| {
        let i = (t * sr) as usize;
        let e = |v: &[f32]| v[i..i + 48].iter().map(|s| (*s as f64).powi(2)).sum::<f64>();
        10.0 * (e(&y) / e(&x)).log10()
    };
    for (t, want, tol) in [(1.005, -9.8, 0.5), (1.010, -11.5, 0.3), (2.1, -9.8, 0.3), (2.3, -4.5, 0.3), (3.0, -0.25, 0.1)] {
        let g = gain_at(t);
        assert!((g - want).abs() < tol, "at {t} s: {g:.2} dB, Pro-Q {want}");
    }
}

#[test]
fn report_counts_dynamic_activity() {
    let sr = 48000.0;
    let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-6"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
    tone_gain(&mut m, 1000.0, -10.0, sr, 1.0, 0.1);
    let r = m.report();
    let d = &r["dynamic"][0];
    assert_eq!(d["band"], 1);
    assert!(d["active_pct"].as_f64().unwrap() > 95.0, "{r}");
    assert!((d["max_db"].as_f64().unwrap() - 6.0).abs() < 0.1, "{r}");
    assert_eq!(d["direction"], "cut");
}

#[test]
fn static_band_response_through_the_module() {
    // the module's own render of an impulse equals the designed response
    let sr = 48000.0;
    let mut m = eq(&[("b1.on", "1"), ("b1.freq", "120"), ("b1.gain", "-4"), ("b2.on", "1"), ("b2.shape", "lowcut"), ("b2.freq", "80"), ("b2.slope", "24")], sr);
    let mut x = vec![0.0f32; 1 << 15];
    x[0] = 1.0;
    m.process(&mut [&mut x[..]]);
    for f in [40.0, 120.0, 1000.0] {
        let w = 2.0 * PI * f / sr;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, v) in x.iter().enumerate() {
            re += *v as f64 * (w * n as f64).cos();
            im -= *v as f64 * (w * n as f64).sin();
        }
        let got = 10.0 * (re * re + im * im).log10();
        let want = m.response_db(f);
        assert!((got - want).abs() < 0.01, "{f} Hz: {got:.3} vs {want:.3}");
    }
}

#[test]
fn static_bands_agree_across_rates() {
    // the coefficients are designed at the running rate (not fitted at 48 kHz and reused): the
    // module's response to the standard `active` bands agrees across rates below 15 kHz
    let set = [("b1.on", "1"), ("b1.shape", "lowcut"), ("b1.freq", "80"), ("b1.slope", "24"), ("b2.on", "1"), ("b2.freq", "120"), ("b2.gain", "-4"), ("b6.on", "1"), ("b6.shape", "highshelf"), ("b6.freq", "4500"), ("b6.gain", "3"), ("b7.on", "1"), ("b7.freq", "9000"), ("b7.gain", "-6"), ("b7.q", "4")];
    let base = eq(&set, 48000.0);
    for sr in RATES {
        // impulse through the module (after the parameter glide has settled), read by DFT
        let mut m = eq(&set, sr);
        let mut warm = vec![0.0f32; sr as usize / 10];
        m.process(&mut [&mut warm[..]]);
        let mut x = vec![0.0f32; 1 << 16];
        x[0] = 0.01; // -40 dBFS
        m.process(&mut [&mut x[..]]);
        for f in [30.0, 80.0, 120.0, 1000.0, 4500.0, 9000.0, 12000.0, 15000.0] {
            let w = 2.0 * PI * f / sr;
            let (mut re, mut im) = (0.0, 0.0);
            for (n, v) in x.iter().enumerate() {
                re += *v as f64 * (w * n as f64).cos();
                im -= *v as f64 * (w * n as f64).sin();
            }
            let b = 10.0 * ((re * re + im * im) / 1e-4).log10();
            let a = base.response_db(f);
            let tol = if f > 10000.0 { 0.1 } else { 0.01 };
            assert!((a - b).abs() < tol, "{sr}: {f} Hz {b:.3} dB vs {a:.3} at 48 kHz");
        }
    }
}

#[test]
fn detector_hears_only_its_band_on_both_sides() {
    use pult_eq::dynamics::{DetCoefs, DetKind, Detector};
    // Pro-Q 4's bell detector (q 1), dB at 1 / 2 / 4 octaves below and above f0
    let pro_q = [(-1.0, -5.6), (-2.0, -12.5), (-4.0, -24.8), (1.0, -5.6), (2.0, -12.7), (4.0, -29.0)];
    for sr in RATES {
        for f0 in [120.0, 1000.0, 3000.0] {
            let c = DetCoefs::new(DetKind::Band, f0, 1.0, sr);
            let read = |f: f64| {
                let mut d = Detector::default();
                let n = (sr * 0.5) as usize;
                let mut peak: f64 = 0.0;
                for i in 0..n {
                    let e = d.process(&c, (2.0 * PI * f * i as f64 / sr).sin());
                    if i > n / 2 {
                        peak = peak.max(e);
                    }
                }
                20.0 * peak.log10()
            };
            assert!(read(f0).abs() < 0.05, "{sr} {f0}: {:.2} dB at f0", read(f0));
            for (oct, want) in pro_q {
                let f = f0 * 2f64.powf(oct);
                if f > 0.45 * sr || f < 5.0 {
                    continue;
                }
                let got = read(f);
                // 4 octaves: Pro-Q's -29 above was read at 16 kHz (warped near Nyquist); a
                // band-pass gives -24..-25 on both sides away from Nyquist
                // above 0.1 x rate the bilinear band-pass falls faster than Pro-Q measured at 48k: only
                // require it to be at least as selective there
                let ok = if oct.abs() > 3.0 {
                    (-33.0..-20.0).contains(&got)
                } else if f > 0.1 * sr {
                    got < want + 0.6
                } else {
                    (got - want).abs() < 0.6
                };
                assert!(ok, "{sr} {f0} at {oct} oct: {got:.2} dB, Pro-Q {want}");
            }
        }
    }
    // the case that found the leak: a 3 kHz de-harsh band must not be keyed by the fundamental
    let sr = 48000.0;
    for (f, max_cut) in [(200.0, 0.0), (375.0, 0.0), (12000.0, 0.0), (3000.0, 6.0)] {
        let mut m = eq(&[("b1.on", "1"), ("b1.freq", "3000"), ("b1.dyn", "1"), ("b1.range", "-6"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
        tone_gain(&mut m, f, -20.0, sr, 0.5, 0.1);
        let r = m.report();
        // median over the tone (the onset of the filters' ringing may touch the knee briefly)
        let got = r["dynamic"][0]["median_db"].as_f64().unwrap_or(0.0);
        assert!((got - max_cut).abs() < 0.05, "-20 dBFS at {f} Hz: the 3 kHz band cut {got:.2} dB ({r})");
    }
}

#[test]
fn tiny_and_extreme_gains_stay_sane() {
    // a releasing dynamic band passes through every tiny gain; the 5-point system is singular at
    // 0 dB exactly, so check conditioning near it, and the corners of the ranges
    let mut worst = (0.0f64, String::new());
    for sr in RATES {
        for f0 in [10.0, 20.0, 60.0, 120.0, 1000.0, 15000.0, 20000.0] {
            for q in [0.025, 0.1, 1.0, 10.0, 40.0] {
                for shape in [Shape::Bell, Shape::LowShelf, Shape::HighShelf] {
                    for g in [1e-9, -1e-9, 1e-7, -1e-6, 1e-5, -1e-4, 1e-3, -1e-2, 0.1, -60.0, 60.0, 30.0, -30.0] {
                        if f0 >= 0.5 * sr {
                            continue;
                        }
                        let c = design(shape, f0, g, q, 12, sr);
                        for s in &c.s[..c.n] {
                            // poles inside the unit circle
                            assert!(s.a2.abs() < 1.0 && s.a1.abs() < 1.0 + s.a2, "{shape:?} {f0} {g} q{q} {sr}: unstable {s:?}");
                            assert!([s.b0, s.b1, s.b2, s.a1, s.a2].iter().all(|v| v.is_finite()));
                        }
                        // never louder than the gain asks (plus a margin); shelves with q > 1
                        // overshoot by design (resonant shelf), so only tiny gains there
                        if shape != Shape::Bell && q > 1.0 && g.abs() > 1e-3 {
                            continue;
                        }
                        for f in [5.0, f0 * 0.5, f0, f0 * 2.0, 0.45 * sr] {
                            let m = c.magnitude_db(f.min(0.49 * sr), sr);
                            // between the matched points a bell above 0.4 x rate may overshoot (+60 dB at
                            // 20 kHz / 44.1k: 1.5 dB)
                            let margin = if f0 > 0.4 * sr { 1.5 } else { 0.5 };
                            let err = if g.abs() < 1.0 { m.abs() - g.abs() } else { m.abs() - g.abs() - margin };
                            if err > worst.0 {
                                worst = (err, format!("{shape:?} {f0} Hz {g} dB q{q} {sr}: {m:.6} dB at {f:.1} Hz"));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(worst.0 < 0.01, "worst excess {:.6} dB: {}", worst.0, worst.1);
}

#[test]
fn a_band_at_0_db_is_bit_exact() {
    let mut m = eq(&[("b1.on", "1"), ("b2.on", "1"), ("b2.shape", "highshelf"), ("b3.on", "1"), ("b3.shape", "lowshelf")], 48000.0);
    let x: Vec<f32> = (0..4800).map(|i| ((i as f32 * 0.37).sin() * 0.5)).collect();
    let mut y = x.clone();
    m.process(&mut [&mut y[..]]);
    assert!(x == y);
}

#[test]
fn turning_dynamics_off_glides_back() {
    // a band 12 dB down when `dyn` goes off returns with the release time, not in one sample
    let sr = 48000.0;
    let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30")], sr);
    assert!((tone_gain(&mut m, 1000.0, -10.0, sr, 0.5, 0.05) + 12.0).abs() < 0.1);
    pult_testkit::apply(&mut m, &[("b1.dyn", "0")]);
    let g = tone_gain(&mut m, 1000.0, -10.0, sr, 0.005, 0.002);
    assert!(g < -11.0, "5 ms after dyn=0: {g:.2} dB (it jumped)");
    let g = tone_gain(&mut m, 1000.0, -10.0, sr, 2.0, 0.1);
    assert!(g.abs() < 0.01, "2 s after dyn=0: {g:.3} dB");
    // and the same for range -> 0
    pult_testkit::apply(&mut m, &[("b1.dyn", "1")]);
    assert!((tone_gain(&mut m, 1000.0, -10.0, sr, 0.5, 0.05) + 12.0).abs() < 0.1);
    pult_testkit::apply(&mut m, &[("b1.range", "0")]);
    assert!(tone_gain(&mut m, 1000.0, -10.0, sr, 0.005, 0.002) < -11.0);
}

#[test]
fn a_glide_lands_exactly_where_a_fresh_instance_starts() {
    // wherever the glide ends relative to the 8-sample update grid, the band ends up with the
    // coefficients of the target, bit for bit
    let sr = 48000.0;
    let fresh = |m: &mut Eq| {
        let mut sil = vec![0.0f32; 48000]; // the glide snaps after ~0.26 s
        m.process(&mut [&mut sil[..]]);
        let mut x = vec![0.0f32; 512];
        x[0] = 1.0;
        m.process(&mut [&mut x[..]]);
        x
    };
    let target = [("b1.on", "1"), ("b1.freq", "1234.5"), ("b1.gain", "-3.3"), ("b1.q", "2.2")];
    let want = fresh(&mut eq(&target, sr));
    for offset in 0..8 {
        let mut m = eq(&[("b1.on", "1"), ("b1.freq", "1000"), ("b1.gain", "2"), ("b1.q", "1")], sr);
        let mut pre = vec![0.0f32; offset];
        m.process(&mut [&mut pre[..]]);
        pult_testkit::apply(&mut m, &target);
        let got = fresh(&mut m);
        let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d == 0.0, "glide started at sample {offset} did not land: max diff {d:e}, first {} vs {}", got[0], want[0]);
    }
}

/// Amplitude of `freq` in `v[from..from + len]` (a whole number of periods of every tone used).
fn amp_at(v: &[f32], freq: f64, sr: f64, from: usize, len: usize) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (i, s) in v[from..from + len].iter().enumerate() {
        let ph = 2.0 * PI * freq * (from + i) as f64 / sr;
        re += *s as f64 * ph.cos();
        im += *s as f64 * ph.sin();
    }
    2.0 * (re * re + im * im).sqrt() / len as f64
}

fn tone(freq: f64, db: f64, sr: f64, n: usize) -> Vec<f32> {
    let a = 10f64.powf(db / 20.0);
    (0..n).map(|i| (a * (2.0 * PI * freq * i as f64 / sr).sin()) as f32).collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

#[test]
fn a_keyed_band_moves_by_the_key_as_a_self_band_by_its_input() {
    use pult_testkit::run_keyed;
    let sr = 48000.0;
    let n = 2 * sr as usize;
    let dynb = |b: &str, f: &str, range: &str| {
        vec![(format!("{b}.on"), "1".to_string()), (format!("{b}.freq"), f.into()), (format!("{b}.dyn"), "1".into()), (format!("{b}.range"), range.into()), (format!("{b}.auto"), "0".into()), (format!("{b}.thr"), "-30".into())]
    };
    // b1: 1 kHz, listens to the key; b2: 300 Hz, listens to itself; b3: a static high shelf
    let mut set = dynb("b1", "1000", "-12");
    set.push(("b1.key".into(), "ext".into()));
    set.extend(dynb("b2", "300", "-6"));
    set.extend([("b3.on", "1"), ("b3.shape", "highshelf"), ("b3.freq", "6000"), ("b3.gain", "3")].map(|(a, b)| (a.to_string(), b.to_string())));
    let set: Vec<(&str, &str)> = set.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let mk = || {
        let mut m = Eq::new();
        pult_testkit::apply(&mut m, &set);
        m.prepare(sr, 2);
        m
    };
    // the input: a quiet 1 kHz tone (far under the threshold) and a loud 300 Hz one (over it)
    let x = add(&tone(1000.0, -60.0, sr, n), &tone(300.0, -15.0, sr, n));
    // the key: 1 kHz at -27 dBFS (in the knee) and a loud 300 Hz the self band must not hear
    let k = add(&tone(1000.0, -27.0, sr, n), &tone(300.0, -6.0, sr, n));
    let silent = vec![0.0f32; n];
    let w = (0.1 * sr) as usize;
    let at = n - w;
    let g = |y: &[f32], f: f64| 20.0 * (amp_at(y, f, sr, at, w) / amp_at(&x, f, sr, at, w)).log10();

    let mut quiet = mk();
    let base = run_keyed(&mut quiet, &[x.clone(), x.clone()], Some(&[silent.clone(), silent.clone()]), &[256]);
    let mut keyed = mk();
    let y = run_keyed(&mut keyed, &[x.clone(), x.clone()], Some(&[k.clone(), k.clone()]), &[256]);
    // what the same band does to the key when it listens to its own input
    let mut own = eq(&dynb("b1", "1000", "-12").iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), sr);
    let mut ko = k.clone();
    own.process(&mut [&mut ko[..]]);
    let want = 20.0 * (amp_at(&ko, 1000.0, sr, at, w) / amp_at(&k, 1000.0, sr, at, w)).log10();
    assert!(want < -2.0, "the key level should be in the knee: {want:.2}");
    for c in 0..2 {
        let moved = g(&y[c], 1000.0) - g(&base[c], 1000.0);
        assert!((moved - want).abs() < 0.02, "ch {c}: the keyed band moved {moved:.2} dB, a self band on the key {want:.2}");
    }
    let (rb, rk) = (quiet.report(), keyed.report());
    let band = |r: &serde_json::Value, i: usize| r["dynamic"].as_array().unwrap().iter().find(|d| d["band"] == i).cloned().unwrap_or_default();
    assert_eq!(band(&rk, 1)["key"], "ext");
    assert_eq!(band(&rk, 2)["key"], "self");
    assert!((band(&rk, 1)["max_db"].as_f64().unwrap() + want).abs() < 0.2, "{rk}");
    assert!(band(&rb, 1)["max_db"].as_f64().unwrap() < 0.1, "{rb}");
    // the self band does not hear the key (its 300 Hz is louder than the input's): its
    // statistics are the same whatever the key does
    for f in ["median_db", "p95_db", "max_db", "active_pct"] {
        assert_eq!(band(&rb, 2)[f], band(&rk, 2)[f], "{f}");
    }
    assert!(band(&rk, 1)["level_vs_thr_db"]["max"].as_f64().unwrap() > 2.0, "{rk}");

    // nothing connected: the keyed band hears silence and says so
    let mut m = mk();
    let y = run_keyed(&mut m, &[x.clone(), x.clone()], None, &[256]);
    assert!((g(&y[0], 1000.0) - g(&base[0], 1000.0)).abs() < 1e-6);
    assert_eq!(band(&m.report(), 1)["key"], "missing");
}

#[test]
fn placement_and_a_one_sided_key() {
    use pult_testkit::run_keyed;
    let sr = 48000.0;
    let n = sr as usize;
    let w = (0.1 * sr) as usize;
    let at = n - w;
    let x = tone(1000.0, -60.0, sr, n);
    let k = tone(1000.0, -27.0, sr, n);
    let silent = vec![0.0f32; n];
    let run = |place: &str, key: [&Vec<f32>; 2]| {
        let mut m = Eq::new();
        pult_testkit::apply(&mut m, &[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30"), ("b1.key", "ext"), ("b1.place", place)]);
        m.prepare(sr, 2);
        let y = run_keyed(&mut m, &[x.clone(), x.clone()], Some(&[key[0].clone(), key[1].clone()]), &[512]);
        [0, 1].map(|c| 20.0 * (amp_at(&y[c], 1000.0, sr, at, w) / amp_at(&x, 1000.0, sr, at, w)).log10())
    };
    let both = run("stereo", [&k, &k]);
    assert!(both[0] < -2.0 && (both[0] - both[1]).abs() < 1e-9);
    // Pro-Q (measured): the key's two channels are linked whatever the placement, so a key in
    // the left channel only moves a stereo or mid band as far as the same key in both, and a
    // right band too (at the band's frequency the whole key and the band-filtered one agree)
    for place in ["stereo", "mid"] {
        let g = run(place, [&k, &silent]);
        assert!((g[0] - both[0]).abs() < 0.01 && (g[1] - both[0]).abs() < 0.01, "{place}: {g:?}, {both:?}");
    }
    let g = run("left", [&k, &silent]);
    assert!((g[0] - both[0]).abs() < 0.01 && g[1].abs() < 1e-6, "left: {g:?}");
    let g = run("right", [&k, &silent]);
    assert!(g[0].abs() < 1e-6 && (g[1] - both[0]).abs() < 0.01, "right: {g:?}");
}

#[test]
fn placement_filters_its_part_only() {
    let sr = 48000.0;
    let n = sr as usize / 2;
    let w = (0.1 * sr) as usize;
    let at = n - w;
    let s = tone(1000.0, -20.0, sr, n);
    let neg: Vec<f32> = s.iter().map(|v| -v).collect();
    let zero = vec![0.0f32; n];
    // a +6 dB bell at 1 kHz on a part of a stereo signal
    let run = |place: &str, l: &Vec<f32>, r: &Vec<f32>, chs: usize| {
        let mut m = Eq::new();
        pult_testkit::apply(&mut m, &[("b1.on", "1"), ("b1.freq", "1000"), ("b1.gain", "6"), ("b1.place", place)]);
        m.prepare(sr, chs);
        let mut y = [l.clone(), r.clone()];
        let [a, b] = &mut y;
        if chs == 2 {
            m.process(&mut [&mut a[..], &mut b[..]]);
        } else {
            m.process(&mut [&mut a[..]]);
        }
        let g = |v: &[f32], x: &[f32]| {
            let ax = amp_at(x, 1000.0, sr, at, w);
            if ax < 1e-9 { amp_at(v, 1000.0, sr, at, w) } else { 20.0 * (amp_at(v, 1000.0, sr, at, w) / ax).log10() }
        };
        [g(&y[0], l), g(&y[1], r)]
    };
    let close = |a: f64, b: f64| (a - b).abs() < 0.02;
    // mid: a mid signal gets the bell, a side signal does not
    let g = run("mid", &s, &s, 2);
    assert!(close(g[0], 6.0) && close(g[1], 6.0), "mid on mid {g:?}");
    let g = run("mid", &s, &neg, 2);
    assert!(close(g[0], 0.0) && close(g[1], 0.0), "mid on side {g:?}");
    let g = run("side", &s, &neg, 2);
    assert!(close(g[0], 6.0) && close(g[1], 6.0), "side on side {g:?}");
    let g = run("side", &s, &s, 2);
    assert!(close(g[0], 0.0) && close(g[1], 0.0), "side on mid {g:?}");
    let g = run("left", &s, &s, 2);
    assert!(close(g[0], 6.0) && close(g[1], 0.0), "left {g:?}");
    let g = run("right", &s, &s, 2);
    assert!(close(g[0], 0.0) && close(g[1], 6.0), "right {g:?}");
    // a left-only signal through a mid band: half of it is mid (L = M + S)
    let g = run("mid", &s, &zero, 2);
    let want = 20.0 * ((10f64.powf(0.3) + 1.0) / 2.0).log10();
    assert!(close(g[0], want), "mid on left only {g:?}, want {want:.2}");
    // mono: stereo, left, right and mid are the one channel, side is nothing
    for place in ["stereo", "left", "right", "mid"] {
        assert!(close(run(place, &s, &s, 1)[0], 6.0), "{place} mono");
    }
    assert!(close(run("side", &s, &s, 1)[0], 0.0), "side mono");
}

#[test]
fn a_placed_band_hears_one_key_channel_whole() {
    // Pro-Q (measured): with a placement other than stereo, one key channel goes through the
    // band filter and the other is heard whole: a 250 Hz key (two octaves under a 1 kHz band)
    // moves a mid band from the right channel as a 1 kHz key would, from the left channel 12 dB
    // less
    use pult_testkit::run_keyed;
    let sr = 48000.0;
    let n = sr as usize;
    let w = (0.1 * sr) as usize;
    let at = n - w;
    let x = tone(1000.0, -60.0, sr, n);
    let silent = vec![0.0f32; n];
    let run = |place: &str, kf: f64, ch: usize| {
        let mut m = Eq::new();
        pult_testkit::apply(&mut m, &[("b1.on", "1"), ("b1.freq", "1000"), ("b1.dyn", "1"), ("b1.range", "-12"), ("b1.auto", "0"), ("b1.thr", "-30"), ("b1.key", "ext"), ("b1.place", place)]);
        m.prepare(sr, 2);
        let k = tone(kf, -24.0, sr, n);
        let key = if ch == 0 { [k, silent.clone()] } else { [silent.clone(), k] };
        let y = run_keyed(&mut m, &[x.clone(), x.clone()], Some(&key), &[512]);
        // the channel the band works on
        let c = if place == "right" { 1 } else { 0 };
        20.0 * (amp_at(&y[c], 1000.0, sr, at, w) / amp_at(&x, 1000.0, sr, at, w)).log10()
    };
    let centre = run("mid", 1000.0, 0);
    assert!(centre < -5.0, "{centre}");
    for (place, whole) in [("mid", 1), ("left", 1), ("right", 0)] {
        let g = run(place, 250.0, whole);
        assert!((g - run(place, 1000.0, whole)).abs() < 0.3, "{place}: the whole channel {g:.2}");
        let g = run(place, 250.0, 1 - whole);
        assert!(g > -0.5, "{place}: the filtered channel {g:.2}");
    }
    // stereo filters both
    assert!(run("stereo", 250.0, 0) > -0.5 && run("stereo", 250.0, 1) > -0.5);
}
