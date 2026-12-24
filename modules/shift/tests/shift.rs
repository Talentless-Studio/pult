//! Shift's own tests: a synthetic voice (harmonics of a known f0 under a known vowel envelope),
//! so pitch, formant, level and timing can be checked against exact expectations.
use pult_core::Module;
use pult_dsp::biquad::{Biquad, Coefs};
use pult_shift::Shift;
use pult_testkit::{apply, run};
use std::f64::consts::PI;

/// The vowel /a/: three resonances over a -6 dB/octave source tilt (linear amplitude at f Hz).
fn envelope(f: f64) -> f64 {
    let res = |fc: f64, bw: f64, g: f64| g / (1.0 + ((f - fc) / (0.5 * bw)).powi(2)).sqrt();
    (res(700.0, 130.0, 1.0) + res(1220.0, 90.0, 0.6) + res(2600.0, 160.0, 0.25) + 0.02) * (150.0 / f.max(50.0)).sqrt()
}

/// A voice by additive synthesis: f0(t) per sample, harmonics up to `top` Hz (none above, so
/// anything up there in the output was made by the processing), amplitudes from `envelope`,
/// normalized to `peak`.
fn voice(sr: f64, f0: impl Fn(f64) -> f64, seconds: f64, top: f64, peak: f64) -> Vec<f32> {
    let n = (seconds * sr) as usize;
    let mut phase = 0.0f64;
    let mut y = vec![0.0f64; n];
    for (i, v) in y.iter_mut().enumerate() {
        let f = f0(i as f64 / sr);
        phase += 2.0 * PI * f / sr;
        let mut s = 0.0;
        let mut k = 1.0;
        while k * f < top {
            // harmonics fade out over the top fifth, so a glide does not switch one on or off
            let taper = ((top - k * f) / (0.2 * top)).min(1.0);
            s += taper * envelope(k * f) * (k * phase).sin();
            k += 1.0;
        }
        // 20 ms fade in / out
        let g = ((i as f64 / sr / 0.02).min(1.0)).min(((n - i) as f64 / sr / 0.02).min(1.0));
        *v = s * g;
    }
    let m = y.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
    y.iter().map(|&v| (v / m * peak) as f32).collect()
}

fn shift(sr: f64, settings: &[(&str, &str)]) -> Shift {
    let mut m = Shift::new();
    apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

fn process(m: &mut Shift, x: &[f32], block: usize) -> Vec<f32> {
    run(m, &[x.to_vec()], &[block]).remove(0)
}

/// Fundamental of `x[a..a+len]` by normalized autocorrelation: the first lag whose correlation
/// is within 5 % of the best (no octave slips on a clean voice), refined by a parabola.
fn f0_of(x: &[f32], a: usize, len: usize, sr: f64) -> f64 {
    let w = &x[a..a + len];
    let (lo, hi) = ((sr / 1500.0) as usize, (sr / 50.0) as usize);
    let ncc = |lag: usize| -> f64 {
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for i in 0..len - hi - 2 {
            let (p, q) = (w[i] as f64, w[i + lag] as f64);
            xy += p * q;
            xx += p * p;
            yy += q * q;
        }
        xy / (xx * yy).sqrt().max(1e-30)
    };
    let r: Vec<f64> = (0..=hi + 1).map(|l| if l < lo { 0.0 } else { ncc(l) }).collect();
    let best = r[lo..=hi].iter().cloned().fold(f64::MIN, f64::max);
    let mut lag = lo;
    for l in lo + 1..hi {
        if r[l] >= 0.95 * best && r[l] >= r[l - 1] && r[l] >= r[l + 1] {
            lag = l;
            break;
        }
    }
    let (y0, y1, y2) = (r[lag - 1], r[lag], r[lag + 1]);
    let den = y0 - 2.0 * y1 + y2;
    let d = if den.abs() > 1e-12 { 0.5 * (y0 - y2) / den } else { 0.0 };
    sr / (lag as f64 + d)
}

fn cents(a: f64, b: f64) -> f64 {
    1200.0 * (a / b).log2()
}

/// Amplitude of `x[a..a+len]` at `f` Hz (Hann-windowed single DFT bin).
fn amp_at(x: &[f32], a: usize, len: usize, f: f64, sr: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for i in 0..len {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / len as f64).cos();
        let ph = 2.0 * PI * f * i as f64 / sr;
        re += w * x[a + i] as f64 * ph.cos();
        im -= w * x[a + i] as f64 * ph.sin();
    }
    (re * re + im * im).sqrt()
}

/// RMS deviation (dB, mean removed) of the output's harmonics of `f0` between 200 and 4000 Hz
/// from `envelope(f / phi)`: how well the spectral envelope moved by the formant ratio `phi` fits.
fn envelope_error_db(y: &[f32], a: usize, len: usize, f0: f64, phi: f64, sr: f64) -> f64 {
    let mut d = Vec::new();
    let mut k = 1.0;
    while k * f0 < 4000.0 {
        let f = k * f0;
        if f >= 200.0 {
            d.push(20.0 * (amp_at(y, a, len, f, sr) / envelope(f / phi)).log10());
        }
        k += 1.0;
    }
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

fn rms_db(x: &[f32]) -> f64 {
    10.0 * (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64 + 1e-30).log10()
}

#[test]
fn fifth_and_octaves_are_in_tune_and_keep_the_formants() {
    for sr in [44100.0, 48000.0, 96000.0] {
        let x = voice(sr, |_| 150.0, 2.0, 5000.0, 0.5);
        for pitch in [7.0, 12.0, -12.0] {
            let mut m = shift(sr, &[("pitch", &pitch.to_string())]);
            let lat = m.latency();
            let y = process(&mut m, &x, 512);
            let (a, len) = (lat + (1.0 * sr) as usize, (0.4 * sr) as usize);
            let want = 150.0 * 2f64.powf(pitch / 12.0);
            let got = f0_of(&y, a, len, sr);
            assert!(cents(got, want).abs() < 3.0, "{sr} Hz, pitch {pitch}: f0 {got:.2} Hz, want {want:.2}");
            let kept = envelope_error_db(&y, a, len, want, 1.0, sr);
            eprintln!("{sr} Hz, pitch {pitch}: f0 error {:.2} c, envelope {kept:.2} dB rms", cents(got, want));
            assert!(kept < 3.0, "{sr} Hz, pitch {pitch}: harmonics off the input's envelope by {kept:.2} dB rms");
        }
    }
}

#[test]
fn formant_moves_the_envelope_and_not_the_pitch() {
    let sr = 48000.0;
    let x = voice(sr, |_| 150.0, 2.0, 5000.0, 0.5);
    for (pitch, formant) in [(0.0, -3.0), (0.0, 3.0), (7.0, -3.0)] {
        let mut m = shift(sr, &[("pitch", &pitch.to_string()), ("formant", &formant.to_string())]);
        let lat = m.latency();
        let y = process(&mut m, &x, 512);
        let (a, len) = (lat + sr as usize, (0.4 * sr) as usize);
        let want = 150.0 * 2f64.powf(pitch / 12.0);
        let got = f0_of(&y, a, len, sr);
        assert!(cents(got, want).abs() < 3.0, "pitch {pitch} formant {formant}: f0 {got:.2} Hz, want {want:.2}");
        let phi = 2f64.powf(formant / 12.0);
        let (moved, kept) = (envelope_error_db(&y, a, len, want, phi, sr), envelope_error_db(&y, a, len, want, 1.0, sr));
        eprintln!("pitch {pitch} formant {formant}: f0 error {:.2} c, moved envelope {moved:.2} dB rms, input's {kept:.2}", cents(got, want));
        assert!(moved < 3.0 && moved + 1.5 < kept, "pitch {pitch} formant {formant}: envelope fits the moved one by {moved:.2} dB rms, the input's by {kept:.2}");
    }
}

#[test]
fn neutral_is_exact_on_a_voice() {
    // pitch 0 / formant 0 on a voiced signal: the grains sit on their own marks and add up to the
    // input; the shared test checks this on its (mostly unvoiced) programme only
    let sr = 48000.0;
    let x = voice(sr, |t| 140.0 * (1.0 + 0.03 * (2.0 * PI * 5.5 * t).sin()), 2.0, 8000.0, 0.5);
    let mut m = shift(sr, &[]);
    let lat = m.latency();
    let y = process(&mut m, &x, 333);
    let r = m.report();
    assert!(r["voiced_pct"].as_f64().unwrap() > 90.0, "the test voice should be voiced: {r}");
    for i in 0..x.len() - lat {
        assert_eq!(y[i + lat], x[i], "sample {i}");
    }
}

#[test]
fn noise_passes_unchanged_at_formant_0() {
    // nothing voiced: unvoiced stretches stay where they are and are not shifted
    let sr = 48000.0;
    let x = pult_testkit::signal::noise((2.0 * sr) as usize, 7, 0.3);
    let mut m = shift(sr, &[("pitch", "7")]);
    let lat = m.latency();
    let y = process(&mut m, &x, 256);
    assert_eq!(m.report()["grains"]["voiced"].as_u64(), Some(0));
    for i in 0..x.len() - lat {
        assert_eq!(y[i + lat], x[i], "sample {i}");
    }
}

#[test]
fn block_size_does_not_matter_on_a_voice() {
    let sr = 48000.0;
    let x = voice(sr, |t| 120.0 * 2f64.powf(t), 1.5, 8000.0, 0.5);
    let settings = [("pitch", "7"), ("formant", "-3")];
    let a = process(&mut shift(sr, &settings), &x, 1);
    let b = process(&mut shift(sr, &settings), &x, 4096);
    let c = run(&mut shift(sr, &settings), &[x.clone()], &[17, 300, 1, 2048]).remove(0);
    assert!(a == b && a == c, "output depends on the block size");
}

#[test]
fn latency_is_the_same_for_every_setting() {
    for sr in [44100.0, 48000.0, 96000.0] {
        let base = shift(sr, &[]).latency();
        let ms = 1000.0 * base as f64 / sr;
        eprintln!("{sr} Hz: latency {base} samples, {ms:.1} ms");
        assert!((90.0..130.0).contains(&ms), "{sr} Hz: latency {ms:.1} ms");
        for s in [[("pitch", "24"), ("formant", "-12")], [("pitch", "-24"), ("formant", "12")]] {
            let mut m = shift(sr, &s);
            assert_eq!(m.latency(), base);
            apply(&mut m, &[("pitch", "-7"), ("formant", "5")]);
            assert_eq!(m.latency(), base);
        }
    }
}

#[test]
fn level_follows_the_input() {
    // lib.rs::comp_gain was fitted on two sung takes (tools/fitgain.py); a clean synthetic voice
    // must land near the input's level as well, so a refit that breaks it shows here
    let sr = 48000.0;
    let x = voice(sr, |t| 150.0 * (1.0 + 0.02 * (2.0 * PI * 5.0 * t).sin()), 2.5, 5000.0, 0.5);
    let n = x.len();
    let ref_db = rms_db(&x[(0.3 * sr) as usize..n - (0.3 * sr) as usize]);
    for (pitch, formant) in [(7.0, 0.0), (12.0, 0.0), (-12.0, 0.0), (-7.0, 0.0), (0.0, -3.0), (0.0, 3.0), (7.0, -3.0)] {
        let mut m = shift(sr, &[("pitch", &pitch.to_string()), ("formant", &formant.to_string())]);
        let lat = m.latency();
        let y = process(&mut m, &x, 512);
        let d = rms_db(&y[lat + (0.3 * sr) as usize..lat + n - (0.3 * sr) as usize]) - ref_db;
        eprintln!("pitch {pitch} formant {formant}: level {d:+.2} dB");
        assert!(d.abs() < 2.0, "pitch {pitch} formant {formant}: level changes by {d:.2} dB");
    }
}

/// Peak, over 5 ms windows, of the energy above 10 kHz relative to the whole signal's RMS (dB):
/// the test voices have no harmonics up there, so this is what grain edges and clicks add.
fn top_burst_db(y: &[f32], sr: f64) -> f64 {
    let c = Coefs::highpass(10000.0, 0.7071, sr);
    let mut h = [Biquad::default(); 4];
    let hp: Vec<f64> = y.iter().map(|&v| h.iter_mut().fold(v as f64, |a, b| b.process(&c, a))).collect();
    let w = (0.005 * sr) as usize;
    let mut worst = f64::MIN;
    for k in (0..hp.len() - w).step_by(w) {
        let e = hp[k..k + w].iter().map(|v| v * v).sum::<f64>() / w as f64;
        worst = worst.max(10.0 * (e + 1e-30).log10());
    }
    worst - rms_db(y)
}

#[test]
fn no_clicks_when_pitch_moves() {
    let sr = 48000.0;
    // the voice glides an octave up and back; the pitch parameter sweeps 0 -> 12 -> -5 meanwhile
    let x = voice(sr, |t| 110.0 * 2f64.powf((PI * t / 3.0).sin()), 3.0, 5000.0, 0.5);
    let mut m = shift(sr, &[("pitch", "0")]);
    let mut y = x.clone();
    let specs = m.params();
    let ip = specs.iter().position(|s| s.id == "pitch").unwrap();
    for (b, chunk) in y.chunks_mut(256).enumerate() {
        let t = b as f64 * 256.0 / sr;
        let st = if t < 1.5 { 8.0 * t } else { 12.0 - 11.3 * (t - 1.5) };
        m.set(ip, specs[ip].quantize(st));
        m.process(&mut [chunk]);
    }
    let lat = m.latency();
    let top = top_burst_db(&y[lat..], sr);
    eprintln!("worst 5 ms above 10 kHz: {top:.1} dB (the input: {:.1} dB)", top_burst_db(&x, sr));
    // measured -94 dB (the input -94): the grains are smooth windows read at formant 0; a click
    // or a cut grain lands far above -70
    assert!(top < -70.0, "a 5 ms burst above 10 kHz at {top:.1} dB re the signal");
    assert_eq!(m.report()["late_samples"].as_u64(), Some(0));
}

#[test]
fn extremes_are_on_time_and_finite() {
    // the longest grains: a 70 Hz voice, formant -12 (grains twice as long); the densest: +24
    let sr = 48000.0;
    for (f0, pitch, formant) in [(70.0, -24.0, -12.0), (70.0, 24.0, -12.0), (70.0, 0.0, -12.0), (1000.0, 24.0, -12.0), (1000.0, -24.0, 12.0)] {
        let x = voice(sr, |t| f0 * (1.0 + 0.03 * (2.0 * PI * 5.0 * t).sin()), 2.0, 16000.0, 0.9);
        let mut m = shift(sr, &[("pitch", &pitch.to_string()), ("formant", &formant.to_string())]);
        let y = process(&mut m, &x, 128);
        let r = m.report();
        assert_eq!(r["late_samples"].as_u64(), Some(0), "{f0} Hz, pitch {pitch}, formant {formant}: {r}");
        assert!(r["grains"]["voiced"].as_u64().unwrap() > 0, "{f0} Hz voice not tracked: {r}");
        assert!(y.iter().all(|v| v.is_finite() && v.abs() < 8.0), "{f0} Hz, pitch {pitch}, formant {formant}: output out of range");
    }
}

#[test]
fn report_reads_the_voice() {
    let sr = 48000.0;
    let x = voice(sr, |_| 150.0, 2.0, 5000.0, 0.5);
    let mut m = shift(sr, &[("pitch", "7")]);
    process(&mut m, &x, 512);
    let r = m.report();
    assert!(r["voiced_pct"].as_f64().unwrap() > 90.0, "{r}");
    let med = r["f0_hz"]["median"].as_f64().unwrap();
    assert!(cents(med, 150.0).abs() < 10.0, "{r}");
    let out = r["out_f0_hz"].as_f64().unwrap();
    assert!(cents(out, 150.0 * 2f64.powf(7.0 / 12.0)).abs() < 10.0, "{r}");
    assert_eq!(r["late_samples"].as_u64(), Some(0));
    assert_eq!(r["jumps"].as_u64(), Some(0));
}
