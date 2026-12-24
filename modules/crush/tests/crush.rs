//! The crusher's own laws: what the hold adds (the images of the voice around multiples of the
//! rate, at the sinc law of a centred zero-order hold, in phase with the dry), what it must not
//! add (fold-back from above the host's Nyquist), the bit grid, the smoothing corner, the mix,
//! the report, and switches without clicks.
use pult_core::Module;
use pult_crush::{smooth_corner, Crush};
use serde_json::Value;
use std::f64::consts::PI;

fn make(sr: f64, settings: &[(&str, f64)]) -> Crush {
    let mut m = Crush::new();
    set(&mut m, settings);
    m.prepare(sr, 1);
    m
}

fn set(m: &mut Crush, settings: &[(&str, f64)]) {
    let specs = m.params();
    for (id, v) in settings {
        let i = specs.iter().position(|s| s.id == *id).unwrap_or_else(|| panic!("no parameter {id}"));
        m.set(i, specs[i].quantize(*v));
    }
}

/// Output aligned with the input (the latency dropped), and the report.
fn render(sr: f64, settings: &[(&str, f64)], x: &[f32]) -> (Vec<f32>, Value) {
    let mut m = make(sr, settings);
    let lat = m.latency();
    let mut buf: Vec<f32> = x.iter().copied().chain(std::iter::repeat(0.0).take(lat)).collect();
    for block in buf.chunks_mut(512) {
        m.process(&mut [block]);
    }
    (buf[lat..].to_vec(), m.report())
}

fn sine(sr: f64, f: f64, seconds: f64, a: f64) -> Vec<f32> {
    (0..(sr * seconds) as usize).map(|i| (a * (2.0 * PI * f * i as f64 / sr).sin()) as f32).collect()
}

/// Amplitude and phase (radians, of a sine) of the component at exactly `f`, over x[from..to]
/// (Blackman-Harris window: leakage below -92 dB more than 4 bins away).
fn component(x: &[f32], sr: f64, f: f64, from: usize, to: usize) -> (f64, f64) {
    let n = to - from;
    let (mut re, mut im, mut wsum) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        let w = 0.35875 - 0.48829 * (2.0 * PI * t).cos() + 0.14128 * (4.0 * PI * t).cos() - 0.01168 * (6.0 * PI * t).cos();
        let ph = 2.0 * PI * f * (from + i) as f64 / sr;
        re += x[from + i] as f64 * w * ph.cos();
        im += x[from + i] as f64 * w * ph.sin();
        wsum += w;
    }
    // a sine a*sin(wt + p) gives im = a/2 cos(p) W, re = a/2 sin(p) W
    (2.0 * re.hypot(im) / wsum, re.atan2(im))
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

#[test]
fn hold_law_images_at_every_rate() {
    // a centred zero-order hold at R of a sine f0: components at kR +- f0 with amplitude
    // |sinc(f / R)|, the baseband one in phase with the input (an uncentred hold lags it by
    // pi f0 / R = 41 degrees here)
    let (f0, rate, a) = (1000.0, 4364.0, 0.5);
    for sr in [44100.0, 48000.0, 96000.0] {
        let x = sine(sr, f0, 1.5, a);
        let (y, _) = render(sr, &[("rate", rate)], &x);
        let (from, to) = ((0.2 * sr) as usize, (1.4 * sr) as usize);
        let (amp, ph) = component(&y, sr, f0, from, to);
        let (_, ph_in) = component(&x, sr, f0, from, to);
        let want = db(sinc(f0 / rate));
        assert!((db(amp / a) - want).abs() < 0.05, "{sr} Hz: baseband {:.3} dB, the hold law says {want:.3}", db(amp / a));
        let lag = (ph - ph_in + 3.0 * PI).rem_euclid(2.0 * PI) - PI;
        assert!(lag.abs().to_degrees() < 0.5, "{sr} Hz: the crushed copy is {:.2} degrees off the dry (the hold is not centred)", lag.to_degrees());
        for f in [rate - f0, rate + f0, 2.0 * rate - f0, 2.0 * rate + f0, 3.0 * rate - f0] {
            let (amp, _) = component(&y, sr, f, from, to);
            let want = db(sinc(f / rate).abs());
            println!("{sr} Hz: image {f} Hz {:.2} dB (law {want:.2})", db(amp / a));
            assert!((db(amp / a) - want).abs() < 0.1, "{sr} Hz: image at {f} Hz is {:.2} dB, the hold law says {want:.2}", db(amp / a));
        }
    }
}

#[test]
fn folding_stays_out() {
    // 4364 Hz at 44.1 kHz is 10.1 host samples per held sample: a hold snapped to the host grid
    // puts the images above 22.05 kHz back into the audio band (and jitters); ours must not.
    // The aliases of k R +- f0 above the Nyquist land at fs - (k R +- f0).
    let (sr, f0, rate, a) = (44100.0, 1000.0, 4364.0, 0.5);
    let x = sine(sr, f0, 1.5, a);
    let (y, _) = render(sr, &[("rate", rate)], &x);
    let (from, to) = ((0.2 * sr) as usize, (1.4 * sr) as usize);
    let mut worst = f64::MIN;
    for k in 5..=12 {
        for f in [k as f64 * rate - f0, k as f64 * rate + f0] {
            if f <= sr / 2.0 {
                continue;
            }
            let alias = (sr - f).abs();
            // only the aliases that land under 18 kHz and away from a real image
            if alias > 18000.0 || (1..=5).any(|j| ((j as f64 * rate - f0) - alias).abs() < 30.0 || ((j as f64 * rate + f0) - alias).abs() < 30.0) || (alias - f0).abs() < 30.0 {
                continue;
            }
            let (amp, _) = component(&y, sr, alias, from, to);
            let grid = db(sinc(f / rate).abs());
            println!("alias of {f} Hz at {alias} Hz: {:.1} dB (a grid crusher: about {grid:.1})", db(amp / a));
            worst = worst.max(db(amp / a));
        }
    }
    assert!(worst < -75.0, "fold-back reaches {worst:.1} dB under the input");
}

#[test]
fn bits_are_a_mid_tread_grid() {
    let sr = 48000.0;
    let x: Vec<f32> = pult_testkit::signal::noise(48000, 7, 0.5);
    let (y, report) = render(sr, &[("bits", 8.0)], &x);
    for (i, (&o, &v)) in y.iter().zip(&x).enumerate() {
        let want = ((v as f64 * 128.0).round() / 128.0) as f32;
        assert_eq!(o, want, "sample {i}: {o} is not {v} on the 8-bit grid ({want})");
    }
    assert_eq!(report["bits"], 8.0);
    assert_eq!(report["rate_hz"], "off");
    // silence stays silence
    let (y, _) = render(sr, &[("bits", 3.0)], &vec![0.0; 4800]);
    assert!(y.iter().all(|&v| v == 0.0));
    // 16 bits on a moving signal: the error is uniform, step / sqrt(12) RMS
    let (y, report) = render(sr, &[("bits", 16.0)], &x);
    let err: f64 = y.iter().zip(&x).map(|(&o, &v)| (o as f64 - v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let want = 20.0 * (2f64.powi(-15) / 12f64.sqrt()).log10();
    assert!((10.0 * err.log10() - want).abs() < 0.3, "16-bit error {:.2} dBFS, uniform law {want:.2}", 10.0 * err.log10());
    assert!((report["added_db"].as_f64().unwrap() - want).abs() < 0.3, "{report}");
}

#[test]
fn smoothing_corner_follows_the_rate() {
    // smooth=100: a 12 dB/octave Butterworth at rate / 2 (bilinear, prewarped)
    let (sr, f0, rate, a) = (48000.0, 1000.0, 4000.0, 0.5);
    for (smooth, corner) in [(100.0, 2000.0), (80.0, 4000.0), (40.0, 16000.0), (0.0, 64000.0)] {
        assert!((smooth_corner(rate, smooth) - corner).abs() < 1e-9, "smooth={smooth}: corner {}", smooth_corner(rate, smooth));
    }
    let x = sine(sr, f0, 1.5, a);
    let (raw, _) = render(sr, &[("rate", rate)], &x);
    let (smooth, report) = render(sr, &[("rate", rate), ("smooth", 100.0)], &x);
    assert_eq!(report["smooth_hz"], 2000.0);
    let (from, to) = ((0.2 * sr) as usize, (1.4 * sr) as usize);
    for f in [f0, rate - f0, rate + f0] {
        let got = db(component(&smooth, sr, f, from, to).0 / component(&raw, sr, f, from, to).0);
        let ratio = (PI * f / sr).tan() / (PI * 2000.0 / sr).tan();
        let want = -10.0 * (1.0 + ratio.powi(4)).log10();
        assert!((got - want).abs() < 0.05, "{f} Hz: smoothing takes {got:.2} dB, a Butterworth at 2 kHz {want:.2}");
    }
    // the corner never goes above 0.45 of the host rate
    let (_, report) = render(44100.0, &[("rate", 20000.0), ("smooth", 10.0)], &x);
    assert_eq!(report["smooth_hz"], 19845.0);
}

#[test]
fn mix_out_and_what_was_added() {
    let sr = 48000.0;
    let x = pult_testkit::signal::programme(sr, 2.0, -6.0);
    let (wet, r100) = render(sr, &[("rate", 4364.0), ("bits", 10.0)], &x);
    let added: f64 = wet.iter().zip(&x).map(|(&y, &v)| (y as f64 - v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let input: f64 = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let report_added = r100["added_db"].as_f64().unwrap();
    // the report runs `latency` samples longer (zeros in, the last of the tail out)
    assert!((report_added - 10.0 * added.log10()).abs() < 0.05, "added_db {report_added}, measured {:.2}", 10.0 * added.log10());
    assert!((r100["added_rel_db"].as_f64().unwrap() - 10.0 * (added / input).log10()).abs() < 0.05, "{r100}");
    assert_eq!(r100["added_out_db"], r100["added_db"]);
    let (y, r) = render(sr, &[("rate", 4364.0), ("bits", 10.0), ("mix", 20.0), ("out", -6.0)], &x);
    let g = 10f64.powf(-6.0 / 20.0);
    for i in 0..x.len() {
        let want = g * (x[i] as f64 + 0.2 * (wet[i] as f64 - x[i] as f64));
        assert!((y[i] as f64 - want).abs() < 1e-6, "sample {i}: mix/out is not out * (dry + mix (wet - dry))");
    }
    assert_eq!(r["added_db"], r100["added_db"]);
    let want = report_added + db(0.2) - 6.0;
    assert!((r["added_out_db"].as_f64().unwrap() - want).abs() < 0.02, "added_out_db {} vs {want:.2}", r["added_out_db"]);
    // mix 0 is the dry signal, exactly
    let (y, _) = render(sr, &[("rate", 2000.0), ("bits", 4.0), ("smooth", 50.0), ("mix", 0.0)], &x);
    assert!(y == x, "mix=0 is not the dry signal");
}

#[test]
fn report_says_the_settings() {
    let x = sine(44100.0, 300.0, 0.2, 0.3);
    let (_, r) = render(44100.0, &[("rate", 4009.0)], &x);
    assert_eq!(r["rate_hz"], 4009.0);
    assert_eq!(r["hold_samples"], 11.0, "dBlue's Downsample 11 at 44.1 kHz: {r}");
    assert_eq!(r["bits"], "off");
    assert_eq!(r["smooth_hz"], "off");
    let (_, r) = render(48000.0, &[("rate", 4364.0)], &x);
    assert_eq!(r["hold_samples"], 10.999);
    let (y, r) = render(48000.0, &[("rate", 48000.0)], &x);
    assert_eq!(r["rate_hz"], "off");
    assert!(y == x, "rate at the top of the range is not off");
    let (_, r) = render(48000.0, &[("rate", 47999.0)], &x);
    assert!(r["added_db"].as_f64().unwrap() > -150.0, "just under the top the hold must work: {r}");
}

#[test]
fn latency_is_fixed() {
    for (sr, want) in [(44100.0, 145), (48000.0, 154), (96000.0, 274)] {
        let mut m = make(sr, &[]);
        assert_eq!(m.latency(), want, "{sr} Hz");
        set(&mut m, &[("rate", 200.0), ("bits", 4.0), ("smooth", 100.0)]);
        assert_eq!(m.latency(), want, "{sr} Hz: the latency moved with the settings");
    }
}

/// Largest sample-to-sample jump of y over a range.
fn max_jump(y: &[f32], from: usize, to: usize) -> f64 {
    (from.max(1)..to).map(|i| (y[i] as f64 - y[i - 1] as f64).abs()).fold(0.0, f64::max)
}

/// Largest jump of a steady render with these settings (after its start).
fn steady_jump(x: &[f32], settings: &[(&str, f64)]) -> f64 {
    let (y, _) = render(48000.0, settings, x);
    max_jump(&y, 4800, y.len() - 4800)
}

#[test]
fn switching_on_and_off_does_not_click() {
    // a mild setting (small steps) switched in and out on a low tone: a click would be a jump
    // larger than anything the steady signal does in any of the states the switch passes through
    let sr = 48000.0;
    let x = sine(sr, 150.0, 1.0, 0.5);
    let off = [("rate", 48000.0), ("bits", 24.0), ("smooth", 0.0)];
    let cases: [(&[(&str, f64)], &[(&str, f64)], &str); 3] = [
        (&[("rate", 20000.0)], &[], "rate"),
        (&[("bits", 12.0)], &[], "bits"),
        // on the way the hold and the smoothing fade at the same pace: the raw hold shows through
        (&[("smooth", 100.0), ("rate", 20000.0)], &[("rate", 20000.0)], "rate + smooth"),
    ];
    for (on, between, label) in cases {
        let mut m = make(sr, &[]);
        let mut y = x.clone();
        for (b, block) in y.chunks_mut(480).enumerate() {
            if b == 30 {
                set(&mut m, on);
            }
            if b == 70 {
                set(&mut m, &off);
            }
            m.process(&mut [block]);
        }
        let lat = m.latency();
        let mut steady = steady_jump(&x, &off).max(steady_jump(&x, on));
        if !between.is_empty() {
            steady = steady.max(steady_jump(&x, between));
        }
        let switch_on = max_jump(&y, 30 * 480 + lat - 50, 34 * 480 + lat);
        let switch_off = max_jump(&y, 70 * 480 + lat - 50, 74 * 480 + lat);
        println!("{label}: steady {steady:.5}, switching on {switch_on:.5}, off {switch_off:.5}");
        assert!(switch_on < 1.1 * steady && switch_off < 1.1 * steady, "{label}: switching jumps {switch_on:.4} / {switch_off:.4}, steady at most {steady:.4}");
    }
}

#[test]
fn settings_before_audio_apply_at_once() {
    // settings made after prepare and then a reset (a host loading a project) give the same
    // render as settings made before prepare: no glide from off at the start of a render
    let sr = 48000.0;
    let x = sine(sr, 1000.0, 0.3, 0.5);
    let settings = [("rate", 4364.0), ("bits", 6.0), ("smooth", 30.0), ("mix", 80.0), ("out", -3.0)];
    let (y, _) = render(sr, &settings, &x);
    let mut m = make(sr, &[]);
    set(&mut m, &settings);
    m.reset();
    let lat = m.latency();
    let mut z: Vec<f32> = x.iter().copied().chain(std::iter::repeat(0.0).take(lat)).collect();
    for block in z.chunks_mut(512) {
        m.process(&mut [block]);
    }
    assert!(y[..] == z[lat..], "a reset after the settings does not start where a fresh render starts");
    // without the reset the same settings glide in (the live case): different at the start only
    let mut m = make(sr, &[]);
    set(&mut m, &settings);
    let mut w: Vec<f32> = x.iter().copied().chain(std::iter::repeat(0.0).take(lat)).collect();
    for block in w.chunks_mut(512) {
        m.process(&mut [block]);
    }
    assert!(y[..480] != w[lat..lat + 480], "settings made while running should glide");
}
