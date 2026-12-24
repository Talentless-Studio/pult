//! What the vocoder promises: the bank, the level, the times, the carriers, the switches.
use pult_core::Module;
use pult_testkit::{apply, run, run_keyed, set_defaults, signal};
use pult_vocoder::Vocoder;
use std::f64::consts::PI;

fn vocoder(settings: &[(&str, &str)], sr: f64) -> Vocoder {
    let mut m = Vocoder::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

fn rms_db(x: &[f32]) -> f64 {
    let p = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    10.0 * p.max(1e-30).log10()
}

/// Power in [lo, hi) Hz by a plain DFT over the given bins (fine for test lengths).
fn band_db(x: &[f32], sr: f64, lo: f64, hi: f64) -> f64 {
    let n = x.len();
    let (k0, k1) = ((lo * n as f64 / sr).ceil() as usize, (hi * n as f64 / sr).floor() as usize);
    let mut p = 0.0;
    for k in k0..=k1.max(k0) {
        let (mut re, mut im) = (0.0, 0.0);
        let w = 2.0 * PI * k as f64 / n as f64;
        for (i, v) in x.iter().enumerate() {
            let a = w * i as f64;
            re += *v as f64 * a.cos();
            im -= *v as f64 * a.sin();
        }
        p += re * re + im * im;
    }
    10.0 * (p / (n as f64).powi(2)).max(1e-30).log10()
}

/// Third-octave levels via Goertzel-free FFT-less averaging: band-pass by DFT on a short window
/// is too slow for long signals, so: mean of several 4096-sample frames.
fn third_octaves(x: &[f32], sr: f64, centres: &[f64]) -> Vec<f64> {
    let frame = 4096;
    let frames: Vec<&[f32]> = x.chunks_exact(frame).skip(2).take(6).collect();
    centres
        .iter()
        .map(|c| {
            let (lo, hi) = (c / 2f64.powf(1.0 / 6.0), c * 2f64.powf(1.0 / 6.0));
            let p: f64 = frames.iter().map(|f| 10f64.powf(band_db(f, sr, lo, hi) / 10.0)).sum::<f64>() / frames.len() as f64;
            10.0 * p.log10()
        })
        .collect()
}

/// A harmonic tone like a sung vowel: 30 partials of f0 with a 1/k tilt and a formant bump
/// around 700 Hz.
fn vowel(sr: f64, f0: f64, seconds: f64, amp: f64) -> Vec<f32> {
    let n = (sr * seconds) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let mut s = 0.0;
            for k in 1..=30 {
                let f = f0 * k as f64;
                if f > 0.45 * sr {
                    break;
                }
                let formant = 1.0 + 3.0 * (-((f / 700.0).ln()).powi(2) * 4.0).exp();
                s += formant / k as f64 * (2.0 * PI * f * t + k as f64).sin();
            }
            (amp * s * 0.25) as f32
        })
        .collect()
}

/// The period (in samples): the first lag in [min, max] whose normalized autocorrelation is a
/// local maximum within 10 % of the highest (a whole-sample lag near 2 periods can correlate a
/// little better than one near the period itself), refined by a parabola.
fn period(x: &[f32], min: usize, max: usize) -> f64 {
    let m = x.len() - max - 1;
    let corr = |lag: usize| -> f64 { (0..m).map(|i| x[i] as f64 * x[i + lag] as f64).sum() };
    let r: Vec<f64> = (min - 1..=max + 1)
        .map(|lag| corr(lag) / ((0..m).map(|i| (x[i + lag] as f64).powi(2)).sum::<f64>()).max(1e-20).sqrt())
        .collect();
    let top = r.iter().cloned().fold(f64::MIN, f64::max);
    let j = (1..r.len() - 1).find(|&j| r[j] >= r[j - 1] && r[j] >= r[j + 1] && r[j] >= 0.9 * top).unwrap();
    let lag = min - 1 + j;
    let (a, b, c) = (corr(lag - 1), corr(lag), corr(lag + 1));
    let den = a - 2.0 * b + c;
    lag as f64 + if den.abs() > 1e-20 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 }
}

#[test]
fn flat_noise_in_flat_noise_out_at_the_inputs_level() {
    // white noise as voice and as carrier: the wet output is flat within the band range and has the
    // input's level there (WET_CAL, SECTION_Q and the alternating signs all show up here)
    for bands in ["4", "8", "12", "16", "24", "32", "48"] {
        let sr = 48000.0;
        let x = signal::noise(sr as usize * 2, 3, 0.3);
        let key = signal::noise(sr as usize * 2, 9, 0.2);
        let mut m = vocoder(&[("key", "ext"), ("mix", "100"), ("bands", bands), ("noise", "0")], sr);
        let y = run_keyed(&mut m, &[x.clone()], Some(&[key]), &[512]);
        let centres: Vec<f64> = (0..13).map(|i| 250.0 * 2f64.powf(i as f64 / 3.0)).collect(); // 250 .. 4 kHz
        let a = third_octaves(&x, sr, &centres);
        let b = third_octaves(&y[0], sr, &centres);
        let d: Vec<f64> = a.iter().zip(&b).map(|(a, b)| b - a).collect();
        let (lo, hi) = (d.iter().cloned().fold(f64::MAX, f64::min), d.iter().cloned().fold(f64::MIN, f64::max));
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        println!("{bands} bands: mean {mean:+.2} dB, {d:.1?}");
        assert!(hi - lo < 2.6, "{bands} bands: output minus input per third octave {d:.1?}");
        // the band followers ride over a noisy band's mean (WET_CAL): +2.5 dB at 4 bands, +0.2 at 48
        assert!(mean > -0.5 && mean < 3.0, "{bands} bands: the wet level is {mean:+.2} dB off the input's ({d:.1?})");
    }
}

#[test]
fn the_wet_signal_has_the_voices_level() {
    // a sung vowel (harmonic, steady): the wet signal at the default 16 bands within 1 dB of the
    // input (what makes mix=25 "about 8 dB under the voice")
    for key in ["follow", "chord"] {
        let sr = 48000.0;
        let mut m = vocoder(&[("key", key), ("mix", "100")], sr);
        run(&mut m, &[vowel(sr, 150.0, 2.0, 0.5)], &[512]);
        let d = m.report()["wet_vs_in_db"].as_f64().unwrap();
        assert!(d.abs() < 1.0, "{key}: wet against input {d:+.2} dB");
    }
}

#[test]
fn a_band_stays_a_band() {
    // a sine in the voice opens its own band; one octave away the output is >= 18 dB down, two
    // octaves >= 30 dB (two sections of 12 dB/oct skirts in analysis)
    let sr = 48000.0;
    let x = signal::sine(sr, 1000.0, 2.0, 0.3);
    let key = signal::noise(x.len(), 9, 0.3);
    let mut m = vocoder(&[("key", "ext"), ("mix", "100"), ("bands", "16"), ("noise", "0")], sr);
    let y = run_keyed(&mut m, &[x], Some(&[key]), &[512]);
    let y = &y[0][24000..];
    let at = |f: f64| band_db(&y[..16384], sr, f / 2f64.powf(1.0 / 6.0), f * 2f64.powf(1.0 / 6.0));
    let centre = at(1000.0);
    let downs: Vec<(f64, f64, f64)> = [(2000.0, 16.0), (500.0, 16.0), (4000.0, 30.0), (250.0, 30.0)].iter().map(|&(f, min)| (f, centre - at(f), min)).collect();
    for (f, down, min) in &downs {
        assert!(down >= min, "{f} Hz is only {down:.1} dB under the 1 kHz band ({downs:.1?})");
    }
}

/// (10..90 % rise of the output's envelope after a burst starts, ms; fall to -20 dB after it stops, ms)
fn burst_times(settings: &[(&str, &str)]) -> (f64, f64) {
    let sr = 48000.0;
    let n = sr as usize;
    // 1 kHz bursts in the voice (0.5 s on at 0.5 s), a 1 kHz sine as the carrier
    let x: Vec<f32> = (0..2 * n).map(|i| if i >= n / 2 && i < n { (0.3 * (2.0 * PI * 1000.0 * i as f64 / sr).sin()) as f32 } else { 0.0 }).collect();
    let key = signal::sine(sr, 1000.0, 2.0, 0.25);
    let mut s = settings.to_vec();
    s.extend([("key", "ext"), ("mix", "100"), ("noise", "0")]);
    let mut m = vocoder(&s, sr);
    let y = run_keyed(&mut m, &[x], Some(&[key]), &[256]);
    // envelope: RMS over one period (48 samples) x sqrt 2
    let env: Vec<f64> = (0..y[0].len() - 48).map(|i| (y[0][i..i + 48].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / 48.0 * 2.0).sqrt()).collect();
    let steady = env[n - 2000];
    let t10 = (n / 2..n).find(|&i| env[i] >= 0.1 * steady).unwrap();
    let t90 = (n / 2..n).find(|&i| env[i] >= 0.9 * steady).unwrap();
    let t20 = (n..2 * n - 48).find(|&i| env[i] <= 0.1 * steady).unwrap();
    // the 48-sample window itself adds ~1 ms on each edge: compare against the window's centre
    ((t90 - t10) as f64 / sr * 1000.0, (t20 as f64 - 24.0 - n as f64) / sr * 1000.0)
}

#[test]
fn attack_and_release_are_the_times_they_say() {
    // ReaVocode's own times (NOTES.md: 10-90 % in 8 ms, -20 dB in 9-10 ms) at attack=8 release=10;
    // the band filter at 1 kHz adds about 1-2 ms
    for (att, rel) in [(8.0, 10.0), (2.0, 100.0), (20.0, 300.0)] {
        let (a, r) = burst_times(&[("attack", &format!("{att}")), ("release", &format!("{rel}"))]);
        println!("attack {att} release {rel}: rise {a:.2} ms, fall 20 dB {r:.2} ms");
        assert!(a >= 0.8 * att && a <= att + 4.5, "attack {att}: the output rises 10-90 % in {a:.2} ms");
        assert!(r >= 0.9 * rel && r <= rel + 3.0, "release {rel}: the output falls 20 dB in {r:.2} ms");
    }
}

#[test]
fn level_follows_the_voice_not_the_carrier() {
    let sr = 48000.0;
    let level = |voice_amp: f32, key_amp: f32, flatten: &str| {
        let x = signal::noise(sr as usize, 3, voice_amp);
        let key = signal::noise(sr as usize, 9, key_amp);
        let mut m = vocoder(&[("key", "ext"), ("mix", "100"), ("noise", "0"), ("flatten", flatten)], sr);
        rms_db(&run_keyed(&mut m, &[x], Some(&[key]), &[512])[0][12000..])
    };
    for flatten in ["100", "0"] {
        // linear in the voice
        let d = level(0.3, 0.3, flatten) - level(0.03, 0.3, flatten);
        assert!((d - 20.0).abs() < 0.3, "flatten {flatten}: 20 dB less voice gives {d:.2} dB less output");
        // the carrier's level does not matter...
        let d = level(0.3, 0.5, flatten) - level(0.3, 0.02, flatten);
        assert!(d.abs() < 0.3, "flatten {flatten}: a carrier 28 dB quieter changes the output by {d:.2} dB");
        // ...until it is under the floor (-50 dBFS in range): then the output falls with it
        let d = level(0.3, 0.02, flatten) - level(0.3, 0.0002, flatten);
        assert!(d > 12.0, "flatten {flatten}: a carrier at -77 dBFS is only {d:.2} dB quieter than one at -37");
    }
}

#[test]
fn flatten_zero_keeps_the_carriers_tone() {
    // a carrier darker than white noise. Flatten 100: the output has the voice's tone. Flatten 0:
    // the band levels multiply (ReaVocode's way): in third octaves the output's tilt is the
    // voice's plus the carrier's
    let sr = 48000.0;
    let n = sr as usize * 2;
    let lowp = signal::noise(n, 9, 0.3);
    let mut key = vec![0.0f32; n];
    // a one-pole low-pass at 600 Hz: about -14 dB at 3 kHz against 300 Hz
    let a = 1.0 - (-2.0 * PI * 600.0 / sr).exp();
    let mut s = 0.0;
    for i in 0..n {
        s += (lowp[i] as f64 - s) * a;
        key[i] = s as f32;
    }
    let x = signal::noise(n, 3, 0.3);
    let tilt = |flatten: &str| {
        let mut m = vocoder(&[("key", "ext"), ("mix", "100"), ("noise", "0"), ("flatten", flatten)], sr);
        let y = run_keyed(&mut m, &[x.clone()], Some(&[key.clone()]), &[512]);
        let t = third_octaves(&y[0], sr, &[300.0, 3000.0]);
        t[0] - t[1]
    };
    let carrier = {
        let t = third_octaves(&key, sr, &[300.0, 3000.0]);
        t[0] - t[1]
    };
    let voice = {
        let t = third_octaves(&x, sr, &[300.0, 3000.0]);
        t[0] - t[1]
    };
    let (keep, flat) = (tilt("0"), tilt("100"));
    assert!((keep - (voice + carrier)).abs() < 2.0, "flatten 0: output tilt {keep:.1} dB, voice {voice:.1} + carrier {carrier:.1}");
    assert!((flat - voice).abs() < 1.5, "flatten 100: output tilt {flat:.1} dB, the voice's {voice:.1}");
}

#[test]
fn follow_sings_the_voices_note() {
    for sr in [44100.0, 48000.0, 96000.0] {
        for (f0, settings, want_hz, note) in [
            (220.0, vec![], 220.0, "A3"),
            (226.0, vec![], 220.0, "A3"),                            // 47 cents sharp: snapped to A3
            (226.0, vec![("snap", "off")], 226.0, "A3"),              // as sung
            (220.0, vec![("transpose", "7")], 329.63, "A3"),          // a fifth up
            (130.81, vec![("transpose", "-12")], 65.41, "C3"),        // an octave down
            (220.0, vec![("tune", "-35")], 220.0 * 2f64.powf(-0.35 / 12.0), "A3"), // the record's tuning
        ] {
            let x = vowel(sr, f0, 1.5, 0.5);
            let mut s = settings.clone();
            s.extend([("mix", "100"), ("noise", "0"), ("glide", "5")]);
            let mut m = vocoder(&s, sr);
            let y = run(&mut m, &[x], &[512]);
            let tail = &y[0][(sr * 1.0) as usize..(sr * 1.2) as usize];
            let p = period(tail, (sr / 400.0) as usize, (sr / 50.0) as usize);
            let hz = sr / p;
            assert!((12.0 * (hz / want_hz).log2()).abs() < 0.1, "{sr} Hz, voice {f0} Hz {settings:?}: the carrier sings {hz:.2} Hz, want {want_hz:.2}");
            let r = m.report();
            assert_eq!(r["pitch"]["median_note"], note, "{sr} Hz, voice {f0}: {}", r["pitch"]);
            assert!(r["pitch"]["voiced_pct"].as_f64().unwrap() > 90.0, "{}", r["pitch"]);
        }
    }
}

#[test]
fn follow_catches_a_new_note_within_40_ms() {
    let sr = 48000.0;
    let mut x = vowel(sr, 220.0, 1.0, 0.5);
    x.extend(vowel(sr, 330.0, 0.5, 0.5));
    let mut m = vocoder(&[("mix", "100"), ("noise", "0"), ("glide", "5")], sr);
    let y = run(&mut m, &[x], &[512]);
    // 40 ms after the change the carrier is on E4 (329.6 Hz)
    let w = &y[0][(sr * 1.04) as usize..(sr * 1.07) as usize];
    let hz = sr / period(w, (sr / 450.0) as usize, (sr / 150.0) as usize);
    assert!((12.0 * (hz / 329.63).log2()).abs() < 0.25, "40 ms after 220 -> 330 Hz the carrier is at {hz:.1} Hz");
}

#[test]
fn chord_carrier_plays_its_notes() {
    let sr = 48000.0;
    let x = signal::noise(sr as usize * 2, 3, 0.3);
    for (tune, k) in [("0", 1.0), ("50", 2f64.powf(0.5 / 12.0))] {
        // slow band envelopes: the partials stay lines (a fast envelope on noise spreads them)
        let mut m = vocoder(&[("key", "chord"), ("root", "c"), ("octave", "3"), ("chord", "major"), ("tune", tune), ("mix", "100"), ("noise", "0"), ("attack", "50"), ("release", "1000")], sr);
        let y = run(&mut m, &[x.clone()], &[512]);
        let seg = &y[0][24000..24000 + 32768];
        for (hz, gap) in [(130.81, 147.83), (164.81, 180.4), (196.0, 213.0)] {
            let on = band_db(seg, sr, hz * k - 1.5, hz * k + 1.5);
            let off = band_db(seg, sr, gap * k - 1.5, gap * k + 1.5);
            assert!(on - off > 12.0, "tune {tune}: no partial at {:.2} Hz ({on:.1} vs {off:.1} dB)", hz * k);
        }
        let r = m.report();
        assert_eq!(r["notes"], serde_json::json!(["C3", "E3", "G3"]));
        let hz0 = r["notes_hz"][0].as_f64().unwrap();
        assert!((hz0 - 130.81 * k).abs() < 0.02, "{hz0}");
    }
}

/// s-like: noise high-passed (two one-pole stages at 5 kHz)
fn hiss(sr: f64, seconds: f64, amp: f32) -> Vec<f32> {
    let raw = signal::noise((sr * seconds) as usize, 21, amp);
    let a = (-2.0 * PI * 5000.0 / sr).exp();
    let (mut l1, mut l2) = (0.0, 0.0);
    raw.iter()
        .map(|v| {
            let v = *v as f64;
            l1 = l1 * a + v * (1.0 - a);
            let h1 = v - l1;
            l2 = l2 * a + h1 * (1.0 - a);
            (h1 - l2) as f32
        })
        .collect()
}

#[test]
fn consonants_hiss_instead_of_buzzing() {
    let sr = 48000.0;
    // the detector: a vowel is voiced, an s is not
    let mut m = vocoder(&[("key", "chord")], sr);
    run(&mut m, &[vowel(sr, 150.0, 1.0, 0.5)], &[512]);
    let u = m.report()["unvoiced_pct"].as_f64().unwrap();
    assert!(u < 2.0, "a vowel counts as unvoiced {u} % of the time");
    let mut m = vocoder(&[("key", "chord")], sr);
    run(&mut m, &[hiss(sr, 1.0, 0.5)], &[512]);
    let u = m.report()["unvoiced_pct"].as_f64().unwrap();
    assert!(u > 95.0, "an s counts as unvoiced only {u} % of the time");
    // the output on an s: with noise=0 the A2 saw's harmonics (every 110 Hz) stand out over the
    // gaps between them in 4-6 kHz; with noise=100 the band is noise (no comb)
    let comb = |noise: &str| {
        let mut m = vocoder(&[("key", "chord"), ("root", "a"), ("octave", "2"), ("mix", "100"), ("noise", noise)], sr);
        let y = run(&mut m, &[hiss(sr, 1.0, 0.5)], &[512]);
        let seg = &y[0][12000..12000 + 16384];
        let (mut on, mut off) = (0.0, 0.0);
        for h in 37..54 {
            let f = 110.0 * h as f64;
            on += 10f64.powf(band_db(seg, sr, f - 8.0, f + 8.0) / 10.0);
            off += 10f64.powf(band_db(seg, sr, f + 47.0, f + 63.0) / 10.0);
        }
        10.0 * (on / off).log10()
    };
    let (buzz, hissy) = (comb("0"), comb("100"));
    assert!(buzz > 15.0, "noise=0 on an s: harmonics only {buzz:.1} dB over the gaps");
    assert!(hissy < 3.0, "noise=100 on an s: harmonics still {hissy:.1} dB over the gaps");
}

#[test]
fn formant_moves_the_tone() {
    let sr = 48000.0;
    let n = sr as usize * 2;
    // a voice with its energy around 1 kHz (noise through a resonance), a noise carrier
    let raw = signal::noise(n, 3, 0.5);
    let mut x = vec![0.0f32; n];
    let (r, w) = (0.995f64, 2.0 * PI * 1000.0 / sr);
    let (mut y1, mut y2) = (0.0, 0.0);
    for i in 0..n {
        let y = raw[i] as f64 * 0.01 + 2.0 * r * w.cos() * y1 - r * r * y2;
        y2 = y1;
        y1 = y;
        x[i] = y as f32;
    }
    let key = signal::noise(n, 9, 0.3);
    let centres: Vec<f64> = (0..19).map(|i| 250.0 * 2f64.powf(i as f64 / 3.0)).collect();
    let peak_at = |formant: &str| {
        let mut m = vocoder(&[("key", "ext"), ("mix", "100"), ("noise", "0"), ("bands", "24"), ("formant", formant)], sr);
        let y = run_keyed(&mut m, &[x.clone()], Some(&[key.clone()]), &[512]);
        let t = third_octaves(&y[0], sr, &centres);
        let i = (0..t.len()).max_by(|a, b| t[*a].partial_cmp(&t[*b]).unwrap()).unwrap();
        centres[i]
    };
    assert!((peak_at("0") / 1000.0).log2().abs() < 0.2);
    assert!((peak_at("12") / 2000.0).log2().abs() < 0.2, "formant +12: peak at {}", peak_at("12"));
    assert!((peak_at("-12") / 500.0).log2().abs() < 0.2, "formant -12: peak at {}", peak_at("-12"));
}

#[test]
fn ext_without_a_key_is_silent_and_says_so() {
    let sr = 48000.0;
    let x = vowel(sr, 200.0, 1.0, 0.5);
    let mut m = vocoder(&[("key", "ext"), ("mix", "100")], sr);
    let y = run(&mut m, &[x.clone()], &[512]);
    assert!(y[0].iter().all(|v| *v == 0.0), "key=ext and no key: the wet signal must be silence");
    assert_eq!(m.report()["key"], "missing");
    let mut m = vocoder(&[("key", "ext"), ("mix", "100")], sr);
    run_keyed(&mut m, &[x.clone()], Some(&[signal::noise(x.len(), 9, 0.3)]), &[512]);
    assert_eq!(m.report()["key"], "ext");
    // mix is equal-power: at 50 % the dry is at -3.01 dB (and the wet is silent here)
    let mut m = vocoder(&[("key", "ext"), ("mix", "50")], sr);
    let y = run(&mut m, &[x.clone()], &[512]);
    let g = y[0][1000] as f64 / x[1000] as f64;
    assert!((20.0 * g.log10() + 3.0103).abs() < 0.01, "dry at mix 50: {:.3} dB", 20.0 * g.log10());
}

#[test]
fn a_huge_carrier_stays_bounded() {
    // the carrier jumps from silence to +120 dBFS: the output stays within a few dB of the voice
    let sr = 48000.0;
    let n = sr as usize;
    let x = signal::noise(n, 3, 0.5);
    let key: Vec<f32> = (0..n).map(|i| if (i / 4000) % 2 == 1 { if i % 2 == 0 { 1e6 } else { -1e6 } } else { 0.0 }).collect();
    let mut m = vocoder(&[("key", "ext"), ("mix", "100")], sr);
    let y = run_keyed(&mut m, &[x], Some(&[key]), &[64]);
    let peak = y[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak < 4.0, "a +120 dBFS carrier gives a peak of {peak}");
}

/// Largest sample-to-sample step in [a, b).
fn max_step(y: &[f32], a: usize, b: usize) -> f64 {
    (a.max(1)..b).map(|i| (y[i] as f64 - y[i - 1] as f64).abs()).fold(0.0, f64::max)
}

#[test]
fn switches_while_running_do_not_click() {
    let sr = 48000.0;
    let x = vowel(sr, 150.0, 3.0, 0.5);
    for (id, to) in [("key", "chord"), ("key", "noise"), ("bands", "24"), ("lo", "300"), ("hi", "4000"), ("chord", "maj7"), ("root", "f"), ("formant", "-8"), ("mix", "0"), ("flatten", "0")] {
        let mut m = vocoder(&[("mix", "100"), ("key", "follow")], sr);
        let specs = m.params();
        let i = specs.iter().position(|s| s.id == id).unwrap();
        let mut y = x.clone();
        let half = y.len() / 2;
        {
            let (a, b) = y.split_at_mut(half);
            m.process(&mut [a]);
            m.set(i, specs[i].parse(to).unwrap());
            m.process(&mut [b]);
        }
        let around = max_step(&y, half - 2400, half + 2400);
        let before = max_step(&y, half - 24000, half - 2400);
        let after = max_step(&y, half + 2400, half + 24000);
        assert!(around <= 1.5 * before.max(after), "{id}={to}: a step of {around:.4} around the change (before {before:.4}, after {after:.4})");
    }
}

#[test]
fn settings_before_audio_apply_at_once() {
    // no fade from the defaults: a render that starts with key=chord bands=24 is the same whether
    // the settings came before or after prepare
    let sr = 48000.0;
    let x = vowel(sr, 150.0, 0.5, 0.5);
    let settings = [("key", "chord"), ("bands", "24"), ("formant", "-3"), ("mix", "100")];
    let a = run(&mut vocoder(&settings, sr), &[x.clone()], &[512]);
    let mut m = Vocoder::new();
    set_defaults(&mut m);
    m.prepare(sr, 1);
    apply(&mut m, &settings);
    let b = run(&mut m, &[x], &[512]);
    assert!(a[0] == b[0], "settings made after prepare but before audio take a different path");
}

#[test]
fn the_report_counts_time() {
    // 1 s of a vowel, then 1 s of silence: active half the time
    let sr = 48000.0;
    let mut x = vowel(sr, 150.0, 1.0, 0.5);
    x.extend(vec![0.0; sr as usize]);
    let mut m = vocoder(&[("key", "chord")], sr);
    run(&mut m, &[x], &[512]);
    let r = m.report();
    let a = r["active_pct"].as_f64().unwrap();
    // the level follower's release adds ~60 ms of the vowel's tail (50 dB down to -60 dBFS)
    assert!(a > 49.0 && a < 55.0, "active {a} % of a half-silent signal");
    assert_eq!(r["carrier"], "chord");
    assert_eq!(r["key"], "internal");
    assert_eq!(r["bands_hz"].as_array().unwrap().len(), 16);
    m.clear_report();
    assert_eq!(m.report()["active_pct"], 0.0);
}
