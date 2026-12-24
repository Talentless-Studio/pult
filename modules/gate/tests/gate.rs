//! What a gate promises: the static curve, the times, hysteresis, look-ahead, no clicks, a linked
//! stereo image, exact unity above the threshold, and a report that tells where to put `thr`.
use pult_core::Module;
use pult_dsp::biquad::{Biquad, Coefs};
use pult_dsp::envelope::expander_gain_db;
use pult_gate::Gate;
use pult_testkit::{apply, run, set_defaults};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

fn gate(settings: &[(&str, &str)], channels: usize) -> Gate {
    let mut m = Gate::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(SR, channels);
    m
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

fn sine(freq: f64, seconds: f64, amp_db: f64) -> Vec<f32> {
    let a = 10f64.powf(amp_db / 20.0);
    (0..(SR * seconds) as usize).map(|i| (a * (2.0 * PI * freq * i as f64 / SR).sin()) as f32).collect()
}

/// A constant (DC) level that changes in steps: (seconds, dBFS). The detector must not high-pass it.
fn dc_steps(steps: &[(f64, f64)]) -> Vec<f32> {
    steps.iter().flat_map(|&(s, d)| std::iter::repeat(10f64.powf(d / 20.0) as f32).take((s * SR) as usize)).collect()
}

/// Gain per sample in dB of a DC signal through the module (latency taken out).
fn dc_gain(m: &mut Gate, x: &[f32]) -> Vec<f64> {
    let lat = m.latency();
    let mut input = x.to_vec();
    input.extend(std::iter::repeat(*x.last().unwrap()).take(lat));
    let y = run(m, &[input], &[256]);
    (0..x.len()).map(|i| db(y[0][i + lat] as f64 / x[i] as f64)).collect()
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

#[test]
fn static_curve_follows_the_formula() {
    // a 1 kHz sine held at each level; the gate closed (it starts closed and never reaches thr)
    for (ratio, knee, range) in [(2.0, 0.0, 20.0), (4.0, 6.0, 30.0), (100.0, 0.0, 12.0), (1.5, 12.0, 80.0)] {
        for level in [-70.0, -55.0, -48.0, -44.0, -41.0] {
            let settings = [("thr", "-40"), ("ratio", &*format!("{ratio}")), ("knee", &*format!("{knee}")), ("range", &*format!("{range}")), ("hyst", "0"), ("hold", "0"), ("lookahead", "0"), ("hpf", "0"), ("release", "5")];
            let mut m = gate(&settings, 1);
            let x = sine(1000.0, 0.6, level);
            let y = run(&mut m, &[x.clone()], &[512]);
            let tail = (0.4 * SR) as usize;
            let got = db(rms(&y[0][tail..]) / rms(&x[tail..]));
            let want = expander_gain_db(level, -40.0 - knee / 2.0, ratio, knee, range).min(0.0);
            assert!((got - want).abs() < 0.05, "ratio {ratio} knee {knee} range {range}, sine at {level} dBFS: gain {got:.3} dB, formula {want:.3}");
        }
    }
}

#[test]
fn peak_detector_reads_a_sine_by_its_peak() {
    // 10 ms release on a 1 kHz sine: the reading sags under 0.5 dB between crests
    let mut m = gate(&[("detector", "peak"), ("thr", "-40"), ("ratio", "2"), ("range", "40"), ("hyst", "0"), ("hold", "0"), ("lookahead", "0"), ("hpf", "0"), ("release", "5")], 1);
    let x = sine(1000.0, 0.6, -50.0);
    let y = run(&mut m, &[x.clone()], &[512]);
    let tail = (0.4 * SR) as usize;
    let got = db(rms(&y[0][tail..]) / rms(&x[tail..]));
    assert!((got + 10.0).abs() < 0.5, "peak detector, sine 10 dB under thr at ratio 2: {got:.2} dB (formula -10)");
}

#[test]
fn exact_unity_above_the_threshold() {
    for detector in ["rms", "peak"] {
        let mut m = gate(&[("detector", detector), ("range", "40")], 2);
        let lat = m.latency();
        let x = sine(220.0, 1.0, -30.0);
        let mut input = vec![x.clone(), x.iter().map(|v| v * 0.5).collect()];
        for c in input.iter_mut() {
            c.extend(std::iter::repeat(0.0).take(lat));
        }
        let y = run(&mut m, &input, &[333]);
        // the gate starts closed; once it has opened (attack 1 ms: within 20 ms) it is bit-exact
        let start = (0.02 * SR) as usize;
        for c in 0..2 {
            for i in start..x.len() {
                assert_eq!(y[c][i + lat], input[c][i], "{detector}: channel {c}, sample {i} changed above the threshold");
            }
        }
        // it starts closed (the first sample sets the gain: -40 dB) and reduces by 0.1 dB or more
        // only while it opens: the detector rises in well under 1 ms, then ln(400) = 6 attack
        // time constants down to 0.1 dB: ~6-7 ms of 1.01 s
        let red = &m.report()["reduction"];
        assert_eq!(red["max_db"].as_f64().unwrap(), 40.0, "{detector}: did not start closed");
        let active = red["active_pct"].as_f64().unwrap();
        assert!(active > 0.5 && active < 1.0, "{detector}: reducing {active} % of the time");
    }
}

#[test]
fn attack_hold_and_release_times() {
    // DC through a peak detector: the levels and times are exact
    let (attack, hold, release) = (2.0, 30.0, 50.0);
    let settings = [("detector", "peak"), ("thr", "-40"), ("ratio", "100"), ("range", "20"), ("hyst", "0"), ("lookahead", "0"), ("hpf", "0"), ("attack", "2"), ("hold", "30"), ("release", "50")];
    let mut m = gate(&settings, 1);
    let x = dc_steps(&[(0.5, -60.0), (0.5, -20.0), (1.0, -60.0)]);
    let g = dc_gain(&mut m, &x);
    let up = (0.5 * SR) as usize;
    let down = (1.0 * SR) as usize;
    // closed before the step
    assert!((g[up - 1] + 20.0).abs() < 0.01, "closed gain {:.3}", g[up - 1]);
    // opening: one pole in dB, attack = time constant
    let at = up + (attack * 0.001 * SR) as usize - 1;
    let want = -20.0 * (-1.0f64).exp();
    assert!((g[at] - want).abs() < 0.2, "{attack} ms after the step up: {:.3} dB, want {want:.3}", g[at]);
    assert_eq!(g[up + (0.05 * SR) as usize], 0.0, "not exactly open 50 ms later");
    // the peak follower falls from -20 to -40 dB in 10 ms * ln(10) = 23 ms, then `hold` ms pass
    let fall = (10e-3 * 10f64.ln() * SR).ceil() as usize;
    let closes = down + fall + (hold * 0.001 * SR) as usize;
    assert_eq!(g[closes - 3], 0.0, "closed before fall + hold");
    assert!(g[closes + 3] < 0.0, "still open after fall + hold");
    let at = closes + (release * 0.001 * SR) as usize;
    let want = -20.0 * (1.0 - (-1.0f64).exp());
    assert!((g[at] - want).abs() < 0.3, "{release} ms into the release: {:.3} dB, want {want:.3}", g[at]);
}

#[test]
fn hysteresis_keeps_it_open_down_to_thr_minus_hyst() {
    let base = [("detector", "peak"), ("thr", "-40"), ("ratio", "100"), ("range", "20"), ("hyst", "6"), ("hold", "0"), ("lookahead", "0"), ("hpf", "0"), ("release", "5"), ("attack", "0.1")];
    // from open: stays open at -45.5 (above -46), closes at -46.5
    for (level, open) in [(-45.5, true), (-46.5, false)] {
        let mut m = gate(&base, 1);
        let g = dc_gain(&mut m, &dc_steps(&[(0.3, -20.0), (0.7, level)]));
        let last = *g.last().unwrap();
        assert_eq!(last == 0.0, open, "after open, held at {level} dBFS: gain {last:.2} dB");
    }
    // from closed: stays closed at -40.5 (on the expander curve), opens at -39.5
    for (level, open) in [(-40.5, false), (-39.5, true)] {
        let mut m = gate(&base, 1);
        let g = dc_gain(&mut m, &dc_steps(&[(0.3, -80.0), (0.7, level)]));
        let last = *g.last().unwrap();
        assert_eq!(last == 0.0, open, "after closed, held at {level} dBFS: gain {last:.2} dB");
    }
}

#[test]
fn lookahead_opens_before_the_onset() {
    for la in ["2", "10", "20"] {
        let mut m = gate(&[("lookahead", la), ("range", "30"), ("attack", "0.2")], 1);
        let lat = m.latency();
        assert_eq!(lat, (la.parse::<f64>().unwrap() * 0.001 * SR).round() as usize);
        // silence, then a 1 kHz burst at -20 dBFS starting on a crest of a cosine
        let n0 = (0.3 * SR) as usize;
        let mut x = vec![0.0f32; n0];
        x.extend((0..(0.2 * SR) as usize).map(|i| (0.1 * (2.0 * PI * 1000.0 * i as f64 / SR).cos()) as f32));
        x.extend(std::iter::repeat(0.0).take(lat + 1000));
        let y = run(&mut m, &[x.clone()], &[100]);
        // the first samples of the burst come out at their place, all but fully open already
        for i in n0..n0 + 48 {
            let g = db(y[0][i + lat] as f64 / x[i] as f64);
            if x[i].abs() > 0.01 {
                assert!(g > -0.5, "lookahead {la} ms: sample {} of the burst at {g:.2} dB", i - n0);
            }
        }
    }
    // without look-ahead the onset is turned down (the gate is still opening)
    let mut m = gate(&[("lookahead", "0"), ("range", "30"), ("attack", "0.2")], 1);
    let n0 = (0.3 * SR) as usize;
    let mut x = vec![0.0f32; n0];
    x.extend((0..(0.2 * SR) as usize).map(|i| (0.1 * (2.0 * PI * 1000.0 * i as f64 / SR).cos()) as f32));
    let y = run(&mut m, &[x.clone()], &[100]);
    assert!(db(y[0][n0] as f64 / x[n0] as f64) < -10.0);
}

/// Energy above 2 kHz of a 100 Hz tone that crosses the threshold, relative to the tone.
fn splatter_db(settings: &[(&str, &str)]) -> f64 {
    let n = (4.0 * SR) as usize;
    // 100 Hz, level -55 -> -25 -> -55 dBFS (crosses -40 twice each way, slowly)
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            let lvl = -55.0 + 30.0 * (1.0 - (t - 2.0).abs() / 2.0);
            (10f64.powf(lvl / 20.0) * (2.0 * PI * 100.0 * t).sin()) as f32
        })
        .collect();
    let mut m = gate(settings, 1);
    let y = run(&mut m, &[x], &[512]);
    let hp = Coefs::highpass(2000.0, 0.7071, SR);
    let (mut f1, mut f2) = (Biquad::default(), Biquad::default());
    let mut e_hf = 0.0;
    for v in &y[0] {
        let h = f2.process(&hp, f1.process(&hp, *v as f64));
        e_hf += h * h;
    }
    let e: f64 = y[0].iter().map(|v| (*v as f64).powi(2)).sum();
    10.0 * (e_hf / e).log10()
}

#[test]
fn no_click_when_the_level_crosses_the_threshold() {
    // the steady tone itself leaves nothing above 2 kHz but the filter's leakage: ~ -100 dB
    let defaults = splatter_db(&[]);
    let deep = splatter_db(&[("range", "40"), ("ratio", "100")]);
    let hard = splatter_db(&[("range", "40"), ("ratio", "100"), ("attack", "0.05"), ("release", "1"), ("lookahead", "0")]);
    assert!(defaults < -95.0, "defaults: {defaults:.1} dB of splatter above 2 kHz");
    assert!(deep < -80.0, "a 40 dB gate with the default times: {deep:.1} dB of splatter above 2 kHz");
    // the measure does see a click: a hard gate splatters far more
    assert!(hard > deep + 20.0, "hard gate {hard:.1} dB vs {deep:.1} dB: the test cannot tell a click");
}

#[test]
fn stereo_link() {
    // left at -20 dBFS (open), right at -60 (under the threshold)
    let (l, r) = (sine(440.0, 1.0, -20.0), sine(330.0, 1.0, -60.0));
    let tail = (0.5 * SR) as usize;
    // linked: the right channel goes with the left one and stays untouched
    let mut m = gate(&[("link", "100"), ("range", "20")], 2);
    let y = run(&mut m, &[l.clone(), r.clone()], &[512]);
    let lat = m.latency();
    assert!(db(rms(&y[1][tail + lat..]) / rms(&r[tail..r.len() - lat])).abs() < 0.01, "linked: the quiet channel was gated");
    // unlinked: the right channel is gated on its own
    let mut m = gate(&[("link", "0"), ("range", "20")], 2);
    let y = run(&mut m, &[l.clone(), r.clone()], &[512]);
    assert!(db(rms(&y[1][tail + lat..]) / rms(&r[tail..r.len() - lat])) < -19.0, "unlinked: the quiet channel was not gated");
    assert!(db(rms(&y[0][tail + lat..]) / rms(&l[tail..l.len() - lat])).abs() < 0.01, "unlinked: the loud channel changed");
}

#[test]
fn report_places_the_threshold_and_counts_transitions() {
    // 10 s: 0.5 s "voice" (1 kHz at -20 dBFS) and 0.5 s "room" (-60), alternating
    let steps: Vec<(f64, f64)> = (0..20).map(|k| (0.5, if k % 2 == 0 { -20.0 } else { -60.0 })).collect();
    let x: Vec<f32> = {
        let levels = dc_steps(&steps);
        levels.iter().enumerate().map(|(i, a)| a * (2.0 * PI * 1000.0 * i as f64 / SR).sin() as f32).collect()
    };
    let mut m = gate(&[], 1);
    run(&mut m, &[x], &[512]);
    let r = m.report();
    let p = |k: &str| r["detector_db"][k].as_f64().unwrap();
    assert!((p("p10") + 60.0).abs() < 1.0 && (p("p25") + 60.0).abs() < 1.0, "room percentiles {} {}", p("p10"), p("p25"));
    assert!((p("p75") + 20.0).abs() < 1.0 && (p("p90") + 20.0).abs() < 1.0, "voice percentiles {} {}", p("p75"), p("p90"));
    // it starts closed: 10 openings and 10 closings (the last pause closes it too) in 1/6 minute
    let tpm = r["transitions_per_min"].as_f64().unwrap();
    assert_eq!(tpm, 20.0 * 6.0, "transitions per minute");
    // open for each "voice" half second plus the time the RMS detector (20 ms) takes to fall
    // 23 dB to thr - hyst (5.3 time constants: 106 ms) plus `hold` (10 ms)
    let open = r["open_pct"].as_f64().unwrap();
    assert!((open - 100.0 * (0.5 + 0.116) / 1.0).abs() < 1.5, "open {open} %");
    // the pauses are all it touched: a negligible share of the energy
    assert!(r["attenuated_energy_pct"].as_f64().unwrap() < 0.1, "{}", r["attenuated_energy_pct"]);
    assert!((r["reduction"]["median_db"].as_f64().unwrap() - 4.0).abs() < 0.1);
    // a gate set into the voice says so
    let mut m = gate(&[("thr", "-15")], 1);
    let levels = dc_steps(&steps);
    let x: Vec<f32> = levels.iter().enumerate().map(|(i, a)| a * (2.0 * PI * 1000.0 * i as f64 / SR).sin() as f32).collect();
    run(&mut m, &[x], &[512]);
    assert!(m.report()["attenuated_energy_pct"].as_f64().unwrap() > 90.0);
}

#[test]
fn never_closes_before_the_audio_has_passed() {
    // DC at -20 dBFS for 0.3 s between silences; peak detector, thr -21, no hold: the detector
    // drops under thr 1.2 ms after the burst's end, 8.8 ms before the delayed audio gets there.
    // The gain must stay exactly 1.0 to the burst's last sample (the look-ahead's sliding maximum).
    let settings = [("detector", "peak"), ("hpf", "0"), ("thr", "-21"), ("hyst", "0"), ("hold", "0"), ("lookahead", "10"), ("range", "20"), ("attack", "0.1"), ("release", "5")];
    let mut m = gate(&settings, 1);
    let lat = m.latency();
    let x = dc_steps(&[(0.3, -200.0), (0.3, -20.0), (0.3, -200.0)]);
    let y = run(&mut m, &[x.clone()], &[128]);
    let (on, off) = ((0.3 * SR) as usize, (0.6 * SR) as usize);
    for i in on + (0.005 * SR) as usize..off {
        assert_eq!(y[0][i + lat], x[i], "sample {} of the burst (of {}) turned down", i - on, off - on);
    }
    // and it does close after the burst
    assert!(m.report()["transitions_per_min"].as_f64().unwrap() > 0.0);
}

#[test]
fn the_detector_high_pass_ignores_rumble() {
    // 30 Hz at -30 dBFS, thr -40: the high-pass (100 Hz, 24 dB/oct) takes it ~42 dB down
    let x = sine(30.0, 3.0, -30.0);
    let open = |hpf: &str| {
        let mut m = gate(&[("hpf", hpf)], 1);
        run(&mut m, &[x.clone()], &[512]);
        m.report()["open_pct"].as_f64().unwrap()
    };
    let (off, on) = (open("0"), open("100"));
    assert!(off > 95.0, "without the high-pass rumble should open it: open {off} %");
    assert_eq!(on, 0.0, "with the high-pass rumble opened it: open {on} %");
}

#[test]
fn a_constant_input_does_not_reopen_the_gate() {
    // DC 0.9 for 5 s at the defaults (hpf 100): the high-pass output decays to nothing, and the
    // gate must stay closed after the onset instead of reopening every time the filter state
    // would be cleared
    let x = vec![0.9f32; (5.0 * SR) as usize];
    let mut m = gate(&[], 1);
    let y = run(&mut m, &[x.clone()], &[512]);
    let r = m.report();
    // the onset opens it once (a step through the high-pass) and it closes once
    assert_eq!(r["transitions_per_min"].as_f64().unwrap(), 2.0 * 12.0, "{r}");
    let closed = 10f64.powf(-4.0 / 20.0);
    for i in (1.0 * SR) as usize..x.len() {
        assert!((y[0][i] as f64 / 0.9 - closed).abs() < 1e-6, "sample {i}: gain {}", y[0][i] / 0.9);
    }
}

#[test]
fn partial_link_mixes_the_levels_in_db() {
    // peak detector on DC: left -20 dBFS (open), right -70. The right channel's level is
    // link * (-20) + (1 - link) * (-70); thr -40, ratio 2: gain = level + 40 dB under -40.
    for (link, want) in [(50.0, -5.0), (25.0, -17.5), (0.0, -30.0), (100.0, 0.0)] {
        let settings = [("detector", "peak"), ("hpf", "0"), ("thr", "-40"), ("hyst", "0"), ("ratio", "2"), ("range", "80"), ("link", &*format!("{link}"))];
        let mut m = gate(&settings, 2);
        let l = dc_steps(&[(0.5, -20.0)]);
        let r = dc_steps(&[(0.5, -70.0)]);
        let y = run(&mut m, &[l.clone(), r.clone()], &[512]);
        let i = l.len() - 1;
        let (gl, gr) = (db(y[0][i] as f64 / l[i] as f64), db(y[1][i] as f64 / r[i] as f64));
        assert!(gl.abs() < 1e-9, "link {link}: the loud channel moved {gl} dB");
        assert!((gr - want).abs() < 0.01, "link {link}: the quiet channel at {gr:.3} dB, want {want}");
    }
}

#[test]
fn a_lookahead_change_of_the_same_samples_leaves_the_audio_alone() {
    // 10.00 -> 10.01 ms is 480 samples at 48 kHz either way: no rebuild, no hole of silence
    let mut m = gate(&[("range", "0")], 1);
    let x = sine(440.0, 1.0, -20.0);
    let half = x.len() / 2;
    let mut y = run(&mut m, &[x[..half].to_vec()], &[256]);
    apply(&mut m, &[("lookahead", "10.01")]);
    assert_eq!(m.latency(), 480);
    y[0].extend(run(&mut m, &[x[half..].to_vec()], &[256]).remove(0));
    for i in 480..x.len() {
        assert_eq!(y[0][i], x[i - 480], "sample {i}");
    }
    // a real change rebuilds the delay with the new latency
    apply(&mut m, &[("lookahead", "5")]);
    assert_eq!(m.latency(), 240);
}

#[test]
fn switching_the_detector_keeps_the_reading() {
    // a closed gate on a quiet tone stays closed, an open gate on a loud one stays open
    for (level, from, to) in [(-60.0, "peak", "rms"), (-60.0, "rms", "peak"), (-20.0, "rms", "peak"), (-20.0, "peak", "rms")] {
        let mut m = gate(&[("detector", from), ("range", "20"), ("hpf", "0")], 1);
        let x = sine(1000.0, 1.0, level);
        let half = x.len() / 2;
        run(&mut m, &[x[..half].to_vec()], &[256]);
        m.clear_report();
        apply(&mut m, &[("detector", to)]);
        run(&mut m, &[x[half..].to_vec()], &[256]);
        let r = m.report();
        assert_eq!(r["transitions_per_min"].as_f64().unwrap(), 0.0, "{level} dBFS, {from} -> {to}: {r}");
        let open = r["open_pct"].as_f64().unwrap();
        assert_eq!(open, if level > -40.0 { 100.0 } else { 0.0 }, "{level} dBFS, {from} -> {to}");
    }
}

#[test]
fn the_reduction_statistics_reach_the_full_range() {
    // range goes to 80 dB: a closed gate at 70 dB of reduction reports 70, not a clipped 60
    let mut m = gate(&[("thr", "-10"), ("ratio", "100"), ("range", "70"), ("hpf", "0")], 1);
    run(&mut m, &[sine(1000.0, 1.0, -60.0)], &[512]);
    let red = m.report()["reduction"].clone();
    for k in ["median_db", "p95_db", "max_db"] {
        assert!((red[k].as_f64().unwrap() - 70.0).abs() < 0.1, "{k}: {red}");
    }
}
