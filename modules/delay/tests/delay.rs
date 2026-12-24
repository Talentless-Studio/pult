//! Delay against ReaDelay's measured impulse responses (numbers from renders of ReaDelay at exact
//! parameter values, `tools/readelay.py`, NOTES.md), and what a delay must not do.
use pult_core::Module;
use pult_delay::{samples_for, Delay};
use pult_testkit::{apply, run, set_defaults, signal};

fn delay(settings: &[(&str, &str)], sr: f64, channels: usize) -> Delay {
    let mut m = Delay::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, channels);
    m
}

/// Stereo impulse of 0.5 at sample 0 in channel `ch`, `len` samples.
fn impulse(ch: usize, len: usize) -> Vec<Vec<f32>> {
    let mut x = vec![vec![0.0f32; len]; 2];
    x[ch][0] = 0.5;
    x
}

fn close(got: f32, want: f64, what: &str) {
    let tol = 2e-6 + 1e-4 * want.abs();
    assert!((got as f64 - want).abs() <= tol, "{what}: {got:.9e}, ReaDelay {want:.9e}");
}

const WET_ONLY: [(&str, &str); 2] = [("wet", "0"), ("dry", "off")];

#[test]
fn rounding_of_times_matches_readelay() {
    // measured: whole samples, nearest, of the time as ReaDelay's f32 slider holds it
    for (ms, sr, want) in [(95.0, 48000.0, 4560), (10.01, 48000.0, 480), (10.015, 48000.0, 481), (95.0, 96000.0, 9120), (95.0, 44100.0, 4189), (5.0, 44100.0, 221), (15.0, 44100.0, 662), (10.0, 44100.0, 441)] {
        assert_eq!(samples_for(ms, sr), want, "{ms} ms at {sr} Hz");
    }
    // within half a sample of the exact time at every rate
    for sr in [44100.0, 48000.0, 96000.0] {
        for ms in [1.0, 95.0, 125.0, 428.57, 3999.99] {
            assert!((samples_for(ms, sr) as f64 - ms * sr / 1000.0).abs() <= 0.5 + 1e-6, "{ms} ms at {sr}");
        }
    }
}

#[test]
fn slaps_null_against_the_two_readelay_instances() {
    // the chain: two ReaDelays (width 0, pan -1 / +1, 95 / 125 ms, HP 300, LP 5000, no feedback)
    // summed = left 95, right 125, width 0. Impulse 0.5 in the LEFT input: the mono sum 0.25 goes
    // into both lines.
    let want = [1.941440254e-02, 6.166845560e-02, 8.174811304e-02, 6.345503032e-02, 3.050544113e-02, 1.952181337e-04];
    let mut m = delay(&WET_ONLY, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 12000), &[333]);
    assert!(y[0][..4560].iter().chain(&y[1][..6000]).all(|v| *v == 0.0), "something before the repeats");
    for (k, w) in want.iter().enumerate() {
        close(y[0][4560 + k], *w, &format!("left, sample {}", 4560 + k));
        close(y[1][6000 + k], *w, &format!("right, sample {}", 6000 + k));
    }
}

#[test]
fn filters_sit_in_the_feedback_loop() {
    // ReaDelay: 100 ms, feedback -6 dB (50.12 %), HP 300, LP 5000, width 1. Each repeat is filtered
    // once more: filtered once at the output instead, the second repeat would be off by -9 dB
    let s = [("left", "100"), ("right", "100"), ("feedback", "50.12"), ("width", "100"), ("hp", "300"), ("lp", "5000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 20000), &[512]);
    let want: [(usize, [f64; 4]); 3] = [
        (4800, [3.882880509e-02, 1.233369112e-01, 1.634962261e-01, 1.269100606e-01]),
        (9600, [1.511255861e-03, 9.600792080e-03, 2.797498554e-02, 5.030493066e-02]),
        (14400, [5.881958714e-05, 5.605086335e-04, 2.523429226e-03, 7.182128262e-03]),
    ];
    for (at, w) in want {
        for k in 0..4 {
            close(y[0][at + k], w[k], &format!("sample {}", at + k));
        }
    }
    assert!(y[1].iter().all(|v| *v == 0.0), "width 100: nothing crosses to the right");
}

#[test]
fn quarter_note_at_140_bpm_with_30_percent() {
    // ReaDelay: 428.571 ms (20571 samples), feedback 30 %, HP 300, LP 5000: the second repeat
    let s = [("left", "428.57"), ("right", "428.57"), ("feedback", "30"), ("width", "100"), ("hp", "300"), ("lp", "5000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 42000), &[4096]);
    let w = [9.046056657e-04, 5.746829789e-03, 1.674523205e-02, 3.011146188e-02];
    for k in 0..4 {
        close(y[0][41142 + k], w[k], &format!("sample {}", 41142 + k));
    }
}

#[test]
fn width_and_cross_reproduce_readelay_width_in_the_loop() {
    // ReaDelay width 0.5, pan 0.5, feedback -6 dB, 100 ms, no filters, impulse 0.5 in L.
    // Ours: width 50, cross 50 x (1 - 0.5) = 25, balance 50.
    let s = [("left", "100"), ("right", "100"), ("feedback", "50.12"), ("width", "50"), ("cross", "25"), ("balance", "50"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 30000), &[100]);
    let want = [(0.1875, 0.125), (0.07831050455570221, 0.0939726009964943), (0.03532340005040169, 0.05494751036167145), (0.016720101237297058, 0.029506059363484383), (0.008133431896567345, 0.015280994586646557)];
    for (k, (l, r)) in want.iter().enumerate() {
        let at = 4800 * (k + 1);
        close(y[0][at], *l, &format!("left, repeat {}", k + 1));
        close(y[1][at], *r, &format!("right, repeat {}", k + 1));
    }
}

#[test]
fn ping_pong() {
    // ReaDelay width -1 (swaps on every pass) = width -100, cross 100: L, R, L, R...
    let s = [("left", "100"), ("right", "100"), ("feedback", "50.12"), ("width", "-100"), ("cross", "100"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 30000), &[100]);
    let want = [(0.0, 0.5), (0.2505936026573181, 0.0), (0.0, 0.12559430301189423), (0.06294625997543335, 0.0), (0.0, 0.03154785931110382)];
    for (k, (l, r)) in want.iter().enumerate() {
        let at = 4800 * (k + 1);
        close(y[0][at], *l, &format!("left, repeat {}", k + 1));
        close(y[1][at], *r, &format!("right, repeat {}", k + 1));
    }
}

#[test]
fn lowpass_below_highpass_is_a_parallel_band_reject() {
    // ReaDelay LP 500, HP 2000: HP(x) + LP(x), DC gain 1
    let s = [("left", "10"), ("right", "10"), ("width", "100"), ("hp", "2000"), ("lp", "500"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 4000), &[64]);
    let want = [4.356850684e-01, -1.239437535e-01, -1.117958650e-01, -9.514224529e-02, -7.594250143e-02, -5.586832389e-02];
    for (k, w) in want.iter().enumerate() {
        close(y[0][480 + k], *w, &format!("sample {}", 480 + k));
    }
    let dc: f64 = y[0].iter().map(|v| *v as f64).sum();
    assert!((dc - 0.5).abs() < 1e-3, "DC gain {}", dc / 0.5);
}

#[test]
fn filters_off_are_exactly_off_and_designed_per_rate() {
    for sr in [44100.0, 48000.0, 96000.0] {
        let d = samples_for(10.0, sr);
        // hp 0 / 1 and lp 20000: a pure delayed impulse
        for hp in ["0", "1"] {
            let mut m = delay(&[("left", "10"), ("right", "10"), ("width", "100"), ("hp", hp), ("lp", "20000"), ("wet", "0"), ("dry", "off")], sr, 2);
            let y = run(&mut m, &impulse(0, 2 * d), &[256]);
            assert!(y[0].iter().enumerate().all(|(i, v)| *v == if i == d { 0.5 } else { 0.0 }), "{sr} Hz, hp {hp}: not a pure delay");
        }
        // LP 5000 is the RBJ low-pass for THIS rate: -2.04 dB at 5 kHz... i.e. Q 1 -> 0 dB at the corner
        let mut m = delay(&[("left", "10"), ("right", "10"), ("width", "100"), ("hp", "0"), ("lp", "5000"), ("wet", "0"), ("dry", "off")], sr, 1);
        let x = signal::sine(sr, 5000.0, 1.0, 0.5);
        let y = run(&mut m, &[x], &[256]);
        let tail = &y[0][y[0].len() / 2..];
        let rms = (tail.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / tail.len() as f64).sqrt();
        let db = 20.0 * (rms / (0.5 / 2f64.sqrt())).log10();
        // mono output = (left + right) / 2, both lines the same here: the gain at the corner is Q = 0 dB
        assert!(db.abs() < 0.02, "{sr} Hz: LP 5000 gives {db:.3} dB at 5 kHz (Q 1: 0 dB)");
    }
}

#[test]
fn settings_made_before_audio_apply_at_once() {
    let mut m = Delay::new();
    set_defaults(&mut m);
    apply(&mut m, &[("left", "200"), ("right", "200"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off"), ("width", "100")]);
    m.prepare(48000.0, 2);
    let y = run(&mut m, &impulse(0, 12000), &[512]);
    assert_eq!(y[0][9600], 0.5, "200 ms set before prepare: the repeat must be at sample 9600, whole");
}

/// The largest sample-to-sample step of the output while the time changes from 95 to 300 ms.
fn largest_step(xfade: bool) -> (f32, f32) {
    let sr = 48000.0;
    let mut m = delay(&[("left", "95"), ("right", "95"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off")], sr, 2);
    let x = signal::sine(sr, 440.0, 2.0, 0.5);
    let mut y = vec![x.clone(), x.clone()];
    let half = y[0].len() / 2;
    {
        let (a, b) = y.split_at_mut(1);
        m.process(&mut [&mut a[0][..half], &mut b[0][..half]]);
        if xfade {
            apply(&mut m, &[("left", "300"), ("right", "300")]);
        } else {
            // a jump: what a click looks like (reset after the change = no crossfade)
            apply(&mut m, &[("left", "300"), ("right", "300")]);
            m.reset();
        }
        m.process(&mut [&mut a[0][half..], &mut b[0][half..]]);
    }
    let around = &y[0][half - 4800..half + 4800];
    let step = around.windows(2).fold(0f32, |s, w| s.max((w[1] - w[0]).abs()));
    let steady = y[0][half - 9600..half - 4800].windows(2).fold(0f32, |s, w| s.max((w[1] - w[0]).abs()));
    (step, steady)
}

#[test]
fn time_changes_do_not_click() {
    let (step, steady) = largest_step(true);
    assert!(step <= steady * 1.05, "a time change makes a step of {step} (the sine's own largest is {steady})");
    // the test can fail: an instant jump of the read position does
    let (jump, _) = largest_step(false);
    assert!(jump > steady * 3.0, "the click check is blind ({jump} vs {steady})");
}

#[test]
fn feedback_decays_and_the_report_counts_repeats() {
    // feedback 50 %, no filters: repeat k at 0.5^k, 60 dB = 9.97 halvings: repeats 1..10 above -60 dB
    let s = [("left", "50"), ("right", "50"), ("feedback", "50"), ("width", "100"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 2400 * 12), &[512]);
    let r = m.report();
    assert_eq!(r["tail_cut"], false, "the last repeat above -60 dBFS (the 9th) is 150 ms before the end of the run: {r}");
    for k in 1..=10 {
        close(y[0][2400 * k], 0.5 * 0.5f64.powi(k as i32 - 1), &format!("repeat {k}"));
    }
    assert_eq!(r["repeats_above_60db"], 10, "{r}");
    assert_eq!(r["loop_gain_db"].as_f64().unwrap(), -6.02);
    assert_eq!(r["left"]["samples"], 2400);
    // the review's case (a): the run ends in a gap between repeats, repeats 6..9 still to come
    let mut m = delay(&s, 48000.0, 2);
    run(&mut m, &impulse(0, 14399), &[512]);
    assert_eq!(m.report()["tail_cut"], true, "ends between repeats 5 and 6: {}", m.report());
    // (b): the input is loud up to the very end (an item trimmed at the phrase end)
    let mut m = delay(&[], 48000.0, 2);
    let x = signal::programme(48000.0, 1.0, -6.0);
    let n = x.len();
    run(&mut m, &[x[..n / 2].to_vec(), x[..n / 2].to_vec()], &[512]);
    assert_eq!(m.report()["tail_cut"], true, "loud input at the end: {}", m.report());
    // a run that ends 10 ms after repeat 5 (-30 dBFS) cuts the tail
    let mut m = delay(&s, 48000.0, 2);
    run(&mut m, &impulse(0, 2400 * 5 + 480), &[512]);
    assert_eq!(m.report()["tail_cut"], true, "{}", m.report());
    // no feedback: one repeat; wet off: none; the chain's slaps at -18 dB under the dry
    let mut m = delay(&[], 48000.0, 2);
    assert_eq!(m.report()["repeats_above_60db"], 1);
    let x = signal::programme(48000.0, 2.0, -12.0);
    run(&mut m, &[x.clone(), x], &[512]);
    let wet = m.report()["wet_vs_input_db"].as_f64().unwrap();
    assert!((-24.0..-17.0).contains(&wet), "slaps at -18 dB: the delayed signal is {wet} dB re the input");
    let m = delay(&[("wet", "-60")], 48000.0, 2);
    assert_eq!(m.report()["repeats_above_60db"], 0);
}

#[test]
fn feedback_is_limited_so_the_loop_cannot_run_away() {
    // (settings, the feedback at which the loop gain reaches -0.2 dB: 97.72 % / the filters' peak)
    // defaults (HP 300, LP 5000, Q 1): peak +1.27 dB -> 84.35 %; close corners peak higher
    for (s, at_most) in [(vec![("feedback", "100")], 84.5), (vec![("feedback", "100"), ("hp", "1000"), ("lp", "2000")], 76.0), (vec![("feedback", "90"), ("hp", "5"), ("lp", "20000")], 85.0)] {
        let mut m = delay(&s, 48000.0, 2);
        let r = m.report();
        let used = r["feedback_used"].as_f64().unwrap();
        assert!(r["feedback_limited"] == true && used < at_most, "{s:?}: {r}");
        assert!((r["loop_gain_db"].as_f64().unwrap() - (-0.2)).abs() < 0.011, "{s:?}: {r}");
        // and the loop really decays: an impulse, then 4 s later the output is far down
        let mut x = vec![vec![0.0f32; 48000 * 6]; 2];
        x[0][0] = 0.5;
        let y = run(&mut m, &x, &[512]);
        let late = y[0][48000 * 5..].iter().chain(&y[1][48000 * 5..]).fold(0f32, |a, v| a.max(v.abs()));
        assert!(late < 0.05, "{s:?}: still at {late} after 5 s");
        assert_eq!(m.report()["loop_clamped_pct"], 0.0);
    }
    // below the limit nothing changes (the ReaDelay nulls: 30 % with the chain's filters)
    let r = delay(&[("feedback", "30")], 48000.0, 2).report();
    assert!(r["feedback_limited"] == false && r["feedback_used"] == 30.0, "{r}");
}

#[test]
fn the_filters_peak_is_found_below_10_hz() {
    // HP 5 Hz (Q 1) peaks near 7 Hz at +1.25 dB: the limit must see it
    let r = delay(&[("feedback", "100"), ("hp", "5"), ("lp", "20000")], 48000.0, 2).report();
    let used = r["feedback_used"].as_f64().unwrap();
    // 97.72 % / 10^(1.249/20) = 84.6 %
    assert!((used - 84.6).abs() < 0.1, "{r}");
}

#[test]
fn one_channel_is_the_average_of_both_sides() {
    let sr = 48000.0;
    let x = signal::programme(sr, 1.0, -6.0);
    let s = [("feedback", "20"), ("balance", "-40")];
    let mono = run(&mut delay(&s, sr, 1), &[x.clone()], &[512]);
    let stereo = run(&mut delay(&s, sr, 2), &[x.clone(), x], &[512]);
    for i in 0..mono[0].len() {
        let avg = 0.5 * (stereo[0][i] as f64 + stereo[1][i] as f64);
        assert!((mono[0][i] as f64 - avg).abs() < 1e-6, "sample {i}: mono {} vs average {avg}", mono[0][i]);
    }
    assert!(delay(&s, sr, 1).report()["channels"].as_str().unwrap().starts_with("mono"));
}

/// Run `base`, apply `changes` (each: after that many samples, these settings) mid-stream, and
/// return the output together with a fresh instance's output at the final settings.
fn changed_vs_fresh(base: &[(&str, &str)], changes: &[(usize, Vec<(&str, &str)>)], x: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let sr = 48000.0;
    let mut m = delay(base, sr, 2);
    let mut y = x.to_vec();
    let mut pos = 0;
    let mut cuts: Vec<usize> = changes.iter().map(|(at, _)| *at).collect();
    cuts.push(x[0].len());
    let mut all: Vec<(&str, &str)> = base.to_vec();
    for (k, at) in cuts.iter().enumerate() {
        let (a, b) = y.split_at_mut(1);
        m.process(&mut [&mut a[0][pos..*at], &mut b[0][pos..*at]]);
        pos = *at;
        if k < changes.len() {
            apply(&mut m, &changes[k].1);
            all.extend(changes[k].1.iter().copied());
        }
    }
    let fresh = run(&mut delay(&all, sr, 2), x, &[512]);
    (y, fresh)
}

fn programme2(seconds: f64) -> Vec<Vec<f32>> {
    let x = signal::programme(48000.0, seconds, -6.0);
    vec![x.clone(), x.iter().map(|v| v * 0.6).collect()]
}

#[test]
fn filter_switches_end_identical_to_a_fresh_instance() {
    // The review's HIGH item: a filter switched on by ONE set used to keep stale coefficients.
    // Without feedback the lines hold the same samples in both, so once the 20 ms fade and the
    // filters' memory are over, the output must be bit-identical to a fresh instance.
    let off = [("feedback", "0"), ("wet", "0"), ("dry", "off"), ("width", "100")];
    let cases: Vec<(&str, Vec<(&str, &str)>, Vec<(&str, &str)>)> = vec![
        ("hp switched on", vec![("hp", "0"), ("lp", "20000")], vec![("hp", "2000")]),
        ("lp switched on", vec![("hp", "0"), ("lp", "20000")], vec![("lp", "3000")]),
        ("hp switched off", vec![("hp", "2000"), ("lp", "20000")], vec![("hp", "0")]),
        ("series -> parallel", vec![("hp", "300"), ("lp", "3000")], vec![("lp", "200")]),
        ("parallel -> series", vec![("hp", "2000"), ("lp", "200")], vec![("lp", "5000")]),
        ("frequency glide", vec![("hp", "300"), ("lp", "5000")], vec![("hp", "2000"), ("lp", "8000")]),
    ];
    let x = programme2(2.0);
    for (name, base, change) in cases {
        let base: Vec<(&str, &str)> = off.iter().copied().chain(base).collect();
        let (y, fresh) = changed_vs_fresh(&base, &[(24000, change)], &x);
        // 0.5 s in; compare the last second
        for c in 0..2 {
            assert!(y[c][48000..] == fresh[c][48000..], "{name}, channel {c}: differs from a fresh instance by {:.1} dB a second after the change", pult_testkit::diff_db(&y[c][48000..], &fresh[c][48000..]));
        }
    }
}

#[test]
fn lowpass_equal_to_highpass_is_series() {
    // ReaDelay LP = HP = 1000: still HP -> LP in series (DC 0), not the parallel band reject
    let s = [("left", "10"), ("right", "10"), ("width", "100"), ("hp", "1000"), ("lp", "1000"), ("wet", "0"), ("dry", "off")];
    let mut m = delay(&s, 48000.0, 2);
    let y = run(&mut m, &impulse(0, 4000), &[64]);
    let want = [1.876685885e-03, 6.986557972e-03, 1.246041246e-02, 1.605002023e-02, 1.796509139e-02, 1.842775568e-02];
    for (k, w) in want.iter().enumerate() {
        close(y[0][480 + k], *w, &format!("sample {}", 480 + k));
    }
}

#[test]
fn a_time_change_during_a_crossfade() {
    // 95 -> 300 ms, and 10 ms later (mid-fade) -> 150 ms: the second waits for the first, then
    // fades; without feedback the result ends identical to a fresh 150 ms instance
    let base = [("left", "95"), ("right", "95"), ("feedback", "0"), ("hp", "0"), ("lp", "20000"), ("wet", "0"), ("dry", "off"), ("width", "100")];
    let x = programme2(1.5);
    let (y, fresh) = changed_vs_fresh(&base, &[(24000, vec![("left", "300"), ("right", "300")]), (24480, vec![("left", "150"), ("right", "150")])], &x);
    // both fades are over 60 ms after the first change
    assert!(y[0][24000 + 2880..] == fresh[0][24000 + 2880..], "after two crossfades the line does not read 150 ms");
    assert!(y[0][24000 + 1000..24000 + 2880] != fresh[0][24000 + 1000..24000 + 2880], "the second change did not wait for the first fade");
}

#[test]
fn changes_with_feedback_and_filters_do_not_click() {
    // a sine through the chain's quarter-note delay with feedback and filters; the time changes
    // twice (one mid-fade), the filters glide, one filter switches: no step larger than the
    // steady output's own
    let sr = 48000.0;
    let x = signal::sine(sr, 440.0, 4.0, 0.5);
    let x = vec![x.clone(), x];
    let base = [("left", "428.57"), ("right", "300"), ("feedback", "40"), ("cross", "30"), ("hp", "300"), ("lp", "5000"), ("wet", "0"), ("dry", "off")];
    let changes = vec![
        (96000, vec![("left", "200"), ("right", "350")]),
        (96500, vec![("left", "250")]),
        (100000, vec![("hp", "800"), ("lp", "3000")]),
        (104000, vec![("hp", "0")]),
    ];
    let (y, _) = changed_vs_fresh(&base, &changes, &x);
    let step = |s: &[f32]| s.windows(2).fold(0f32, |a, w| a.max((w[1] - w[0]).abs()));
    for c in 0..2 {
        let before = step(&y[c][72000..96000]);
        let after = step(&y[c][170000..192000]);
        let during = step(&y[c][96000..170000]);
        assert!(during <= 1.05 * before.max(after), "channel {c}: step {during} while changing, steady {before} / {after}");
    }
}
