//! The band hold (`bN.hold`): a dynamic band waits `hold` ms after its level rises over the
//! threshold, then moves with its attack; the release is unchanged. Zilkov's move for a big low hit
//! (let ~0.5 s of the attack through, then pull the low end): here a decaying 50 Hz hit.
use pult_core::Module;
use pult_eq::Eq;
use pult_testkit::{apply, run, set_defaults};
use std::f64::consts::PI;

fn eq(settings: &[(&str, &str)], sr: f64) -> Eq {
    let mut m = Eq::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(sr, 1);
    m
}

/// Decaying 50 Hz hits: (start s, peak dBFS) each, time constant `tau` s, `secs` long.
fn hits(sr: f64, secs: f64, at: &[(f64, f64)], tau: f64) -> Vec<f32> {
    (0..(secs * sr) as usize)
        .map(|i| {
            let t = i as f64 / sr;
            at.iter()
                .filter(|(s, _)| t >= *s)
                .map(|(s, db)| 10f64.powf(db / 20.0) * (-(t - s) / tau).exp() * (2.0 * PI * 50.0 * (t - s)).sin())
                .sum::<f64>() as f32
        })
        .collect()
}

/// Gain (dB) of y against x over one 50 Hz period starting at `t` s.
fn gain(x: &[f32], y: &[f32], sr: f64, t: f64) -> f64 {
    let (a, n) = ((t * sr) as usize, (sr / 50.0).round() as usize);
    let e = |v: &[f32]| v[a..a + n].iter().map(|s| (*s as f64).powi(2)).sum::<f64>();
    10.0 * (e(y) / e(x)).log10()
}

/// The largest second difference (a click shows as a spike; a 50 Hz sine's is tiny).
fn d2_max(v: &[f32], from: usize, to: usize) -> f64 {
    (from.max(2)..to).map(|i| (v[i] as f64 - 2.0 * v[i - 1] as f64 + v[i - 2] as f64).abs()).fold(0.0, f64::max)
}

const BAND: [(&str, &str); 6] = [("b1.on", "1"), ("b1.freq", "50"), ("b1.dyn", "1"), ("b1.range", "-6"), ("b1.auto", "0"), ("b1.thr", "-30")];

#[test]
fn a_held_band_lets_the_hit_through_then_takes_the_full_range_within_its_attack() {
    for sr in [44100.0, 48000.0, 96000.0] {
        let x = hits(sr, 2.0, &[(0.05, -6.0)], 1.0);
        for hold in [100.0, 500.0, 1200.0] {
            let mut set = BAND.to_vec();
            let h = format!("{hold}");
            set.push(("b1.hold", &h));
            let y = run(&mut eq(&set, sr), &[x.clone()], &[512]);
            let y = &y[0];
            // untouched for `hold` after the hit starts: the band sits at 0 dB, bit for bit
            let end = ((0.05 + hold / 1000.0) * sr) as usize;
            assert!(x[..end] == y[..end], "{sr} hold {hold}: the band moved during the hold");
            // then the full range within the attack (3.37 ms time constant at q 1; 25 ms = 7 of them)
            let t = 0.05 + hold / 1000.0 + 0.025;
            let level = -6.0 - 8.686 * (t - 0.05);
            assert!(level > -30.0 + 6.0 + 3.0, "test setup: the hit must still be over the knee at {t} s");
            let g = gain(&x, y, sr, t);
            assert!((g + 6.0).abs() < 0.2, "{sr} hold {hold}: {g:.2} dB 25 ms after the hold, want -6");
            // no click where it starts to move: the output's second difference stays near that of
            // the 50 Hz sine (~2e-5 here; a gain step of 0.1 dB in one sample would add ~4e-3)
            let (a, b) = (end - (0.01 * sr) as usize, end + (0.05 * sr) as usize);
            let (dy, dx) = (d2_max(y, a, b), d2_max(&x, a, b));
            println!("{sr} hold {hold}: {g:.3} dB 25 ms after the hold; second difference {:.2} x the input's", dy / dx);
            assert!(dy < 2.0 * dx, "{sr} hold {hold}: second difference {dy:.3e} against the input's {dx:.3e}");
        }
    }
}

#[test]
fn hold_zero_moves_at_once_and_the_release_is_the_same() {
    let sr = 48000.0;
    // a hit that decays under the threshold at about 2.8 s: both bands release from the full range
    let x = hits(sr, 4.0, &[(0.05, -6.0)], 0.4);
    let y0 = run(&mut eq(&BAND, sr), &[x.clone()], &[512]);
    let mut set = BAND.to_vec();
    set.push(("b1.hold", "300"));
    let y1 = run(&mut eq(&set, sr), &[x.clone()], &[512]);
    let g0 = gain(&x, &y0[0], sr, 0.08);
    assert!((g0 + 6.0).abs() < 0.2, "hold 0: {g0:.2} dB 30 ms into the hit");
    assert!(gain(&x, &y1[0], sr, 0.08).abs() < 0.01, "hold 300: moved 30 ms into the hit");
    // from where both have the full range on, they are the same band
    for t in [0.5, 1.0, 2.0, 2.6, 2.9, 3.2] {
        let (a, b) = (gain(&x, &y0[0], sr, t), gain(&x, &y1[0], sr, t));
        assert!((a - b).abs() < 0.01, "at {t} s: hold 0 {a:.3} dB, hold 300 {b:.3} dB");
    }
}

#[test]
fn every_new_hit_waits_again_and_a_short_dip_does_not_restart_the_hold() {
    let sr = 48000.0;
    let mut set = BAND.to_vec();
    set.push(("b1.hold", "400"));
    // two hits with 0.4 s of silence between: the second one gets its full hold too
    let x = hits(sr, 2.5, &[(0.05, -6.0)], 0.1);
    let mut x2 = hits(sr, 2.5, &[(1.2, -6.0)], 1.0);
    for (a, b) in x2.iter_mut().zip(&x) {
        *a += b;
    }
    let x = x2;
    let y = run(&mut eq(&set, sr), &[x.clone()], &[512]);
    let (s, e) = ((1.2 * sr) as usize, ((1.2 + 0.4) * sr) as usize);
    let worst = (s..e).map(|i| (x[i] - y[0][i]).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-5, "the second hit was touched during its hold (diff {worst:e})");
    let g = gain(&x, &y[0], sr, 1.2 + 0.4 + 0.025);
    assert!((g + 6.0).abs() < 0.2, "second hit: {g:.2} dB after its hold");

    // one long hit with a 20 ms near-silent dip 0.8 s in, after the band has moved: the band
    // stays down (a restarted hold would let it release towards 0 dB for 400 ms)
    let mut x = hits(sr, 2.0, &[(0.05, -6.0)], 2.0);
    let (d0, d1) = ((0.85 * sr) as usize, (0.87 * sr) as usize);
    for v in &mut x[d0..d1] {
        *v *= 0.001;
    }
    let y = run(&mut eq(&set, sr), &[x.clone()], &[512]);
    for t in [0.95, 1.1, 1.25] {
        let g = gain(&x, &y[0], sr, t);
        assert!(g < -5.5, "after the dip at {t} s: {g:.2} dB (the hold restarted)");
    }
}

#[test]
fn the_hold_works_with_the_auto_threshold_and_upward_bands() {
    let sr = 48000.0;
    // a held note (no decay): the auto threshold sits |range| under it, so the full range is due
    let x = hits(sr, 1.0, &[(0.05, -6.0)], 1e9);
    for (range, want) in [("-6", -6.0), ("4", 4.0)] {
        let set = [("b1.on", "1"), ("b1.freq", "50"), ("b1.dyn", "1"), ("b1.range", range), ("b1.hold", "250")];
        let y = run(&mut eq(&set, sr), &[x.clone()], &[512]);
        let end = (0.3 * sr) as usize;
        assert!(x[..end] == y[0][..end], "range {range}, auto: moved during the hold");
        // 30 ms after the hold: the full range, as the band without a hold has it
        let y0 = run(&mut eq(&set[..4], sr), &[x.clone()], &[512]);
        let (g, g0) = (gain(&x, &y[0], sr, 0.33), gain(&x, &y0[0], sr, 0.33));
        assert!((g - want).abs() < 0.2 && (g - g0).abs() < 0.2, "range {range}, auto: {g:.2} dB after the hold, {g0:.2} without one, want {want}");
    }
}

#[test]
fn the_report_says_how_long_the_band_was_held() {
    let sr = 48000.0;
    let x = hits(sr, 2.0, &[(0.0, -6.0)], 1.0);
    let mut set = BAND.to_vec();
    set.push(("b1.hold", "500"));
    let mut m = eq(&set, sr);
    run(&mut m, &[x.clone()], &[512]);
    let r = m.report();
    let d = &r["dynamic"][0];
    assert_eq!(d["hold_ms"], 500.0, "{r}");
    let held = d["held_pct"].as_f64().unwrap();
    assert!((held - 25.0).abs() < 0.5, "held {held} % of 2 s, want 25: {r}");
    // without a hold the report is what it was
    let mut m = eq(&BAND, sr);
    run(&mut m, &[x], &[512]);
    let r = m.report();
    assert!(r["dynamic"][0].get("hold_ms").is_none() && r["dynamic"][0].get("held_pct").is_none(), "{r}");
}
