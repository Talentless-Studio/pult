//! Not a test of behaviour: prints the true-peak overshoot (dB over the ceiling, as read by a
//! 4x12, an 8x24 and a 16x48 meter) for detector variants. Run with
//! `./cargo.sh test -p pult-limiter --test explore -- --ignored --nocapture`.
use pult_core::Module;
use pult_dsp::truepeak::true_peak;
use pult_limiter::Limiter;
use pult_testkit::{apply, run, set_defaults, signal};
use std::f64::consts::PI;

#[test]
#[ignore]
fn detector_variants() {
    for sr in [44100.0, 48000.0, 96000.0] {
        let n = sr as usize;
        let signals: Vec<(&str, Vec<f32>)> = vec![
            ("programme", signal::programme(sr, 3.0, 12.0)),
            ("fs/4", (0..2 * n).map(|i| if (i / 3000) % 2 == 0 { (1.4 * (2.0 * PI * 0.25 * i as f64 + PI / 4.0).sin()) as f32 } else { 0.0 }).collect()),
            ("square", (0..n).map(|i| if (i / 50) % 2 == 0 { 1.0 } else { -1.0 }).collect()),
            ("noise", signal::noise(2 * n, 11, 2.0)),
            ("sweep", (0..2 * n).map(|i| { let t = i as f64 / sr; (2.0 * (2.0 * PI * (8000.0 * t + 3000.0 * t * t)).sin()) as f32 }).collect()),
            ("clicks", (0..n).map(|i| if i % 4001 == 0 { 3.0 } else if i % 4001 == 1 { -3.0 } else { 0.0 }).collect()),
        ];
        for (taps, atten) in [(12, 90.0), (16, 90.0), (16, 60.0), (24, 60.0), (32, 60.0), (32, 90.0), (48, 70.0)] {
            let mut line = format!("{sr:>6} taps {taps} atten {atten}:");
            for (name, x) in &signals {
                let mut worst = [f64::MIN; 3];
                for settings in [vec![("ceiling", "-1")], vec![("ceiling", "-1"), ("gain", "6"), ("lookahead", "0.3"), ("release", "5"), ("slow", "0")]] {
                    let mut m = Limiter::with_detector(taps, atten);
                    set_defaults(&mut m);
                    apply(&mut m, &settings);
                    m.prepare(sr, 1);
                    // trailing silence: the limiter must see the signal end, or the meter measures a cut it never saw
                    let mut x = x.clone();
                    x.extend(std::iter::repeat(0.0).take(4000));
                    let y = run(&mut m, &[x], &[512]);
                    for (k, (os, t)) in [(4usize, 12usize), (8, 24), (16, 48)].iter().enumerate() {
                        worst[k] = worst[k].max(20.0 * true_peak(&y[0], *os, *t).log10() + 1.0);
                    }
                }
                line.push_str(&format!("  {name} {:+.3}/{:+.3}/{:+.3}", worst[0], worst[1], worst[2]));
            }
            println!("{line}");
        }
    }
}
