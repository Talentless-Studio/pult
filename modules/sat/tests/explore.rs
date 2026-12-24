//! Measurements behind the numbers in NOTES.md, printed (run with `--ignored --nocapture`).
use pult_core::Module;
use pult_sat::Sat;
use pult_testkit::{apply, run, set_defaults};
use std::f64::consts::PI;

fn amp(y: &[f32], freq: f64, n: usize, sr: f64) -> f64 {
    let y = &y[y.len() - n..];
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let (s, c) = (2.0 * PI * freq * i as f64 / sr).sin_cos();
        re += v as f64 * c;
        im += v as f64 * s;
    }
    2.0 * (re * re + im * im).sqrt() / n as f64
}

/// Aliasing of a 5 kHz tone (everything at multiples of 1 kHz that are not harmonics), dBc, all
/// wet, per style / drive / level, at 48 kHz (8x).
#[test]
#[ignore]
fn aliasing_table() {
    let sr = 48000.0;
    for (style, drives) in [("tape", [1.78, 5.92, 14.8, 29.6]), ("tube", [1.40, 4.66, 11.64, 23.3])] {
        for drive in drives {
            let mut row = format!("{style} drive {drive:5.2}:");
            for level in [-18.0, -12.0, -6.0, 0.0] {
                let mut m = Sat::new();
                set_defaults(&mut m);
                apply(&mut m, &[("style", style), ("drive", &format!("{drive}")), ("mix", "100"), ("wet", "0")]);
                m.prepare(sr, 1);
                let a = 10f64.powf(level / 20.0);
                let x: Vec<f32> = (0..24000).map(|i| (a * (2.0 * PI * 5000.0 * i as f64 / sr).sin()) as f32).collect();
                let y = run(&mut m, &[x], &[512]);
                let n = 9600;
                let f0 = amp(&y[0], 5000.0, n, sr);
                let alias: f64 = (1..24).filter(|k| k % 5 != 0).map(|k| amp(&y[0], 1000.0 * k as f64, n, sr).powi(2)).sum::<f64>().sqrt();
                row += &format!("  {level:+4} dBFS: {:6.1}", 20.0 * (alias / f0).log10());
            }
            println!("{row}");
        }
    }
}
