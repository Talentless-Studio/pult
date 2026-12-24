//! `pult ab` on files of different lengths: a processed version that is longer than the source
//! (trailing silence, as a REAPER project-length render has) must compare as if it were not.
use std::path::{Path, PathBuf};
use std::process::Command;

fn write(path: &Path, x: &[f32]) {
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &v in x {
        w.write_sample(v).unwrap();
    }
    w.finalize().unwrap();
}

#[test]
fn extra_length_does_not_bias_the_comparison() {
    let dir: PathBuf = std::env::temp_dir().join(format!("pult-ab-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // 4 s of a few partials with a slow tremolo
    let src: Vec<f32> = (0..4 * 48000)
        .map(|i| {
            let t = i as f64 / 48000.0;
            let body: f64 = [220.0, 880.0, 3100.0, 7000.0].iter().map(|f| (std::f64::consts::TAU * f * t).sin() / 8.0).sum();
            (body * (0.6 + 0.4 * (std::f64::consts::TAU * 3.0 * t).sin())) as f32
        })
        .collect();
    // b = the source 2 dB down, delayed by 100 samples, followed by 6 s of silence
    let mut long: Vec<f32> = vec![0.0; 100];
    long.extend(src.iter().map(|v| v * 10f32.powf(-2.0 / 20.0)));
    long.extend(std::iter::repeat(0.0).take(6 * 48000));
    let (s, b) = (dir.join("src.wav"), dir.join("long.wav"));
    write(&s, &src);
    write(&b, &long);
    let out = Command::new(env!("CARGO_BIN_EXE_pult")).args(["ab", s.to_str().unwrap(), s.to_str().unwrap(), b.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let d = &v["b_minus_a"];
    assert_eq!(v["b"]["lag"], 100);
    assert!((d["lufs"].as_f64().unwrap() + 2.0).abs() < 0.05, "{d}");
    assert!(d["tone_max_db"].as_f64().unwrap() < 0.1, "a plain gain change must read as no tonal change: {d}");
    assert!(d["null_db"].as_f64().unwrap() < -80.0, "{d}");
    // a version 40 samples shorter than the source (a REAPER render with time bounds loses a few
    // samples at the end): the missing tail is not a difference
    let short = dir.join("short.wav");
    write(&short, &src[..src.len() - 40]);
    let out = Command::new(env!("CARGO_BIN_EXE_pult")).args(["ab", s.to_str().unwrap(), s.to_str().unwrap(), short.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(v["b_minus_a"]["null_db"].as_f64().unwrap() < -80.0, "{}", v["b_minus_a"]);
    assert!((v["compared_s"].as_f64().unwrap() - (src.len() - 40) as f64 / 48000.0).abs() < 0.001);
    // a stereo version with two identical channels against the mono source: compared as mono,
    // with a note (not 3 LU louder and un-nullable)
    let stereo = dir.join("stereo.wav");
    {
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(&stereo, spec).unwrap();
        for &v in &src {
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_pult")).args(["ab", s.to_str().unwrap(), s.to_str().unwrap(), stereo.to_str().unwrap()]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(v["note"].as_str().unwrap().contains("mono mix"), "{v}");
    assert_eq!(v["b"]["stereo"]["correlation"], 1.0, "{}", v["b"]);
    assert!(v["b_minus_a"]["lufs"].as_f64().unwrap().abs() < 0.05 && v["b_minus_a"]["null_db"].as_f64().unwrap() < -80.0, "{}", v["b_minus_a"]);
    let _ = std::fs::remove_dir_all(&dir);
}
