//! End-to-end checks on generated signals. Measure the actual WAV, not just the report.
use serde_json::Value;
use std::{
    f64::consts::TAU,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Case(PathBuf);
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Case {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pult-unmask-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, sr: u32, channels: u16, f: impl Fn(f64, u16) -> f64) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(name), spec).unwrap();
        // Deliberately leave an incomplete hop.
        for i in 0..sr * 2 + 37 {
            for c in 0..channels {
                w.write_sample(f(i as f64 / sr as f64, c) as f32).unwrap()
            }
        }
        w.finalize().unwrap()
    }
    fn read(&self, name: &str) -> Vec<f32> {
        hound::WavReader::open(self.0.join(name))
            .unwrap()
            .samples()
            .map(Result::unwrap)
            .collect()
    }
    fn call(&self, opts: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .args(["unmask", "--focus", "focus", "--bed", "bed"])
            .args(opts)
            .output()
            .unwrap()
    }
    fn run(&self, opts: &[&str]) -> Value {
        let o = self.call(opts);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    }
}
fn tone(t: f64, hz: f64) -> f64 {
    0.1 * (TAU * hz * t).sin()
}
fn db(x: &[f32], sr: u32, hz: f64) -> f64 {
    let (mut a, mut b) = (0., 0.);
    for (i, &v) in x.iter().enumerate() {
        let t = TAU * hz * i as f64 / sr as f64;
        a += t.sin() * v as f64;
        b += t.cos() * v as f64
    }
    20. * (2. * a.hypot(b) / x.len() as f64).log10()
}
#[test]
fn duck_shared_partial_only_and_release() {
    let s = Case::new("tone");
    for sr in [44100, 48000, 96000] {
        s.write(
            "focus",
            sr,
            1,
            |t, _| if t < 1. { tone(t, 1000.) } else { 0. },
        );
        s.write("bed", sr, 1, |t, _| tone(t, 1000.) + tone(t, 4000.));
        let file = format!("out{sr}");
        let report = s.run(&["--out", &file, "--release", "65"]);
        assert!(!report["hotspots"].as_array().unwrap().is_empty());
        let y = s.read(&file);
        assert_eq!(y.len(), 2 * sr as usize + 37);
        let start = sr as usize / 2;
        let active = &y[start..start + sr as usize * 4 / 10];
        let recovered = &y[3 * start..4 * start];
        assert!((-23.01..-22.3).contains(&db(active, sr, 1000.)));
        assert!((db(active, sr, 4000.) + 20.).abs() < 0.01);
        assert!((db(recovered, sr, 1000.) + 20.).abs() < 0.02);
    }
}
#[test]
fn preserve_side_and_reconstruct_from_delta() {
    let s = Case::new("delta");
    s.write("focus", 24000, 1, |t, _| tone(t, 500.));
    s.write("bed", 24000, 2, |t, c| {
        tone(t, 500.) + tone(t, 510.) * if c == 1 { -1. } else { 1. }
    });
    let r = s.run(&["--mid", "--out", "main"]);
    let d = s.run(&["--mid", "--delta", "--out", "removed"]);
    assert_eq!(r["hotspots"], d["hotspots"]);
    let (x, y, z) = (s.read("bed"), s.read("main"), s.read("removed"));
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), z.len());
    assert!(z.iter().any(|v| v.abs() > 0.01));
    for i in 0..x.len() {
        assert_eq!(z[i], z[i ^ 1]);
        assert!((x[i] - y[i] - z[i]).abs() < 3e-8);
    }
}
#[test]
fn silence_zero_depth_and_inverted_key() {
    let s = Case::new("bypass");
    s.write("bed", 24000, 2, |t, _| tone(t, 800.));
    s.write("focus", 24000, 2, |t, c| {
        tone(t, 800.) * if c == 0 { 1. } else { -1. }
    });
    s.run(&["--out", "mid", "--mid"]);
    s.run(&["--out", "linked"]);
    s.run(&["--depth", "0", "--out", "zero"]);
    s.write("focus", 24000, 1, |_, _| 0.);
    let report = s.run(&["--out", "silent"]);
    assert_eq!(report["hotspots"], serde_json::json!([]));
    let x = s.read("bed");
    for f in ["zero", "mid", "silent"] {
        assert!(x == s.read(f))
    }
    assert!(x != s.read("linked"));
}
#[test]
fn nearby_but_distinct_notes_do_not_trigger_a_broad_cut() {
    let s = Case::new("apart");
    s.write("bed", 24000, 1, |t, _| tone(t, 1080.));
    s.write("focus", 24000, 1, |t, _| tone(t, 1000.));
    s.run(&["--out", "out"]);
    let y = s.read("out");
    assert!((db(&y[12000..36000], 24000, 1080.) + 20.).abs() < 0.05);
}
#[test]
fn bass_range_and_stereo_link() {
    let s = Case::new("bass");
    s.write("focus", 24000, 1, |t, _| tone(t, 60.) + tone(t, 1000.));
    s.write("bed", 24000, 2, |t, c| {
        (tone(t, 60.) + tone(t, 1000.)) * if c == 0 { 1. } else { -0.5 }
    });
    s.run(&["--low", "30", "--high", "180", "--out", "out"]);
    let y = s.read("out");
    for p in y.chunks_exact(2) {
        assert_eq!(p[1], -0.5 * p[0])
    }
    let l: Vec<_> = y.iter().step_by(2).copied().collect();
    assert!(db(&l[12000..36000], 24000, 60.) < -22.);
    assert!((db(&l[12000..36000], 24000, 1000.) + 20.).abs() < 0.01);
}
#[test]
fn protect_sources_and_reject_bad_inputs() {
    let s = Case::new("invalid");
    s.write("focus", 24000, 1, |_, _| 0.);
    s.write("bed", 24000, 1, |_, _| 0.);
    let original = fs::read(s.0.join("focus")).unwrap();
    for flags in [
        ["--out", "focus"],
        ["--high", "15000"],
        ["--depth", "NaN"],
        ["--low", "12000"],
        ["--mid", "--mid"],
    ] {
        let o = s.call(&flags);
        assert!(!o.status.success() && o.stdout.is_empty())
    }
    assert!(fs::read(s.0.join("focus")).unwrap() == original);
    s.write("bed", 48000, 1, |_, _| 0.);
    assert!(!s.call(&["--out", "new"]).status.success());
    assert!(!s.0.join("new").exists());
}
