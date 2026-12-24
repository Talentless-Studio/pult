//! `pult unstable` on synthetic voices: an intermittent 2.5 kHz burst is found and cut, a constant
//! resonance and an intermittent dip are not called unstable; options, files and refusals.
use pult_dsp::biquad::{Biquad, Coefs};
use serde_json::Value;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;

const SR: f64 = 48000.0;
const SECONDS: f64 = 12.0;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
impl Scratch {
    fn new(label: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("pult-unstable-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

fn write(path: &str, x: &[f64]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SR as u32,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &v in x {
        w.write_sample(v as f32).unwrap();
    }
    w.finalize().unwrap();
}

/// A sung line: eight notes of 0.5 s (165-247 Hz, levels +-2 dB) with 1/k harmonics up to 10 kHz,
/// in phrases of 3 s with 0.4 s rests.
fn voice() -> Vec<f64> {
    let notes = [196.0, 220.0, 247.0, 220.0, 196.0, 175.0, 165.0, 196.0];
    let gains = [1.0, 0.8, 1.2, 0.9, 1.1, 0.85, 1.0, 1.15];
    let n = (SR * SECONDS) as usize;
    let mut phase = 0.0f64;
    (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            let k = (t / 0.5) as usize % notes.len();
            phase += TAU * notes[k] / SR;
            let mut v = 0.0;
            for h in 1..60 {
                if h as f64 * notes[k] < 10000.0 {
                    v += 0.3 / h as f64 * (h as f64 * phase).sin();
                }
            }
            v * gains[k] * phrase(t) * 0.3
        })
        .collect()
}

fn phrase(t: f64) -> f64 {
    let pos = t % 3.4;
    if pos > 3.0 {
        0.0
    } else {
        (pos / 0.02).min((3.0 - pos) / 0.02).min(1.0)
    }
}

/// 1 while a 0.3 s event is on (every 1.5 s from 0.4 s: a fifth of the time), 10 ms ramps.
fn events(t: f64) -> f64 {
    if t < 0.4 {
        return 0.0;
    }
    let pos = (t - 0.4) % 1.5;
    if pos >= 0.3 {
        0.0
    } else {
        (pos / 0.01).min((0.3 - pos) / 0.01).min(1.0)
    }
}

fn filtered(x: &[f64], c: Coefs) -> Vec<f64> {
    let mut f = Biquad::default();
    x.iter().map(|&v| f.process(&c, v)).collect()
}

fn unstable(args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_pult"))
        .arg("unstable")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn fails(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_pult"))
        .args(args)
        .output()
        .unwrap();
    assert!(!out.status.success(), "{args:?} should fail");
    String::from_utf8_lossy(&out.stderr).to_string()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// Proposed bands within `oct` octaves of `hz`.
fn proposed_near(r: &Value, hz: f64, oct: f64) -> Vec<Value> {
    r["proposal"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| (f(&b["hz"]) / hz).log2().abs() <= oct)
        .cloned()
        .collect()
}

fn grid_near(r: &Value, hz: f64, oct: f64) -> Vec<Value> {
    r["bands"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| (f(&b["hz"]) / hz).log2().abs() <= oct)
        .cloned()
        .collect()
}

#[test]
fn an_intermittent_burst_is_found_and_cut() {
    let d = Scratch::new("burst");
    let v = voice();
    // a 2.5 kHz tone in a fifth of the time, about 15 dB over the voice's own 2.5 kHz region
    let x: Vec<f64> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / SR;
            s + 0.09 * (TAU * 2500.0 * t).sin() * events(t) * phrase(t)
        })
        .collect();
    let path = d.path("burst.wav");
    write(&path, &x);
    let r = unstable(&[&path]);
    let near = proposed_near(&r, 2500.0, 1.0 / 6.0);
    assert_eq!(
        near.len(),
        1,
        "the burst must be proposed: {}",
        r["proposal"]
    );
    let b = &near[0];
    // the strongest instability of the take
    let top = r["proposal"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| f(&p["why"]["excess_db"]))
        .fold(f64::MIN, f64::max);
    assert_eq!(f(&b["why"]["excess_db"]), top, "{}", r["proposal"]);
    assert!(f(&b["why"]["excess_db"]) > 8.0, "{b}");
    // a cut within the cap, measured again: the jump falls
    assert!((-4.0..=-2.0).contains(&f(&b["range_db"])), "{b}");
    assert!(
        f(&b["effect"]["jump_db"]) < f(&b["why"]["jump_db"]) - 0.5,
        "{b}"
    );
    // the burst's own times are where it says to listen
    let first = &b["why"]["loudest_runs"][0];
    let start = f(&first["start_s"]);
    assert!(
        events(start + 0.1) > 0.0 || events(start + 0.05) > 0.0,
        "{first}"
    );
    // the whole proposal: loudness back within 0.5 LU, every band within 3 dB of the raw track
    let e = &r["effect"];
    assert!(f(&e["loudness_change_lu"]).abs() < 0.5, "{e}");
    assert!(f(&e["largest_tone_change_db"]).abs() <= 3.0, "{e}");
    assert!(
        f(&e["cuts_loudness_lu"]) < 0.0 && f(&e["makeup_db"]) >= 0.0,
        "{e}"
    );
    let chain = r["chain"].as_str().unwrap();
    assert!(
        chain.starts_with("eq ") && chain.contains("dyn=1") && chain.contains("auto=0"),
        "{chain}"
    );
    assert!(
        !chain.contains("range=0") && !chain.contains("range=+"),
        "cuts only: {chain}"
    );
    // the analyzer view sees the burst in max hold
    assert!(
        r["spectrum"]["sticks_out"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| (f(&p["hz"]) / 2500.0).log2().abs() < 0.2),
        "{}",
        r["spectrum"]["sticks_out"]
    );
}

#[test]
fn a_constant_resonance_is_not_unstable() {
    let d = Scratch::new("reso");
    // +12 dB at 2.5 kHz all the time: it sticks out of the spectrum, it does not jump
    let x = filtered(&voice(), Coefs::peak(2500.0, 4.0, 12.0, SR));
    let path = d.path("reso.wav");
    write(&path, &x);
    let r = unstable(&[&path]);
    assert!(
        proposed_near(&r, 2500.0, 1.0 / 3.0).is_empty(),
        "{}",
        r["proposal"]
    );
    for b in grid_near(&r, 2500.0, 1.0 / 6.0) {
        assert!(f(&b["excess_db"]) < 2.0 && b["unstable"] == false, "{b}");
    }
    // the analyzer shows it as a static peak
    assert!(
        r["spectrum"]["sticks_out"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| (f(&p["hz"]) / 2500.0).log2().abs() < 0.2),
        "{}",
        r["spectrum"]["sticks_out"]
    );
}

#[test]
fn an_intermittent_dip_is_ignored() {
    let d = Scratch::new("dip");
    let v = voice();
    // -20 dB at 2.5 kHz in a fifth of the time: a dip is never filled
    let notched = filtered(&v, Coefs::peak(2500.0, 2.0, -20.0, SR));
    let x: Vec<f64> = v
        .iter()
        .zip(&notched)
        .enumerate()
        .map(|(i, (&a, &b))| {
            let m = events(i as f64 / SR);
            a * (1.0 - m) + b * m
        })
        .collect();
    let path = d.path("dip.wav");
    write(&path, &x);
    let r = unstable(&[&path]);
    assert!(
        proposed_near(&r, 2500.0, 1.0 / 3.0).is_empty(),
        "{}",
        r["proposal"]
    );
    for b in grid_near(&r, 2500.0, 1.0 / 6.0) {
        assert!(f(&b["excess_db"]) < 2.0, "{b}");
    }
    // nothing anywhere is boosted
    let chain = r["chain"].as_str().unwrap_or("");
    assert!(!chain.contains("gain="), "{chain}");
}

#[test]
fn options_files_and_refusals() {
    let d = Scratch::new("options");
    let v = voice();
    let x: Vec<f64> = v
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let t = i as f64 / SR;
            s + 0.09 * (TAU * 2500.0 * t).sin() * events(t) * phrase(t)
        })
        .collect();
    let path = d.path("burst.wav");
    write(&path, &x);
    // --range caps every band, --max keeps the strongest
    let (chain, json) = (d.path("dyn.txt"), d.path("report.json"));
    let r = unstable(&[
        &path, "--range", "-2", "--max", "1", "--chain", &chain, "--json", &json,
    ]);
    let bands = r["proposal"].as_array().unwrap();
    assert_eq!(bands.len(), 1, "{}", r["proposal"]);
    assert!(f(&bands[0]["range_db"]) >= -2.0, "{}", bands[0]);
    assert!(
        (f(&bands[0]["hz"]) / 2500.0).log2().abs() <= 1.0 / 6.0,
        "{}",
        bands[0]
    );
    assert!(
        r["dropped"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["reason"].as_str().unwrap().contains("--max")),
        "{}",
        r["dropped"]
    );
    // the files: the eq line exactly, the same JSON as stdout
    assert_eq!(
        std::fs::read_to_string(&chain).unwrap().trim(),
        r["chain"].as_str().unwrap()
    );
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(saved, r);
    // the chain file runs as it is
    let out = d.path("out.wav");
    let run = Command::new(env!("CARGO_BIN_EXE_pult"))
        .args(["run", &chain, &path, &out])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    // never overwrite, never past 6 dB, a valid --max
    assert!(fails(&["unstable", &path, "--json", &json]).contains("exists"));
    assert!(fails(&["unstable", &path, "--range", "7"]).contains("--range"));
    assert!(fails(&["unstable", &path, "--max", "9"]).contains("--max"));
    assert!(fails(&["unstable", &path, "--bogus"]).contains("unknown"));
    // too little to measure
    let silent = d.path("silent.wav");
    write(&silent, &vec![0.0; 48000]);
    assert!(fails(&["unstable", &silent]).contains("too"));
    let tiny = d.path("tiny.wav");
    write(&tiny, &vec![0.1; 100]);
    assert!(fails(&["unstable", &tiny]).contains("too"));
    assert!(Path::new(&chain).exists());
}
