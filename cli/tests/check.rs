use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Scratch {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("pult-check-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, file: &str, rate: u32, seconds: u32, mut sample: impl FnMut(f64) -> f32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(file), spec).unwrap();
        for i in 0..rate * seconds {
            w.write_sample(sample(i as f64 / rate as f64)).unwrap()
        }
        w.finalize().unwrap()
    }
    fn write_stereo(&self, file: &str, rate: u32, seconds: u32, mut sample: impl FnMut(f64) -> (f32, f32)) {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(file), spec).unwrap();
        for i in 0..rate * seconds {
            let (l, r) = sample(i as f64 / rate as f64);
            w.write_sample(l).unwrap();
            w.write_sample(r).unwrap()
        }
        w.finalize().unwrap()
    }
    fn check(&self, args: &[&str]) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .arg("check")
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
}
fn tone(t: f64, hz: f64) -> f32 {
    (std::f64::consts::TAU * t * hz).sin() as f32 * 0.1
}
#[test]
fn balance_sections_and_reference() {
    let d = Scratch::new("balance");
    let mut seed = 17u32;
    d.write("beat", 48000, 9, |_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32 / i32::MAX as f32) * 0.085
    });
    d.write("vox", 48000, 8, |t| {
        if t < 4. {
            tone(t, 1000.) * 0.5
        } else {
            0.
        }
    });
    fs::write(
        d.0.join("parts"),
        "# seconds\n0 4 куплет 1 # comment\n4 8 пауза",
    )
    .unwrap();
    let r = d.check(&[
        "--beat",
        "beat",
        "--vox",
        "vox",
        "--ref-beat",
        "beat",
        "--ref-vox",
        "vox",
        "--sections",
        "parts",
        "--json",
        "result",
    ]);
    assert_eq!(
        r,
        serde_json::from_slice::<Value>(&fs::read(d.0.join("result")).unwrap()).unwrap()
    );
    let s = &r["sections"][0];
    assert_eq!(s["name"], "куплет 1");
    // White noise K-weighting adds about 3.1 dB at 48 kHz.
    let diff = s["vox_minus_beat_lu"].as_f64().unwrap();
    assert!((diff + 6.).abs() < 0.3, "{diff}");
    assert!(r["sections"][1]["vox_lufs"].is_null());
    assert_eq!(r["mix_minus_ref"]["vox_minus_beat_lu"]["p50"], 0.);
    assert!(r["vox"]["side_minus_mid_db"].is_null());
    assert!(r["notes"].as_array().unwrap().len() >= 3);
}
#[test]
fn high_shelf_and_range() {
    let d = Scratch::new("shelf");
    d.write("dry", 44100, 5, |t| tone(t, 900.) + tone(t, 7000.));
    d.write("vox", 44100, 5, |t| {
        tone(t, 900.) + tone(t, 7000.) * if t >= 1. { 2. } else { 1. }
    });
    let r = d.check(&[
        "--vox", "vox", "--beat", "dry", "--dry", "dry", "--from", "1", "--to", "5", "--mix", "vox",
    ]);
    assert!((r["tone_vs_dry_db"]["5120-10240"].as_f64().unwrap() - 6.02).abs() < 0.01);
    assert!(r["outside_3_db_hz"]
        .as_array()
        .unwrap()
        .iter()
        .any(|x| x == "5120-10240"));
    assert!(r["mix"]["lra_lu"].as_f64().unwrap() < 0.01);
}
#[test]
fn silence_and_mixed_rates() {
    let d = Scratch::new("silent");
    d.write("a", 48000, 4, |_| 0.);
    d.write("b", 44100, 4, |_| 0.);
    let r = d.check(&["--vox", "a", "--beat", "b"]);
    assert!(r["vox_minus_beat_lu"]["p50"].is_null());
    assert!(r["vox"]["crest_db"].is_null());
    assert!(r["notes"].to_string().contains("sample rate"));
}
#[test]
fn invalid_flags() {
    for args in [
        &["--vox", "a", "--beat", "b", "--ref-mix", "c"],
        &["--vox", "a", "--beat", "b", "--from", "NaN"],
        &["--vox", "a", "--beat", "b", "--unknown", "0"],
    ] {
        let o = Command::new(env!("CARGO_BIN_EXE_pult"))
            .arg("check")
            .args(args)
            .output()
            .unwrap();
        assert!(!o.status.success() && o.stdout.is_empty());
    }
}

/// Lil Krain's case on stems: a centred lead plus two unrelated doubles, one per side, against a
/// mono beat. The vocal sinks in mono against the beat; the suggested width, rendered with
/// `pult run`, brings the stereo and mono balances within 0.3 dB.
#[test]
fn mono_fold_flags_wide_doubles_and_the_width_fixes_them() {
    let d = Scratch::new("fold");
    let mut seeds = [5u32, 77, 901, 4242];
    let mut noise = move |k: usize| {
        seeds[k] = seeds[k].wrapping_mul(1664525).wrapping_add(1013904223);
        seeds[k] as i32 as f32 / i32::MAX as f32
    };
    d.write("beat", 48000, 10, |_| noise(0) * 0.1);
    // the phrases: 1 s sung, 0.5 s rest
    let on = |t: f64| (t * 2.) as usize % 3 != 2;
    d.write_stereo("vox", 48000, 10, |t| {
        let (lead, a, b) = (noise(1) * 0.08, noise(2) * 0.08, noise(3) * 0.08);
        if on(t) {
            (lead + a, lead + b)
        } else {
            (0., 0.)
        }
    });
    let r = d.check(&["--vox", "vox", "--beat", "beat"]);
    let f = &r["mono_fold"];
    // the beat is a mono file: centred, played on both sides
    assert_eq!(f["beat"]["drop_db"], 0., "{f}");
    // lead and side doubles of equal power: fold 1.5 / stereo 2 = -1.25 dB
    let drop = f["vox"]["drop_db"].as_f64().unwrap();
    assert!((drop + 1.25).abs() < 0.05, "{f}");
    let change = f["change_db"].as_f64().unwrap();
    assert!((change - drop).abs() < 0.011, "{f}");
    let st = f["vox_minus_beat_lu"]["stereo"].as_f64().unwrap();
    assert!((f["vox_minus_beat_lu"]["mono"].as_f64().unwrap() - st - change).abs() < 0.011, "{f}");
    assert_eq!(f["flag"], true);
    let line = f["line"].as_str().unwrap();
    let w = f["width"].as_f64().unwrap();
    // fold / (fold + k^2 side) = 10^-0.02 with side / fold = 1/3: k = sqrt(3 (10^0.02 - 1)) = 0.376
    assert!((w - 37.6).abs() < 0.5, "{f}");
    assert!(r["notes"].to_string().contains(line), "{}", r["notes"]);
    // rendered with that width: within 0.3 dB, no flag
    let o = Command::new(env!("CARGO_BIN_EXE_pult"))
        .current_dir(&d.0)
        .args(["run", line, "vox", "vox_w.wav"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r = d.check(&["--vox", "vox_w.wav", "--beat", "beat"]);
    let f = &r["mono_fold"];
    let change = f["change_db"].as_f64().unwrap();
    assert!(change.abs() < 0.3 && f["flag"] == false, "{f}");
    assert!((change + 0.2).abs() < 0.03, "{f}");
    println!("before: width {w}; after: {f}");
    // a mono vocal against a wide beat: louder in mono, and no width on the vocal helps
    d.write_stereo("wide", 48000, 10, |_| (noise(0) * 0.1, noise(3) * 0.1));
    d.write("mono_vox", 48000, 10, |t| if on(t) { noise(1) * 0.1 } else { 0. });
    let r = d.check(&["--vox", "mono_vox", "--beat", "wide"]);
    let f = &r["mono_fold"];
    assert!(f["change_db"].as_f64().unwrap() > 2.9 && f["flag"] == true && f["width"].is_null(), "{f}");
    assert!(f["why"].as_str().unwrap().contains("mono"), "{f}");
}
