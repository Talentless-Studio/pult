//! Black-box tests. All inputs are synthetic and live only for one test.
use serde_json::Value;
use std::{
    f64::consts::TAU,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Take(PathBuf);

impl Drop for Take {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Take {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pult-restore-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, sr: u32, channels: u16, samples: &[f32]) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join("in.wav"), spec).unwrap();
        for &v in samples {
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
    }

    fn read(&self, name: &str) -> Vec<f32> {
        let mut r = hound::WavReader::open(self.0.join(name)).unwrap();
        let source = hound::WavReader::open(self.0.join("in.wav")).unwrap();
        assert_eq!(r.spec(), source.spec());
        assert_eq!(r.duration(), source.duration());
        r.samples::<f32>().map(Result::unwrap).collect()
    }

    fn cmd(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .args(["restore", "in.wav"])
            .args(args)
            .output()
            .unwrap()
    }

    fn run(&self, args: &[&str]) -> Value {
        let out = self.cmd(args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

fn vowel(sr: u32) -> Vec<f32> {
    (0..sr)
        .map(|i| {
            let p = TAU * 198. * i as f64 / sr as f64;
            (0.14 * p.sin() + 0.052 * (3. * p + 0.1).sin() + 0.017 * (5. * p + 0.5).cos()) as f32
        })
        .collect()
}

#[test]
fn localized_repair_at_multiple_rates_against_known_clean_signal() {
    for rate in [44100, 48000, 96000, 192000] {
        let t = Take::new(&format!("vowel-{rate}"));
        let clean = vowel(rate);
        let mut x = clean.clone();
        let sr = rate as usize;
        let at = [sr * 8 / 100, sr * 23 / 100, sr * 38 / 100, sr * 53 / 100];
        x[at[0]] += 0.2;
        x[at[1]] -= 0.18;
        x[at[1] + 1] += 0.09;
        for v in &mut x[at[2]..at[2] + sr / 5000] {
            *v += 0.15;
        }
        // A damped click. Leaving the tail in the predictor can destroy
        // more of the underlying vowel than the original click did.
        for j in 0..(0.00046 * sr as f64).round() as usize {
            let s = j as f64 / sr as f64;
            x[at[3] + j] += (0.23 * (-s / 0.00012).exp() * (TAU * 6500. * s).sin()) as f32;
        }
        t.write(rate, 1, &x);
        let preview = t.run(&[]);
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
        let args = [
            "--out",
            "out.wav",
            "--delta",
            "diff.wav",
            "--json",
            "review.json",
        ];
        let r = t.run(&args);
        assert_eq!(r["events"], preview["events"]);
        assert_eq!(
            r,
            serde_json::from_slice::<Value>(&fs::read(t.0.join("review.json")).unwrap()).unwrap()
        );
        assert_eq!(r["repaired"], 4, "{rate}: {r}");
        let y = t.read("out.wav");
        let z = t.read("diff.wav");
        let mut inside = vec![false; sr];
        for (row, pos) in r["events"].as_array().unwrap().iter().zip(at) {
            let a = row["start_frame"].as_u64().unwrap() as usize;
            let b = row["end_frame"].as_u64().unwrap() as usize;
            assert!((a..b).contains(&pos));
            assert_eq!(row["status"], "repaired");
            assert!((b - a) * 10000 <= 12 * sr);
            inside[a..b].fill(true);
            let err = |v: &[f32]| {
                (pos - sr / 500..pos + sr / 500)
                    .map(|i| (v[i] - clean[i]).powi(2))
                    .sum::<f32>()
            };
            assert!(err(&y) < 0.01 * err(&x), "{rate} Hz, frame {pos}: {row}");
        }
        for i in 0..sr {
            if !inside[i] {
                assert_eq!(y[i].to_bits(), x[i].to_bits());
            }
            assert_eq!(z[i], x[i] - y[i]);
            assert!((x[i] - (y[i] + z[i])).abs() < 1e-7);
        }
        assert_eq!(r["changed_samples"], z.iter().filter(|&&v| v != 0.).count());
    }
}

#[test]
fn protect_vowel_onsets_delayed_stops_and_sibilants() {
    let t = Take::new("consonants");
    let mut x = vowel(48000);
    x[..3000].fill(0.);
    x[3000] += 0.65;
    // A narrow stop burst precedes voicing by 6 ms.
    x[10000..16288].fill(0.);
    x[16000] = -0.13;
    for (i, v) in x[16288..16432].iter_mut().enumerate() {
        *v *= (0.5 - 0.5 * (std::f64::consts::PI * i as f64 / 144.).cos()) as f32;
    }
    // A strong spike inside a much quieter hiss clears the contrast
    // threshold. The surrounding spectrum should still veto the edit.
    for (i, v) in x[22000..30000].iter_mut().enumerate() {
        let p = TAU * i as f64 / 48000.;
        *v = (0.009 * (8100. * p).sin() + 0.004 * (6700. * p).cos()) as f32;
    }
    x[26000] += 0.65;
    // More than a millisecond of frication, with a bright leading edge.
    for (i, v) in x[36000..36120].iter_mut().enumerate() {
        *v += (0.15 * (1. - i as f64 / 120.) * (TAU * i as f64 / 5.).cos()) as f32;
    }
    x[43000..].fill(0.);
    t.write(48000, 1, &x);
    let r = t.run(&["--out", "y"]);
    assert_eq!(r["repaired"], 0, "{r}");
    let rows = r["events"].as_array().unwrap();
    for reason in ["attack_or_release", "bright_context"] {
        assert!(rows.iter().any(|e| e["reason"] == reason), "{r}");
    }
    assert!(
        rows.iter()
            .any(|e| e["start_frame"] == 16000 && e["reason"] == "attack_or_release"),
        "{r}"
    );
    assert_eq!(t.read("y"), x);
}

#[test]
fn periodic_excitation_and_edges_stay_intact() {
    let t = Take::new("train");
    let mut x = vowel(48000);
    for i in (8000..16000).step_by(336) {
        x[i] += 0.04;
    }
    x[0] = 0.9;
    x[47999] = -0.9;
    t.write(48000, 1, &x);
    let r = t.run(&["--out", "y"]);
    assert_eq!(r["repaired"], 0);
    assert!(r["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["reason"] == "cluster"));
    assert_eq!(t.read("y"), x);
}

#[test]
fn higher_threshold_cannot_unmask_a_cluster_or_erase_a_smooth_offset() {
    let t = Take::new("guard");
    let mut x = vowel(48000);
    x[12000] += 0.3;
    x[12336] += 0.01;
    // Both edges are conspicuous. Filling the entire gap would remove
    // a sustained offset, so leave it for review.
    for v in &mut x[30000..30024] {
        *v += 0.15;
    }
    t.write(48000, 1, &x);
    for threshold in ["14", "18", "36"] {
        let r = t.run(&["--threshold-db", threshold]);
        assert_eq!(r["repaired"], 0, "{r}");
        assert_eq!(r["events"][0]["reason"], "cluster", "{r}");
        assert!(
            r["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["reason"] == "uncertain_prediction"),
            "{r}"
        );
    }
}

#[test]
fn stereo_channels_and_amount_are_independent_and_repeatable() {
    let t = Take::new("stereo");
    let mut x: Vec<f32> = vowel(48000).into_iter().flat_map(|v| [v, -v]).collect();
    x[16001] -= 0.25;
    x[46000] += 0.18;
    t.write(48000, 2, &x);
    let r = t.run(&["--out", "full"]);
    assert_eq!(r["repaired"], 2);
    assert_eq!(r["events"][0]["channel"], 2);
    assert_eq!(r["events"][1]["channel"], 1);
    let full = t.read("full");
    t.run(&["--out", "half", "--amount", "50"]);
    t.run(&["--out", "zero", "--amount", "0"]);
    t.run(&["--delta", "delta"]);
    t.run(&["--out", "again"]);
    assert_eq!(t.read("zero"), x);
    assert_eq!(t.read("again"), full);
    let half = t.read("half");
    let diff = t.read("delta");
    for i in 0..x.len() {
        assert_eq!(half[i], (x[i] + full[i]) * 0.5);
        assert_eq!(diff[i], x[i] - full[i]);
        assert_eq!(x[i] != full[i], matches!(i, 16001 | 46000));
    }
}

#[test]
fn duration_threshold_and_silence() {
    let t = Take::new("limits");
    let mut x = vowel(48000);
    x[24000..24010].iter_mut().for_each(|v| *v += 0.15);
    t.write(48000, 1, &x);
    let r = t.run(&["--max-ms", "0.2", "--out", "same"]);
    assert_eq!(r["events"][0]["reason"], "duration");
    assert_eq!(t.read("same"), x);
    let mut quiet = vowel(48000);
    quiet[24000] += 0.01;
    t.write(48000, 1, &quiet);
    assert_eq!(t.run(&["--threshold-db", "14"])["repaired"], 1);
    assert_eq!(t.run(&["--threshold-db", "36"])["repaired"], 0);
    t.write(48000, 1, &[0.; 3]);
    assert_eq!(t.run(&[])["repaired"], 0);
    let mut silence = vec![0.; 4800];
    silence[2400] = 0.2;
    t.write(48000, 1, &silence);
    t.run(&["--out", "quiet"]);
    assert_eq!(t.read("quiet"), vec![0.; 4800]);
}

#[test]
fn bad_options_audio_and_colliding_destinations_never_overwrite_or_leave_partial_outputs() {
    let t = Take::new("errors");
    t.write(48000, 1, &vowel(48000));
    let original = fs::read(t.0.join("in.wav")).unwrap();
    fs::hard_link(t.0.join("in.wav"), t.0.join("alias")).unwrap();
    for args in [
        &["--out", "in.wav"][..],
        &["--out", "y", "--delta", "alias"],
        &["--out", "y", "--delta", "./y"],
        &["--out", "y", "--delta", "z", "--json", "in.wav"],
        &["--out", "y", "--out", "z"],
        &["--json", "--out"],
        &["--delta"],
        &["--amount", "NaN"],
        &["--amount", "101"],
        &["--max-ms", "0"],
        &["--threshold-db", "inf"],
        &["--threshold-db", "13"],
        &["--bad"],
    ] {
        let o = t.cmd(args);
        assert!(!o.status.success() && o.stdout.is_empty(), "{args:?}");
        assert_eq!(fs::read(t.0.join("in.wav")).unwrap(), original);
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), 2, "{args:?}");
    }
    for (sr, v) in [(8000, &[0.][..]), (48000, &[]), (48000, &[f32::NAN])] {
        t.write(sr, 1, v);
        assert!(!t.cmd(&["--out", "y"]).status.success());
        assert!(!t.0.join("y").exists());
    }
}
