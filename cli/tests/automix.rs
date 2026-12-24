//! Whole CLI, including preview, file safety and direct replay through the
//! individual commands. All fixtures are generated in a private directory.
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Work(PathBuf);

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const SR: u32 = 16000;
const FOCUS: &str = "Мелодия #1.wav";
const BED: &str = "band.wav";

impl Work {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("automix-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(
        &self,
        name: &str,
        sr: u32,
        channels: u16,
        frames: u32,
        sample: impl Fn(u32, u16) -> f32,
    ) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: sr,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(name), spec).unwrap();
        for i in 0..frames {
            for ch in 0..channels {
                w.write_sample(sample(i, ch)).unwrap();
            }
        }
        w.finalize().unwrap();
    }
    fn tone(&self, name: &str, channels: u16, amplitude: impl Fn(f64) -> f32) {
        self.write(name, SR, channels, SR * 5 + 37, |i, _| {
            let t = i as f64 / SR as f64;
            amplitude(t) * (t * 512. * std::f64::consts::TAU).sin() as f32
        })
    }
    fn samples(&self, name: &str) -> Vec<f32> {
        let mut r = hound::WavReader::open(self.0.join(name)).unwrap();
        assert_eq!(r.spec().channels, 2);
        assert_eq!(r.spec().sample_rate, SR);
        assert_eq!(r.spec().sample_format, hound::SampleFormat::Float);
        r.samples::<f32>().map(Result::unwrap).collect()
    }
    fn cmd(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Vec<u8> {
        let o = self.cmd(args);
        assert!(
            o.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        o.stdout
    }
    fn run(&self, args: &[&str]) -> Value {
        let args = [&["automix", "--focus", FOCUS, "--bed", BED][..], args].concat();
        serde_json::from_slice(&self.success(&args)).unwrap()
    }
    fn reject(&self, args: &[&str]) {
        let args = [&["automix", "--focus", FOCUS, "--bed", BED][..], args].concat();
        let o = self.cmd(&args);
        assert!(
            !o.status.success() && o.stdout.is_empty() && !o.stderr.is_empty(),
            "{args:?}"
        );
    }
}

#[test]
fn preview_and_independent_replay_agree() {
    let s = Work::new("replay");
    s.tone(FOCUS, 2, |t| {
        if t < 1.6 {
            0.06
        } else if t < 3.5 {
            0.18
        } else {
            0.28
        }
    });
    s.tone(BED, 2, |_| 0.23);
    let flags = [
        "--curve",
        "--amount",
        "65",
        "--max-db",
        "2.5",
        "--window",
        "1",
        "--depth",
        "3.5",
        "--mid",
        "--low",
        "180",
        "--high",
        "3000",
        "--target",
        "0",
        "--ceiling",
        "-12",
    ];
    let preview = s.run(&[&flags[..], &["--plan"]].concat());
    assert_eq!(fs::read_dir(&s.0).unwrap().count(), 2);
    let report = s.run(
        &[
            &flags[..],
            &["--out", "result.wav", "--json", "report.json"],
        ]
        .concat(),
    );
    assert_eq!(
        report,
        serde_json::from_slice::<Value>(&fs::read(s.0.join("report.json")).unwrap()).unwrap()
    );
    for k in ["plan", "before", "after"] {
        assert_eq!(preview[k], report[k]);
    }
    let plan = &report["plan"];
    assert!(plan["ride"]["max_boost"]["gain_db"].as_f64().unwrap() > 0.);
    assert!(plan["unmask"]["change_lu"].as_f64().unwrap() < -0.1);
    assert_eq!(report["after"]["focus_minus_bed_lu"]["p50"], 0.);
    assert!(plan["headroom"]["master_fader_db"].as_f64().unwrap() < 0.);
    let ride: Value = serde_json::from_slice(&s.success(&[
        "ride",
        "--focus",
        FOCUS,
        "--bed",
        BED,
        "--out",
        "focus.wav",
        "--amount",
        "65",
        "--max-db",
        "2.5",
        "--window",
        "1",
        "--curve",
    ]))
    .unwrap();
    assert_eq!(ride["curve"], plan["ride"]["curve"]);
    s.success(&[
        "unmask",
        "--focus",
        "focus.wav",
        "--bed",
        BED,
        "--out",
        "bed.wav",
        "--mid",
        "--depth",
        "3.5",
        "--low",
        "180",
        "--high",
        "3000",
    ]);
    fs::write(s.0.join("replay.mix"), plan["session"].as_str().unwrap()).unwrap();
    s.success(&["mix", "replay.mix", "replay.wav"]);
    assert_eq!(s.samples("result.wav"), s.samples("replay.wav"));
    let checked: Value = serde_json::from_slice(&s.success(&[
        "check",
        "--vox",
        "focus.wav",
        "--beat",
        "bed.wav",
        "--mix",
        "result.wav",
    ]))
    .unwrap();
    assert_eq!(report["after"]["mix"], checked["mix"]);
}

#[test]
fn original_balance_or_bounded_trim_with_mixed_channel_layouts() {
    let s = Work::new("balance");
    s.tone(FOCUS, 1, |_| 0.05);
    s.tone(BED, 2, |_| 0.1);
    let r = s.run(&["--out", "default"]);
    assert_eq!(r["before"]["focus_minus_bed_lu"]["p50"], -6.021);
    assert_eq!(r["after"]["focus_minus_bed_lu"]["p50"], -6.021);
    let r = s.run(&[
        "--amount",
        "0",
        "--depth",
        "0",
        "--target",
        "0",
        "--max-trim",
        "3",
        "--out",
        "adj",
    ]);
    let b = &r["plan"]["balance"];
    assert_eq!(b["focus_fader_db"], 3.);
    assert_eq!(r["after"]["focus_minus_bed_lu"]["p50"], -3.021);
    assert!(!r["notes"].as_array().unwrap().is_empty());
    let gain = 0.5 * 10f64.powf(3. / 20.) + 1.;
    let y = s.samples("adj");
    assert_eq!(y.len(), (SR as usize * 5 + 37) * 2);
    for (v, x) in y.into_iter().zip(s.samples(BED)) {
        assert_eq!(v, (x as f64 * gain) as f32);
    }
}

#[test]
fn intersample_peak_and_last_sample_are_included() {
    let s = Work::new("peak");
    // Repeated 45-degree samples: the stored sum is below -1 dBFS, but
    // the reconstructed waveform crosses full scale.
    s.write(FOCUS, SR, 1, SR, |i, _| if i % 4 < 2 { 0.4 } else { -0.4 });
    s.write(BED, SR, 2, SR, |i, _| if i % 4 < 2 { 0.4 } else { -0.4 });
    let r = s.run(&["--amount", "0", "--depth", "0", "--out", "guard"]);
    assert!(r["plan"]["headroom"]["pre_trim_dbtp"].as_f64().unwrap() > 0.);
    let peak = r["after"]["mix"]["true_peak_dbtp"].as_f64().unwrap();
    assert!((-1.02..=-1.).contains(&peak));
    assert!(s.samples("guard").iter().all(|x| x.abs() < 0.8));
    s.write(
        FOCUS,
        SR,
        2,
        17,
        |i, c| if i == 16 && c == 1 { 1.5 } else { 0. },
    );
    s.write(BED, SR, 1, 17, |_, _| 0.);
    let r = s.run(&["--ceiling", "-3", "--out", "end"]);
    assert!(r["after"]["mix"]["true_peak_dbtp"].as_f64().unwrap() <= -3.);
    assert!(s.samples("end")[33] > 0.6);
}

#[test]
fn silent_bed_and_bypass_do_not_move_the_focus() {
    let s = Work::new("silent");
    s.tone(FOCUS, 2, |_| 0.1);
    s.tone(BED, 1, |_| 0.);
    let r = s.run(&["--target", "10", "--out", "unchanged"]);
    assert_eq!(r["active_windows"], 0);
    assert!(r["after"]["focus_minus_bed_lu"]["p50"].is_null());
    assert_eq!(s.samples("unchanged"), s.samples(FOCUS));
    s.tone(BED, 2, |_| 0.1);
    let r = s.run(&["--depth", "0", "--amount", "0", "--out", "bypass"]);
    assert_eq!(r["before"], r["after"]);
    assert_eq!(
        s.samples("bypass"),
        s.samples(FOCUS)
            .into_iter()
            .map(|x| x * 2.)
            .collect::<Vec<_>>()
    );
}

#[test]
fn reject_invalid_input_without_leaving_outputs_or_overwriting_sources() {
    let s = Work::new("safety");
    s.tone(FOCUS, 1, |_| 0.1);
    s.tone(BED, 2, |_| 0.1);
    let original = fs::read(s.0.join(FOCUS)).unwrap();
    fs::hard_link(s.0.join(FOCUS), s.0.join("alias")).unwrap();
    for args in [
        ["--plan", "--out", "new", "--curve"],
        ["--target", "NaN", "--out", "new"],
        ["--amount", "-1", "--out", "new"],
        ["--ceiling", "0.02", "--out", "new"],
        ["--high", "9000", "--out", "new"],
        ["--out", "new", "--out", "dup"],
        ["--out", "alias", "--json", "new"],
        ["--out", "new", "--json", FOCUS],
        ["--out", "new", "--json", "new"],
    ] {
        s.reject(&args);
        assert!(!s.0.join("new").exists());
    }
    assert_eq!(original, fs::read(s.0.join(FOCUS)).unwrap());
    for (sr, n, v) in [
        (SR, 0, 0.),
        (SR, SR, 0.),
        (44100, SR * 5 + 37, 0.),
        (SR, SR * 5 + 37, f32::NAN),
    ] {
        s.write(BED, sr, 1, n, |_, _| v);
        s.reject(&["--out", "new", "--json", "log"]);
        assert!(!s.0.join("new").exists() && !s.0.join("log").exists());
    }
}

#[test]
fn saved_project_replays_from_another_directory_without_the_sources() {
    let s = Work::new("project");
    s.tone(FOCUS, 1, |t| if t < 2. { 0.4 } else { 0.2 });
    s.tone(BED, 2, |_| 0.3);
    let flags = ["--target", "2", "--project", "take"];
    let report = s.run(&flags);
    let original = s.samples("take/mix.wav");
    assert_eq!(report["out"], "take/mix.wav");
    assert_eq!(
        report,
        serde_json::from_slice::<Value>(&fs::read(s.0.join("take/report.json")).unwrap()).unwrap()
    );
    s.reject(&flags);
    s.reject(&["--plan", "--project", "other"]);
    s.reject(&["--out", "x", "--project", "other"]);
    s.reject(&["--json", "y", "--project", "other"]);
    assert!(!s.0.join("other").exists());
    fs::remove_file(s.0.join(FOCUS)).unwrap();
    fs::remove_file(s.0.join(BED)).unwrap();
    fs::rename(s.0.join("take"), s.0.join("another folder")).unwrap();
    s.success(&["mix", "another folder/automix.mix", "again.wav"]);
    assert_eq!(s.samples("again.wav"), original);
}

#[test]
fn quiet_and_loud_sections_keep_the_same_activity_mask() {
    let s = Work::new("mask");
    s.tone(FOCUS, 2, |t| {
        if t < 1.5 {
            0.
        } else if t < 3.5 {
            0.08
        } else {
            0.3
        }
    });
    s.tone(BED, 2, |t| if t > 4.5 { 0. } else { 0.2 });
    let r = s.run(&[
        "--depth",
        "0",
        "--target",
        "-4",
        "--max-trim",
        "12",
        "--curve",
    ]);
    let row = &r["plan"]["ride"]["sections"][0];
    assert_eq!(r["active_windows"], row["active_windows"]);
    assert!(r["active_windows"].as_u64().unwrap() < 40);
    assert_eq!(r["after"]["focus_minus_bed_lu"]["p50"], -4.);
    let shift = r["plan"]["balance"]["focus_fader_db"].as_f64().unwrap();
    for q in ["p10", "p50", "p90"] {
        let v = r["after"]["focus_minus_bed_lu"][q].as_f64().unwrap();
        assert!((v - row["after_lu"][q].as_f64().unwrap() - shift).abs() < 0.002);
    }
}
