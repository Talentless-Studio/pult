use serde_json::Value;
use std::{fs, path::Path, process::Command};

fn command(dir: &Path, args: &[&str], ok: bool) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_pult"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(out.status.success(), ok, "{:?}", out);
    serde_json::from_slice(&out.stdout).unwrap_or(Value::Null)
}

#[test]
fn preview_render_replay_and_refusal() {
    let dir = std::env::temp_dir().join(format!("pult-automaster-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let call = |args: &[&str], ok| command(&dir, args, ok);
    for (rate, channels) in [(44100, 1), (48000, 2), (96000, 2)] {
        let mut w = hound::WavWriter::create(
            dir.join("mix.wav"),
            hound::WavSpec {
                channels,
                sample_rate: rate,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for i in 0..rate * 4 {
            for c in 0..channels {
                let x = (i as f32 * std::f32::consts::TAU * (440. + c as f32 * 110.) / rate as f32)
                    .sin()
                    * 0.2;
                w.write_sample(if i == rate * 4 - 1 { 0.68 } else { x })
                    .unwrap()
            }
        }
        w.finalize().unwrap();
        let p = call(
            &["automaster", "mix.wav", "--lufs", "-12", "--tp", "-1.5"],
            true,
        );
        assert_eq!(p["status"], "accepted");
        assert!(p["before"]["lra_lu"].is_number());
        assert!((p["after"]["integrated_lufs"].as_f64().unwrap() + 12.).abs() <= 0.2);
        assert!(p["after"]["true_peak_dbtp"].as_f64().unwrap() <= -1.5);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        let r = call(
            &[
                "automaster",
                "mix.wav",
                "--lufs",
                "-12",
                "--tp",
                "-1.5",
                "--out",
                "out.wav",
            ],
            true,
        );
        assert_eq!(r["trials"], p["trials"]);
        call(
            &[
                "run",
                r["chain"].as_str().unwrap().trim(),
                "mix.wav",
                "replay.wav",
            ],
            true,
        );
        assert_eq!(
            fs::read(dir.join("out.wav")).unwrap(),
            fs::read(dir.join("replay.wav")).unwrap()
        );
        assert_eq!(
            hound::WavReader::open(dir.join("out.wav"))
                .unwrap()
                .duration(),
            rate * 4
        );
        let before = fs::read(dir.join("mix.wav")).unwrap();
        call(&["automaster", "mix.wav", "--out", "mix.wav"], false);
        assert_eq!(before, fs::read(dir.join("mix.wav")).unwrap());
        for file in ["out.wav", "replay.wav"] {
            fs::remove_file(dir.join(file)).unwrap()
        }
        let bad = call(
            &[
                "automaster",
                "mix.wav",
                "--gentle",
                "--lufs",
                "-5",
                "--out",
                "bad.wav",
            ],
            false,
        );
        assert!(bad["reason"].as_str().unwrap().contains("dynamics"));
        assert!(!dir.join("bad.wav").exists());
    }
    for value in ["NaN", "1", "-31"] {
        call(&["automaster", "mix.wav", "--tp", value], false);
    }
    let mut w = hound::WavWriter::create(
        dir.join("silent.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for _ in 0..48000 {
        w.write_sample(0i16).unwrap();
    }
    w.finalize().unwrap();
    call(&["automaster", "silent.wav", "--out", "bad.wav"], false);
    assert!(!dir.join("bad.wav").exists());
    fs::remove_dir_all(dir).unwrap()
}
