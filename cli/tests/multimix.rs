use std::{fs, path::Path, process::Command};

/// Interleaved samples of a float WAV.
fn read(path: &Path) -> Vec<f32> {
    hound::WavReader::open(path).unwrap().samples::<f32>().map(Result::unwrap).collect()
}

#[test]
fn role_mix_replays_and_respects_ceiling() {
    let dir = std::env::temp_dir().join(format!("multimix-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap()
    };
    assert_eq!(
        run(&["help", "multimix"]).stdout,
        run(&["multimix", "--help"]).stdout
    );
    for (file, hz) in [
        ("one #1.wav", 440.),
        ("two.wav", 83.),
        ("three.wav", 1200.),
        ("silent.wav", 0.),
    ] {
        let mut w = hound::WavWriter::create(
            dir.join(file),
            hound::WavSpec {
                channels: 1,
                sample_rate: 44100,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        for i in 0..44100 {
            w.write_sample(0.4 * (std::f32::consts::TAU * hz * i as f32 / 44100.).sin())
                .unwrap()
        }
        w.finalize().unwrap();
    }
    let mut args = vec![
        "multimix",
        "--track",
        "a",
        "lead",
        "one #1.wav",
        "--gain",
        "-2",
        "--send",
        "-15",
        "--track",
        "b",
        "bass",
        "two.wav",
        "--group",
        "low",
        "--bus",
        "low",
        "-3",
        "--track",
        "c",
        "fx",
        "three.wav",
        "--pan",
        "40",
        "--target",
        "-1",
        "--ceiling",
        "-6",
    ];
    let preview = run(&args);
    assert!(preview.status.success(), "{:?}", preview);
    args.extend(["--out", "result"]);
    let result = run(&args);
    assert!(result.status.success(), "{:?}", result);
    assert_eq!(preview.stdout, result.stdout);
    let plan = String::from_utf8(result.stdout).unwrap();
    for expected in [
        "send room -15",
        "pan=40",
        "vca=vca_low",
        "vca vca_low fader=-3",
        "vca vca_effects fader=0",
        "eq as=room_in b1: on=on shape=lowcut freq=200",
        "eq as=room_out",
        "trim -2 dB",
        "-6.01 dBTP (PASS)",
    ] {
        assert!(plan.contains(expected), "{plan}")
    }
    let mix = run(&["mix", "result/session.mix", "again.wav"]);
    assert!(mix.status.success(), "{mix:?}");
    let master = fs::read(dir.join("result/master.wav")).unwrap();
    assert_eq!(master, fs::read(dir.join("again.wav")).unwrap());
    // The group trap (Zilkov, Kurs2 05:55): moving a group by -6 dB moves its dry signal AND its
    // part of the room by -6 dB. With the other groups muted the whole master is that group, and
    // the room is linear, so every sample is 0.501 of what it was.
    let only_a = ["--set", "b.mute=on", "--set", "c.mute=on"];
    let render = |name: &str, extra: &[&str]| {
        let mut args = vec!["mix", "result/session.mix", name];
        args.extend(only_a);
        args.extend(extra);
        let out = run(&args);
        assert!(out.status.success(), "{out:?}");
        read(&dir.join(name))
    };
    let base = render("base.wav", &[]);
    let down = render("down.wav", &["--set", "vca_voices.fader=-6"]);
    let g = 10f32.powf(-6.0 / 20.0);
    let peak = base.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = base.iter().zip(&down).map(|(a, b)| (a * g - b).abs()).fold(0f32, f32::max);
    assert!(worst < peak * 1e-5, "the group moved by other than -6 dB: off by {worst:e} of {peak}");
    // its tail after the files end is the room alone: it moved too
    let n = base.len();
    let tail = |x: &[f32]| x[n - 44100..].iter().map(|v| v * v).sum::<f32>();
    assert!(tail(&base) > 0.0 && (tail(&down) / tail(&base) / (g * g) - 1.0).abs() < 1e-3);
    // the old layout (a bus after the sends) fails this: its room stays where it was
    let session = fs::read_to_string(dir.join("result/session.mix")).unwrap();
    let old = session.replace("vca=vca_voices", "out=bus_voices").replace("vca vca_voices fader=0", "track bus_voices fader=0");
    fs::write(dir.join("old.mix"), old).unwrap();
    let mut old_args = vec!["mix", "old.mix", "old_down.wav", "--set", "bus_voices.fader=-6"];
    old_args.extend(only_a);
    assert!(run(&old_args).status.success());
    let old_down = read(&dir.join("old_down.wav"));
    assert!((tail(&old_down) / tail(&base) - 1.0).abs() < 1e-3, "the old bus moved the room");
    assert!(!run(&args).status.success());
    assert!(!run(&[
        "multimix",
        "--track",
        "x",
        "lead",
        "silent.wav",
        "--track",
        "y",
        "raw",
        "two.wav"
    ])
    .status
    .success());
    fs::remove_dir_all(dir).unwrap();
}
