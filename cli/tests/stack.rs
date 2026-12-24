use std::{fs, path::Path, process::Command};

fn run(dir: &Path, args: &[&str], success: bool) -> String {
    let result = Command::new(env!("CARGO_BIN_EXE_pult"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        result.status.success(),
        success,
        "{args:?} {}",
        String::from_utf8_lossy(&result.stderr)
    );
    String::from_utf8(result.stdout).unwrap()
}
fn take(dir: &Path, name: &str, rate: u32, scale: f32) {
    let mut w = hound::WavWriter::create(
        dir.join(name),
        hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for i in 0..rate {
        w.write_sample(scale * (i as f32 * 0.11).sin()).unwrap();
    }
    w.finalize().unwrap();
}
#[test]
fn session_round_trip() {
    let dir = std::env::temp_dir().join(format!("pult stack #{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let cmd = |args: &[&str], ok| run(&dir, args, ok);
    assert_eq!(
        cmd(&["help", "stack"], true),
        cmd(&["stack", "--help"], true)
    );
    take(&dir, "a.wav", 44100, 0.2);
    take(&dir, "b.wav", 44100, 0.1);
    take(&dir, "silent.wav", 44100, 0.);
    take(&dir, "other.wav", 48000, 0.1);
    let args = [
        "stack",
        "--lead",
        "a.wav",
        "--double",
        "a.wav",
        "--double",
        "b.wav",
        "--harmony",
        "a.wav",
        "--back",
        "b.wav",
        "--out",
        "live.mix",
    ];
    cmd(&args, true);
    let text = fs::read_to_string(dir.join("live.mix")).unwrap();
    for token in [
        "pan=-85 out=doubles",
        "pan=85 out=doubles",
        "pan=0 out=harmonies",
        "fader=6.02 pan=0 out=backs",
        "send room",
        "eq as=room_in b1: on=on shape=lowcut freq=250 slope=24 b2: on=on shape=highcut freq=5600",
        "reverb style=modern decay=1.1 predelay=30 mix=100\n  eq as=room_out",
    ] {
        assert!(text.contains(token), "{text}");
    }
    assert!(!text.contains("synthetic") && !dir.join("live.doubler.wav").exists());
    // the lead bus has no chain; every other bus de-esses harder and thins the low mids. The
    // lead (0.2 at ~840 Hz) is -17.4 LUFS per channel: thr = -22 + (-17.4 + 23) - 10 = -26.4
    let bus = |name: &str| text.split(&format!("track {name} ")).nth(1).unwrap().split("\n\n").next().unwrap().to_string();
    assert!(!bus("leads").contains("deess") && !bus("leads").contains("eq"), "{}", bus("leads"));
    for name in ["doubles", "harmonies", "backs"] {
        let b = bus(name);
        assert!(b.contains("deess thr=-26.4 range=12") && b.contains("eq as=thin b1: on=on shape=bell freq=280 gain=-3 q=1"), "{b}");
    }
    // no air unless asked
    assert!(!text.contains("track air") && !text.contains("send air"));
    // The group trap (Zilkov, Kurs2 05:55) does not exist here: a role's room send leaves its
    // bus after the bus fader, so -6 dB on a bus moves its dry and its reverb by -6 dB. With the
    // other roles muted the whole output is that bus: every sample, the tail included, x 0.501.
    let only_backs = ["--set", "leads.mute=on", "--set", "doubles.mute=on", "--set", "harmonies.mute=on"];
    let render = |name: &str, extra: &[&str]| -> Vec<f32> {
        let mut args = vec!["mix", "live.mix", name];
        args.extend(only_backs);
        args.extend(extra);
        cmd(&args, true);
        hound::WavReader::open(dir.join(name)).unwrap().samples::<f32>().map(Result::unwrap).collect()
    };
    let base = render("base.wav", &[]);
    let down = render("down.wav", &["--set", "backs.fader=-16"]);
    let g = 10f32.powf(-6.0 / 20.0);
    let peak = base.iter().fold(0f32, |m, v| m.max(v.abs()));
    let worst = base.iter().zip(&down).map(|(a, b)| (a * g - b).abs()).fold(0f32, f32::max);
    assert!(peak > 0.0 && worst < peak * 1e-5, "off by {worst:e} of {peak}");
    let n = base.len();
    let tail = |x: &[f32]| x[n - 44100..].iter().map(|v| v * v).sum::<f32>();
    assert!(tail(&base) > 0.0 && (tail(&down) / tail(&base) / (g * g) - 1.0).abs() < 1e-3);
    // --air: a parallel bus fed by the lead bus only
    cmd(&["stack", "--lead", "a.wav", "--air", "--out", "air.mix"], true);
    let air = fs::read_to_string(dir.join("air.mix")).unwrap();
    assert!(air.contains("track air out=vocals fader=-15\n  excite mix=0\n  eq as=top b1: on=on shape=lowcut freq=3500 slope=24"), "{air}");
    assert_eq!(air.matches("send air 0").count(), 1);
    assert!(air.split("track leads ").nth(1).unwrap().split("\n\n").next().unwrap().contains("send air 0"));
    cmd(&["mix", "air.mix", "air.wav"], true);
    cmd(&args, false);
    cmd(
        &["mix", "live.mix", "out.wav", "--set", "backs.mute=on"],
        true,
    );
    let synth = [
        "stack",
        "--lead",
        "a.wav",
        "--synthetic",
        "--out",
        "new.mix",
    ];
    let side = dir.join("new.doubler.wav");
    fs::write(&side, b"existing").unwrap();
    cmd(&synth, false);
    assert!(!dir.join("new.mix").exists());
    assert_eq!(fs::read(&side).unwrap(), b"existing");
    fs::remove_file(&side).unwrap();
    cmd(&synth, true);
    cmd(
        &["doubler", "a.wav", "--wet-only", "--out", "compare.wav"],
        true,
    );
    // The dry/wet sum can change the sign of floating-point zero.
    let mut actual = hound::WavReader::open(side).unwrap();
    let mut expected = hound::WavReader::open(dir.join("compare.wav")).unwrap();
    assert_eq!(actual.spec(), expected.spec());
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.samples::<f32>().zip(expected.samples::<f32>()) {
        assert_eq!(a.unwrap(), b.unwrap());
    }
    cmd(&["mix", "new.mix", "wet.wav"], true);
    for file in ["silent.wav", "other.wav", "missing.wav"] {
        cmd(
            &[
                "stack",
                "--lead",
                "a.wav",
                "--back",
                file,
                "--out",
                "bad.mix",
                "--synthetic",
            ],
            false,
        );
        assert!(!dir.join("bad.mix").exists() && !dir.join("bad.doubler.wav").exists());
    }
    fs::remove_dir_all(dir).unwrap();
}
