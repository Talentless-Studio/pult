use std::{fs, process::Command};

#[test]
fn read_only_cli() {
    let pult = || Command::new(env!("CARGO_BIN_EXE_pult"));
    let topic = pult().args(["help", "doctor"]).output().unwrap();
    assert!(topic.status.success());
    assert_eq!(
        topic.stdout,
        pult().args(["doctor", "--help"]).output().unwrap().stdout
    );
    let dir = std::env::temp_dir().join(format!("pult-doctor-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("test.wav");
    let mut w = hound::WavWriter::create(
        &path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 44100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for x in [0i16, 32767, 32767, 32767, 0] {
        w.write_sample(x).unwrap();
    }
    w.finalize().unwrap();
    let original = fs::read(&path).unwrap();
    let output = pult().arg("doctor").arg(&path).output().unwrap();
    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["findings"][0]["metrics"]["first_frame"], 1);
    assert!(!pult()
        .arg("doctor")
        .arg(&path)
        .arg("--out")
        .arg(&path)
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(fs::read(&path).unwrap(), original);
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
}
