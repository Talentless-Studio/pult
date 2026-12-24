use std::{fs, process::Command};
const BIN: &str = env!("CARGO_BIN_EXE_pult");

#[test]
fn help_preview_delta_and_exclusive_outputs() {
    let root = std::env::temp_dir().join(format!("pult-denoise-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("source.wav");
    let mut w = hound::WavWriter::create(
        &path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for i in 0..12000 {
        w.write_sample((i as f32 * 0.042).sin() * 0.1).unwrap();
    }
    w.finalize().unwrap();
    let read = |name: &str| {
        hound::WavReader::open(root.join(name))
            .unwrap()
            .samples::<f32>()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
    };
    let original = read("source.wav");
    for mode in ["denoise", "deroom"] {
        let call = |args: &[&str]| {
            Command::new(BIN)
                .current_dir(&root)
                .arg(mode)
                .args(args)
                .output()
                .unwrap()
        };
        let help = Command::new(BIN).args(["help", mode]).output().unwrap();
        assert!(help.status.success());
        assert_eq!(help.stdout, call(&["--help"]).stdout);
        let preview = call(&["source.wav"]);
        assert!(preview.status.success());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        assert!(
            !call(&["source.wav", "--out", "out.wav", "--delta", "source.wav"])
                .status
                .success()
        );
        assert!(!root.join("out.wav").exists());
        assert_eq!(read("source.wav"), original);
        let result = call(&[
            "source.wav",
            "--out",
            "out.wav",
            "--delta",
            "delta.wav",
            "--json",
            "report.json",
        ]);
        assert!(result.status.success());
        assert_eq!(result.stdout, preview.stdout);
        assert_eq!(result.stdout, fs::read(root.join("report.json")).unwrap());
        let y = read("out.wav");
        let d = read("delta.wav");
        assert_eq!(y.len(), original.len());
        assert_eq!(d.len(), original.len());
        for i in 0..y.len() {
            assert!((original[i] - y[i] - d[i]).abs() < 1e-7);
        }
        for name in ["out.wav", "delta.wav", "report.json"] {
            fs::remove_file(root.join(name)).unwrap();
        }
    }
    fs::remove_file(path).unwrap();
    fs::remove_dir(root).unwrap();
}
