//! Spawn a real CLI with a pipe that has no reader *before* the first write.
//! Running "pult ... | head" would race the kernel's pipe buffer.
use std::process::{ChildStdin, Command, Stdio};

const PULT: &str = env!("CARGO_BIN_EXE_pult");

fn closed_pipe() -> ChildStdin {
    let mut reader = Command::new(PULT)
        .arg("--help")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let writer = reader.stdin.take().unwrap();
    assert!(reader.wait().unwrap().success());
    writer
}

#[test]
fn a_reader_may_stop_before_text_or_json_arrives() {
    for args in [&["--help"][..], &["modules"], &["help", "limiter"]] {
        let output = Command::new(PULT)
            .args(args)
            .stdout(closed_pipe())
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
    }
}

#[test]
fn actual_command_errors_keep_their_exit_code() {
    let output = Command::new(PULT)
        .arg("no-such-tool")
        .stdout(closed_pipe())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown command"));
}

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_closed_pipe_must_not_skip_the_report_or_hide_a_report_error() {
    let dir = std::env::temp_dir().join(format!("pult-pipe-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let scratch = Scratch(dir);
    let input = scratch.0.join("input.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut file = hound::WavWriter::create(&input, spec).unwrap();
    for i in 0..4800 {
        file.write_sample(if i == 479 { 0.75_f32 } else { 0.0 })
            .unwrap();
    }
    file.finalize().unwrap();

    let render = |wav: &str, report: &str| {
        Command::new(PULT)
            .current_dir(&scratch.0)
            .args(["run", "limiter", "input.wav", wav, "--json", report])
            .stdout(closed_pipe())
            .output()
            .unwrap()
    };
    let ok = render("out.wav", "out.json");
    assert!(ok.status.success(), "{ok:?}");
    assert!(ok.stderr.is_empty(), "{ok:?}");
    let json = std::fs::read(scratch.0.join("out.json")).unwrap();
    let report: serde_json::Value = serde_json::from_slice(&json).unwrap();
    assert!(report["latency"].as_u64().unwrap() > 0);
    let output = hound::WavReader::open(scratch.0.join("out.wav")).unwrap();
    assert_eq!(output.duration(), 4800);

    let err = render("other.wav", "missing/out.json");
    assert_eq!(err.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&err.stderr).contains("missing/out.json"));
}
