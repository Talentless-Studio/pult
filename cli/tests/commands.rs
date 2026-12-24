//! Keep help and dispatch discoverable when combining independently added tools.
use std::process::Command;

fn help(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_pult"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn offline_tools_have_both_help_forms() {
    let usage = help(&["--help"]);
    for tool in [
        "automaster",
        "automix",
        "check",
        "denoise",
        "deroom",
        "doctor",
        "doubler",
        "multimix",
        "restore",
        "ride",
        "stack",
        "style",
        "taste",
        "unmask",
        "unstable",
    ] {
        let topic = help(&["help", tool]);
        let name = format!("pult {tool} ");
        assert!(usage.contains(&name) && topic.contains(&name), "{tool}");
        assert_eq!(topic, help(&[tool, "--help"]));
    }
}

fn noise(path: &std::path::Path, seconds: usize) {
    // white noise at about -20 dBFS RMS, deterministic
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    let mut seed = 12345u32;
    for _ in 0..48000 * seconds {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        w.write_sample((seed as i32 as f32 / i32::MAX as f32) * 0.17).unwrap();
    }
    w.finalize().unwrap();
}

fn run_delta(chain: &str, input: &std::path::Path, out: &std::path::Path, json: &std::path::Path) -> (String, serde_json::Value) {
    let o = Command::new(env!("CARGO_BIN_EXE_pult"))
        .args(["run", chain, input.to_str().unwrap(), out.to_str().unwrap(), "--delta", "--json", json.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    (String::from_utf8(o.stdout).unwrap(), serde_json::from_str(&std::fs::read_to_string(json).unwrap()).unwrap())
}

#[test]
fn run_delta_is_what_the_chain_did() {
    let dir = std::env::temp_dir().join(format!("pult-delta-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let input = dir.join("noise.wav");
    noise(&input, 4);
    // a neutral chain with latency (the limiter looks ahead): the aligned delta is silence
    let (text, report) = run_delta("limiter", &input, &dir.join("null.wav"), &dir.join("null.json"));
    assert!(report["latency"].as_u64().unwrap() > 0, "{report}");
    assert!(text.contains("delta (written instead of the output): exact null"), "{text}");
    assert!(report["delta"]["below_input_db"].as_f64().unwrap() > 120.0, "{}", report["delta"]);
    let reader = hound::WavReader::open(dir.join("null.wav")).unwrap();
    let peak = reader.into_samples::<f32>().map(|s| s.unwrap().abs()).fold(0.0f32, f32::max);
    assert!(peak < 1e-6 * 0.17, "neutral delta peaks at {peak}");
    // a -6 dB bell at 1 kHz: the delta is that band only
    let (_, report) = run_delta("eq b1: on=1 freq=1000 q=4 gain=-6", &input, &dir.join("bell.wav"), &dir.join("bell.json"));
    let d = &report["delta"];
    assert!(d["below_input_db"].as_f64().unwrap() > 10.0, "{d}");
    // per third-octave band, the delta against the input: |H - 1| of the bell
    let bands = |p: &std::path::Path| -> Vec<(String, f64)> {
        let m = Command::new(env!("CARGO_BIN_EXE_pult")).args(["measure", p.to_str().unwrap()]).output().unwrap();
        let v: serde_json::Value = serde_json::from_slice(&m.stdout).unwrap();
        v["bands"].as_array().unwrap().iter().map(|b| (b["band"].as_str().unwrap().to_string(), b["db"].as_f64().unwrap())).collect()
    };
    let (dry, wet) = (bands(&input), bands(&dir.join("bell.wav")));
    let ratio = |name: &str| {
        let i = dry.iter().position(|(n, _)| n == name).unwrap();
        wet[i].1 - dry[i].1
    };
    // at the centre a -6 dB cut leaves half the signal out: the delta is 6 dB under the input
    assert!((ratio("1k") + 6.0).abs() < 1.0, "1k: {}", ratio("1k"));
    // and it falls away from the bell: one octave >= 14 dB under, two >= 20, three or more >= 27
    for (far, under) in [("500", 14.0), ("2k", 14.0), ("250", 20.0), ("4k", 20.0), ("125", 27.0), ("8k", 27.0), ("63", 27.0), ("16k", 27.0)] {
        assert!(ratio(far) < -under, "{far}: delta {} dB against the input", ratio(far));
    }
    // --delta keeps the alignment: it cannot leave the latency in
    let o = Command::new(env!("CARGO_BIN_EXE_pult"))
        .args(["run", "limiter", input.to_str().unwrap(), dir.join("x.wav").to_str().unwrap(), "--delta", "--raw-latency"])
        .output()
        .unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("--raw-latency"));
    let _ = std::fs::remove_dir_all(&dir);
}
