//! Exercise the offline command through actual float WAVs.
use serde_json::Value;
use std::{
    f64::consts::TAU,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Files(PathBuf);
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Files {
    fn new(label: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("pult-doubler-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn source(&self, rate: u32, channels: u16, data: impl IntoIterator<Item = f32>) {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join("in"), spec).unwrap();
        for v in data {
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
    }
    fn read(&self, file: &str, sr: u32) -> Vec<[f32; 2]> {
        let mut r = hound::WavReader::open(self.0.join(file)).unwrap();
        assert_eq!(r.spec().channels, 2);
        assert_eq!(r.spec().sample_rate, sr);
        assert_eq!(r.spec().sample_format, hound::SampleFormat::Float);
        let samples: Vec<f32> = r.samples().map(Result::unwrap).collect();
        assert!(samples.iter().all(|x| x.is_finite()));
        samples.as_chunks::<2>().0.to_vec()
    }
    fn cmd(&self, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .args(["doubler", "in"])
            .args(extra)
            .output()
            .unwrap()
    }
    fn run(&self, extra: &[&str]) -> Value {
        let o = self.cmd(extra);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice(&o.stdout).unwrap()
    }
}

fn tone(i: usize, sr: u32) -> f32 {
    (0.3 * (TAU * 440. * i as f64 / sr as f64).sin()) as f32
}

#[test]
fn same_seed_same_bytes_preview_and_dual_mono() {
    let f = Files::new("seed");
    let source: Vec<f32> = (0..48000).map(|i| tone(i, 48000)).collect();
    f.source(48000, 1, source.iter().copied());
    let preview = f.run(&[]);
    assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
    assert_eq!(preview, f.run(&["--out", "a"]));
    assert_eq!(preview, f.run(&["--seed", "1", "--out", "b"]));
    f.run(&["--seed", "0", "--out", "c"]);
    f.source(48000, 2, source.iter().flat_map(|&x| [x, x]));
    f.run(&["--out", "d"]);
    let bytes = |name| fs::read(f.0.join(name)).unwrap();
    assert_eq!(bytes("a"), bytes("b"));
    assert_eq!(bytes("a"), bytes("d"));
    assert_ne!(bytes("a"), bytes("c"));
    assert_eq!(preview["variations"]["pieces"], 1);
    assert!(preview["mono"]["fold_change_db"].as_f64().unwrap() > -1.);
}

#[test]
fn width_preserves_mid_and_level_only_scales_doubles() {
    let f = Files::new("width");
    let src: Vec<_> = (0..24000).map(|i| tone(i, 24000)).collect();
    f.source(24000, 1, src.iter().copied());
    for (name, width) in [("full", "100"), ("half", "50"), ("center", "0")] {
        f.run(&["--wet-only", "--width", width, "--out", name]);
    }
    f.run(&["--level-db", "-6", "--out", "mix"]);
    let wide = f.read("full", 24000);
    let half = f.read("half", 24000);
    let center = f.read("center", 24000);
    let mix = f.read("mix", 24000);
    assert_eq!(wide.len(), src.len());
    assert_ne!(wide, center);
    for i in 0..src.len() {
        let mid = (wide[i][0] + wide[i][1]) * 0.5;
        assert_eq!(center[i], [mid, mid]);
        for c in 0..2 {
            assert!((half[i][c] - (wide[i][c] + mid) * 0.5).abs() < 1e-7);
            assert!((mix[i][c] - src[i] - wide[i][c] * 10f32.powf(-0.3)).abs() < 1e-7);
        }
    }
}

#[test]
fn timing_moves_each_attack_once_without_repitching() {
    let f = Files::new("attack");
    for sr in [44100, 48000, 96000] {
        let n = sr as usize;
        let hits = [n / 10, n / 3, n / 2, 4 * n / 5];
        let src: Vec<_> = (0..n)
            .map(|i| if hits.contains(&i) { 0.4 } else { 0. })
            .collect();
        f.source(sr, 1, src.iter().copied());
        let file = sr.to_string();
        let r = f.run(&[
            "--timing-ms",
            "30",
            "--detune-cents",
            "0",
            "--wet-only",
            "--out",
            &file,
        ]);
        assert!(r["variations"]["pieces"].as_u64().unwrap() >= 4);
        let out = f.read(&file, sr);
        for c in 0..2 {
            let pulses: Vec<_> = out.iter().enumerate().filter(|(_, p)| p[c] != 0.).collect();
            assert_eq!(pulses.len(), hits.len());
            let mut delays = Vec::new();
            for ((i, p), hit) in pulses.iter().zip(hits) {
                assert_eq!(p[c], 0.4);
                let delay = i - hit;
                assert!((n / 100..=n * 3 / 100).contains(&delay));
                delays.push(delay);
            }
            assert!(delays.windows(2).any(|w| w[0] != w[1]));
        }
    }
}

#[test]
fn detune_is_a_bounded_drift_measured_on_the_output() {
    let f = Files::new("pitch");
    for sr in [44100, 48000, 96000] {
        let n = sr as usize * 3;
        f.source(sr, 1, (0..n).map(|i| tone(i, sr)));
        let file = sr.to_string();
        let r = f.run(&[
            "--wet-only",
            "--timing-ms",
            "0",
            "--detune-cents",
            "12",
            "--out",
            &file,
        ]);
        let y = f.read(&file, sr);
        assert_eq!(y.len(), n);
        for (c, key) in ["left_cents", "right_cents"].iter().enumerate() {
            // Zero crossings of the actual sine, ignoring the padded edges.
            let guard = sr as usize / 100;
            let crossings: Vec<_> = y
                .windows(2)
                .enumerate()
                .skip(guard)
                .take(n - 2 * guard)
                .filter(|(_, p)| p[0][c] < 0. && p[1][c] >= 0.)
                .map(|(i, p)| i as f64 - p[0][c] as f64 / (p[1][c] - p[0][c]) as f64)
                .collect();
            let cents: Vec<_> = crossings
                .windows(5)
                .map(|w| 1200. * (4. * sr as f64 / ((w[4] - w[0]) * 440.)).log2())
                .collect();
            let lo = cents.iter().copied().fold(0., f64::min);
            let hi = cents.iter().copied().fold(0., f64::max);
            assert!(
                lo >= -12.01 && hi <= 12.01 && hi - lo > 10.,
                "{sr} Hz, ch {c}, {lo}..{hi} cents"
            );
            for (k, est) in [lo, hi].into_iter().enumerate() {
                assert!((est - r["variations"][key][k].as_f64().unwrap()).abs() < 0.15);
            }
        }
    }
}

#[test]
fn detects_one_cancelled_window_inside_a_healthy_stereo_file() {
    let f = Files::new("mono");
    f.source(
        48000,
        2,
        (0..48000).flat_map(|i| {
            let x = tone(i, 48000);
            [x, if (9600..14400).contains(&i) { -x } else { x }]
        }),
    );
    let r = f.run(&["--timing-ms", "0", "--detune-cents", "0", "--out", "out"]);
    assert!(r["mono"]["fold_change_db"].as_f64().unwrap() > -1.);
    assert_eq!(r["mono"]["risk"], true);
    assert_eq!(r["mono"]["fold_100ms"]["below_threshold"], 1);
    assert_eq!(r["mono"]["fold_100ms"]["min_db"], -200.);
    assert_eq!(r["mono"]["fold_100ms"]["start_s"], 0.2);
    assert!(!r["warnings"].as_array().unwrap().is_empty());
    let y = f.read("out", 48000);
    for (i, sample) in y.iter().enumerate().take(14400).skip(9600) {
        assert_eq!(*sample, [tone(i, 48000), -tone(i, 48000)]);
    }
}

#[test]
fn exact_copy_silence_and_short_files() {
    let f = Files::new("short");
    let x: Vec<_> = (0..8191).map(|i| tone(i, 44100)).collect();
    f.source(44100, 1, x.iter().copied());
    let r = f.run(&[
        "--wet-only",
        "--timing-ms",
        "0",
        "--detune-cents",
        "0",
        "--out",
        "copy",
    ]);
    assert_eq!(r["mono"]["fold_change_db"], 0.);
    assert_eq!(r["mono"]["lr_correlation"], 1.);
    assert!(r["mono"]["vs_dry_db"].is_null());
    assert_eq!(
        f.read("copy", 44100),
        x.iter().map(|&v| [v, v]).collect::<Vec<_>>()
    );
    f.source(8000, 1, [0.]);
    let r = f.run(&["--out", "zero", "--timing-ms", "50", "--detune-cents", "25"]);
    assert!(r["mono"]["lr_correlation"].is_null());
    assert!(r["mono"]["fold_change_db"].is_null());
    assert_eq!(r["mono"]["risk"], false);
    assert_eq!(f.read("zero", 8000), [[0., 0.]]);
}

#[test]
fn reject_bad_arguments_and_preserve_files() {
    let f = Files::new("errors");
    f.source(48000, 1, [0.2, 0.5]);
    let original = fs::read(f.0.join("in")).unwrap();
    fs::hard_link(f.0.join("in"), f.0.join("link")).unwrap();
    for args in [
        "--out in",
        "--out link",
        "--out",
        "--width NaN",
        "--width -1",
        "--timing-ms 51",
        "--detune-cents inf",
        "--level-db 7",
        "--seed -1",
        "--wet-only --wet-only",
        "--seed 0 --seed 1",
        "--seed --wet-only",
        "--foo",
    ] {
        let r = f.cmd(&args.split_whitespace().collect::<Vec<_>>());
        assert_eq!(r.status.code(), Some(1), "{args}");
        assert!(r.stdout.is_empty());
        assert!(!r.stderr.is_empty());
        assert_eq!(fs::read(f.0.join("in")).unwrap(), original);
    }
    for samples in [vec![], vec![f32::NAN], vec![f32::INFINITY]] {
        f.source(48000, 1, samples);
        assert_eq!(f.cmd(&["--out", "bad"]).status.code(), Some(1));
        assert!(!f.0.join("bad").exists());
    }
}

#[test]
fn shifted_copies_end_smoothly_even_without_source_padding() {
    let f = Files::new("edge");
    f.source(48000, 1, vec![0.4; 48000 * 3]);
    for (name, lag, cents) in [
        ("timing", "28", "0"),
        ("drift", "0", "12"),
        ("both", "28", "12"),
    ] {
        f.run(&[
            "--out",
            name,
            "--timing-ms",
            lag,
            "--detune-cents",
            cents,
            "--wet-only",
        ]);
        let y = f.read(name, 48000);
        for c in 0..2 {
            assert_eq!(y.last().unwrap()[c], 0.);
            assert!((y[y.len() - 1000][c] - 0.4).abs() < 1e-6);
            for w in y[y.len() - 1000..].windows(2) {
                assert!((w[0][c] - w[1][c]).abs() < 0.007);
            }
        }
    }
}

#[test]
fn mono_can_cancel_against_the_lead_even_at_zero_width() {
    // Seed 1 on a steady 90 Hz tone: 16.29 and 27.73 ms are both
    // close to odd multiples of half a period.
    let f = Files::new("dry");
    f.source(
        48000,
        1,
        (0..48000).map(|i| (0.5 * (TAU * 90. * i as f64 / 48000.).sin()) as f32),
    );
    let r = f.run(&["--level-db", "0", "--detune-cents", "0", "--width", "0"]);
    assert_eq!(r["mono"]["lr_correlation"], 1.);
    assert_eq!(r["mono"]["fold_change_db"], 0.);
    assert!(r["mono"]["vs_dry_db"].as_f64().unwrap() < -10.);
    assert!(
        r["mono"]["vs_dry_100ms"]["below_threshold"]
            .as_u64()
            .unwrap()
            >= 9
    );
    assert_eq!(r["mono"]["risk"], true);
}

#[test]
fn hot_float_is_preserved_and_flagged() {
    let f = Files::new("headroom");
    f.source(48000, 1, (0..48000).map(|i| 3. * tone(i, 48000)));
    let r = f.run(&[
        "--level-db",
        "0",
        "--timing-ms",
        "0",
        "--detune-cents",
        "0",
        "--out",
        "hot",
    ]);
    assert!(r["true_peak_db"].as_f64().unwrap() > 5.);
    assert!(!r["warnings"].as_array().unwrap().is_empty());
    assert!(f.read("hot", 48000).iter().any(|p| p[0] > 1.7));
}
