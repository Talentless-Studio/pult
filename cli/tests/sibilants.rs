//! `pult sibilants` on synthetic takes: a vowel with sibilants of known kind and level between.
use serde_json::Value;
use std::{
    f64::consts::PI,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Dir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("pult-sib-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn p(&self, f: &str) -> String {
        self.0.join(f).display().to_string()
    }
}

fn write(path: &str, sr: u32, ch: &[Vec<f32>]) {
    let spec = hound::WavSpec { channels: ch.len() as u16, sample_rate: sr, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..ch[0].len() {
        for c in ch {
            w.write_sample(c[i]).unwrap();
        }
    }
    w.finalize().unwrap();
}

fn read(path: &str) -> Vec<Vec<f32>> {
    let mut r = hound::WavReader::open(path).unwrap();
    let n = r.spec().channels as usize;
    let s: Vec<f32> = r.samples::<f32>().map(Result::unwrap).collect();
    (0..n).map(|c| s.iter().skip(c).step_by(n).copied().collect()).collect()
}

fn pult(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pult")).args(args).output().unwrap()
}

fn run(args: &[&str]) -> Value {
    let mut a = vec!["sibilants"];
    a.extend_from_slice(args);
    let out = pult(&a);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

/// RBJ biquad, direct form I.
struct Bq([f64; 5], [f64; 4]);
impl Bq {
    fn new(kind: &str, f: f64, q: f64, sr: f64) -> Bq {
        let w = 2. * PI * f / sr;
        let (c, a) = (w.cos(), w.sin() / (2. * q));
        let (b, a0) = match kind {
            "hp" => ([(1. + c) / 2., -(1. + c), (1. + c) / 2.], 1. + a),
            "lp" => ([(1. - c) / 2., 1. - c, (1. - c) / 2.], 1. + a),
            _ => ([a, 0., -a], 1. + a), // band-pass, 0 dB peak
        };
        Bq([b[0] / a0, b[1] / a0, b[2] / a0, -2. * c / a0, (1. - a) / a0], [0.; 4])
    }
    fn run(&mut self, x: f64) -> f64 {
        let [b0, b1, b2, a1, a2] = self.0;
        let [x1, x2, y1, y2] = self.1;
        let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        self.1 = [x, x1, y, y1];
        y
    }
}

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

/// A fricative of `kind` ("s", "sh", "smeared", "breath"), RMS 1 (roughly), `n` samples.
fn fricative(kind: &str, n: usize, sr: f64, seed: u64) -> Vec<f64> {
    let mut rng = Noise(seed);
    let mut filters: Vec<Bq> = match kind {
        "s" => vec![Bq::new("hp", 5500., 0.7, sr), Bq::new("hp", 5500., 0.7, sr), Bq::new("bp", 8000., 1.2, sr)],
        "sh" => vec![Bq::new("bp", 3000., 2.5, sr), Bq::new("bp", 3000., 2.5, sr), Bq::new("hp", 1800., 0.7, sr)],
        "smeared" => vec![Bq::new("hp", 2200., 0.7, sr), Bq::new("hp", 2200., 0.7, sr), Bq::new("lp", 6500., 0.7, sr), Bq::new("lp", 6500., 0.7, sr)],
        // a breath: broad, peaking under 2 kHz, little body
        _ => vec![Bq::new("hp", 1000., 0.7, sr), Bq::new("hp", 1000., 0.7, sr), Bq::new("bp", 1500., 0.6, sr)],
    };
    let mut x: Vec<f64> = (0..n + 2000).map(|_| filters.iter_mut().fold(rng.next(), |v, f| f.run(v))).skip(2000).collect();
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    x.iter_mut().for_each(|v| *v /= rms);
    x
}

/// A sung vowel: f0 `f0`, harmonics to 5 kHz under two formants, RMS 1 (roughly).
fn vowel(n: usize, sr: f64, f0: f64, offset: usize) -> Vec<f64> {
    let formant = |f: f64| 1. / (1. + ((f - 700.) / 250.).powi(2)) + 0.5 / (1. + ((f - 1200.) / 300.).powi(2)) + 0.02;
    let harmonics: Vec<(f64, f64)> = (1..).map(|k| k as f64 * f0).take_while(|&f| f < 5000.).map(|f| (f, formant(f) / (f / f0).sqrt())).collect();
    let norm = (harmonics.iter().map(|h| h.1 * h.1).sum::<f64>() / 2.).sqrt();
    (0..n).map(|i| harmonics.iter().map(|&(f, a)| a * (2. * PI * f * (i + offset) as f64 / sr).sin()).sum::<f64>() / norm).collect()
}

/// (start s, end s, kind, dB relative to the vowel RMS) of every fricative in the test take.
fn layout() -> Vec<(f64, f64, &'static str, f64)> {
    vec![
        (1.00, 1.12, "s", 3.),
        (2.00, 2.14, "s", -6.),
        (3.00, 3.10, "s", 6.),
        (4.00, 4.12, "sh", 0.),
        (5.00, 5.12, "smeared", -1.),
        (6.00, 6.16, "s", -2.),
        (7.00, 7.30, "breath", -24.),
        (8.00, 8.12, "s", -21.),
        (9.00, 9.12, "s", 0.),
    ]
}

/// 10.5 s: vowel at -20 dBFS RMS with the fricatives in place of it (2 ms crossfades), 0.4 s of
/// silence at both ends.
fn take(sr: u32) -> Vec<f32> {
    let srf = sr as f64;
    let n = (10.5 * srf) as usize;
    let v = vowel(n, srf, 196., 0);
    let mut env = vec![0f64; n];
    let edge = (0.4 * srf) as usize;
    let ramp = (0.002 * srf) as usize;
    for i in edge..n - edge {
        env[i] = ((i - edge) as f64 / ramp as f64).min(((n - edge - i) as f64) / ramp as f64).min(1.);
    }
    let mut x: Vec<f64> = (0..n).map(|i| 0.1 * v[i] * env[i]).collect();
    for (k, &(a, b, kind, db)) in layout().iter().enumerate() {
        let (s0, s1) = ((a * srf) as usize, (b * srf) as usize);
        let f = fricative(kind, s1 - s0, srf, 17 + k as u64);
        let g = 0.1 * 10f64.powf(db / 20.);
        for i in s0 - ramp..s1 + ramp {
            // 1 inside the fricative, crossfading over `ramp` at both ends
            let w = (((i + ramp - s0) as f64) / ramp as f64).min(((s1 + ramp - i) as f64) / ramp as f64).clamp(0., 1.);
            let fr = if (s0..s1).contains(&i) { f[i - s0] } else { 0. };
            x[i] = x[i] * (1. - w) + g * fr * w;
        }
    }
    x.iter().map(|&v| v as f32).collect()
}

fn events(r: &Value) -> Vec<&Value> {
    r["events"].as_array().unwrap().iter().collect()
}

#[test]
fn finds_every_sibilant_and_its_kind() {
    let d = Dir::new("kinds");
    write(&d.p("v.wav"), 48000, &[take(48000)]);
    let r = run(&[&d.p("v.wav")]);
    let ev = events(&r);
    let want: Vec<_> = layout().into_iter().filter(|e| e.3 > -15.).collect();
    assert_eq!(ev.len(), want.len(), "{:#?}", r["events"]);
    for (e, w) in ev.iter().zip(&want) {
        let (s, t) = (e["start_s"].as_f64().unwrap(), e["end_s"].as_f64().unwrap());
        assert!((s - w.0).abs() < 0.012 && (t - w.1).abs() < 0.012, "{e} vs {w:?}");
        assert_eq!(e["kind"], w.2, "{e}");
        // the level relative to the phrase follows the level it was made with (+- K-weighting
        // and the vowel's own spectrum: the s band gains ~4 dB, the vowel ~0)
        let rel = e["level_rel_db"].as_f64().unwrap();
        assert!((rel - w.3).abs() < 6., "{e} vs {w:?}");
    }
    // the relative levels keep their order
    let s: Vec<f64> = ev.iter().filter(|e| e["kind"] == "s").map(|e| e["level_rel_db"].as_f64().unwrap()).collect();
    assert!(s[2] > s[0] && s[0] > s[4] && s[4] > s[3] && s[3] > s[1], "{s:?}");
    // the breath is "other", the -21 dB s is "quiet": neither counted, both listed
    let skipped = r["skipped"].as_array().unwrap();
    assert!(skipped.iter().any(|e| e["kind"] == "other" && (e["start_s"].as_f64().unwrap() - 7.).abs() < 0.02), "{skipped:?}");
    assert!(skipped.iter().any(|e| e["kind"] == "quiet" && (e["start_s"].as_f64().unwrap() - 8.).abs() < 0.02), "{skipped:?}");
    assert_eq!(r["found"]["counted"], want.len());
    let smeared = r["smeared"].as_array().unwrap();
    assert_eq!(smeared.len(), 1);
    assert!((smeared[0]["start_s"].as_f64().unwrap() - 5.).abs() < 0.012);
    // the default line: this take's median + 3 dB
    let median = r["median_db"].as_f64().unwrap();
    assert!((r["depth_db"].as_f64().unwrap() - (median + 3.).min(0.)).abs() < 0.011);
    // no audio without --out
    assert!(r["out"].is_null());
}

#[test]
fn one_line_for_all_sibilants_and_nothing_else_moves() {
    let d = Dir::new("level");
    let x = take(48000);
    let right: Vec<f32> = x.iter().map(|v| -0.5 * v).collect();
    write(&d.p("v.wav"), 48000, &[x.clone(), right]);
    let r = run(&[&d.p("v.wav"), "--depth", "-4", "--max-cut", "24", "--out", &d.p("o.wav"), "--json", &d.p("o.json")]);
    let saved: Value = serde_json::from_str(&fs::read_to_string(d.p("o.json")).unwrap()).unwrap();
    assert_eq!(saved, r);
    // every counted sibilant louder than -4 comes down to it, the quieter ones keep their level
    for e in events(&r) {
        let (rel, cut) = (e["level_rel_db"].as_f64().unwrap(), e["cut_db"].as_f64().unwrap());
        assert!((cut - (-4. - rel).min(0.)).abs() < 0.011, "{e}");
    }
    let after = &r["after"];
    assert!(after["max"].as_f64().unwrap() < -4. + 0.3, "{after}");
    assert!(r["before"]["max"].as_f64().unwrap() > 2.);
    assert!(r["after"]["spread_db"].as_f64().unwrap() < r["before"]["spread_db"].as_f64().unwrap() - 3.);
    // the vowels: untouched
    for k in ["voiced", "all"] {
        let o = &r["outside"][k];
        assert!(o["change_db"].as_f64().unwrap().abs() < 0.2 && o["worst_400ms_db"].as_f64().unwrap().abs() < 0.2, "{o}");
    }
    let out = read(&d.p("o.wav"));
    // both channels got the same gain, sample for sample
    for (l, r) in out[0].iter().zip(&out[1]) {
        assert_eq!(*r, -0.5 * l);
    }
    // outside the cut sibilants and their fades (5 ms on each side) the take is bit-exact
    let cut: Vec<(usize, usize)> = events(&r)
        .iter()
        .filter(|e| e["cut_db"].as_f64().unwrap() < 0.)
        .map(|e| (((e["start_s"].as_f64().unwrap() - 0.0055) * 48000.) as usize, ((e["end_s"].as_f64().unwrap() + 0.0055) * 48000.) as usize))
        .collect();
    assert!(cut.len() >= 3);
    for (i, (a, b)) in x.iter().zip(&out[0]).enumerate() {
        if !cut.iter().any(|&(s, t)| (s..t).contains(&i)) {
            assert_eq!(a, b, "sample {i}");
        }
    }
    // no click: the gain moves at most as fast as a 10 ms raised cosine of the deepest cut
    let deepest = events(&r).iter().map(|e| -e["cut_db"].as_f64().unwrap()).fold(0., f64::max);
    let limit = deepest * PI / 2. / 480. * 1.05 + 1e-3;
    let gain: Vec<Option<f64>> = x.iter().zip(&out[0]).map(|(&a, &b)| (a.abs() > 1e-3).then(|| 20. * (b as f64 / a as f64).log10())).collect();
    for w in gain.windows(2) {
        if let [Some(a), Some(b)] = w {
            assert!((b - a).abs() <= limit, "{a} -> {b}");
        }
    }
    // --against with our own output measures what we measured
    let again = run(&[&d.p("v.wav"), "--depth", "-4", "--max-cut", "24", "--against", &d.p("o.wav")]);
    assert_eq!(again["against"]["sibilants_rel_db"], r["after"]);
    assert_eq!(again["against"]["outside"], r["outside"]);
}

#[test]
fn never_raises_and_a_line_above_every_sibilant_is_bit_exact() {
    let d = Dir::new("exact");
    let x = take(48000);
    write(&d.p("v.wav"), 48000, &[x.clone()]);
    let r = run(&[&d.p("v.wav"), "--depth", "0", "--max-cut", "0", "--out", &d.p("a.wav")]);
    assert_eq!(r["cut"]["events"], 0);
    assert_eq!(read(&d.p("a.wav"))[0], x);
    let r = run(&[&d.p("v.wav"), "--depth", "-40", "--max-cut", "3", "--out", &d.p("b.wav")]);
    for e in events(&r) {
        assert_eq!(e["cut_db"].as_f64().unwrap(), -3., "{e}");
    }
    let out = &read(&d.p("b.wav"))[0];
    assert!(x.iter().zip(out).all(|(a, b)| b.abs() <= a.abs()));
}

#[test]
fn the_same_sibilants_at_44_1_48_and_96_khz() {
    let d = Dir::new("rates");
    let mut runs = vec![];
    for sr in [44100, 48000, 96000] {
        let f = d.p(&format!("v{sr}.wav"));
        write(&f, sr, &[take(sr)]);
        runs.push(run(&[&f]));
    }
    let key = |r: &Value| -> Vec<(String, f64, f64)> {
        events(r).iter().map(|e| (e["kind"].as_str().unwrap().to_string(), e["start_s"].as_f64().unwrap(), e["level_rel_db"].as_f64().unwrap())).collect()
    };
    let base = key(&runs[1]);
    for r in [&runs[0], &runs[2]] {
        let k = key(r);
        assert_eq!(k.len(), base.len());
        for (a, b) in k.iter().zip(&base) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 0.006 && (a.2 - b.2).abs() < 0.5, "{a:?} vs {b:?}");
        }
    }
}

#[test]
fn refuses_bad_input_and_never_overwrites() {
    let d = Dir::new("errors");
    write(&d.p("v.wav"), 48000, &[take(48000)]);
    write(&d.p("short.wav"), 48000, &[vec![0.; 4800]]);
    write(&d.p("low.wav"), 22050, &[vec![0.; 22050]]);
    let original = fs::read(d.p("v.wav")).unwrap();
    let v = d.p("v.wav");
    for args in [
        vec!["sibilants"],
        vec!["sibilants", &v, "--depth", "3"],
        vec!["sibilants", &v, "--depth", "x"],
        vec!["sibilants", &v, "--max-cut", "30"],
        vec!["sibilants", &v, "--out", &v],
        vec!["sibilants", &v, "--against", &d.p("short.wav")],
        vec!["sibilants", &d.p("low.wav")],
        vec!["sibilants", &v, "--bogus", "1"],
        vec!["sibilants", &v, "--depth", "-3", "--depth", "-4"],
    ] {
        let o = pult(&args);
        assert!(!o.status.success() && o.stdout.is_empty(), "{args:?}");
    }
    assert_eq!(fs::read(d.p("v.wav")).unwrap(), original);
    // a taken --json path: the --out written before it is removed again
    fs::write(d.p("taken.json"), "x").unwrap();
    let o = pult(&["sibilants", &v, "--out", &d.p("new.wav"), "--json", &d.p("taken.json")]);
    assert!(!o.status.success());
    assert!(!d.0.join("new.wav").exists());
    // silence: nothing found, nothing changed
    write(&d.p("quiet.wav"), 48000, &[vec![0.; 48000]]);
    let r = run(&[&d.p("quiet.wav"), "--out", &d.p("q.wav")]);
    assert_eq!(r["found"]["counted"], 0);
    assert_eq!(read(&d.p("q.wav"))[0], vec![0.; 48000]);
    // help
    let h = pult(&["help", "sibilants"]);
    assert!(String::from_utf8_lossy(&h.stdout).contains("--depth"));
}
