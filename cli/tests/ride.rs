//! Exercise the CLI with synthetic stems, never a user's sessions.
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Session(PathBuf);
impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Session {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("pult-ride-{label}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let s = Self(path);
        s.write("bed", 8, |_| 0.2);
        s
    }
    fn write(&self, file: &str, seconds: u32, amp: impl Fn(f64) -> f32) {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 24000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(file), spec).unwrap();
        for i in 0..24000 * seconds {
            let t = i as f64 / 24000.;
            let x = amp(t) * (std::f64::consts::TAU * t * 500.).sin() as f32;
            w.write_sample(x).unwrap();
            w.write_sample(-0.5 * x).unwrap();
        }
        w.finalize().unwrap()
    }
    fn samples(&self, file: &str) -> Vec<f32> {
        hound::WavReader::open(self.0.join(file))
            .unwrap()
            .samples()
            .map(Result::unwrap)
            .collect()
    }
    fn cmd(&self, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .args(["ride", "--focus", "focus", "--bed", "bed"])
            .args(extra)
            .output()
            .unwrap()
    }
    fn run(&self, extra: &[&str]) -> Value {
        let out = self.cmd(extra);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}
#[test]
fn self_mode_tames_wide_swings_and_preserves_stereo() {
    let s = Session::new("self");
    // A sustained middle plateau fixes the median at 0 LU. A direct step
    // between the two extremes would put it inside a mixed-energy block.
    s.write("bed", 20, |_| 0.2);
    s.write("focus", 20, |t| {
        if t < 8. {
            0.1
        } else if t < 12. {
            0.2
        } else {
            0.4
        }
    });
    let r = s.run(&["--curve", "--out", "out", "--max-db", "2"]);
    let row = &r["sections"][0];
    let spread = |k: &str| row[k]["p90"].as_f64().unwrap() - row[k]["p10"].as_f64().unwrap();
    assert_eq!(row["target_lu"], 0.);
    assert!(spread("before_lu") - spread("after_lu") > 3.9);
    assert_eq!(r["max_boost"]["gain_db"], 2.);
    assert_eq!(r["max_cut"]["gain_db"], -2.);
    let out = s.samples("out");
    let src = s.samples("focus");
    assert_eq!(out.len(), src.len());
    for p in out.chunks_exact(2) {
        assert_eq!(p[1], -0.5 * p[0])
    }
    let g = r["curve"]["gain_db"].as_array().unwrap();
    for (i, (&x, &y)) in src.iter().zip(&out).step_by(2).enumerate() {
        let frac = (i % 2400) as f64 / 2400.;
        let db =
            g[i / 2400].as_f64().unwrap() * (1. - frac) + g[i / 2400 + 1].as_f64().unwrap() * frac;
        assert!((x as f64 * 10f64.powf(db / 20.) - y as f64).abs() < 1e-6);
    }
}
#[test]
fn reference_uses_its_own_clock_and_manual_target_agrees() {
    let s = Session::new("ref");
    s.write("focus", 8, |_| 0.1);
    s.write("ref", 5, |_| 0.2);
    let r = s.run(&[
        "--ref-focus",
        "ref",
        "--ref-bed",
        "ref",
        "--max-db",
        "7",
        "--amount",
        "100",
        "--curve",
    ]);
    let t = s.run(&[
        "--target", "0", "--max-db", "7", "--amount", "100", "--curve",
    ]);
    assert_eq!(r["curve"], t["curve"]);
    assert_eq!(r["sections"][0]["after_lu"]["p50"], 0.);
    assert!(!s.0.join("out").exists());
}
#[test]
fn disjoint_sections_and_bypass_preserve_samples() {
    let s = Session::new("sections");
    s.write("focus", 8, |t| if t < 4. { 0.1 } else { 0.4 });
    fs::write(
        s.0.join("parts"),
        "0.13 2.79 первый куплет\n5.12 7.12 второй",
    )
    .unwrap();
    let r = s.run(&["--sections", "parts", "--target", "0", "--out", "out"]);
    assert_eq!(r["sections"][0]["name"], "первый куплет");
    let input = s.samples("focus");
    let out = s.samples("out");
    assert_ne!(input, out);
    for (i, (a, b)) in input.iter().zip(&out).enumerate() {
        let t = i as f64 / 48000.;
        if !(0.13..2.79).contains(&t) && !(5.12..7.12).contains(&t) {
            assert_eq!(a, b)
        }
    }
    s.run(&["--amount", "0", "--out", "unity"]);
    assert_eq!(input, s.samples("unity"));
    s.run(&["--sections", "parts", "--out", "natural"]);
    assert_eq!(input, s.samples("natural"));
}
#[test]
fn silent_reference_or_bed_does_not_move_the_fader() {
    let s = Session::new("silent");
    s.write("focus", 8, |_| 0.2);
    s.write("zero", 8, |_| 0.);
    let r = s.run(&["--ref-bed", "zero", "--ref-focus", "focus", "--out", "out"]);
    assert!(r["sections"][0]["target_lu"].is_null());
    assert_eq!(s.samples("out"), s.samples("focus"));
    s.write("bed", 8, |_| 0.);
    let r = s.run(&["--target", "3", "--out", "mute"]);
    assert_eq!(r["sections"][0]["active_windows"], 0);
    assert_eq!(s.samples("mute"), s.samples("focus"));
}
#[test]
fn errors_never_overwrite_a_source() {
    let s = Session::new("errors");
    s.write("focus", 8, |_| 0.1);
    let original = fs::read(s.0.join("focus")).unwrap();
    fs::write(s.0.join("bad"), "0 5 x\n4 6 y").unwrap();
    for args in [
        ["--amount", "NaN"],
        ["--sections", "bad"],
        ["--ref-bed", "bed"],
        ["--out", "focus"],
        ["--window", "0"],
        ["--target", "inf"],
    ] {
        let o = s.cmd(&args);
        assert!(!o.status.success() && o.stdout.is_empty())
    }
    assert_eq!(fs::read(s.0.join("focus")).unwrap(), original);
    s.write("bed", 7, |_| 0.2);
    assert!(!s.cmd(&["--out", "out"]).status.success());
    assert!(!s.0.join("out").exists());
}

// ---- --tone: a phrase that sinks gets presence first, body for a thin one, fader last ----

/// One sung phrase: f0, harmonics to 6 kHz falling 6 dB/oct, the 0.9-3.5 kHz harmonics times
/// `presence`, the 150-400 Hz ones times `body`.
fn phrase(t: f64, f0: f64, presence: f64, body: f64) -> f64 {
    let mut x = 0.;
    let mut k = 1.;
    while k * f0 < 6000. {
        let f = k * f0;
        let g = if (900. ..3500.).contains(&f) {
            presence
        } else if (150. ..400.).contains(&f) {
            body
        } else {
            1.
        };
        x += g / k * (std::f64::consts::TAU * f * t).sin();
        k += 1.;
    }
    x
}

/// 7 phrases of 1 s with 0.5 s pauses (0.5 s of lead-in); `odd(i)` = (presence, body, gain) of
/// phrase i. The bed: steady noise, 1 kHz low-passed, about 8 dB under the voice. Mono, 48 kHz.
fn tone_take(dir: &std::path::Path, odd: impl Fn(usize) -> (f64, f64, f64)) {
    let sr = 48000;
    let n = sr * 11;
    let spec = hound::WavSpec { channels: 1, sample_rate: sr as u32, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut f = hound::WavWriter::create(dir.join("focus"), spec).unwrap();
    let mut b = hound::WavWriter::create(dir.join("bed"), spec).unwrap();
    let (mut seed, mut lp) = (7u64, 0.);
    for i in 0..n {
        let t = i as f64 / sr as f64;
        let k = ((t - 0.5) / 1.5).floor();
        let inside = t >= 0.5 && (t - 0.5) % 1.5 < 1.0 && k < 7.;
        let mut x = 0.;
        if inside {
            let (p, bo, g) = odd(k as usize);
            let edge = (((t - 0.5) % 1.5) / 0.02).min((1.0 - (t - 0.5) % 1.5) / 0.02).min(1.);
            x = 0.05 * g * edge * phrase(t, [196., 220., 247., 220., 196., 175., 196.][k as usize], p, bo);
        }
        f.write_sample(x as f32).unwrap();
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let w = ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.;
        lp += (w - lp) * 0.12;
        b.write_sample((0.06 * lp) as f32).unwrap();
    }
    f.finalize().unwrap();
    b.finalize().unwrap();
}

fn tone_run(dir: &std::path::Path, extra: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_pult")).current_dir(dir).args(["ride", "--focus", "focus", "--bed", "bed", "--tone"]).args(extra).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

fn moves(r: &Value, k: &str) -> Vec<f64> {
    r["phrases"].as_array().unwrap().iter().map(|p| p["move_db"][k].as_f64().unwrap()).collect()
}

#[test]
fn tone_lifts_presence_on_a_dark_phrase_and_pult_mix_renders_the_lines() {
    let s = Session::new("tone-dark");
    tone_take(&s.0, |i| if i == 3 { (0.35, 1., 1.) } else { (1., 1., 1.) });
    let r = tone_run(&s.0, &["--out", "out", "--lines", "lines.txt", "--fader", "-2"]);
    assert_eq!(r["phrases_found"], 7);
    let p = moves(&r, "presence");
    assert!(p[3] > 1.5 && p[3] <= 3., "{p:?}");
    for (i, v) in p.iter().enumerate() {
        if i != 3 {
            assert_eq!(*v, 0., "{p:?}");
        }
    }
    assert!(moves(&r, "body").iter().all(|v| *v == 0.));
    // the phrase's presence moves toward its neighbours by about the lift
    let ph = &r["phrases"][3];
    let gap = |k: &str| ph["neighbours"]["presence_db"].as_f64().unwrap() - ph[k]["presence_db"].as_f64().unwrap();
    assert!(gap("before") > 3. && gap("before") - gap("after") > 0.6 * p[3], "{ph}");
    // the lines: an EQ slot with the bell, its gain lane, the fader lane relative to --fader
    let lines = fs::read_to_string(s.0.join("lines.txt")).unwrap();
    assert_eq!(lines.trim_end(), r["mix_lines"].as_str().unwrap());
    assert!(lines.starts_with("eq as=ride b1: on=on shape=bell freq=1200 q=1\nauto ride.b1.gain 0:0 "), "{lines}");
    for l in lines.lines().filter(|l| l.starts_with("auto fader")) {
        assert!(l.contains("0:-2 "), "{l}");
    }
    // they parse and render in `pult mix`; with fader=-2 on the track and its lane relative to it,
    // the track's output is --out turned down 2 dB
    fs::write(s.0.join("s.mix"), format!("track focus file=focus fader=-2\n{lines}\ntrack bed file=bed\nsave focus\n")).unwrap();
    let mix = Command::new(env!("CARGO_BIN_EXE_pult")).current_dir(&s.0).args(["mix", "s.mix", "m.wav"]).output().unwrap();
    assert!(mix.status.success(), "{}", String::from_utf8_lossy(&mix.stderr));
    let rendered: Vec<f32> = s.samples("m_track_focus.wav").into_iter().step_by(2).collect();
    let ours = s.samples("out");
    let g = 10f64.powf(-2. / 20.);
    for (a, b) in rendered.iter().zip(&ours) {
        assert!((*a as f64 - *b as f64 * g).abs() < 1e-6, "{a} vs {b}");
    }
    // outside the dark phrase and its ramps the focus is untouched
    let src = s.samples("focus");
    for (i, (a, b)) in src.iter().zip(&ours).enumerate() {
        let t = i as f64 / 48000.;
        if !(4.8..6.7).contains(&t) {
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1e-3), "{t}: {a} {b}");
        }
    }
}

#[test]
fn tone_lifts_a_thin_phrase_with_the_shelf_and_a_quiet_one_last_with_the_fader() {
    let s = Session::new("tone-thin");
    tone_take(&s.0, |i| if i == 2 { (1., 0.3, 1.) } else { (1., 1., 1.) });
    let r = tone_run(&s.0, &["--amount", "100"]);
    let b = moves(&r, "body");
    assert!(b[2] > 1.5 && b.iter().enumerate().all(|(i, v)| i == 2 || *v == 0.), "{b:?}");
    assert!(r["mix_lines"].as_str().unwrap().contains("b2: on=on shape=lowshelf freq=250 q=1"));
    let ph = &r["phrases"][2];
    let gap = |k: &str| ph["neighbours"]["body_db"].as_f64().unwrap() - ph[k]["body_db"].as_f64().unwrap();
    assert!(gap("before") - gap("after") > 1., "{ph}");

    let s = Session::new("tone-quiet");
    tone_take(&s.0, |i| if i == 4 { (1., 1., 0.5) } else { (1., 1., 1.) });
    let r = tone_run(&s.0, &["--amount", "100", "--max-db", "6"]);
    let (p, f) = (moves(&r, "presence"), moves(&r, "fader"));
    // presence first (6 dB quieter = 6 dB less presence against the bed), the fader for the rest,
    // each within --max-db
    assert!(p[4] > 1. && p[4] <= 6. && f[4] > 0.3 && f[4] <= 6., "{p:?} {f:?}");
    assert!(p.iter().chain(&f).enumerate().all(|(i, v)| i % 7 == 4 || *v == 0.), "{p:?} {f:?}");
    let ph = &r["phrases"][4];
    let gap = |k: &str| ph["neighbours"]["level_lu"].as_f64().unwrap() - ph[k]["level_lu"].as_f64().unwrap();
    assert!(gap("after").abs() < gap("before") - 2., "{ph}");
}

#[test]
fn tone_moves_nothing_when_nothing_sinks_and_refuses_mixed_modes() {
    let s = Session::new("tone-flat");
    tone_take(&s.0, |_| (1., 1., 1.));
    let r = tone_run(&s.0, &["--out", "out"]);
    assert_eq!(r["phrases_moved"], 0);
    assert_eq!(r["mix_lines"], "");
    assert_eq!(s.samples("out"), s.samples("focus"));
    for args in [["--tone", "--target", "0"].as_slice(), &["--tone", "--curve"], &["--lines", "x"], &["--fader", "-3"], &["--tone", "--fader", "20"]] {
        let o = s.cmd(args);
        assert!(!o.status.success() && o.stdout.is_empty(), "{args:?}");
    }
    // a taken --lines path: nothing is left behind
    fs::write(s.0.join("taken"), "x").unwrap();
    let o = s.cmd(&["--tone", "--out", "new", "--lines", "taken"]);
    assert!(!o.status.success());
    assert!(!s.0.join("new").exists());
}
