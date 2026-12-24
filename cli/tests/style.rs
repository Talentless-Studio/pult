use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Scratch {
    fn new(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!("pult-style-{label}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn write<const N: usize>(
        &self,
        path: &str,
        rate: u32,
        seconds: u32,
        sample: impl Fn(f64) -> [f64; N],
    ) {
        let spec = hound::WavSpec {
            channels: N as u16,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(self.0.join(path), spec).unwrap();
        for i in 0..rate * seconds {
            for v in sample(i as f64 / rate as f64) {
                w.write_sample(v as f32).unwrap();
            }
        }
        w.finalize().unwrap();
    }

    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_pult"))
            .current_dir(&self.0)
            .arg("style")
            .args(args)
            .output()
            .unwrap()
    }

    fn report(&self, args: &[&str]) -> Value {
        let out = self.invoke(args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

fn tone(t: f64, hz: f64) -> f64 {
    0.1 * (TAU * t * hz).sin()
}
fn near(v: &Value, target: f64, tolerance: f64) {
    assert!(
        (v.as_f64().unwrap() - target).abs() <= tolerance,
        "{v} expected {target} within {tolerance}"
    );
}
fn hint(row: &Value, metric: &str) -> bool {
    row["hints"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v["metric"] == metric)
}

#[test]
fn reference_profile_has_real_units_and_exclusive_output() {
    let d = Scratch::new("ref");
    d.write("a", 48000, 4, |t| [tone(t, 997.)]);
    let args = ["--ref", "a", "--json", "report"];
    let report = d.report(&args);
    let row = &report["overall"];
    assert!(row.get("mix").is_none());
    let a = &row["ref"];
    near(&a["integrated_lufs"], -23.01, 0.02);
    near(&a["true_peak_dbtp"], -20., 0.02);
    near(&a["plr_db"], 3.01, 0.02);
    near(&a["crest_50ms_db"], 3.01, 0.03);
    near(&a["lra_lu"], 0., 0.01);
    near(&a["spectrum_db"]["500-1000"], 0., 0.01);
    assert!(a["side_energy_pct"].is_null());
    let saved = fs::read(d.0.join("report")).unwrap();
    assert_eq!(report, serde_json::from_slice::<Value>(&saved).unwrap());
    assert!(!d.invoke(&args).status.success());
    assert_eq!(fs::read(d.0.join("report")).unwrap(), saved);
    let source = fs::read(d.0.join("a")).unwrap();
    assert!(!d.invoke(&["--ref", "a", "--json", "a"]).status.success());
    assert_eq!(source, fs::read(d.0.join("a")).unwrap());
}

#[test]
fn constant_gain_only_changes_absolute_levels() {
    let d = Scratch::new("gain");
    for (path, gain) in [("a", 1.), ("b", 0.5)] {
        d.write(path, 44100, 5, |t| {
            let m = gain * tone(t, 250.);
            let s = gain * 0.5 * tone(t, 8000.);
            [m + s, m - s]
        });
    }
    fs::write(d.0.join("parts"), "0 2 verse\n2 5 chorus").unwrap();
    let report = d.report(&["--ref", "a", "--mix", "b", "--sections", "parts"]);
    let row = &report["overall"];
    let delta = &row["mix_minus_ref"];
    near(&delta["integrated_lu"], -6.021, 0.005);
    near(&delta["true_peak_db"], -6.021, 0.005);
    for key in [
        "plr_db",
        "lra_lu",
        "crest_50ms_db",
        "lr_correlation",
        "side_energy_pp",
        "side_minus_mid_db",
    ] {
        near(&delta[key], 0., 0.002);
    }
    near(&row["mix"]["side_energy_pct"], 20., 0.002);
    near(&row["mix"]["side_minus_mid_db"], -6.021, 0.002);
    near(&row["mix"]["lr_correlation"], 0.6, 0.002);
    near(&delta["spectrum_db"]["6300-10000"], 0., 0.015);
    assert_eq!(row["hints"].as_array().unwrap().len(), 1);
    assert!(hint(row, "integrated_lu"));
    for s in report["sections"].as_array().unwrap() {
        near(&s["mix_minus_ref"]["relative_to_song_lu"], 0., 0.002);
        assert_eq!(s["hints"], json!([]));
    }
}

#[test]
fn different_arrangements_pair_by_name_with_independent_clocks() {
    let d = Scratch::new("clocks");
    d.write(
        "ref",
        48000,
        6,
        |t| [tone(t, 1000.) + 0.25 * tone(t, 8000.)],
    );
    d.write("mix", 44100, 8, |t| {
        [tone(t, 1000.) + (if t < 4. { 1. } else { 0.25 }) * tone(t, 8000.)]
    });
    fs::write(d.0.join("a"), "0 3 куплет 1 # comment\n3 6 припев").unwrap();
    fs::write(d.0.join("b"), "0 4 припев\n5 8 куплет 1").unwrap();
    let r = d.report(&[
        "--ref",
        "ref",
        "--mix",
        "mix",
        "--sections",
        "a",
        "--mix-sections",
        "b",
    ]);
    let verse = &r["sections"][0];
    let chorus = &r["sections"][1];
    assert_eq!(verse["name"], "куплет 1");
    assert_eq!(verse["mix"]["range_s"], json!([5., 8.]));
    assert_eq!(chorus["ref"]["range_s"], json!([3., 6.]));
    assert_eq!(chorus["mix"]["range_s"], json!([0., 4.]));
    near(&verse["mix_minus_ref"]["integrated_lu"], 0., 0.05);
    near(
        &verse["mix_minus_ref"]["spectrum_db"]["6300-10000"],
        0.,
        0.025,
    );
    // Treble power share rises from 1/17 to 1/2.
    near(
        &chorus["mix_minus_ref"]["spectrum_db"]["6300-10000"],
        10. * 8.5f64.log10(),
        0.025,
    );
    assert!(hint(chorus, "spectrum_db"));
    assert!(hint(verse, "relative_to_song_lu"));
    for h in chorus["hints"].as_array().unwrap() {
        let delta = &chorus["mix_minus_ref"][h["metric"].as_str().unwrap()];
        let measured = h["band_hz"].as_str().map_or(delta, |b| &delta[b]);
        assert_eq!(h["delta"], *measured);
        assert!(h["delta"].as_f64().unwrap().abs() >= h["threshold"].as_f64().unwrap());
        assert!(!h["check"].as_str().unwrap().is_empty());
    }
}

#[test]
fn anti_phase_preserves_power_and_reveals_mono_loss() {
    let d = Scratch::new("polarity");
    d.write("a", 48000, 2, |t| [tone(t, 250.); 2]);
    d.write("b", 96000, 2, |t| [tone(t, 250.), -tone(t, 250.)]);
    let r = d.report(&["--ref", "a", "--mix", "b"]);
    let row = &r["overall"];
    near(&row["ref"]["lr_correlation"], 1., 0.);
    near(&row["mix"]["lr_correlation"], -1., 0.);
    near(&row["mix_minus_ref"]["side_energy_pp"], 100., 0.);
    near(&row["mix_minus_ref"]["spectrum_db"]["200-400"], 0., 0.01);
    assert!(row["mix_minus_ref"]["side_minus_mid_db"].is_null());
    assert!(hint(row, "side_energy_pp"));
    assert!(!hint(row, "spectrum_db"));
}

#[test]
fn silence_short_sections_and_nyquist_are_not_fake_differences() {
    let d = Scratch::new("quiet");
    d.write("a", 48000, 4, |t| [tone(t, 500.) + tone(t, 8000.); 2]);
    d.write("b", 8000, 4, |t| [if t < 2. { tone(t, 500.) } else { 0. }]);
    fs::write(d.0.join("p"), "0 1 first\n1 1.02 tiny\n2 4 silent").unwrap();
    let r = d.report(&["--ref", "a", "--mix", "b", "--sections", "p"]);
    let first = &r["sections"][0];
    near(&first["mix_minus_ref"]["spectrum_db"]["500-1000"], 0., 0.02);
    assert!(first["mix_minus_ref"]["spectrum_db"]["6300-10000"].is_null());
    assert!(first["mix_minus_ref"]["side_energy_pp"].is_null());
    assert!(first["mix"]["lra_lu"].is_null());
    assert!(r["sections"][1]["ref"]["integrated_lufs"].is_null());
    let silent = &r["sections"][2];
    for k in [
        "integrated_lufs",
        "true_peak_dbtp",
        "plr_db",
        "crest_50ms_db",
        "relative_to_song_lu",
    ] {
        assert!(silent["mix"][k].is_null());
    }
    assert!(silent["mix_minus_ref"]["integrated_lu"].is_null());
    assert!(silent["mix_minus_ref"]["spectrum_db"]["500-1000"].is_null());
    assert_eq!(silent["hints"], json!([]));
    assert_eq!(r["notes"].as_array().unwrap().len(), 2);
}

#[test]
fn same_master_has_no_hints_and_transients_change_dynamics() {
    let d = Scratch::new("dynamics");
    d.write("steady", 24000, 12, |t| [tone(t, 1000.)]);
    d.write("hits", 24000, 12, |t| {
        let gain = if t < 6. { 0.25 } else { 1. };
        [gain * tone(t, 1000.) * if (t * 20.).fract() < 0.1 { 1. } else { 0.1 }]
    });
    let same = d.report(&["--ref", "hits", "--mix", "hits"]);
    assert_eq!(same["overall"]["hints"], json!([]));
    assert_eq!(same["overall"]["ref"], same["overall"]["mix"]);
    let r = d.report(&["--ref", "steady", "--mix", "hits"]);
    let row = &r["overall"];
    near(&row["mix_minus_ref"]["lra_lu"], 12.04, 0.05);
    near(&row["mix_minus_ref"]["crest_50ms_db"], 9.63, 0.08);
    assert!(hint(row, "lra_lu"));
    assert!(hint(row, "crest_50ms_db"));
    assert!(hint(row, "plr_db"));
}

#[test]
fn invalid_inputs_never_write_partial_reports() {
    let d = Scratch::new("invalid");
    d.write("a", 8000, 1, |t| [tone(t, 500.)]);
    d.write("nan", 8000, 1, |_| [f64::NAN]);
    d.write("empty", 8000, 0, |_| [0.]);
    d.write("low", 4000, 1, |_| [0.]);
    fs::write(d.0.join("map"), "0 0.5 first\n0.5 1 last").unwrap();
    let reject = |args: &[&str]| {
        let out = d.invoke(args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(out.stdout.is_empty() && !out.stderr.is_empty());
        assert!(!d.0.join("out").exists());
    };
    for args in [
        &[][..],
        &["--mix", "a"],
        &["--ref", "a", "--mix"],
        &["--ref", "a", "--ref", "a"],
        &["--ref", "a", "--out", "out"],
        &["--ref", "a", "--mix-sections", "map"],
        &["--ref", "a", "--mix", "a", "--mix-sections", "map"],
        &["--ref", "nan", "--json", "out"],
        &["--ref", "empty", "--json", "out"],
        &["--ref", "low", "--json", "out"],
        &["--ref", "a", "--mix", "missing", "--json", "out"],
    ] {
        reject(args);
    }
    for body in [
        "# empty",
        "inf 1 first",
        "0 1.1 first",
        "0 0.00001 empty",
        "0 0.7 first\n0.5 1 last",
    ] {
        fs::write(d.0.join("bad"), body).unwrap();
        reject(&["--ref", "a", "--sections", "bad", "--json", "out"]);
    }
    for body in [
        "0 1 first",
        "0 0.5 first\n0.5 1 first",
        "0 0.5 first\n0.5 0.9 last\n0.9 1 extra",
    ] {
        fs::write(d.0.join("bad"), body).unwrap();
        reject(&[
            "--ref",
            "a",
            "--mix",
            "a",
            "--sections",
            "map",
            "--mix-sections",
            "bad",
            "--json",
            "out",
        ]);
    }
}

#[test]
fn short_mix_does_not_erase_reference_and_weak_bands_do_not_trigger() {
    let d = Scratch::new("band-floor");
    for (name, amount) in [("a", 0.002), ("b", 0.008)] {
        d.write(
            name,
            48000,
            2,
            |t| [tone(t, 500.) + amount * tone(t, 8000.)],
        );
    }
    fs::write(d.0.join("long"), "0 2 verse").unwrap();
    fs::write(d.0.join("short"), "0 0.01 verse").unwrap();
    let r = d.report(&[
        "--ref",
        "a",
        "--mix",
        "b",
        "--sections",
        "long",
        "--mix-sections",
        "short",
    ]);
    assert!(r["overall"]["ref"]["spectrum_db"]["6300-10000"].is_number());
    assert!(r["overall"]["mix_minus_ref"]["spectrum_db"]["6300-10000"].is_null());
    assert_eq!(r["overall"]["hints"], json!([]));
    let s = &r["sections"][0];
    assert!(s["ref"]["spectrum_db"]["500-1000"].is_number());
    assert!(s["mix"]["spectrum_db"]["500-1000"].is_null());
    assert!(!s["mix"]["notes"].as_array().unwrap().is_empty());
    assert_eq!(s["hints"], json!([]));
}

#[test]
fn modest_width_shift_in_a_narrow_pair_can_be_measured() {
    let d = Scratch::new("width");
    for (name, side) in [("a", 0.1), ("b", 0.2)] {
        d.write(name, 44100, 2, |t| {
            let m = tone(t, 500.);
            let s = side * tone(t, 700.);
            [m + s, m - s]
        });
    }
    let r = d.report(&["--ref", "a", "--mix", "b"]);
    near(
        &r["overall"]["mix_minus_ref"]["side_minus_mid_db"],
        6.021,
        0.002,
    );
    assert!(hint(&r["overall"], "side_minus_mid_db"));
    assert!(!hint(&r["overall"], "side_energy_pp"));
}
