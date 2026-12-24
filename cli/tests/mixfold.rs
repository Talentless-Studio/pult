//! `pult mix` and the mono fold from the command line: the page's columns, mix.json and the
//! per-track reports, `--lead` against the session's `lead` line.
use serde_json::Value;
use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wav(path: &PathBuf, ch: &[Vec<f32>]) {
    let spec = hound::WavSpec { channels: ch.len() as u16, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..ch[0].len() {
        for c in ch {
            w.write_sample(c[i]).unwrap();
        }
    }
    w.finalize().unwrap()
}

fn noise(seed: u32, amp: f32) -> Vec<f32> {
    let mut x = seed;
    (0..48000 * 6)
        .map(|i| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            if (i / 24000) % 3 == 2 {
                0.0
            } else {
                x as i32 as f32 / i32::MAX as f32 * amp
            }
        })
        .collect()
}

fn read(path: PathBuf) -> Value {
    serde_json::from_slice(&fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

#[test]
fn mix_reports_the_fold_and_takes_a_lead() {
    let d = Scratch(std::env::temp_dir().join(format!("pult-mixfold-{}", std::process::id())));
    fs::create_dir(&d.0).unwrap();
    wav(&d.0.join("lead.wav"), &[noise(1, 0.25)]);
    wav(&d.0.join("pair.wav"), &[noise(2, 0.2), noise(3, 0.2)]);
    wav(&d.0.join("beat.wav"), &[noise(4, 0.3)]);
    fs::write(d.0.join("s.mix"), "track lead file=lead.wav\ntrack dbl file=pair.wav fader=-6\ntrack beat file=beat.wav fader=-4\n").unwrap();
    let run = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_pult")).current_dir(&d.0).arg("mix").arg("s.mix").args(args).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8(o.stdout).unwrap()
    };
    let page = run(&["out.wav"]);
    println!("{page}");
    assert!(page.contains("vs lead") && page.contains("Lead: lead (auto:"), "{page}");
    let dbl_row = page.lines().find(|l| l.starts_with("dbl ")).unwrap();
    assert!(dbl_row.contains("-3.0") && dbl_row.contains(" !"), "{dbl_row}");
    assert!(page.contains("NOTE: dbl: against lead it is 3.0 dB quieter in mono") && page.contains("`stereo width="), "{page}");
    let summary = read(d.0.join("out_reports/mix.json"));
    assert_eq!(summary["fold"]["lead"], "lead");
    let report = read(d.0.join("out_reports/dbl.json"));
    assert_eq!(report["mix"]["fold"]["flag"], true);
    assert!(read(d.0.join("out_reports/master.json"))["mix"]["fold"]["drop_db"].as_f64().unwrap() < 0.0);
    // another track named: --lead, and a `lead` line in the session (--lead overrides it)
    let page = run(&["b.wav", "--lead", "beat"]);
    assert!(page.contains("Lead: beat (named"), "{page}");
    fs::write(d.0.join("s.mix"), "track lead file=lead.wav\ntrack dbl file=pair.wav fader=-6\ntrack beat file=beat.wav fader=-4\nlead dbl\n").unwrap();
    run(&["c.wav"]);
    assert_eq!(read(d.0.join("c_reports/mix.json"))["fold"]["lead"], "dbl");
    run(&["e.wav", "--lead", "lead"]);
    assert_eq!(read(d.0.join("e_reports/mix.json"))["fold"]["lead"], "lead");
    let o = Command::new(env!("CARGO_BIN_EXE_pult")).current_dir(&d.0).args(["mix", "s.mix", "f.wav", "--lead", "nope"]).output().unwrap();
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("no such track"));
}
