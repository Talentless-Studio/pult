//! Exploration (ignored): loudness / true peak / tone of a few settings at 44.1 / 48 / 96 kHz.
//! `./cargo.sh test -p pult-vocoder --test explore -- --ignored --nocapture`
use pult_core::Session;
use pult_testkit::{run_session, signal, RATES};

fn session(settings: &str) -> Session {
    let mut s = Session::single(Box::new(pult_vocoder::Vocoder::new()));
    for kv in settings.split_whitespace() {
        let (k, v) = kv.split_once('=').unwrap();
        let i = s.specs(0).iter().position(|p| p.id == k).unwrap();
        let val = s.specs(0)[i].parse(v).unwrap();
        s.set_value(0, i, val);
    }
    s
}

#[test]
#[ignore]
fn rates() {
    for settings in [
        "key=chord root=a octave=2 chord=minor bands=20 noise=80 flatten=70 formant=-2 mix=70",
        "mix=100",
    ] {
        println!("== {settings}");
        for level in [-3.0, -40.0] {
            for sr in RATES {
                let mut s = session(settings);
                s.prepare(sr, 1);
                let x = vec![signal::programme(sr, 4.0, level)];
                run_session(&mut s, &x, 1024);
                let r = s.report();
                let d = &r["slots"][0]["did"];
                println!("  {level} dBFS {sr}: lufs {:.2} tp {:.2}  wet_vs_in {} uv {} pitch {} notes {}", r["out"]["lufs"], r["out"]["true_peak_db"], d["wet_vs_in_db"], d["unvoiced_pct"], d["pitch"], d["notes"]);
            }
        }
    }
}
