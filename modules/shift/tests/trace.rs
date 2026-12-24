//! Not a test: a probe for debugging the tracker and the marks on a real take.
//!   SHIFT_TRACE_IN=<mono f32le raw, 48 kHz> SHIFT_TRACE_OUT=<dir> cargo test -p pult-shift --test trace -- --ignored
//! writes <dir>/frames.csv (frame, centre s, voiced, active, f0 Hz) and <dir>/marks.csv
//! (pos s, voiced, run, period ms) for the whole file.
use pult_shift::engine::Engine;
use std::io::Write;

#[test]
#[ignore]
fn trace() {
    let (Ok(inp), Ok(out)) = (std::env::var("SHIFT_TRACE_IN"), std::env::var("SHIFT_TRACE_OUT")) else { return };
    let bytes = std::fs::read(inp).unwrap();
    let x: Vec<f64> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64).collect();
    let sr = 48000.0;
    let mut e = Engine::new(sr, 1);
    e.rho = 2f64.powf(7.0 / 12.0);
    let (mut w, mut d) = ([0.0], [0.0]);
    let dir = std::path::Path::new(&out);
    let mut ff = std::fs::File::create(dir.join("frames.csv")).unwrap();
    writeln!(ff, "frame,t,voiced,active,f0").unwrap();
    let mut marks: Vec<(i64, bool, u32, f64)> = Vec::new();
    let mut next_frame = 0i64;
    for (i, &v) in x.iter().enumerate() {
        e.step(&[v], &mut w, &mut d);
        while next_frame <= e.tracker.decided() {
            let fr = e.tracker.frame(next_frame);
            writeln!(ff, "{next_frame},{:.4},{},{},{:.2}", e.tracker.frame_pos(next_frame) as f64 / sr, fr.voiced as u8, fr.active as u8, if fr.voiced { sr / fr.period } else { 0.0 }).unwrap();
            next_frame += 1;
        }
        if i % 4096 == 4095 || i + 1 == x.len() {
            for mk in e.trace_marks() {
                if marks.last().map_or(true, |l| mk.0 > l.0) {
                    marks.push(mk);
                }
            }
        }
    }
    let mut f = std::fs::File::create(dir.join("marks.csv")).unwrap();
    writeln!(f, "t,voiced,run,period_ms").unwrap();
    for (p, v, r, per) in marks {
        writeln!(f, "{:.5},{},{},{:.3}", p as f64 / sr, v as u8, r, per / sr * 1000.0).unwrap();
    }
}

/// Not a test: what the tracker makes of the shared tests' programme at each rate
/// (`rates_agree` compares the tone of the active settings across rates).
#[test]
#[ignore]
fn programme_rates() {
    use pult_core::Module;
    for sr in [44100.0, 48000.0, 96000.0] {
        let mut m = pult_shift::Shift::new();
        m.prepare(sr, 1);
        let ps = m.params();
        for (id, v) in [("pitch", 7.0), ("formant", -3.0)] {
            let i = ps.iter().position(|p| p.id == id).unwrap();
            m.set(i, v);
        }
        let x: Vec<f32> = pult_testkit::signal::programme(sr, 4.0, -3.0);
        let mut y = x.clone();
        for c in y.chunks_mut(512) {
            m.process(&mut [c]);
        }
        println!("{sr}: {}", m.report());
    }
}
