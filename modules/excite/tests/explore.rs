//! Printouts for the notes (run with --ignored --nocapture).
use pult_excite::Excite;

#[test]
#[ignore]
fn side_response_per_rate() {
    for f in [300.0, 500.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 4000.0, 8000.0, 10000.0, 12500.0, 16000.0, 20000.0] {
        let r: Vec<String> = [44100.0, 48000.0, 96000.0, 192000.0].iter().map(|&sr| {
            let (d, p) = Excite::side_response(sr, f);
            format!("{d:+7.2} dB {p:+7.1} deg")
        }).collect();
        println!("{f:>7}: {}", r.join(" | "));
    }
}
