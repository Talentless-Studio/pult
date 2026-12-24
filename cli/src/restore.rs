//! Offline vocal de-click. A preview runs exactly the same repair as a render.
mod declick;

use crate::wav::{self, Audio};
use declick::Settings;
use pult_dsp::util::{lin_to_db, round_to};
use serde_json::json;
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub const HELP: &str = r#"pult restore <in.wav> [--out <new.wav>] [--delta <removed.wav>] [--json <report.json>]
             [--threshold-db 18] [--max-ms 1.2] [--amount 100]

Preview short, isolated clicks in a dry vocal. No files written by default.
Mono or stereo WAV, 16 to 192 kHz. Channels are analysed independently.
--out        repaired audio, same rate, channels and timing, 32-bit float
--delta      original minus repaired, aligned float WAV, no extra gain
--json       save the stdout report as well
Use new paths in existing directories. No overwrites.
--threshold-db  minimum high-frequency contrast to both sides in dB (14..36)
--max-ms        longest repair in milliseconds (0.2..1.5)
--amount        percent of the predicted replacement (0..100, zero bypasses)

Events are per channel (1 = mono or left, 2 = right). Frame ranges are
zero-based, end exclusive. Times start at the beginning of the input.
Skipped candidates include a reason. The guard favours keeping consonants
and attacks. It can miss clicks and cannot identify every mouth sound.
Listen to the delta. If it contains speech, raise the threshold or shorten
--max-ms. Use the original if a wanted transient is still affected.

  pult restore lead.wav
  pult restore lead.wav --out clean.wav --delta removed.wav --json review.json"#;

struct Options<'a> {
    input: &'a str,
    paths: BTreeMap<&'a str, &'a str>,
    settings: Settings,
}

fn parse(args: &[String]) -> Result<Options<'_>, String> {
    let mut args = args.iter().map(String::as_str);
    let input = args
        .next()
        .filter(|a| !a.is_empty() && !a.starts_with('-'))
        .ok_or("restore needs an input WAV. See pult help restore")?;
    let mut paths = BTreeMap::new();
    while let Some(k) = args.next() {
        if !matches!(
            k,
            "--out" | "--delta" | "--json" | "--threshold-db" | "--max-ms" | "--amount"
        ) {
            return Err(format!("unknown restore option {k}"));
        }
        let value = args
            .next()
            .filter(|s| !s.is_empty() && !s.starts_with("--"))
            .ok_or_else(|| format!("{k} needs a value"))?;
        if paths.insert(k, value).is_some() {
            return Err(format!("duplicate {k}"));
        }
    }
    let number = |k: &str, min: f64, max: f64, default: f64| -> Result<f64, String> {
        let Some(s) = paths.get(k) else {
            return Ok(default);
        };
        s.parse::<f64>()
            .ok()
            .filter(|v| (min..=max).contains(v))
            .ok_or_else(|| format!("{k} must be in {min}..{max}"))
    };
    let settings = Settings {
        threshold_db: number("--threshold-db", declick::MIN_THRESHOLD_DB, 36., 18.)?,
        max_ms: number("--max-ms", 0.2, 1.5, 1.2)?,
        amount_pct: number("--amount", 0., 100., 100.)?,
    };
    Ok(Options {
        input,
        paths,
        settings,
    })
}

// Every write uses exclusive creation, including the report. If the last
// path is taken, roll back only files created by this call.
fn save(opts: &Options, audio: &Audio, delta: Option<&Audio>, report: &str) -> Result<(), String> {
    let mut created = vec![];
    let result = (|| {
        if let Some(out) = opts.paths.get("--out") {
            wav::write_new_float(Path::new(out), audio)?;
            created.push(out);
        }
        if let Some(d) = delta {
            let path = opts.paths.get("--delta").unwrap();
            wav::write_new_float(Path::new(path), d)?;
            created.push(path);
        }
        if let Some(path) = opts.paths.get("--json") {
            let mut file = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
            created.push(path);
            writeln!(file, "{report}").map_err(|e| format!("{path}: {e}"))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for path in created {
            let _ = fs::remove_file(path);
        }
    }
    result
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [a] if a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let opts = parse(args)?;
    let cfg = &opts.settings;
    let mut audio = wav::read(Path::new(opts.input))?;
    if !(16000..=192000).contains(&audio.sr) || audio.len() == 0 {
        return Err("restore needs nonempty audio at 16000..192000 Hz".into());
    }
    if audio.ch.iter().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite audio".into());
    }
    if (opts.paths.contains_key("--out") || opts.paths.contains_key("--delta"))
        && audio.len() * audio.ch.len() * 4 + 68 > u32::MAX as usize
    {
        return Err("output exceeds the 4 GiB WAV limit".into());
    }
    let sr = audio.sr as f64;
    let input_peak = audio.peak();
    let mut delta = opts.paths.contains_key("--delta").then(|| Audio {
        sr: audio.sr,
        ch: vec![vec![0.; audio.len()]; audio.ch.len()],
    });
    let mut events = vec![];
    let mut changed = 0;
    let mut repaired = 0;
    let mut removed_peak = 0f32;
    for (channel, x) in audio.ch.iter_mut().enumerate() {
        for event in declick::scan(x, sr, cfg) {
            let span = event.span;
            let mut row = json!({
                "channel": channel+1, "start_frame": span.start, "end_frame": span.end,
                "start_s": round_to(span.start as f64 / sr, 7),
                "duration_ms": round_to(span.len() as f64 * 1000. / sr, 5),
                "contrast_db": round_to(event.contrast_db, 2)
            });
            match event.result {
                Ok(patch) => {
                    let mut peak = 0f32;
                    for (i, v) in span.zip(patch) {
                        let difference = x[i] - v;
                        if let Some(d) = &mut delta {
                            d.ch[channel][i] = difference;
                        }
                        peak = peak.max(difference.abs());
                        changed += usize::from(x[i] != v);
                        x[i] = v;
                    }
                    removed_peak = removed_peak.max(peak);
                    repaired += 1;
                    row["status"] = json!("repaired");
                    row["delta_peak_dbfs"] = json!(round_to(lin_to_db(peak as f64), 3));
                }
                Err(reason) => {
                    row["status"] = json!("skipped");
                    row["reason"] = json!(reason);
                }
            }
            events.push(row);
        }
    }
    events.sort_by_key(|e| e["start_frame"].as_u64());
    let report = json!({
        "input":opts.input, "out":opts.paths.get("--out"), "delta":opts.paths.get("--delta"),
        "sample_rate_hz":audio.sr, "channels":audio.ch.len(), "frames":audio.len(),
        "threshold_db":cfg.threshold_db, "max_ms":cfg.max_ms, "amount_pct":cfg.amount_pct,
        "repaired":repaired, "skipped":events.len()-repaired, "changed_samples":changed,
        "changed_pct":round_to(100. * changed as f64 / (audio.len()*audio.ch.len()) as f64, 6),
        "input_peak_dbfs":round_to(lin_to_db(input_peak as f64), 3),
        "output_peak_dbfs":round_to(lin_to_db(audio.peak() as f64), 3),
        "delta_peak_dbfs":round_to(lin_to_db(removed_peak as f64), 3),
        "events":events,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    save(&opts, &audio, delta.as_ref(), &text)?;
    println!("{text}");
    Ok(())
}
