//! Offline artificial double tracking. No live state or DAW round trip.
mod mono;
mod variation;

use crate::{check::true_peak, wav};
use pult_dsp::util::{db_to_lin, round_to};
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

pub const HELP: &str = r#"pult doubler part.wav [--out new.wav] [--wet-only]
             [--timing-ms 28] [--detune-cents 9] [--width 100]
             [--level-db -12] [--seed 1]

Make two variations of one part. No --out previews the same render in memory.
--out exclusively creates a stereo float WAV at the input rate and length.
Leave silence at the ends for late attacks and pitch drift (80 ms is enough).
Mono input feeds both sides. Stereo input supplies its mid for the doubles.
The original stays at unity with its stereo image intact unless --wet-only.

--timing-ms     max base lag (0..50 ms). Varies from 1/3 to full lag across
                quiet gaps. Sustained passages hold their current lag.
--detune-cents  peak drift (0..25 cents), independent per side. Small smooth
                changes in playback speed also move timing by a few ms.
--width         side gain of doubles only (0..100 percent). 0 centers both,
                100 gives one double per channel. Their mono sum stays fixed.
--level-db      gain of the doubles (-60..6 dB, default -12, or 0 wet-only).
--wet-only      omit the original, e.g. to send a pair to a separate bus.
--seed          unsigned 64-bit integer for repeatable timing and pitch.
Set both timing and detune to zero for exact copies at unity in wet-only mode.

JSON reports the actual output. mono.fold_change_db compares (L+R)/2 power
to mean channel power. Check flagged 100 ms windows and the true peak before
mixing. A quiet or narrow-band cancellation can escape a broadband check.

  pult doubler lead.wav --timing-ms 18 --detune-cents 6 --width 70 --out stack.wav
  pult doubler guitar.wav --seed 23 --wet-only --out pair.wav"#;

struct Options<'a> {
    input: &'a str,
    out: Option<&'a str>,
    timing_ms: f64,
    detune_cents: f64,
    width: f64,
    level_db: f64,
    seed: u64,
    wet_only: bool,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut args = args.iter().map(String::as_str);
        let input = args
            .next()
            .filter(|s| !s.is_empty() && !s.starts_with('-'))
            .ok_or("usage: pult doubler <part.wav> [options] (see pult help doubler)")?;
        let mut values = BTreeMap::new();
        let mut wet_only = false;
        while let Some(key) = args.next() {
            match key {
                "--wet-only" if !wet_only => {
                    wet_only = true;
                    continue;
                }
                "--out" | "--timing-ms" | "--detune-cents" | "--width" | "--level-db"
                | "--seed" => {}
                _ => return Err(format!("unknown or repeated doubler option {key}")),
            }
            let value = args
                .next()
                .filter(|v| !v.is_empty() && !v.starts_with("--"))
                .ok_or_else(|| format!("{key} needs a value"))?;
            if values.insert(key, value).is_some() {
                return Err(format!("duplicate {key}"));
            }
        }
        let number = |k: &str, lo: f64, hi: f64, default: f64| -> Result<f64, String> {
            let Some(v) = values.get(k) else {
                return Ok(default);
            };
            v.parse::<f64>()
                .ok()
                .filter(|n| (lo..=hi).contains(n))
                .ok_or_else(|| format!("{k} must be in {lo}..{hi}"))
        };
        Ok(Self {
            input,
            out: values.get("--out").copied(),
            timing_ms: number("--timing-ms", 0., 50., 28.)?,
            detune_cents: number("--detune-cents", 0., 25., 9.)?,
            width: number("--width", 0., 100., 100.)?,
            level_db: number("--level-db", -60., 6., if wet_only { 0. } else { -12. })?,
            seed: values
                .get("--seed")
                .unwrap_or(&"1")
                .parse()
                .map_err(|_| "--seed takes an unsigned 64-bit integer")?,
            wet_only,
        })
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [v] if v == "--help" || v == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let opts = Options::parse(args)?;
    let src = wav::read(Path::new(opts.input))?;
    if !(8000..=384000).contains(&src.sr) || src.len() == 0 {
        return Err("doubler needs nonempty audio at 8000..384000 Hz".into());
    }
    if src.ch.iter().flatten().any(|x| !x.is_finite()) {
        return Err("non-finite input sample".into());
    }
    let mid = src.mono();
    if mid.iter().any(|v| !v.is_finite()) {
        return Err("source mid overflow, lower the source level".into());
    }
    let (mut output, variations) = variation::pair(&mid, src.sr, &opts);
    let gain = db_to_lin(opts.level_db);
    let width = opts.width / 100.;
    let [left, right] = &mut output.ch[..] else {
        unreachable!()
    };
    for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
        let m = (*l as f64 + *r as f64) * 0.5;
        let s = (*l as f64 - *r as f64) * 0.5 * width;
        let dry = |ch: usize| {
            if opts.wet_only {
                0.
            } else {
                src.ch[ch % src.ch.len()][i] as f64
            }
        };
        *l = (dry(0) + gain * (m + s)) as f32;
        *r = (dry(1) + gain * (m - s)) as f32;
        if !l.is_finite() || !r.is_finite() {
            return Err("non-finite doubler output, lower the source level".into());
        }
    }
    let peak = true_peak(&output);
    let (mono, lufs, risk) = mono::check(&output, (!opts.wet_only).then_some(&mid));
    let mut warnings = Vec::new();
    if risk {
        warnings.push("Check the mono fold at the reported worst windows");
    }
    if mid.iter().all(|&v| v == 0.) {
        warnings.push("Silent source mid, no doubles");
    }
    if peak > 0. {
        warnings.push("Output exceeds 0 dBTP, lower gain before playback or integer export");
    }
    let report = json!({
        "ok": true, "sr": src.sr, "frames": src.len(), "source_channels": src.ch.len(),
        "settings": {"timing_ms": opts.timing_ms, "detune_cents": opts.detune_cents,
            "width_percent": opts.width, "level_db": opts.level_db,
            "seed": opts.seed, "wet_only": opts.wet_only},
        "variations": variations,
        "lufs": round_to(lufs, 3), "true_peak_db": round_to(peak, 3), "mono": mono, "warnings": warnings,
    });
    if let Some(path) = opts.out {
        wav::write_new_float(Path::new(path), &output)?;
    }
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

/// The default wet-only stereo pair before any mixer gain or balance.
pub(crate) fn stack_pair(src: &wav::Audio) -> Result<wav::Audio, String> {
    let args = ["lead".into(), "--wet-only".into()];
    let opts = Options::parse(&args)?;
    Ok(variation::pair(&src.mono(), src.sr, &opts).0)
}
