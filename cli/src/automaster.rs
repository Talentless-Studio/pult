//! Conservative, measured mastering of a finished mix.
use crate::{
    check::true_peak,
    wav::{self, Audio},
    Session, FACTORY,
};
use pult_dsp::lufs::{loudness_range, LufsMeter};
use serde_json::{json, Value};
use std::path::Path;

pub const HELP: &str = r#"pult automaster mix.wav [--lufs -14] [--tp -1] [--gentle] [--out new.wav]

Preview by default. Render the full mono/stereo mix in memory, compensate latency
and measure again. JSON on stdout includes the replayable chain, before/after,
limiter statistics and every trial. --out creates a new float WAV only on success.
--lufs sets integrated loudness (-36 to -5 LUFS, tolerance 0.2 LU).
--tp is a hard measured ceiling (-12 to 0 dBTP). Stereo stays linked.
Allow up to 4 dB peak reduction, 1 dB average and 1.5 LU range loss.
--gentle lowers these to 1.5 dB, 0.3 dB and 0.5 LU. Short clips may lack LRA.
On refusal try a lower loudness target. See docs/automaster.md."#;

struct Goal {
    lufs: f64,
    tp: f64,
    gentle: bool,
}
struct Levels {
    lufs: f64,
    tp: f64,
    range: Option<f64>,
}
impl Levels {
    fn measure(a: &Audio) -> Result<Self, String> {
        let (lufs, short) = LufsMeter::timeline(&a.ch, a.sr as f64);
        if !lufs.is_finite() || lufs < -70. {
            return Err("no gated loudness: silent, too quiet or too short".into());
        }
        Ok(Self {
            lufs,
            tp: true_peak(a),
            range: loudness_range(&short),
        })
    }
    fn json(&self) -> Value {
        json!({"integrated_lufs":self.lufs,"true_peak_dbtp":self.tp,"lra_lu":self.range,"peak_to_loudness_db":self.tp-self.lufs})
    }
}

fn render(src: &Audio, gain: f64, ceiling: f64) -> Result<(Audio, Value), String> {
    let chain =
        format!("limiter gain={gain:.2} ceiling={ceiling:.2} lookahead=1.5 release=60 slow=500");
    let mut s = Session::from_chain_text(FACTORY, &chain)?;
    s.prepare(src.sr as f64, src.ch.len());
    let pad = s.latency();
    let mut a = Audio {
        sr: src.sr,
        ch: src.ch.clone(),
    };
    for c in &mut a.ch {
        c.resize(src.len() + pad, 0.);
    }
    for start in (0..a.len()).step_by(8192) {
        let end = (start + 8192).min(a.len());
        let mut blocks: Vec<_> = a.ch.iter_mut().map(|c| &mut c[start..end]).collect();
        s.process(&mut blocks);
    }
    for c in &mut a.ch {
        c.drain(..pad);
    }
    let r = s.report();
    if let Some(problem) = r["problem"].as_str() {
        return Err(problem.into());
    }
    Ok((
        a,
        json!({"chain":s.chain_text(),"latency_samples":pad,"limiter":r["slots"][0]["did"]}),
    ))
}

fn master(src: &Audio, g: Goal) -> Result<(Value, Option<Audio>), String> {
    if !(32000..=192000).contains(&src.sr)
        || src.seconds() < 0.4
        || src.ch.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("expected finite audio at 32–192 kHz, at least 400 ms".into());
    }
    let before = Levels::measure(src)?;
    let (peak, mean, range) = if g.gentle {
        (1.5, 0.3, 0.5)
    } else {
        (4., 1., 1.5)
    };
    let mut gain = g.lufs - before.lufs;
    // Round down to the limiter's parameter grid and reserve interpolation margin.
    let mut ceiling = (g.tp * 100.).floor() / 100. - 0.02;
    let mut report = json!({
        "before": before.json(),
        "goal": {"lufs": g.lufs, "max_dbtp": g.tp, "tolerance_lu": 0.2, "gentle": g.gentle},
        "limits": {"max_reduction_db": peak, "mean_reduction_db": mean, "max_lra_loss_lu": range},
        "gain_estimate_db": gain,
        "predicted_unlimited_dbtp": before.tp + gain,
        "trials": [],
        "status": "refused"
    });
    let mut reason = "did not converge within five passes".to_string();
    for _ in 0..5 {
        if !(-30.0..=36.0).contains(&gain) {
            reason = format!("required gain {gain:.2} dB outside limiter range -30..36 dB");
            break;
        }
        let (a, mut trial) = render(src, gain, ceiling)?;
        let after = Levels::measure(&a)?;
        let error = g.lufs - after.lufs;
        let loss = before.range.zip(after.range).map(|(x, y)| x - y);
        let gr = &trial["limiter"]["gain_reduction"];
        let max = gr["max_db"].as_f64().ok_or("missing peak reduction")?;
        let avg = gr["mean_db"].as_f64().ok_or("missing mean reduction")?;
        trial["after"] = after.json();
        trial["lra_loss_lu"] = json!(loss);
        trial["remaining_lu"] = json!(error);
        report["trials"].as_array_mut().unwrap().push(trial);
        report["after"] = after.json();
        if max > peak
            || avg > mean
            || loss.is_some_and(|v| v > range)
            || (before.range.is_some() && after.range.is_none())
        {
            let lost = loss.map_or("unknown".into(), |x| format!("{x:.2}"));
            reason = format!(
                "dynamics limit exceeded: peak {max:.2}/{peak} dB, mean {avg:.3}/{mean} dB, LRA loss {lost}/{range} LU; lower --lufs"
            );
            break;
        }
        if after.tp > g.tp {
            ceiling -= (after.tp - g.tp) + 0.02;
            reason = format!("measured {:.3} dBTP above ceiling {} dBTP", after.tp, g.tp);
            continue;
        }
        if error.abs() <= 0.2 {
            report["status"] = json!("accepted");
            report["chain"] = report["trials"].as_array().unwrap().last().unwrap()["chain"].clone();
            return Ok((report, Some(a)));
        }
        reason = format!(
            "remaining loudness error {error:+.2} LU after bounded search; try lower --lufs"
        );
        gain += error;
    }
    report["reason"] = json!(reason);
    Ok((report, None))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut it = args.iter().map(String::as_str);
    let input = it.next().ok_or(HELP)?;
    let mut goal = Goal {
        lufs: -14.,
        tp: -1.,
        gentle: false,
    };
    let mut out = None;
    let mut seen = std::collections::HashSet::new();
    while let Some(key) = it.next() {
        if !seen.insert(key) {
            return Err(format!("duplicate {key}"));
        }
        match key {
            "--gentle" => goal.gentle = true,
            "--out" => out = Some(it.next().filter(|p| !p.starts_with("--")).ok_or(HELP)?),
            "--lufs" | "--tp" => {
                let v = it.next().ok_or(HELP)?.parse::<f64>().map_err(|_| HELP)?;
                match key {
                    "--lufs" if (-36.0..=-5.0).contains(&v) => goal.lufs = v,
                    "--tp" if (-12.0..=0.0).contains(&v) => goal.tp = v,
                    _ => return Err(HELP.into()),
                }
            }
            _ => return Err(HELP.into()),
        }
    }
    let (mut report, audio) = master(&wav::read(Path::new(input))?, goal)?;
    if let (Some(path), Some(a)) = (out, &audio) {
        wav::write_new_float(Path::new(path), a)?;
        report["output"] = json!(path);
    }
    println!("{report}");
    if audio.is_none() {
        return Err(report["reason"].as_str().unwrap().into());
    }
    Ok(())
}
