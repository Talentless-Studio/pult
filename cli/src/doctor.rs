//! Read-only diagnostics. All power measurements use the mean channel energy.
use crate::wav::{self, Audio};
use realfft::RealFftPlanner;
use serde_json::{json, Value};
use std::path::Path;

pub const HELP: &str = r#"pult doctor <mix.wav>
Read a mono or stereo WAV (16–192 kHz). Print JSON to stdout. No file writes.
Times in seconds from frame zero, end exclusive. Inspect the flagged intervals
by ear. Confidence describes evidence for the pattern, not artistic intent.
Distortion, sustained notes, wide effects and soft attacks may be deliberate.
Mono loss compares (L+R)/2 with stereo RMS. Sample overs indicate risk on
integer export. Flat tops suggest clipping. No true peak test (see pult measure).
Resonance, compression and attack flags are hypotheses from one mix.
See cli/DOCTOR.md for thresholds and blind spots."#;

pub fn run(args: &[String]) -> Result<(), String> {
    let [path] = args else {
        return Err(HELP.into());
    };
    let a = wav::read(Path::new(path))?;
    if !(16000..=192000).contains(&a.sr)
        || a.len() == 0
        || a.ch.iter().flatten().any(|x| !x.is_finite())
    {
        return Err("doctor needs nonempty finite audio at 16–192 kHz".into());
    }
    println!("{}", serde_json::to_string_pretty(&diagnose(&a)).unwrap());
    Ok(())
}

fn db(power: f64) -> f64 {
    10. * power.max(1e-16).log10()
}

fn diagnose(a: &Audio) -> Value {
    let sr = a.sr as usize;
    let mut findings = vec![];
    // 50 ms Hann frames give 20 Hz bins. Reuse the plan across channels.
    let n = sr / 20;
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n);
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let hann: Vec<_> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos())
        .collect();
    let mut active = 0;
    for start in (0..a.len()).step_by(sr) {
        let end = (start + sr).min(a.len());
        let len = end - start;
        let mut flag = |kind: &str, confidence: &str, metrics: Value| {
            findings.push(json!({"kind":kind,"confidence":confidence,"start_s":start as f64/sr as f64,"end_s":end as f64/sr as f64,"metrics":metrics}));
        };
        let mut peak = 0.0_f64;
        let mut energy = vec![0.; len];
        for (c, ch) in a.ch.iter().enumerate() {
            let mut overs = 0;
            let mut flats = 0;
            let mut first = None;
            let mut channel_peak = 0.0_f64;
            for (i, &v) in ch[start..end].iter().enumerate() {
                let x = v as f64;
                energy[i] += x * x / a.ch.len() as f64;
                channel_peak = channel_peak.max(x.abs());
                let k = start + i;
                if x.abs() > 1. {
                    overs += 1;
                    first.get_or_insert(k);
                }
                // Count a run once, including runs across analysis boundaries.
                if x.abs() >= 0.5
                    && k >= 2
                    && ch[k - 2] == v
                    && ch[k - 1] == v
                    && (k == 2 || ch[k - 3] != v)
                {
                    flats += 1;
                    first.get_or_insert(k - 2);
                }
            }
            peak = peak.max(channel_peak);
            if overs > 0 || flats > 0 {
                flag(
                    "clipping_risk",
                    if overs > 0 || flats >= 3 {
                        "high"
                    } else {
                        "medium"
                    },
                    json!({"channel":c+1,"sample_peak_dbfs":db(channel_peak.powi(2)),"over_samples":overs,"flat_runs":flats,"first_frame":first}),
                );
            }
        }
        let power = energy.iter().sum::<f64>() / len as f64;
        if power < 1e-6 {
            continue;
        }
        active += 1;
        if a.ch.len() == 2 && len >= sr / 20 {
            let (mut l, mut r, mut cross, mut mid) = (0., 0., 0., 0.);
            for i in start..end {
                let x = a.ch[0][i] as f64;
                let y = a.ch[1][i] as f64;
                l += x * x;
                r += y * y;
                cross += x * y;
                mid += (x + y).powi(2) / 4.;
            }
            let loss = -db(mid / (power * len as f64));
            if loss >= 6. {
                flag(
                    "mono_cancellation",
                    if loss >= 10. { "high" } else { "medium" },
                    json!({"loss_db":loss,"correlation":cross/(l*r).sqrt()}),
                );
            }
        }
        if len < sr / 2 {
            continue;
        }
        let mut broadband_frames = 0;
        let mut votes = vec![0usize; spectrum.len()];
        let mut contrast = vec![0.; spectrum.len()];
        for offset in (start..=end - n).step_by(n) {
            let mut bins = vec![0.; spectrum.len()];
            for ch in &a.ch {
                for ((v, w), x) in input.iter_mut().zip(&hann).zip(&ch[offset..offset + n]) {
                    *v = w * (*x as f64);
                }
                fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                    .unwrap();
                for (b, x) in bins.iter_mut().zip(&spectrum) {
                    *b += x.norm_sqr();
                }
            }
            let total = bins.iter().sum::<f64>();
            if total < 1e-6 * (n * n) as f64 / 8. {
                continue;
            }
            // A lone sustained sine also has tiny crest and RMS spread.
            if bins
                .windows(5)
                .any(|w| w.iter().sum::<f64>() > total * 0.96)
            {
                continue;
            }
            broadband_frames += 1;
            for k in 10..bins.len() - 9 {
                let p = bins[k];
                if p < total * 0.05 || p > total * 0.65 || p <= bins[k - 1] || p < bins[k + 1] {
                    continue;
                }
                let shoulders = (3..=9).map(|j| bins[k - j] + bins[k + j]).sum::<f64>() / 14.;
                let prominence = db(p / shoulders.max(1e-20));
                if prominence >= 18. {
                    votes[k] += 1;
                    contrast[k] += prominence;
                }
            }
        }
        let frames = len / n;
        if broadband_frames * 2 >= frames {
            dynamics(&energy, sr, db(peak * peak / power), &mut flag);
        }
        for (k, &hits) in votes.iter().enumerate() {
            if hits * 4 >= frames * 3 {
                flag(
                    "possible_resonance",
                    "low",
                    json!({"hz":k as f64*sr as f64/n as f64,"mean_prominence_db":contrast[k]/hits as f64,"frames":frames,"persistent_frames":hits}),
                );
            }
        }
    }
    json!({"sample_rate_hz":sr,"channels":a.ch.len(),"duration_s":a.seconds(),"active_windows":active,"findings":findings,"interpretation":"Review by ear. Distortion and dynamics may be intentional. Confidence rates pattern evidence, not cause. No reference or true peak measurement."})
}

fn dynamics(energy: &[f64], sr: usize, crest: f64, flag: &mut impl FnMut(&str, &str, Value)) {
    let hop = sr / 100;
    let mut levels: Vec<_> = energy
        .chunks_exact(hop)
        .map(|b| db(b.iter().sum::<f64>() / hop as f64))
        .collect();
    let mut hits = 0;
    let mut soft = 0;
    let mut contrast_sum = 0.;
    let mut next = 0;
    for (i, w) in levels.windows(9).enumerate() {
        if i < next || w[1] - w[0] < 6. || w[1] < -45. {
            continue;
        }
        let front = w[1..4].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let body = w[4..].iter().sum::<f64>() / 5.;
        hits += 1;
        if (front - body).abs() < 1.5 {
            soft += 1;
            contrast_sum += front - body;
        }
        next = i + 9;
    }
    if soft >= 2 && soft * 4 >= hits * 3 {
        flag(
            "possible_attack_loss",
            "low",
            json!({"onsets":hits,"flat_onsets":soft,"mean_flat_attack_minus_body_db":contrast_sum / soft as f64}),
        );
    }
    levels.sort_by(f64::total_cmp);
    let spread = levels[levels.len() * 9 / 10] - levels[levels.len() / 10];
    if crest < 4.5 && spread < 3. {
        flag(
            "possible_overcompression",
            "low",
            json!({"crest_db":crest,"rms_p90_minus_p10_db":spread}),
        );
    }
}

#[cfg(test)]
mod tests;
