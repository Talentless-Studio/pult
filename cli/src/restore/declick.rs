//! Isolated sub-millisecond impulses on a single dry vocal channel.
//! Analyse the original throughout. Never train on a previous repair.
use pult_dsp::util::{db_to_lin, lin_to_db, ms_to_samples};
use std::ops::Range;

pub const MIN_THRESHOLD_DB: f64 = 14.;

pub struct Settings {
    pub threshold_db: f64,
    pub max_ms: f64,
    pub amount_pct: f64,
}

pub struct Event {
    pub span: Range<usize>,
    pub contrast_db: f64,
    pub result: Result<Vec<f32>, &'static str>,
}

fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

fn curvature(x: &[f32]) -> impl Iterator<Item = f64> + '_ {
    x.windows(3)
        .map(|w| f64::from(w[0]) - 2. * f64::from(w[1]) + f64::from(w[2]))
}

fn hf_energy(x: &[f32]) -> f64 {
    curvature(x).map(|v| v * v).sum()
}

// Burg linear prediction. Fit on one side of the gap, ordered towards it.
// The reflection coefficient bound keeps the predictor stable on pure tones.
fn predict(context: impl Iterator<Item = f32>, order: usize, count: usize) -> Vec<f64> {
    let mut x: Vec<f64> = context.map(f64::from).collect();
    let mut forward = x.clone();
    let mut backward = x.clone();
    let mut a = vec![1.0];
    for k in 1..=order {
        let mut cross = 0.;
        let mut power = 0.;
        for i in k..x.len() {
            let (f, b) = (forward[i], backward[i - 1]);
            cross += f * b;
            power += f * f + b * b;
        }
        if power <= 1e-20 {
            break;
        }
        let r = (-2. * cross / power).clamp(-0.99999, 0.99999);
        for i in (k..x.len()).rev() {
            let (f, b) = (forward[i], backward[i - 1]);
            forward[i] = f + r * b;
            backward[i] = b + r * f;
        }
        let old = a.clone();
        a.push(r);
        for i in 1..k {
            a[i] += r * old[k - i];
        }
    }
    let offset = x.len();
    for _ in 0..count {
        let v = a[1..].iter().zip(x.iter().rev()).map(|(w, v)| -w * v).sum();
        x.push(v);
    }
    x.split_off(offset)
}

fn protect(l: &[f32], r: &[f32], scale: f64) -> Result<(), &'static str> {
    // A new note, stop release or breath often has a very strong leading
    // edge. Require similar levels before and after, even on a clean onset.
    let (a, b) = (energy(l), energy(r));
    let floor = l.len() as f64 * db_to_lin(-65.).powi(2);
    if a.max(b) > 10. * a.min(b).max(floor) {
        return Err("attack_or_release");
    }

    // Do not cut into noisy consonants. Curvature response to a given
    // frequency falls roughly as 1/sr^2. Ignore very quiet room noise.
    for (side, power) in [(l, a), (r, b)] {
        if power > floor * 10. && hf_energy(side) > power * (0.20 * scale).powi(2) {
            return Err("bright_context");
        }
    }

    Ok(())
}

fn repair(
    x: &[f32],
    span: Range<usize>,
    sr: f64,
    settings: &Settings,
) -> Result<Vec<f32>, &'static str> {
    let n = span.len();
    if n as f64 > sr * settings.max_ms / 1000. {
        return Err("duration");
    }
    let context = ms_to_samples(3.5, sr);
    let l = &x[span.start - context..span.start];
    let r = &x[span.end..span.end + context];

    let scale = (48000. / sr).powi(2).min(4.);
    protect(l, r, scale)?;
    // A stop burst can precede the sustained vowel or hiss by a few ms.
    let outer = ms_to_samples(10., sr)
        .min(span.start)
        .min(x.len() - span.end);
    protect(
        &x[span.start - outer..span.start],
        &x[span.end..span.end + outer],
        scale,
    )?;

    let order = ms_to_samples(0.33, sr).min(32);
    let fwd = predict(l.iter().copied(), order, n);
    let rev = predict(r.iter().rev().copied(), order, n);
    let original = &x[span.clone()];
    let mut patch = Vec::with_capacity(n);
    let cap = x[span.start - context..span.end + context]
        .iter()
        .map(|v| v.abs())
        .fold(0., f32::max);
    for i in 0..n {
        let t = (i + 1) as f64 / (n + 1) as f64;
        let blend = t * t * (3. - 2. * t);
        let v = ((1. - blend) * fwd[i] + blend * rev[n - 1 - i]) as f32;
        if !v.is_finite() || v.abs() > cap {
            return Err("prediction_peak");
        }
        patch.push(v);
    }

    // Include both joins. A successful prediction must reduce the impulse
    // without removing a large, smoothly varying part of the voice.
    let before = &x[span.start - 2..span.end + 2];
    let mut after = before.to_vec();
    after[2..2 + n].copy_from_slice(&patch);
    let removed: Vec<f32> = before.iter().zip(&after).map(|(a, b)| a - b).collect();
    let area: f64 = removed.iter().copied().map(f64::from).sum();
    let power = energy(&removed);
    if hf_energy(&after) > 0.25 * hf_energy(before)
        || hf_energy(&removed) < (0.12 * scale).powi(2) * power
        // A long, mostly one-sided delta suggests drift in the prediction.
        || (n > ms_to_samples(0.4, sr) && area * area > 0.25 * n as f64 * power)
        || removed.iter().any(|v| !v.is_finite())
    {
        return Err("uncertain_prediction");
    }
    if settings.amount_pct == 0. {
        return Err("bypass");
    }
    let mix = settings.amount_pct / 100.;
    for (y, &v) in patch.iter_mut().zip(original) {
        *y = ((1. - mix) * f64::from(v) + mix * f64::from(*y)) as f32;
    }
    Ok(patch)
}

struct Peak {
    center: usize,
    core: f64,
    background: f64,
}

// Follow the ring until the curvature falls back to the local floor.
// A quiet gap separates the click from unrelated vocal peaks.
fn locate(window: &[f32], start: usize, sr: f64, p: &Peak) -> Range<usize> {
    let h: Vec<f64> = curvature(window).map(f64::abs).collect();
    let max = h.iter().copied().fold(0., f64::max);

    // A one- or two-sample digital impulse has three or four dominant
    // second differences. The outside two belong to intact samples.
    let cutoff = (3.5 * p.background.sqrt()).max(0.02 * p.core.sqrt());
    let strong = |v: &f64| *v > (0.12 * max).max(cutoff);
    let a = h.iter().position(strong).unwrap();
    let b = h.iter().rposition(strong).unwrap();
    if (2..=3).contains(&(b - a)) {
        return start + a + 1..start + b;
    }

    let gap = ms_to_samples(0.15, sr);
    let pad = ms_to_samples(0.04, sr);
    let mut left = a;
    for i in (0..a).rev() {
        if left - i > gap {
            break;
        }
        if h[i] > cutoff {
            left = i;
        }
    }
    let mut right = b;
    for (i, &value) in h.iter().enumerate().skip(b + 1) {
        if i - right > gap {
            break;
        }
        if value > cutoff {
            right = i;
        }
    }
    start + left.saturating_sub(pad)..start + (right + 1 + pad).min(h.len())
}

pub fn scan(x: &[f32], sr: f64, settings: &Settings) -> Vec<Event> {
    // Each bin accumulates squared second differences, centred one sample
    // after the start of the first triple. Two bins straddle each test point.
    let hop = ms_to_samples(0.125, sr);
    let guard = ms_to_samples(0.75, sr).div_ceil(hop);
    let flank = ms_to_samples(4., sr).div_ceil(hop);
    let edge = guard + flank;
    let bins: Vec<f64> = (0..x.len().saturating_sub(2) / hop)
        .map(|i| hf_energy(&x[i * hop..(i + 1) * hop + 2]))
        .collect();
    // Find and group peaks at a fixed floor. Raising the user threshold
    // must never turn a protected cluster into a new isolated repair.
    let min_contrast = db_to_lin(MIN_THRESHOLD_DB).powi(2);
    let limit = db_to_lin(settings.threshold_db).powi(2);
    let floor = db_to_lin(-62.).powi(2);
    let mut peaks: Vec<Peak> = Vec::new();
    for i in edge..bins.len().saturating_sub(edge) {
        let core = (bins[i - 1] + bins[i]) / (2 * hop) as f64;
        if core < floor {
            continue;
        }
        let left = bins[i - edge..i - guard].iter().sum::<f64>();
        let right = bins[i + guard..i + edge].iter().sum::<f64>();
        let background = left.max(right) / (flank * hop) as f64;
        if core < background * min_contrast {
            continue;
        }
        let peak = Peak {
            center: 1 + i * hop,
            core,
            background,
        };
        // Keep one maximum per overlapping search region.
        if let Some(last) = peaks.last_mut() {
            if peak.center - last.center < 2 * guard * hop {
                if peak.core > last.core {
                    *last = peak;
                }
                continue;
            }
        }
        peaks.push(peak);
    }

    // Similar peaks just beyond the flanks can be periodic vocal
    // excitation. Keep the whole group intact, including the first pulse.
    let nearby = ms_to_samples(12., sr);
    peaks
        .iter()
        .enumerate()
        .filter(|(_, p)| p.core >= p.background * limit)
        .map(|(i, p)| {
            let radius = guard * hop;
            let region = p.center - radius..p.center + radius;
            let window = &x[region.start - 1..region.end + 1];
            let span = locate(window, region.start, sr, p);
            let repeated = (i > 0 && p.center - peaks[i - 1].center < nearby)
                || peaks
                    .get(i + 1)
                    .is_some_and(|next| next.center - p.center < nearby);
            let result = if repeated {
                Err("cluster")
            } else if span.start == region.start
                || span.end == region.end
                || p.core * ((2 * hop) as f64) < 0.45 * hf_energy(window)
            {
                Err("spread")
            } else {
                repair(x, span.clone(), sr, settings)
            };
            Event {
                span,
                contrast_db: lin_to_db((p.core / p.background.max(1e-20)).sqrt()),
                result,
            }
        })
        .collect()
}
