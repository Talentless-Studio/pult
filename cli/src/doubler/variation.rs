//! Move whole pieces between quiet dips, then vary the read speed slightly.
//! Timing splices and pitch drift use independent random streams.
use super::Options;
use crate::wav::Audio;
use pult_dsp::util::round_to;
use serde_json::{json, Value};
use std::f64::consts::PI;

// SplitMix64, also defined for seed zero.
struct Random(u64);
impl Random {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn smooth(t: f64) -> f64 {
    t * t * (3. - 2. * t)
}

// A change from lag A to B is centered at cut + (A+B)/2. Both reads must
// stay in the dip for all 8 ms of the fade, even at the largest lag step.
fn cuts(x: &[f32], rate: f64, max_lag: f64) -> Vec<usize> {
    if max_lag == 0. {
        return vec![];
    }
    let step = (rate * 0.005).round() as usize;
    let power: Vec<f64> = x
        .chunks_exact(step)
        .map(|frame| frame.iter().map(|&v| (v as f64).powi(2)).sum())
        .collect();
    let radius = ((max_lag / 3. + rate * 0.004) / step as f64).ceil() as usize;
    let mut points = Vec::new();
    for i in radius..power.len().saturating_sub(radius) {
        let center = i * step + step / 2;
        if center < points.last().copied().unwrap_or(0) + 28 * step {
            continue;
        }
        let around = &power[i.saturating_sub(24)..power.len().min(i + 25)];
        let peak = around.iter().copied().fold(0., f64::max);
        let dip = &power[i - radius..=i + radius];
        // Require at least 12 dB of clearance, including the fade shoulders.
        if peak > 0. && dip.iter().all(|p| p * 16. <= peak && *p >= power[i]) {
            points.push(center);
        }
    }
    points
}

fn delayed(x: &[f32], cuts: &[usize], lags: &[usize], rate: f64) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    let half = (0.004 * rate).round() as usize;
    let mut lag = lags[0];
    let sample = |i: usize, lag: usize| if i >= lag { x[i - lag] } else { 0. };
    for (&cut, &next) in cuts.iter().zip(&lags[1..]) {
        let start = cut + (lag + next) / 2 - half;
        y.extend((y.len()..start.min(x.len())).map(|i| sample(i, lag)));
        for i in start..(start + 2 * half).min(x.len()) {
            let w = smooth((i - start) as f64 / (2 * half) as f64);
            y.push(((1. - w) * sample(i, lag) as f64 + w * sample(i, next) as f64) as f32);
        }
        lag = next;
    }
    y.extend((y.len()..x.len()).map(|i| sample(i, lag)));
    y
}

// Windowed sinc, interpolated between phases. Linear audio interpolation
// would darken the copies as the fractional delay moves through half a sample.
const TAPS: usize = 24;
const PHASES: usize = 256;
fn kernel() -> Vec<[f64; TAPS]> {
    let sinc = |x: f64| {
        if x == 0. {
            1.
        } else {
            (PI * x).sin() / (PI * x)
        }
    };
    (0..=PHASES)
        .map(|p| {
            let a = std::array::from_fn(|j| {
                let t = j as f64 - (TAPS / 2 - 1) as f64 - p as f64 / PHASES as f64;
                sinc(t) * sinc(t / (TAPS / 2) as f64)
            });
            let sum = a.iter().sum::<f64>();
            a.map(|v| v / sum)
        })
        .collect()
}

fn sample(x: &[f32], pos: f64, table: &[[f64; TAPS]]) -> f32 {
    let phase = (pos - pos.floor()) * PHASES as f64;
    let p = (phase as usize).min(PHASES - 1);
    let (a, b) = (&table[p], &table[p + 1]);
    let start = pos.floor() as isize - (TAPS / 2 - 1) as isize;
    let mut sum = 0.;
    for j in 0..TAPS {
        let v = x.get((start + j as isize) as usize).copied().unwrap_or(0.);
        sum += v as f64 * (a[j] + (phase - p as f64) * (b[j] - a[j]));
    }
    sum as f32
}

// A late copy may end in the middle of a cycle. An advancing read head
// may meet the zero pad before the file ends. Fade at the earlier edge.
fn tail(remaining: f64, rate: f64) -> f64 {
    smooth((remaining / (0.002 * rate)).clamp(0., 1.))
}

fn drift(
    x: &[f32],
    rate: f64,
    cents: f64,
    mut rng: Random,
    table: &[[f64; TAPS]],
) -> (Vec<f32>, [f64; 2]) {
    // smooth'(t) <= 1.5. Limiting speed by the smaller (downward) ratio
    // bounds both directions in cents. Reflect before accumulated sync error
    // exceeds 0.5 s * speed. No periodic oscillator or pitch-reset splice.
    let speed = 1. - 2f64.powf(-cents / 1200.);
    let limit = 0.5 * rate * speed;
    let mut offset: f64 = 0.;
    let mut range = [0_f64; 2];
    let mut y = Vec::with_capacity(x.len());
    while y.len() < x.len() {
        let start = y.len();
        let span = (rate * (0.18 + 0.54 * rng.draw())).round() as usize;
        let mut delta = speed * span as f64 * (0.5 + 0.5 * rng.draw()) / 1.5;
        if rng.draw() < 0.5 {
            delta = -delta;
        }
        if (offset + delta).abs() > limit {
            delta = -delta;
        }
        // Report the extrema of the speed curve over the rendered span,
        // which may stop short of the halfway point of the last excursion.
        let t = ((x.len() - 1 - start) as f64 / span as f64).min(0.5);
        let peak = 1200. * (1. + delta * 6. * t * (1. - t) / span as f64).log2();
        range = [range[0].min(peak), range[1].max(peak)];
        for i in start..(start + span).min(x.len()) {
            let t = (i - start) as f64 / span as f64;
            let pos = i as f64 + offset + delta * smooth(t);
            let remaining = (x.len() - 1) as f64 - pos.max(i as f64);
            let gain = tail(remaining, rate);
            y.push((sample(x, pos, table) as f64 * gain) as f32);
        }
        offset += delta;
    }
    (y, range.map(|n| round_to(n, 3)))
}

pub(super) fn pair(x: &[f32], sr: u32, opts: &Options) -> (Audio, Value) {
    let rate = sr as f64;
    let max_lag = rate * opts.timing_ms / 1000.;
    let cuts = cuts(x, rate, max_lag);
    let mut rng = Random(opts.seed);
    let mut lags = [Vec::new(), Vec::new()];
    for _ in 0..=cuts.len() {
        // Trade the earlier side to avoid always pulling the image one way.
        let early = usize::from(rng.draw() < 0.5);
        lags[early].push((max_lag * (1. + rng.draw()) / 3.).round() as usize);
        lags[1 - early].push((max_lag * (2. + rng.draw()) / 3.).round() as usize);
    }
    let table = (opts.detune_cents > 0.).then(kernel);
    let mut ch = Vec::new();
    let mut shifts = Vec::new();
    for (lags, salt) in lags.iter().zip([0xa796e51910138ec5, 0x39e1dba315bed759]) {
        let mut timed = delayed(x, &cuts, lags, rate);
        let (audio, range) = match &table {
            Some(t) => drift(&timed, rate, opts.detune_cents, Random(opts.seed ^ salt), t),
            None => {
                if max_lag > 0. {
                    for (i, v) in timed
                        .iter_mut()
                        .rev()
                        .take((0.002 * rate).ceil() as usize)
                        .enumerate()
                    {
                        *v *= tail(i as f64, rate) as f32;
                    }
                }
                (timed, [0.; 2])
            }
        };
        ch.push(audio);
        shifts.push(range);
    }
    let range = |v: &[usize]| {
        let ms = |n: usize| round_to(1000. * n as f64 / rate, 3);
        [ms(*v.iter().min().unwrap()), ms(*v.iter().max().unwrap())]
    };
    let report = json!({"pieces": cuts.len()+1, "left_lag_ms": range(&lags[0]),
        "right_lag_ms": range(&lags[1]), "left_cents": shifts[0], "right_cents": shifts[1]});
    (Audio { sr, ch }, report)
}
