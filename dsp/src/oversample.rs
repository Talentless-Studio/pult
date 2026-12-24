//! Oversampling by 2, 4 or 8 with linear-phase half-band FIR stages.
//!
//! `Oversampler::process(x, f)` runs `f` on every oversampled sample and returns one sample at the
//! base rate. The round trip (up, `f` = identity, down) is a pure delay of `latency()` whole base
//! samples: stages above the first get a small extra delay so their round trip is whole too.
use crate::delay::Delay;
use crate::fir;

/// One 2x stage: a half-band kernel of 4k+3 taps. Only the odd-offset taps and the centre are
/// non-zero, so each direction costs 2k+2 multiplies per base sample.
#[derive(Clone, Debug)]
struct Stage {
    /// h[2i], i = 0..=2k+1: the non-zero taps apart from the centre (which is 0.5)
    taps: Vec<f64>,
    k: usize,
    up_hist: Vec<f64>,
    up_pos: usize,
    down_even: Vec<f64>,
    down_odd: Vec<f64>,
    down_pos: usize,
    /// makes the stage's round trip a whole number of base samples (stages 2 and 3)
    pad: Delay<f64>,
}

impl Stage {
    fn new(k: usize, atten_db: f64, pad: usize) -> Stage {
        let n = 4 * k + 3;
        let h = fir::lowpass(n, 0.25, atten_db);
        let taps: Vec<f64> = (0..=2 * k + 1).map(|i| h[2 * i]).collect();
        // a windowed half-band has an exact 0.5 centre only up to the normalisation: rescale the
        // odd-offset taps so the two polyphase branches have the same DC gain (0.5 each)
        let s: f64 = taps.iter().sum();
        let taps: Vec<f64> = taps.iter().map(|t| t * 0.5 / s).collect();
        let len = taps.len();
        Stage { taps, k, up_hist: vec![0.0; len], up_pos: 0, down_even: vec![0.0; len], down_odd: vec![0.0; len], down_pos: 0, pad: Delay::new(pad) }
    }

    /// One input sample to two output samples (time order).
    #[inline]
    fn up(&mut self, x: f64) -> (f64, f64) {
        let len = self.up_hist.len();
        self.up_hist[self.up_pos] = x;
        // y[2n] = 2 * sum h[2i] x[n-i];  y[2n+1] = x[n-k]
        let mut acc = 0.0;
        let mut idx = self.up_pos;
        for &t in &self.taps {
            acc += t * self.up_hist[idx];
            idx = if idx == 0 { len - 1 } else { idx - 1 };
        }
        let centre = self.up_hist[(self.up_pos + len - self.k) % len];
        self.up_pos = (self.up_pos + 1) % len;
        (2.0 * acc, centre)
    }

    /// Two input samples (time order) to one output sample.
    #[inline]
    fn down(&mut self, a: f64, b: f64) -> f64 {
        let len = self.down_even.len();
        self.down_even[self.down_pos] = a;
        self.down_odd[self.down_pos] = b;
        // y[n] = 0.5 * v_odd[n-k-1] + sum h[2i] v_even[n-i]
        let mut acc = 0.0;
        let mut idx = self.down_pos;
        for &t in &self.taps {
            acc += t * self.down_even[idx];
            idx = if idx == 0 { len - 1 } else { idx - 1 };
        }
        acc += 0.5 * self.down_odd[(self.down_pos + len - self.k - 1) % len];
        self.down_pos = (self.down_pos + 1) % len;
        acc
    }

    fn reset(&mut self) {
        self.up_hist.fill(0.0);
        self.down_even.fill(0.0);
        self.down_odd.fill(0.0);
        self.up_pos = 0;
        self.down_pos = 0;
        self.pad.reset();
    }
}

#[derive(Clone, Debug)]
pub struct Oversampler {
    stages: Vec<Stage>,
    latency: usize,
}

impl Oversampler {
    /// `factor`: 1 (no oversampling, zero latency), 2, 4 or 8. The first stage keeps the audio band
    /// flat to 0.45 of the base rate with ~100 dB of image rejection; later stages are short.
    pub fn new(factor: usize) -> Oversampler {
        assert!(matches!(factor, 1 | 2 | 4 | 8), "oversampling factor must be 1, 2, 4 or 8");
        let n_stages = factor.trailing_zeros() as usize;
        let mut stages = Vec::new();
        let mut latency_num = 0usize; // in units of 1/2^s base samples, accumulated as base samples below
        let mut latency = 0usize;
        for s in 0..n_stages {
            let (k, atten) = match s {
                0 => (23, 100.0), // 95 taps
                1 => (5, 100.0),  // 23 taps: transition band is wide at 2x
                _ => (3, 100.0),  // 15 taps
            };
            let rate = 1usize << s; // this stage's input rate relative to base
            let trip = 2 * k + 1;
            let pad = (rate - trip % rate) % rate;
            latency += (trip + pad) / rate;
            latency_num += (trip + pad) % rate;
            stages.push(Stage::new(k, atten, pad));
        }
        debug_assert_eq!(latency_num, 0);
        Oversampler { stages, latency }
    }

    pub fn factor(&self) -> usize {
        1 << self.stages.len()
    }

    /// Round-trip delay in base-rate samples.
    pub fn latency(&self) -> usize {
        self.latency
    }

    /// Run `f` at the oversampled rate around one base-rate sample.
    #[inline]
    pub fn process(&mut self, x: f64, f: &mut impl FnMut(f64) -> f64) -> f64 {
        Self::run(&mut self.stages, x, f)
    }

    fn run(stages: &mut [Stage], x: f64, f: &mut impl FnMut(f64) -> f64) -> f64 {
        let Some((stage, rest)) = stages.split_first_mut() else {
            return f(x);
        };
        let (a, b) = stage.up(x);
        let a = Self::run(rest, a, f);
        let b = Self::run(rest, b, f);
        let y = stage.down(a, b);
        stage.pad.process(y)
    }

    pub fn reset(&mut self) {
        self.stages.iter_mut().for_each(Stage::reset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn round_trip_is_a_pure_delay() {
        for factor in [1usize, 2, 4, 8] {
            let mut os = Oversampler::new(factor);
            let lat = os.latency();
            let sr = 48000.0;
            let x: Vec<f64> = (0..4800).map(|i| 0.5 * (2.0 * PI * 1000.0 * i as f64 / sr).sin() + 0.3 * (2.0 * PI * 15000.0 * i as f64 / sr).sin()).collect();
            let y: Vec<f64> = x.iter().map(|&v| os.process(v, &mut |s| s)).collect();
            let mut err = 0.0f64;
            for i in (lat + 400)..x.len() {
                err = err.max((y[i] - x[i - lat]).abs());
            }
            assert!(err < 2e-4, "factor {factor}: latency {lat}, error {err}");
        }
    }

    #[test]
    fn harmonics_above_nyquist_do_not_alias() {
        // x^7 of a 5 kHz sine has harmonics at 15, 25 and 35 kHz and nothing above (a hard clip
        // would alias at the oversampled rate itself, which no filter can undo)
        let sr = 48000.0;
        let mut os = Oversampler::new(8);
        let n = 1 << 14;
        let y: Vec<f64> = (0..n + 2000).map(|i| os.process((2.0 * PI * 5000.0 * i as f64 / sr).sin(), &mut |s: f64| s.powi(7))).collect();
        let y = &y[2000..];
        let probe = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &v) in y.iter().enumerate() {
                let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
                let (s, c) = (2.0 * PI * f * i as f64 / sr).sin_cos();
                re += v * w * c;
                im += v * w * s;
            }
            20.0 * ((re * re + im * im).sqrt() / (n as f64 / 4.0)).log10()
        };
        assert!(probe(15000.0) > -30.0, "3rd harmonic is kept: {}", probe(15000.0));
        // the 7th harmonic (35 kHz) would fold to 13 kHz. (The 5th, 25 kHz, sits in the half-band
        // transition and folds to 23 kHz only partly attenuated: above the audio band.)
        assert!(probe(13000.0) < -90.0, "alias of the 7th harmonic: {}", probe(13000.0));
    }
}
