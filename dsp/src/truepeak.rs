//! Inter-sample ("true") peak detection by polyphase interpolation, as in ITU-R BS.1770 Annex 2.
use crate::fir;

/// Default stop-band attenuation of the interpolation kernel, dB.
pub const ATTEN_DB: f64 = 90.0;

/// Streaming detector for one channel. For every input sample it returns the largest absolute
/// value of the signal over one sample period, delayed by `latency()` samples: the value returned
/// for input `n` covers the interval between input `n - latency` and `n - latency + 1`.
#[derive(Clone, Debug)]
pub struct TruePeakDetector {
    /// phases 1..P-1 of the interpolation kernel, `taps` each (phase 0 is the pure delay)
    phases: Vec<f64>,
    n_phases: usize,
    taps: usize,
    hist: Vec<f64>,
    pos: usize,
}

impl TruePeakDetector {
    /// `oversample`: 2, 4, 8 or 16 points per sample. `taps`: kernel taps per phase (even; 12 as
    /// in BS.1770, 16+ for tighter readings near Nyquist).
    pub fn new(oversample: usize, taps: usize) -> Self {
        Self::with_attenuation(oversample, taps, ATTEN_DB)
    }

    /// `atten_db`: stop-band attenuation of the interpolation kernel. Less attenuation = a
    /// narrower transition band = tones near Nyquist are read correctly with fewer taps.
    pub fn with_attenuation(oversample: usize, taps: usize, atten_db: f64) -> Self {
        assert!(oversample >= 1 && taps >= 2 && taps % 2 == 0);
        let p = oversample;
        let len = p * taps + 1;
        // cutoff at the base Nyquist: sinc with zeros on every p-th tap, so phase 0 is a delta
        let w = fir::kaiser(len, fir::kaiser_beta(atten_db));
        let c = (p * taps / 2) as f64;
        let h: Vec<f64> = (0..len).map(|m| fir::sinc((m as f64 - c) / p as f64) * w[m]).collect();
        let mut phases = Vec::with_capacity((p - 1) * taps);
        for ph in 1..p {
            // normalise each phase to unit DC gain: a constant input reads its own level
            let sum: f64 = (0..taps).map(|k| h[ph + p * k]).sum();
            for k in 0..taps {
                phases.push(h[ph + p * k] / sum);
            }
        }
        TruePeakDetector { phases, n_phases: p - 1, taps, hist: vec![0.0; taps], pos: 0 }
    }

    /// A detector matched to the sample rate: 8 points per sample up to 50 kHz, 4 up to 100 kHz,
    /// 2 above (the reading error depends on the ratio of signal frequency to the oversampled rate).
    pub fn for_rate(sr: f64, taps: usize, atten_db: f64) -> Self {
        let os = if sr < 50_000.0 {
            8
        } else if sr < 100_000.0 {
            4
        } else {
            2
        };
        Self::with_attenuation(os, taps, atten_db)
    }

    pub fn latency(&self) -> usize {
        self.taps / 2
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let n = self.taps;
        self.hist[self.pos] = x;
        // phase p at input time n: sum_k h[p + P k] x[n - k], i.e. the point (n - taps/2 + p/P)
        let mut peak = self.hist[(self.pos + n - n / 2) % n].abs();
        for ph in 0..self.n_phases {
            let taps = &self.phases[ph * n..(ph + 1) * n];
            let mut acc = 0.0;
            let mut idx = self.pos;
            for &t in taps {
                acc += t * self.hist[idx];
                idx = if idx == 0 { n - 1 } else { idx - 1 };
            }
            peak = peak.max(acc.abs());
        }
        self.pos = (self.pos + 1) % n;
        peak
    }

    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
    }
}

/// True peak of a whole buffer (linear). For tests and offline measurements.
pub fn true_peak(x: &[f32], oversample: usize, taps: usize) -> f64 {
    let mut d = TruePeakDetector::new(oversample, taps);
    let mut peak = 0.0f64;
    for &v in x {
        peak = peak.max(d.process(v as f64));
    }
    for _ in 0..taps {
        peak = peak.max(d.process(0.0));
    }
    peak
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn finds_the_peak_between_samples() {
        // fs/4 sine sampled at 45 degrees: sample peak is -3.01 dB, true peak is 0 dB
        // (faded in and out: an abrupt start is a different signal with its own overshoot)
        let fade = |i: usize| (i.min(3999 - i) as f64 / 500.0).min(1.0);
        let x: Vec<f32> = (0..4000).map(|i| (fade(i) * (2.0 * PI * 0.25 * i as f64 + PI / 4.0).sin()) as f32).collect();
        let sample_peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((20.0 * (sample_peak as f64).log10() + 3.0103).abs() < 0.01);
        for (os, tol) in [(4usize, 0.2), (8, 0.06), (16, 0.03)] {
            let tp = 20.0 * true_peak(&x, os, 16).log10();
            assert!(tp.abs() < tol, "{os}x: {tp} dB");
        }
    }

    #[test]
    fn never_reads_below_the_sample_peak() {
        let mut seed = 1u32;
        let x: Vec<f32> = (0..20000)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect();
        let sample_peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
        assert!(true_peak(&x, 4, 12) >= sample_peak);
    }
}
