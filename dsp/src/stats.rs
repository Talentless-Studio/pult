//! Statistics a module keeps about what it did, for its report.
use crate::util::round_to;

/// Histogram of a non-negative dB quantity sampled once per audio sample: gain reduction, boost,
/// suppression depth. Fixed bins, no allocation after construction.
#[derive(Clone, Debug)]
pub struct DbHistogram {
    bins: Vec<u64>,
    step: f64,
    total: u64,
    max: f64,
    sum: f64,
}

impl DbHistogram {
    /// Bins of `step` dB from 0 to `max_db`; larger values land in the last bin.
    pub fn new(step: f64, max_db: f64) -> Self {
        DbHistogram { bins: vec![0; (max_db / step).ceil() as usize + 1], step, total: 0, max: 0.0, sum: 0.0 }
    }

    /// 0.05 dB bins up to 60 dB: fits any gain-reduction meter.
    pub fn gain_reduction() -> Self {
        Self::new(0.05, 60.0)
    }

    #[inline]
    pub fn push(&mut self, db: f64) {
        let db = if db > 0.0 { db } else { 0.0 };
        let bin = ((db / self.step) as usize).min(self.bins.len() - 1);
        self.bins[bin] += 1;
        self.total += 1;
        self.sum += db;
        if db > self.max {
            self.max = db;
        }
    }

    pub fn reset(&mut self) {
        self.bins.fill(0);
        self.total = 0;
        self.max = 0.0;
        self.sum = 0.0;
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn max(&self) -> f64 {
        self.max
    }

    /// Share (0..1) of samples at or above `db`.
    pub fn share_above(&self, db: f64) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let first = ((db / self.step).round() as usize).min(self.bins.len());
        self.bins[first..].iter().sum::<u64>() as f64 / self.total as f64
    }

    /// `p`-th percentile (0..100) of the samples at or above `floor_db`; 0 when there are none.
    pub fn percentile_above(&self, p: f64, floor_db: f64) -> f64 {
        let first = ((floor_db / self.step).round() as usize).min(self.bins.len());
        let n: u64 = self.bins[first..].iter().sum();
        if n == 0 {
            return 0.0;
        }
        let want = (p / 100.0 * n as f64).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, &c) in self.bins[first..].iter().enumerate() {
            seen += c;
            if seen >= want {
                return ((first + i) as f64 + 0.5) * self.step;
            }
        }
        self.max
    }

    /// The standard block for a report: how often the module was working and how hard.
    /// "active" = at or above `active_db` (0.1 dB is a good threshold for gain reduction).
    pub fn report(&self, active_db: f64) -> serde_like::Stats {
        serde_like::Stats {
            active_pct: round_to(100.0 * self.share_above(active_db), 2),
            median_db: round_to(self.percentile_above(50.0, active_db), 2),
            p95_db: round_to(self.percentile_above(95.0, active_db), 2),
            max_db: round_to(self.max, 2),
            mean_db: round_to(if self.total > 0 { self.sum / self.total as f64 } else { 0.0 }, 3),
        }
    }
}

pub mod serde_like {
    /// Plain numbers; the core crate turns them into JSON.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Stats {
        /// % of the time the quantity was at or above the "active" threshold
        pub active_pct: f64,
        /// median while active (dB)
        pub median_db: f64,
        /// 95th percentile while active (dB)
        pub p95_db: f64,
        pub max_db: f64,
        /// mean over all samples, active or not (dB): the average level change
        pub mean_db: f64,
    }
}

/// Histogram of a signed dB quantity (a detector level against the threshold): fixed bins over
/// [lo, hi], values outside land in the end bins; the true maximum is kept.
#[derive(Clone, Debug)]
pub struct SignedDbHistogram {
    bins: Vec<u64>,
    lo: f64,
    step: f64,
    total: u64,
    max: f64,
}

impl SignedDbHistogram {
    pub fn new(lo: f64, hi: f64, step: f64) -> Self {
        SignedDbHistogram { bins: vec![0; ((hi - lo) / step).ceil() as usize + 1], lo, step, total: 0, max: f64::MIN }
    }

    #[inline]
    pub fn push(&mut self, v: f64) {
        let i = (((v - self.lo) / self.step).max(0.0) as usize).min(self.bins.len() - 1);
        self.bins[i] += 1;
        self.total += 1;
        if v > self.max {
            self.max = v;
        }
    }

    pub fn reset(&mut self) {
        self.bins.fill(0);
        self.total = 0;
        self.max = f64::MIN;
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    /// the largest value pushed (f64::MIN when empty)
    pub fn max(&self) -> f64 {
        self.max
    }

    /// p-th percentile (0..100), the middle of its bin; 0 when empty
    pub fn percentile(&self, p: f64) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let want = (p / 100.0 * self.total as f64).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, &c) in self.bins.iter().enumerate() {
            seen += c;
            if seen >= want {
                return self.lo + (i as f64 + 0.5) * self.step;
            }
        }
        self.max
    }

    /// share (0..1) of the values above `v`
    pub fn share_above(&self, v: f64) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let first = (((v - self.lo) / self.step).max(0.0).round() as usize).min(self.bins.len());
        self.bins[first..].iter().sum::<u64>() as f64 / self.total as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_share() {
        let mut h = DbHistogram::gain_reduction();
        for _ in 0..900 {
            h.push(0.0);
        }
        for i in 0..100 {
            h.push(1.0 + i as f64 * 0.02); // 1.00 .. 2.98
        }
        let r = h.report(0.1);
        assert_eq!(r.active_pct, 10.0);
        assert!((r.median_db - 2.0).abs() < 0.06, "{}", r.median_db);
        assert!((r.p95_db - 2.9).abs() < 0.06, "{}", r.p95_db);
        assert!((r.max_db - 2.98).abs() < 1e-9);
    }

    #[test]
    fn signed_histogram() {
        let mut h = SignedDbHistogram::new(-100.0, 60.0, 0.1);
        assert_eq!((h.total(), h.percentile(50.0), h.share_above(0.0)), (0, 0.0, 0.0));
        for i in 0..1000 {
            h.push(-30.0 + i as f64 * 0.04); // -30 .. +9.96
        }
        assert!((h.percentile(50.0) + 10.0).abs() < 0.11, "{}", h.percentile(50.0));
        assert!((h.share_above(0.0) - 0.25).abs() < 0.005, "{}", h.share_above(0.0));
        assert!((h.max() - 9.96).abs() < 1e-9);
        h.push(500.0); // outside the range: counted in the last bin, the true maximum kept
        assert_eq!(h.max(), 500.0);
        h.reset();
        assert_eq!(h.total(), 0);
    }
}
