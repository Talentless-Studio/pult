//! Gain smoothing for compressors, in dB: a slow stage that carries a share of the needed
//! reduction, a fast stage that carries the rest, and an optional slower parallel branch mixed
//! in. Fitted shapes of FabFilter Pro-C 2's Opto / Clean / Vocal styles (modules/comp NOTES.md):
//! the slow stage gives program dependence (the release slows after long compression), the
//! parallel branch the slow tail of an opto attack. Per-sample, deterministic, no allocation.
use crate::util::tau_coef;

/// One-pole coefficients of the three stages for the current times and rate.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoStageCoefs {
    pub fast_a: f64,
    pub fast_r: f64,
    pub slow_a: f64,
    pub slow_r: f64,
    /// attack of the parallel branch (its release is the fast release)
    pub par_a: f64,
}

impl TwoStageCoefs {
    /// Time constants in seconds (0 = instant).
    pub fn new(fast_att: f64, fast_rel: f64, slow_att: f64, slow_rel: f64, par_att: f64, sr: f64) -> Self {
        TwoStageCoefs {
            fast_a: tau_coef(fast_att, sr),
            fast_r: tau_coef(fast_rel, sr),
            slow_a: tau_coef(slow_att, sr),
            slow_r: tau_coef(slow_rel, sr),
            par_a: tau_coef(par_att, sr),
        }
    }
}

/// State of one channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoStageGain {
    slow: f64,
    fast: f64,
    par: f64,
}

impl TwoStageGain {
    /// `need`: the static curve's gain in dB (<= 0). `slow_frac` (0..1): the share the slow stage
    /// carries. `par_w` (0..1): weight of the parallel branch (0 = none, its state stays 0).
    /// Returns the gain in dB (<= 0), exactly 0 once idle: `need` is 0 and every stage is within
    /// `snap_db` of 0 (so an untouched signal passes bit-exact).
    #[inline]
    pub fn process(&mut self, need: f64, slow_frac: f64, par_w: f64, k: &TwoStageCoefs, snap_db: f64) -> f64 {
        let target = need * slow_frac;
        self.slow += (target - self.slow) * if target < self.slow { k.slow_a } else { k.slow_r };
        let rest = need - self.slow;
        self.fast += (rest - self.fast) * if rest < self.fast { k.fast_a } else { k.fast_r };
        let mut g = self.slow + self.fast;
        if par_w > 0.0 {
            self.par += (need - self.par) * if need < self.par { k.par_a } else { k.fast_r };
            g = (1.0 - par_w) * g + par_w * self.par;
        }
        if need == 0.0 && self.slow > -snap_db && self.fast > -snap_db && self.par > -snap_db {
            *self = Self::default();
            return 0.0;
        }
        g.min(0.0)
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settles_on_the_need_and_snaps_back_to_exactly_zero() {
        let sr = 48000.0;
        let k = TwoStageCoefs::new(0.005, 0.05, 0.5, 0.5, 0.05, sr);
        let mut s = TwoStageGain::default();
        let mut g = 0.0;
        for _ in 0..(10.0 * sr) as usize {
            g = s.process(-6.0, 0.4, 0.2, &k, 1e-6);
        }
        assert!((g + 6.0).abs() < 1e-6, "{g}");
        for _ in 0..(10.0 * sr) as usize {
            g = s.process(0.0, 0.4, 0.2, &k, 1e-6);
        }
        assert_eq!(g, 0.0);
    }
}
