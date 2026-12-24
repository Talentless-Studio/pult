//! The constant-loudness blend: one value between two tracks that carry the same performance.
//!
//! The shape: with each track taken at its own fader and pan (`A`, `B`, loudness `La`, `Lb`) and
//! scaled to unit loudness, the blend at `x` (0..1) is `cos(x pi/2) A^ + sin(x pi/2) B^`, then the
//! whole sum is brought to the loudness `La + x (Lb - La)`: flat when the two ends are equally loud,
//! a straight line in dB between them when they are not (their faders set the ends).
//! An equal-power law alone holds two uncorrelated takes (+-0 dB) but adds up to 3 dB at the middle
//! for a correlated pair (dry against processed); a linear law holds the correlated pair and drops
//! 3 dB for the uncorrelated one. So the level of the sum is MEASURED: on the tracks' own audio,
//! the integrated loudness (BS.1770, the meter `pult measure` uses) of the shaped sum at a grid of
//! points (every 10 %, plus every value the session uses) gives the correction in dB at each point;
//! between points it is interpolated linearly in dB. Loudness gating is scale invariant, so at a
//! measured point the sum lands on its target to the meter's 0.1 LU histogram bins.
use super::db_gain;
use pult_dsp::lufs;
use std::f64::consts::FRAC_PI_2;

/// Correction limits (dB): an anti-phase pair can cancel at the middle; more than this is refused
/// as a boost and noted.
pub(super) const MAX_BOOST_DB: f64 = 12.0;
const MAX_CUT_DB: f64 = -24.0;
/// The ends are measured only when both tracks are louder than this (LUFS).
const SILENT_LUFS: f64 = -70.0;

#[derive(Clone, Debug)]
pub(super) struct Law {
    /// loudness of each track alone at its fader and pan (LUFS); None: not measured
    pub la: Option<f64>,
    pub lb: Option<f64>,
    /// Lb - La (dB): the line the sum follows from x = 0 to 1
    pub ends_db: f64,
    /// (x 0..1, correction dB), sorted by x, 0 and 1 included
    pub nodes: Vec<(f64, f64)>,
    /// measured correlation of the two (from the middle point): 1 = identical, 0 = independent
    pub rho: Option<f64>,
    /// why the measured law is not used (equal power instead)
    pub fallback: Option<String>,
    pub clamped: bool,
}

impl Law {
    /// Equal power, unmeasured: when one of the two is muted or silent.
    pub fn fallback(why: String) -> Law {
        Law { la: None, lb: None, ends_db: 0.0, nodes: vec![(0.0, 0.0), (1.0, 0.0)], rho: None, fallback: Some(why), clamped: false }
    }

    fn correction_db(&self, x: f64) -> f64 {
        let i = self.nodes.partition_point(|&(p, _)| p <= x);
        if i == 0 {
            return self.nodes[0].1;
        }
        let (x0, c0) = self.nodes[i - 1];
        match self.nodes.get(i) {
            None => c0,
            Some(&(x1, c1)) => c0 + (c1 - c0) * (x - x0) / (x1 - x0),
        }
    }

    /// The shape alone (no correction): gains of a and b at `x` 0..1.
    fn shape(&self, x: f64) -> (f64, f64) {
        let x = x.clamp(0.0, 1.0);
        let (c, s) = if x <= 0.0 {
            (1.0, 0.0)
        } else if x >= 1.0 {
            (0.0, 1.0)
        } else {
            ((x * FRAC_PI_2).cos(), (x * FRAC_PI_2).sin())
        };
        (c * 10f64.powf(x * self.ends_db / 20.0), s * 10f64.powf(-(1.0 - x) * self.ends_db / 20.0))
    }

    /// Gains (linear) of track a and track b at `value` 0..100.
    pub fn gains(&self, value: f64) -> (f64, f64) {
        let x = (value / 100.0).clamp(0.0, 1.0);
        let (a, b) = self.shape(x);
        let k = db_gain(self.correction_db(x));
        (a * k, b * k)
    }
}

fn shaped_sum(law: &Law, x: f64, a: &[Vec<f32>], b: &[Vec<f32>], out: &mut [Vec<f32>]) {
    let (ga, gb) = law.shape(x);
    for c in 0..out.len() {
        for ((o, &u), &v) in out[c].iter_mut().zip(&a[c]).zip(&b[c]) {
            *o = (u as f64 * ga + v as f64 * gb) as f32;
        }
    }
}

/// Measure the law on the two tracks' audio (two channels each, equal lengths, each at its own
/// fixed fader and pan). `points`: values 0..100 the session uses (static value, automation
/// points): measured exactly, on top of the 10 % grid.
pub(super) fn measure(sr: f64, a: &[Vec<f32>], b: &[Vec<f32>], points: &[f64]) -> Law {
    let la = lufs::integrated(a, sr);
    let lb = lufs::integrated(b, sr);
    for (name, l) in [("the first", la), ("the second", lb)] {
        if l <= SILENT_LUFS {
            let mut law = Law::fallback(format!("{name} track is silent (below {SILENT_LUFS} LUFS at its fader): equal power, not measured"));
            (law.la, law.lb) = (Some(la), Some(lb));
            return law;
        }
    }
    let mut xs: Vec<f64> = (0..=10).map(|k| k as f64 / 10.0).collect();
    xs.extend(points.iter().map(|v| (v / 100.0).clamp(0.0, 1.0)));
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|p, q| (*p - *q).abs() < 1e-9);
    // at most 40 measured points: past that the grid's interpolation is as good
    if xs.len() > 40 {
        xs = (0..=20).map(|k| k as f64 / 20.0).collect();
    }
    let mut law = Law { la: Some(la), lb: Some(lb), ends_db: lb - la, nodes: Vec::with_capacity(xs.len()), rho: None, fallback: None, clamped: false };
    let mut sum: Vec<Vec<f32>> = vec![vec![0.0; a[0].len()]; a.len()];
    for &x in &xs {
        if x <= 0.0 || x >= 1.0 {
            law.nodes.push((x, 0.0));
            continue;
        }
        shaped_sum(&law, x, a, b, &mut sum);
        let measured = lufs::integrated(&sum, sr);
        let target = la + x * (lb - la);
        let mut c = target - measured;
        if !(MAX_CUT_DB..=MAX_BOOST_DB).contains(&c) {
            c = c.clamp(MAX_CUT_DB, MAX_BOOST_DB);
            law.clamped = true;
        }
        if (x - 0.5).abs() < 1e-9 {
            // at the middle the unit-loudness halves add to 1 + rho (in power)
            law.rho = Some(10f64.powf(-c / 10.0) - 1.0);
        }
        law.nodes.push((x, c));
    }
    law
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f64 / (1u64 << 31) as f64 - 1.0) as f32 * 0.2
            })
            .collect()
    }

    fn at(law: &Law, v: f64, a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
        let (ga, gb) = law.gains(v);
        let sum: Vec<Vec<f32>> = (0..2).map(|c| a[c].iter().zip(&b[c]).map(|(&u, &w)| (u as f64 * ga + w as f64 * gb) as f32).collect()).collect();
        lufs::integrated(&sum, 48000.0)
    }

    /// Correlated (the same noise, one copy 2 dB louder), uncorrelated and half correlated pairs:
    /// the sum stays on the line between the ends at every point, measured or interpolated.
    #[test]
    fn the_sum_follows_the_line_between_the_ends() {
        let n = 48000 * 4;
        let x = noise(1, n);
        let y = noise(2, n);
        let cases: [(&str, Vec<f32>, f64); 3] = [
            ("correlated", x.iter().map(|v| v * 1.26).collect(), 1.0),
            ("uncorrelated", y.clone(), 0.0),
            ("half", x.iter().zip(&y).map(|(u, w)| (u + w) * 0.7071).collect(), 0.7071),
        ];
        for (name, other, rho) in cases {
            let a = vec![x.clone(), x.clone()];
            let b = vec![other.clone(), other.clone()];
            let law = measure(48000.0, &a, &b, &[37.0]);
            let (la, lb) = (law.la.unwrap(), law.lb.unwrap());
            assert!(law.fallback.is_none() && !law.clamped, "{name}");
            assert!((law.rho.unwrap() - rho).abs() < 0.03, "{name}: rho {:?}", law.rho);
            for v in [0.0, 5.0, 25.0, 37.0, 50.0, 63.0, 90.0, 100.0] {
                let want = la + v / 100.0 * (lb - la);
                let got = at(&law, v, &a, &b);
                assert!((got - want).abs() < 0.06, "{name} at {v}: {got:.3} want {want:.3}");
            }
            // the ends are the tracks alone
            assert_eq!(law.gains(0.0), (1.0, 0.0));
            assert_eq!(law.gains(100.0), (0.0, 1.0));
        }
    }

    #[test]
    fn a_silent_track_falls_back_to_equal_power() {
        let a = vec![noise(3, 48000); 2];
        let b = vec![vec![0.0f32; 48000]; 2];
        let law = measure(48000.0, &a, &b, &[]);
        assert!(law.fallback.as_deref().unwrap().contains("second"));
        let (ga, gb) = law.gains(50.0);
        assert!((ga - 0.5f64.sqrt()).abs() < 1e-12 && (gb - 0.5f64.sqrt()).abs() < 1e-12);
    }
}
