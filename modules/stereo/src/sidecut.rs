//! The side low cut. Two forms, every slope of both running while the cut is on so that a switch
//! is a crossfade, never a filter starting cold:
//! - minimum: Butterworth high-pass of order 2 / 4 / 8 on the side (-3 dB at the frequency); the
//!   mid is not touched;
//! - matched: Linkwitz-Riley high-pass of order 2 / 4 / 8 on the side (-6 dB at the frequency)
//!   and its all-pass twin on the mid (LR low + high = that all-pass), so above the cut mid and
//!   side turn alike and the image stays where it was.
//!
//! LR2 = Butterworth 1 squared needs the high band inverted (LP1^2 - HP1^2 = the first-order
//! all-pass); LR4 = BW2^2 and LR8 = BW4^2 sum in phase (B(s) B(-s) = 1 + s^2n for even n).
//! All sections are TPT (zero-delay feedback, Simper's state-variable form), stable while the
//! frequency glides.
use pult_dsp::biquad::butterworth_qs;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

pub const SLOPES: [&str; 3] = ["12", "24", "48"];
pub const PHASES: [&str; 2] = ["minimum", "matched"];

/// TPT one-pole; `g` = G / (1 + G), G = tan(pi f / sr). Returns the low-pass.
#[derive(Clone, Copy, Default)]
struct OnePole {
    s: f64,
}

impl OnePole {
    #[inline]
    fn lp(&mut self, x: f64, g: f64) -> f64 {
        let v = (x - self.s) * g;
        let lp = v + self.s;
        self.s = lp + v;
        lp
    }
}

#[derive(Clone, Copy)]
struct Coefs {
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
}

impl Coefs {
    const NONE: Coefs = Coefs { a1: 1.0, a2: 0.0, a3: 0.0, k: 2.0 };

    fn new(g: f64, q: f64) -> Coefs {
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        Coefs { a1, a2, a3: g * a2, k }
    }
}

/// TPT state-variable section.
#[derive(Clone, Copy, Default)]
struct Section {
    ic1: f64,
    ic2: f64,
}

impl Section {
    /// (band, low)
    #[inline]
    fn run(&mut self, c: &Coefs, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v1, v2)
    }

    #[inline]
    fn hp(&mut self, c: &Coefs, x: f64) -> f64 {
        let (b, l) = self.run(c, x);
        x - c.k * b - l
    }

    #[inline]
    fn ap(&mut self, c: &Coefs, x: f64) -> f64 {
        let (b, _) = self.run(c, x);
        x - 2.0 * c.k * b
    }
}

fn chain_hp(states: &mut [Section], coefs: &[Coefs], x: f64) -> f64 {
    states.iter_mut().zip(coefs).fold(x, |y, (s, c)| s.hp(c, y))
}

pub struct SideCut {
    /// section Qs of Butterworth 4 and 8 (computed once: `set_freq` runs on the audio thread)
    q4: [f64; 2],
    q8: [f64; 4],
    g1: f64,
    /// Butterworth 2 (one section), 4 (two), 8 (four)
    bw2: [Coefs; 1],
    bw4: [Coefs; 2],
    bw8: [Coefs; 4],
    // minimum phase, on the side
    min12: [Section; 1],
    min24: [Section; 2],
    min48: [Section; 4],
    // matched: Linkwitz-Riley on the side, its all-pass on the mid
    lr12: [OnePole; 2],
    lr24: [Section; 2],
    lr48: [Section; 4],
    ap12: OnePole,
    ap24: [Section; 1],
    ap48: [Section; 2],
}

impl SideCut {
    pub fn new() -> Self {
        let (q4, q8) = (butterworth_qs(4), butterworth_qs(8));
        SideCut {
            q4: [q4[0], q4[1]],
            q8: [q8[0], q8[1], q8[2], q8[3]],
            g1: 0.0,
            bw2: [Coefs::NONE; 1],
            bw4: [Coefs::NONE; 2],
            bw8: [Coefs::NONE; 4],
            min12: Default::default(),
            min24: Default::default(),
            min48: Default::default(),
            lr12: Default::default(),
            lr24: Default::default(),
            lr48: Default::default(),
            ap12: OnePole::default(),
            ap24: Default::default(),
            ap48: Default::default(),
        }
    }

    pub fn set_freq(&mut self, hz: f64, sr: f64) {
        let g = (PI * hz.clamp(1.0, sr * 0.49) / sr).tan();
        self.g1 = g / (1.0 + g);
        self.bw2 = [Coefs::new(g, FRAC_1_SQRT_2)];
        for (c, q) in self.bw4.iter_mut().zip(&self.q4) {
            *c = Coefs::new(g, *q);
        }
        for (c, q) in self.bw8.iter_mut().zip(&self.q8) {
            *c = Coefs::new(g, *q);
        }
    }

    /// Clear the filter states (the coefficients stay).
    pub fn reset(&mut self) {
        let sections = self.min12.iter_mut().chain(&mut self.min24).chain(&mut self.min48).chain(&mut self.lr24).chain(&mut self.lr48).chain(&mut self.ap24).chain(&mut self.ap48);
        for s in sections {
            *s = Section::default();
        }
        for o in self.lr12.iter_mut().chain(std::iter::once(&mut self.ap12)) {
            *o = OnePole::default();
        }
    }

    /// One sample: side `s`, mid `m`; `slope` = weights of 12 / 24 / 48, `matched` = weight of
    /// the matched form (0 = minimum). Returns (what to take out of the side, what to add to the
    /// mid). Every filter runs whatever the weights, so a crossfade finds it warm.
    #[inline]
    pub fn process(&mut self, s: f64, m: f64, slope: [f64; 3], matched: f64) -> (f64, f64) {
        // minimum phase: Butterworth on the side
        let min = [chain_hp(&mut self.min12, &self.bw2, s), chain_hp(&mut self.min24, &self.bw4, s), chain_hp(&mut self.min48, &self.bw8, s)];
        // matched: LR2 = -(HP1 HP1), LR4 = BW2 BW2, LR8 = BW4 BW4 on the side ...
        let h1 = s - self.lr12[0].lp(s, self.g1);
        let lr12 = -(h1 - self.lr12[1].lp(h1, self.g1));
        let h2 = self.lr24[0].hp(&self.bw2[0], s);
        let lr24 = self.lr24[1].hp(&self.bw2[0], h2);
        let h4 = chain_hp(&mut self.lr48[..2], &self.bw4, s);
        let lr48 = chain_hp(&mut self.lr48[2..], &self.bw4, h4);
        // ... and the all-pass they sum to on the mid
        let ap12 = 2.0 * self.ap12.lp(m, self.g1) - m;
        let ap24 = self.ap24[0].ap(&self.bw2[0], m);
        let a4 = self.ap48[0].ap(&self.bw4[0], m);
        let ap48 = self.ap48[1].ap(&self.bw4[1], a4);
        let lr = [lr12, lr24, lr48];
        let ap = [ap12, ap24, ap48];
        let (mut removed, mut mid) = (0.0, 0.0);
        for k in 0..3 {
            if slope[k] != 0.0 {
                removed += slope[k] * ((1.0 - matched) * (s - min[k]) + matched * (s - lr[k]));
                mid += slope[k] * matched * (ap[k] - m);
            }
        }
        (removed, mid)
    }
}

impl Default for SideCut {
    fn default() -> Self {
        Self::new()
    }
}
