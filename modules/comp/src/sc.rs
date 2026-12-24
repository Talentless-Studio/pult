//! The detector filter (`sc_lo` / `sc_hi`): a low cut and a high cut on what the detector hears
//! (the signal or the key), as Pro-C 2's side chain filters (Expert mode, side chain EQ low / high).
//!
//! Measured (NOTES.md, "Detector filter"): Pro-C 2's filters are Butterworth of order slope / 6
//! with matched poles (z = exp(sT)), the same construction as Pro-Q's cuts
//! (`modules/eq/src/design.rs`) but with exact Butterworth section Qs and no extra zero:
//! - low cut: zeros at DC, poles matched, gain so that |H(Nyquist)| is the analog filter's;
//! - high cut: poles matched, each section's zeros fitted to the analog magnitude at 0 Hz,
//!   min(1.2 f0, 0.98 Nyquist) and Nyquist (minimum phase);
//! - a first-order section for odd orders (6 / 18 / 30 dB/oct): pole exp(-w0); Pro-C 2's own odd
//!   high cut is a second-order thing that this does not reproduce (up to 1.2 dB off, NOTES).
//! Designed at the running rate. No allocation.
use pult_dsp::biquad::Coefs;
use std::f64::consts::PI;

/// Pro-C 2's slopes (dB/oct); the parameter's choices in this order.
pub const SLOPES: [usize; 9] = [6, 12, 18, 24, 30, 36, 48, 72, 96];
pub const SLOPE_NAMES: [&str; 9] = ["6", "12", "18", "24", "30", "36", "48", "72", "96"];
/// index of 24 dB/oct, Pro-C 2's default
pub const SLOPE_DEFAULT: usize = 3;
/// 96 dB/oct = order 16 = 8 second-order sections
pub const MAX_SECTIONS: usize = 8;
/// the ends of the ranges (Hz), which mean "off"
pub const LO_OFF: f64 = 10.0;
pub const HI_OFF: f64 = 20000.0;
/// `sc_lo` at or under this is off (half a step of the parameter over its bottom: its f32 snap lands
/// a hair above 10 Hz), `sc_hi` at or over HI_OFF - this
pub const OFF_SLACK: f64 = 0.05;

/// A cascade of second-order sections (a first-order one has b2 = a2 = 0).
#[derive(Clone, Copy, Debug)]
pub struct Cascade {
    pub s: [Coefs; MAX_SECTIONS],
    pub n: usize,
}

impl Cascade {
    pub const NONE: Cascade = Cascade { s: [Coefs::IDENTITY; MAX_SECTIONS], n: 0 };

    /// Magnitude (dB) at `freq`.
    pub fn magnitude_db(&self, freq: f64, sr: f64) -> f64 {
        self.s[..self.n].iter().map(|c| c.magnitude_db(freq, sr)).sum()
    }
}

/// One section's state (transposed direct form II, flushed: the detector runs on silence for hours).
#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    z: [[f64; 2]; MAX_SECTIONS],
}

impl State {
    #[inline]
    pub fn process(&mut self, c: &Cascade, mut x: f64) -> f64 {
        for (k, z) in c.s[..c.n].iter().zip(self.z.iter_mut()) {
            let y = k.b0 * x + z[0];
            z[0] = k.b1 * x - k.a1 * y + z[1];
            z[1] = k.b2 * x - k.a2 * y;
            // each state on its own (a cut fed DC holds non-tiny states behind a tiny output)
            if z[0].abs() < 1e-30 {
                z[0] = 0.0;
            }
            if z[1].abs() < 1e-30 {
                z[1] = 0.0;
            }
            x = y;
        }
        x
    }

    pub fn reset(&mut self) {
        *self = State::default();
    }
}

/// The detector filter: a low cut and a high cut (either may be off: n = 0).
#[derive(Clone, Copy, Debug)]
pub struct Filter {
    pub lo: Cascade,
    pub hi: Cascade,
}

/// Its state for one channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct FilterState {
    pub lo: State,
    pub hi: State,
}

impl Filter {
    pub const NONE: Filter = Filter { lo: Cascade::NONE, hi: Cascade::NONE };

    pub fn on(&self) -> bool {
        self.lo.n > 0 || self.hi.n > 0
    }

    #[inline]
    pub fn process(&self, st: &mut FilterState, mut x: f64) -> f64 {
        if self.lo.n > 0 {
            x = st.lo.process(&self.lo, x);
        }
        if self.hi.n > 0 {
            x = st.hi.process(&self.hi, x);
        }
        x
    }
}

/// Butterworth section Qs of `order` (floor(order / 2) of them, the most resonant first) into `q`;
/// returns their number.
fn butterworth(order: usize, q: &mut [f64; MAX_SECTIONS]) -> usize {
    let n = order / 2;
    for k in 0..n {
        // k-th pole pair: Q = 1 / (2 sin((2k + 1) pi / (2 order)))
        q[k] = 1.0 / (2.0 * ((2 * k + 1) as f64 * PI / (2 * order) as f64).sin());
    }
    n
}

/// Denominator (a1, a2) of the analog poles s^2 + s/Q + 1 (units of w0) mapped by z = exp(s w0).
fn matched_poles(q: f64, w0: f64) -> (f64, f64) {
    if q > 0.5 {
        let re = -0.5 / q;
        let im = (1.0 - 0.25 / (q * q)).sqrt();
        let r = (re * w0).exp();
        (-2.0 * r * (im * w0).cos(), r * r)
    } else {
        let d = (0.25 / (q * q) - 1.0).sqrt();
        let (p1, p2) = ((-0.5 / q + d) * w0, (-0.5 / q - d) * w0);
        (-(p1.exp() + p2.exp()), (p1 + p2).exp())
    }
}

/// |1 + a1 e^-jw + a2 e^-2jw|^2
fn den2(a1: f64, a2: f64, w: f64) -> f64 {
    let re = 1.0 + a1 * w.cos() + a2 * (2.0 * w).cos();
    let im = -(a1 * w.sin() + a2 * (2.0 * w).sin());
    re * re + im * im
}

/// sin^2(w/2) basis: |b0 + b1 z^-1 + b2 z^-2|^2 = B0 phi0 + B1 phi1 + B2 phi2.
fn phi(w: f64) -> [f64; 3] {
    let p1 = (0.5 * w).sin().powi(2);
    let p0 = 1.0 - p1;
    [p0, p1, 4.0 * p0 * p1]
}

/// Minimum-phase (b0, b1, b2) of |N|^2 given by (B0, B1, B2).
fn factor(b: [f64; 3]) -> [f64; 3] {
    let (r0, r1) = (b[0].max(0.0).sqrt(), b[1].max(0.0).sqrt());
    let w = 0.5 * (r0 + r1);
    let b0 = 0.5 * (w + (w * w + b[2]).max(0.0).sqrt());
    let b1 = 0.5 * (r0 - r1);
    let b2 = if b0 > 0.0 { -b[2] / (4.0 * b0) } else { 0.0 };
    [b0, b1, b2]
}

/// 3 x 3 linear system (Cramer); None when singular.
fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> Option<[f64; 3]> {
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    if d.abs() < 1e-300 {
        return None;
    }
    let mut x = [0.0; 3];
    for (j, xj) in x.iter_mut().enumerate() {
        let mut mj = m;
        for i in 0..3 {
            mj[i][j] = r[i];
        }
        *xj = det(&mj) / d;
    }
    Some(x)
}

/// (re, im) helpers for the analog magnitudes
fn norm2(re: f64, im: f64) -> f64 {
    re * re + im * im
}

/// A low cut (`high` = false) or a high cut at `freq` Hz, `slope` dB/oct (a multiple of 6, up to 96).
pub fn design(high: bool, freq: f64, slope: usize, sr: f64) -> Cascade {
    let order = (slope / 6).clamp(1, 2 * MAX_SECTIONS);
    let f0 = freq.clamp(1.0, 0.49 * sr);
    let w0 = 2.0 * PI * f0 / sr;
    let xn = 0.5 * sr / f0; // Nyquist in units of f0
    let mut qs = [0.0; MAX_SECTIONS];
    let n = butterworth(order, &mut qs);
    let odd = order % 2 == 1;
    let mut out = Cascade::NONE;
    if !high {
        // zeros at DC, poles matched; one gain so that |H(Nyquist)| = the analog filter's
        let (mut digital_ny, mut analog_ny) = (1.0, 1.0);
        for &q in &qs[..n] {
            let (a1, a2) = matched_poles(q, w0);
            out.s[out.n] = Coefs { b0: 1.0, b1: -2.0, b2: 1.0, a1, a2 };
            out.n += 1;
            digital_ny *= 4.0 / (1.0 - a1 + a2).abs();
            // |s^2 / (s^2 + s/Q + 1)| at s = j xn
            analog_ny *= xn * xn / norm2(1.0 - xn * xn, xn / q).sqrt();
        }
        if odd {
            let p = (-w0).exp();
            out.s[out.n] = Coefs { b0: 1.0, b1: -1.0, b2: 0.0, a1: -p, a2: 0.0 };
            out.n += 1;
            digital_ny *= 2.0 / (1.0 + p);
            analog_ny *= xn / (xn * xn + 1.0).sqrt();
        }
        let g = analog_ny / digital_ny;
        out.s[0].b0 *= g;
        out.s[0].b1 *= g;
        out.s[0].b2 *= g;
    } else {
        // poles matched; each section's zeros fitted to its analog magnitude at three frequencies
        let ny = 0.5 * sr;
        let x = (1.2 * f0).min(0.98 * ny);
        for &q in &qs[..n] {
            let (a1, a2) = matched_poles(q, w0);
            let mut m = [[0.0; 3]; 3];
            let mut r = [0.0; 3];
            for (i, f) in [0.0, x, ny].into_iter().enumerate() {
                let w = 2.0 * PI * f / sr;
                let u = f / f0;
                m[i] = phi(w);
                r[i] = den2(a1, a2, w) / norm2(1.0 - u * u, u / q);
            }
            let b = factor(solve3(m, r).unwrap_or([1.0, 0.0, 0.0]));
            out.s[out.n] = Coefs { b0: b[0], b1: b[1], b2: b[2], a1, a2 };
            out.n += 1;
        }
        if odd {
            let p = (-w0).exp();
            let sum = 1.0 - p; // |H(0)| |D(1)|
            let diff = (1.0 + p) / (xn * xn + 1.0).sqrt(); // |H(ny)| |D(-1)|
            out.s[out.n] = Coefs { b0: 0.5 * (sum + diff), b1: 0.5 * (sum - diff), b2: 0.0, a1: -p, a2: 0.0 };
            out.n += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_points() {
        // Pro-C 2 at 48 kHz (audition IRs): low cut 100 Hz, one octave down, per slope
        let pro_c = [(6, -6.99), (12, -12.30), (18, -18.13), (24, -24.10), (30, -30.11), (36, -36.13), (48, -48.17), (72, -72.25), (96, -96.34)];
        for (slope, want) in pro_c {
            let c = design(false, 100.0, slope, 48000.0);
            let got = c.magnitude_db(50.0, 48000.0);
            assert!((got - want).abs() < 0.02, "low cut 100 Hz {slope} dB/oct at 50 Hz: {got:.3}, Pro-C 2 {want}");
            assert!((c.magnitude_db(100.0, 48000.0) + 3.01).abs() < 0.01);
        }
    }
}
