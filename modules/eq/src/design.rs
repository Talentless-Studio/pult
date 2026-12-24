//! Filter design: the static shapes of FabFilter Pro-Q 4 in its default "Zero Latency" mode, as
//! measured (NOTES.md, "Static shapes"). Every shape is a cascade of at most `MAX_SECTIONS`
//! biquads; nothing here allocates.
//!
//! - bell, shelves, notch: one biquad whose MAGNITUDE equals the analog prototype's at five
//!   frequencies (0 Hz, r1*f0, r2*f0, f0, Nyquist), phase minimum. This is Pro-Q's own design:
//!   for bells it reproduces Pro-Q's impulse responses to -83..-137 dB at 44.1/48/96 kHz.
//! - low cut: analog Butterworth-like poles mapped with z = exp(s T) ("matched z"), zeros at DC
//!   plus one slightly off DC, gain matched at Nyquist (-86..-89 dB against Pro-Q at 80 Hz).
//! - high cut: the same poles, each section's zeros chosen so its magnitude matches the analog
//!   section at 0 Hz, 1.2 f0 and Nyquist (exact to ~-60 dB up to 5 kHz; deviates above 10 kHz).
use pult_dsp::biquad::Coefs;
use std::f64::consts::{PI, SQRT_2};

pub const MAX_SECTIONS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Bell,
    LowShelf,
    HighShelf,
    LowCut,
    HighCut,
    Notch,
}

impl Shape {
    pub const NAMES: [&'static str; 6] = ["bell", "lowshelf", "highshelf", "lowcut", "highcut", "notch"];

    pub fn from_index(i: usize) -> Shape {
        match i {
            1 => Shape::LowShelf,
            2 => Shape::HighShelf,
            3 => Shape::LowCut,
            4 => Shape::HighCut,
            5 => Shape::Notch,
            _ => Shape::Bell,
        }
    }

    /// Shapes with a gain (and so with dynamics).
    pub fn has_gain(self) -> bool {
        matches!(self, Shape::Bell | Shape::LowShelf | Shape::HighShelf)
    }
}

/// Cut slopes, dB/oct, in the order of the `slope` choice.
pub const SLOPES: [usize; 6] = [6, 12, 18, 24, 36, 48];
pub const SLOPE_NAMES: [&str; 6] = ["6", "12", "18", "24", "36", "48"];

/// A designed filter: `n` sections.
#[derive(Clone, Copy, Debug)]
pub struct Cascade {
    pub n: usize,
    pub s: [Coefs; MAX_SECTIONS],
}

impl Cascade {
    pub const IDENTITY: Cascade = Cascade { n: 0, s: [Coefs::IDENTITY; MAX_SECTIONS] };

    fn one(c: Coefs) -> Cascade {
        let mut s = [Coefs::IDENTITY; MAX_SECTIONS];
        s[0] = c;
        Cascade { n: 1, s }
    }

    /// Complex response at `freq`: (magnitude, phase).
    pub fn response(&self, freq: f64, sr: f64) -> (f64, f64) {
        let (mut m, mut p) = (1.0, 0.0);
        for c in &self.s[..self.n] {
            let (cm, cp) = c.response(freq, sr);
            m *= cm;
            p += cp;
        }
        (m, p)
    }

    pub fn magnitude_db(&self, freq: f64, sr: f64) -> f64 {
        20.0 * self.response(freq, sr).0.max(1e-30).log10()
    }
}

/// Complex number, the little this file needs.
#[derive(Clone, Copy, Debug)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn scale(self, k: f64) -> C {
        C(self.0 * k, self.1 * k)
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// The analog prototypes, |H(j f/f0)|^2. `a` = 10^(gain/40), `qe` = the prototype's Q.
fn analog2(shape: Shape, x: f64, a: f64, qe: f64) -> f64 {
    let s = C(0.0, x);
    let s2 = s.mul(s);
    let one = C(1.0, 0.0);
    let (num, den) = match shape {
        Shape::Bell => (s2.add(s.scale(a / qe)).add(one), s2.add(s.scale(1.0 / (a * qe))).add(one)),
        Shape::Notch => (s2.add(one), s2.add(s.scale(1.0 / qe)).add(one)),
        Shape::LowShelf => {
            let k = a.sqrt() / qe;
            (s2.add(s.scale(k)).add(C(a, 0.0)).scale(a), s2.scale(a).add(s.scale(k)).add(one))
        }
        Shape::HighShelf => {
            let k = a.sqrt() / qe;
            (s2.scale(a).add(s.scale(k)).add(one).scale(a), s2.add(s.scale(k)).add(C(a, 0.0)))
        }
        _ => (one, one),
    };
    num.norm2() / den.norm2().max(1e-300)
}

/// sin^2(w/2) basis: |N(e^jw)|^2 = B0*phi0 + B1*phi1 + B2*phi2 for N = b0 + b1 z^-1 + b2 z^-2.
fn phi(w: f64) -> [f64; 3] {
    let p1 = (0.5 * w).sin().powi(2);
    let p0 = 1.0 - p1;
    [p0, p1, 4.0 * p0 * p1]
}

/// Minimum-phase factor of |N|^2 given by (B0, B1, B2): returns (b0, b1, b2).
fn factor(b: [f64; 3]) -> [f64; 3] {
    let (r0, r1) = (b[0].max(0.0).sqrt(), b[1].max(0.0).sqrt());
    let w = 0.5 * (r0 + r1);
    let b0 = 0.5 * (w + (w * w + b[2]).max(0.0).sqrt());
    let b1 = 0.5 * (r0 - r1);
    let b2 = if b0 > 0.0 { -b[2] / (4.0 * b0) } else { 0.0 };
    [b0, b1, b2]
}

/// Solve the n x n system `m x = r` (partial pivoting); None when it is singular.
fn solve<const N: usize>(mut m: [[f64; N]; N], mut r: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut piv = col;
        for row in col + 1..N {
            if m[row][col].abs() > m[piv][col].abs() {
                piv = row;
            }
        }
        m.swap(col, piv);
        r.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-300 {
            return None;
        }
        for row in col + 1..N {
            let k = m[row][col] / d;
            if k != 0.0 {
                for c in col..N {
                    m[row][c] -= k * m[col][c];
                }
                r[row] -= k * r[col];
            }
        }
    }
    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let mut acc = r[row];
        for c in row + 1..N {
            acc -= m[row][c] * x[c];
        }
        x[row] = acc / m[row][row];
    }
    Some(x)
}

/// Gains below this (dB) are the identity: see `single`.
pub const MIN_GAIN_DB: f64 = 1e-6;

/// One biquad whose |H|^2 equals `target[i]` at `freqs[i]` (5 points, Hz), and how far (max dB)
/// it misses them; None when the solution is not a stable filter (extreme corners: a shelf of
/// -60 dB with q 0.1 at 15 kHz). It misses when the squared spectrum dips below zero between the
/// points (the factor then clamps).
fn biquad_5(freqs: [f64; 5], target: [f64; 5], sr: f64) -> Option<(Coefs, f64)> {
    // unknowns B0 B1 B2 A1 A2 (A0 = 1):  B.phi - t (A1 phi1 + A2 phi2) = t phi0
    let mut m = [[0.0; 5]; 5];
    let mut r = [0.0; 5];
    for i in 0..5 {
        let p = phi(2.0 * PI * freqs[i] / sr);
        let t = target[i];
        m[i] = [p[0], p[1], p[2], -t * p[1], -t * p[2]];
        r[i] = t * p[0];
    }
    let x = solve(m, r)?;
    let b = factor([x[0], x[1], x[2]]);
    let a = factor([1.0, x[3], x[4]]);
    if !(a[0] > 0.0) || !b.iter().chain(a.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let c = Coefs { b0: b[0] / a[0], b1: b[1] / a[0], b2: b[2] / a[0], a1: a[1] / a[0], a2: a[2] / a[0] };
    let stable = c.a2.abs() < 1.0 - 1e-12 && c.a1.abs() < 1.0 + c.a2;
    stable.then(|| (c, miss_db(&c, &freqs, &target, sr)))
}

/// Largest miss (dB) of `c` against squared-magnitude targets (anything below -60 dB counts as
/// -60: a notch's zero).
fn miss_db(c: &Coefs, freqs: &[f64; 5], target: &[f64; 5], sr: f64) -> f64 {
    let db = |v: f64| 10.0 * v.max(1e-6).log10();
    (0..5).map(|i| (db(c.response(freqs[i].min(0.5 * sr), sr).0.powi(2)) - db(target[i])).abs()).fold(0.0, f64::max)
}

/// Q of the shelf prototype for the knob's Q (fitted on Pro-Q: 0.5 -> 0.5106, 1 -> 0.7071,
/// 2 -> 0.9793, a power law between them).
fn shelf_qe(q: f64) -> f64 {
    0.707_106_8 * q.powf(0.4697)
}

/// Bell, shelf or notch. `gain_db` 0 gives the identity (bit-exact pass-through).
pub fn single(shape: Shape, freq: f64, gain_db: f64, q: f64, sr: f64) -> Cascade {
    // the 5-point system is singular at 0 dB (any denominator fits) and ill-conditioned near it:
    // below MIN_GAIN_DB a bell / shelf is the identity (an error of at most that much)
    if shape != Shape::Notch && gain_db.abs() < MIN_GAIN_DB {
        return Cascade::one(Coefs::IDENTITY);
    }
    let ny = 0.5 * sr;
    let f0 = freq.clamp(1.0, 0.49 * sr);
    let q = q.max(1e-3);
    let a = 10f64.powf(gain_db / 40.0);
    let qe = match shape {
        Shape::LowShelf | Shape::HighShelf => shelf_qe(q),
        _ => q / SQRT_2,
    };
    let r1 = (1.0 - 1.0 / q).clamp(0.2, 0.9);
    let r2 = 1.0 - (1.0 - r1) / 20.0;
    // the Nyquist point carries the prototype's value at f* (bells / notch) or at Nyquist (shelves)
    let fstar = match shape {
        Shape::LowShelf | Shape::HighShelf => ny,
        _ => ny.min((0.9 * ny).max(1.2 * f0)),
    };
    let freqs = [0.0, r1 * f0, r2 * f0, f0, ny];
    let at = [0.0, r1 * f0, r2 * f0, f0, fstar];
    let mut t = [0.0; 5];
    for i in 0..5 {
        t[i] = analog2(shape, at[i] / f0, a, qe);
    }
    // fallback for the corners where the matched design fails: the bilinear (RBJ) form of the
    // same prototype, always stable, cramped near Nyquist
    // the bilinear (RBJ) form of the same prototype: always stable, cramped near Nyquist; used
    // where the matched design fails or misses its points by more
    let rbj = match shape {
        Shape::LowShelf => Coefs::low_shelf(f0, qe, gain_db, sr),
        Shape::HighShelf => Coefs::high_shelf(f0, qe, gain_db, sr),
        Shape::Notch => Coefs::notch(f0, qe, sr),
        _ => Coefs::peak(f0, qe, gain_db, sr),
    };
    let c = match biquad_5(freqs, t, sr) {
        Some((c, miss)) if miss < 0.01 || miss <= miss_db(&rbj, &freqs, &t, sr) => c,
        _ => rbj,
    };
    Cascade::one(c)
}

/// Second-order sections of a cut: (pole Q, extra zero `a` (in units of w0, 0 = at DC)).
/// The section that the Q knob scales is the last one.
fn cut_sections(slope: usize, q: f64) -> ([(f64, f64); 4], usize, bool) {
    let mut s = [(0.0, 0.0); 4];
    let (n, odd) = match slope {
        6 => (0, true),
        12 => {
            // measured: Q 0.5/1/2 -> pole Q 0.3557/0.7043/1.4016, zero a = 0.06258 / pole Q
            let qp = 0.69724 * q + 0.00711;
            s[0] = (qp, 0.06258 / qp);
            (1, false)
        }
        18 => {
            s[0] = (0.9970 * q, 0.07792);
            (1, true)
        }
        24 => {
            s[0] = (0.5405, 0.08489);
            s[1] = (1.3035 * q, 0.0);
            (2, false)
        }
        36 => {
            s[0] = (0.5173, 0.0);
            s[1] = (0.7062, 0.0840);
            s[2] = (1.9287 * q, 0.0);
            (3, false)
        }
        _ => {
            s[0] = (0.5098, 0.0);
            s[1] = (0.6013, 0.0);
            s[2] = (0.9000, 0.0);
            s[3] = (2.5629 * q, 0.0);
            (4, false)
        }
    };
    (s, n, odd)
}

/// Denominator 1 + a1 z^-1 + a2 z^-2 of analog poles s^2 + s/Q + 1 (units of w0) mapped by
/// z = exp(s w0 / ...), `w0` in radians per sample.
fn matched_poles(q: f64, w0: f64) -> (f64, f64) {
    if q > 0.5 {
        let re = -0.5 / q;
        let im = (1.0 - 0.25 / (q * q)).sqrt();
        let r = (re * w0).exp();
        (-2.0 * r * (im * w0).cos(), r * r)
    } else {
        let d = (0.25 / (q * q) - 1.0).sqrt();
        let (p1, p2) = (((-0.5 / q) + d) * w0, ((-0.5 / q) - d) * w0);
        (-(p1.exp() + p2.exp()), (p1 + p2).exp())
    }
}

fn den2(a1: f64, a2: f64, w: f64) -> f64 {
    // |1 + a1 e^-jw + a2 e^-2jw|^2
    let re = 1.0 + a1 * w.cos() + a2 * (2.0 * w).cos();
    let im = -(a1 * w.sin() + a2 * (2.0 * w).sin());
    re * re + im * im
}

/// Low cut (high-pass) or high cut (low-pass).
pub fn cut(high: bool, freq: f64, slope: usize, q: f64, sr: f64) -> Cascade {
    let f0 = freq.clamp(1.0, 0.49 * sr);
    let w0 = 2.0 * PI * f0 / sr;
    let q = q.max(1e-3);
    let (secs, n, odd) = cut_sections(slope, q);
    let mut out = Cascade::IDENTITY;
    let xn = 0.5 * sr / f0; // Nyquist in units of f0
    if !high {
        // zeros at DC (and one at -a w0), poles matched; gain so that |H(Nyquist)| = analog
        let mut digital_ny = 1.0;
        let mut analog_ny = 1.0;
        for &(qp, a) in &secs[..n] {
            let (a1, a2) = matched_poles(qp, w0);
            let e = (-a * w0).exp();
            let c = Coefs { b0: 1.0, b1: -(1.0 + e), b2: e, a1, a2 };
            digital_ny *= ((1.0 + (1.0 + e) + e) / (1.0 - a1 + a2)).abs();
            let s = C(0.0, xn);
            let num = s.mul(s.add(C(a, 0.0)));
            let den = s.mul(s).add(s.scale(1.0 / qp)).add(C(1.0, 0.0));
            analog_ny *= (num.norm2() / den.norm2()).sqrt();
            out.s[out.n] = c;
            out.n += 1;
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
        // the mirror image: analog sections (1 + a s) / (s^2 + s/Q + 1); poles matched, each
        // section's zeros fit to its magnitude at 0 Hz, 1.2 f0 and Nyquist
        let ny = 0.5 * sr;
        let x = (1.2 * f0).min(0.98 * ny);
        for &(qp, a) in &secs[..n] {
            let (a1, a2) = matched_poles(qp, w0);
            let mut m = [[0.0; 3]; 3];
            let mut r = [0.0; 3];
            for (i, f) in [0.0, x, ny].into_iter().enumerate() {
                let w = 2.0 * PI * f / sr;
                let s = C(0.0, f / f0);
                let num = C(1.0, 0.0).add(s.scale(a));
                let den = s.mul(s).add(s.scale(1.0 / qp)).add(C(1.0, 0.0));
                m[i] = phi(w);
                r[i] = num.norm2() / den.norm2() * den2(a1, a2, w);
            }
            // three distinct frequencies: never singular
            let b = factor(solve(m, r).unwrap_or([1.0, 0.0, 0.0]));
            out.s[out.n] = Coefs { b0: b[0], b1: b[1], b2: b[2], a1, a2 };
            out.n += 1;
        }
        if odd {
            let p = (-w0).exp();
            let sum = 1.0 - p; // |H(0)| |D(1)|
            let hn = 1.0 / (xn * xn + 1.0).sqrt();
            let diff = hn * (1.0 + p); // |H(ny)| |D(-1)|
            out.s[out.n] = Coefs { b0: 0.5 * (sum + diff), b1: 0.5 * (sum - diff), b2: 0.0, a1: -p, a2: 0.0 };
            out.n += 1;
        }
    }
    out
}

/// Any shape. `slope` is in dB/oct (cuts only).
pub fn design(shape: Shape, freq: f64, gain_db: f64, q: f64, slope: usize, sr: f64) -> Cascade {
    match shape {
        Shape::LowCut => cut(false, freq, slope, q, sr),
        Shape::HighCut => cut(true, freq, slope, q, sr),
        _ => single(shape, freq, gain_db, q, sr),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solver_and_factor() {
        let x = solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
        // (1 - 0.5 z^-1)^2: |N|^2 at DC 0.25, Nyquist 2.25
        let b = [1.0, -1.0, 0.25];
        let mut bb = [0.0; 3];
        let mut m = [[0.0; 3]; 3];
        for (i, w) in [0.0, 1.0, PI].into_iter().enumerate() {
            let re = b[0] + b[1] * w.cos() + b[2] * (2.0 * w).cos();
            let im = -(b[1] * w.sin() + b[2] * (2.0 * w).sin());
            m[i] = phi(w);
            bb[i] = re * re + im * im;
        }
        let f = factor(solve(m, bb).unwrap());
        for i in 0..3 {
            assert!((f[i] - b[i]).abs() < 1e-9, "{f:?}");
        }
    }
}
