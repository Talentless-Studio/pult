//! State variable filter (trapezoidal integration, Andrew Simper's "SvfLinearTrapOptimised2").
//! Stable under per-sample changes of frequency, Q and gain: the one to use for dynamic bands.
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
    Peak,
    Bell,
    LowShelf,
    HighShelf,
}

/// Coefficients: the integrator terms and the mix of (input, band, low).
#[derive(Clone, Copy, Debug)]
pub struct SvfCoefs {
    a1: f64,
    a2: f64,
    a3: f64,
    m0: f64,
    m1: f64,
    m2: f64,
}

impl SvfCoefs {
    pub const IDENTITY: SvfCoefs = SvfCoefs { a1: 0.0, a2: 0.0, a3: 0.0, m0: 1.0, m1: 0.0, m2: 0.0 };

    /// `gain_db` matters for Bell and the shelves only.
    pub fn new(shape: Shape, freq: f64, q: f64, gain_db: f64, sr: f64) -> SvfCoefs {
        let f = freq.clamp(1.0, sr * 0.499);
        let a = 10f64.powf(gain_db / 40.0);
        let mut g = (PI * f / sr).tan();
        let mut k = 1.0 / q.max(1e-3);
        let (m0, m1, m2);
        match shape {
            Shape::Lowpass => (m0, m1, m2) = (0.0, 0.0, 1.0),
            Shape::Highpass => (m0, m1, m2) = (1.0, -k, -1.0),
            Shape::Bandpass => (m0, m1, m2) = (0.0, k, 0.0), // 0 dB at the centre
            Shape::Notch => (m0, m1, m2) = (1.0, -k, 0.0),
            Shape::Peak => (m0, m1, m2) = (1.0, -k, -2.0),
            Shape::Bell => {
                k = 1.0 / (q.max(1e-3) * a);
                (m0, m1, m2) = (1.0, k * (a * a - 1.0), 0.0);
            }
            Shape::LowShelf => {
                g /= a.sqrt();
                (m0, m1, m2) = (1.0, k * (a - 1.0), a * a - 1.0);
            }
            Shape::HighShelf => {
                g *= a.sqrt();
                (m0, m1, m2) = (a * a, k * (1.0 - a) * a, 1.0 - a * a);
            }
        }
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        SvfCoefs { a1, a2, a3, m0, m1, m2 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Svf {
    ic1: f64,
    ic2: f64,
}

impl Svf {
    #[inline]
    pub fn process(&mut self, c: &SvfCoefs, x: f64) -> f64 {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        c.m0 * x + c.m1 * v1 + c.m2 * v2
    }

    pub fn reset(&mut self) {
        *self = Svf::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain_at(shape: Shape, f0: f64, q: f64, gain: f64, probe: f64) -> f64 {
        let sr = 48000.0;
        let c = SvfCoefs::new(shape, f0, q, gain, sr);
        let mut f = Svf::default();
        let mut peak = 0.0f64;
        for i in 0..96000 {
            let y = f.process(&c, (2.0 * PI * probe * i as f64 / sr).sin());
            if i > 48000 {
                peak = peak.max(y.abs());
            }
        }
        20.0 * peak.log10()
    }

    #[test]
    fn shapes_have_the_expected_gains() {
        assert!((gain_at(Shape::Bell, 1000.0, 1.0, -6.0, 1000.0) + 6.0).abs() < 0.02);
        assert!((gain_at(Shape::Bell, 1000.0, 1.0, 5.0, 1000.0) - 5.0).abs() < 0.02);
        assert!((gain_at(Shape::LowShelf, 1000.0, 0.707, 4.0, 40.0) - 4.0).abs() < 0.05);
        let hs = gain_at(Shape::HighShelf, 1000.0, 0.707, -4.0, 20000.0);
        assert!((hs + 4.0).abs() < 0.05, "{hs}");
        assert!((gain_at(Shape::Highpass, 100.0, 0.7071, 0.0, 100.0) + 3.01).abs() < 0.03);
        assert!(gain_at(Shape::Bandpass, 1000.0, 2.0, 0.0, 1000.0).abs() < 0.02);
    }
}
