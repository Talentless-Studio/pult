//! Biquad sections: RBJ cookbook coefficients, transposed direct form II state.
//! Use for static filters. For filters whose frequency or gain moves at audio rate use `svf`.
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Coefs {
    pub const IDENTITY: Coefs = Coefs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    fn norm(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Coefs {
        Coefs { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    /// Frequencies are clamped to (1 Hz, 0.499 sr): a module never has to guard its own ranges.
    fn w0(freq: f64, sr: f64) -> f64 {
        2.0 * PI * freq.clamp(1.0, sr * 0.499) / sr
    }

    pub fn lowpass(freq: f64, q: f64, sr: f64) -> Coefs {
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn highpass(freq: f64, q: f64, sr: f64) -> Coefs {
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Band-pass with 0 dB peak gain.
    pub fn bandpass(freq: f64, q: f64, sr: f64) -> Coefs {
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn notch(freq: f64, q: f64, sr: f64) -> Coefs {
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm(1.0, -2.0 * c, 1.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn allpass(freq: f64, q: f64, sr: f64) -> Coefs {
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm(1.0 - alpha, -2.0 * c, 1.0 + alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Bell. `gain_db` = 0 gives the identity exactly.
    pub fn peak(freq: f64, q: f64, gain_db: f64, sr: f64) -> Coefs {
        if gain_db == 0.0 {
            return Coefs::IDENTITY;
        }
        let a = 10f64.powf(gain_db / 40.0);
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        Self::norm(1.0 + alpha * a, -2.0 * c, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * c, 1.0 - alpha / a)
    }

    pub fn low_shelf(freq: f64, q: f64, gain_db: f64, sr: f64) -> Coefs {
        if gain_db == 0.0 {
            return Coefs::IDENTITY;
        }
        let a = 10f64.powf(gain_db / 40.0);
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        let k = 2.0 * a.sqrt() * alpha;
        Self::norm(
            a * ((a + 1.0) - (a - 1.0) * c + k),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - k),
            (a + 1.0) + (a - 1.0) * c + k,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - k,
        )
    }

    pub fn high_shelf(freq: f64, q: f64, gain_db: f64, sr: f64) -> Coefs {
        if gain_db == 0.0 {
            return Coefs::IDENTITY;
        }
        let a = 10f64.powf(gain_db / 40.0);
        let w = Self::w0(freq, sr);
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * q);
        let k = 2.0 * a.sqrt() * alpha;
        Self::norm(
            a * ((a + 1.0) + (a - 1.0) * c + k),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - k),
            (a + 1.0) - (a - 1.0) * c + k,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - k,
        )
    }

    /// Complex response at `freq`: (magnitude, phase in radians).
    pub fn response(&self, freq: f64, sr: f64) -> (f64, f64) {
        let w = 2.0 * PI * freq / sr;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let (nr, ni) = (self.b0 + self.b1 * c1 + self.b2 * c2, -(self.b1 * s1 + self.b2 * s2));
        let (dr, di) = (1.0 + self.a1 * c1 + self.a2 * c2, -(self.a1 * s1 + self.a2 * s2));
        let mag = ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt();
        (mag, ni.atan2(nr) - di.atan2(dr))
    }

    pub fn magnitude_db(&self, freq: f64, sr: f64) -> f64 {
        20.0 * self.response(freq, sr).0.max(1e-30).log10()
    }
}

/// Q of each second-order section of a Butterworth filter of even `order` (2, 4, 6, 8):
/// a low/high cut of 12 dB/oct per section.
pub fn butterworth_qs(order: usize) -> Vec<f64> {
    let n = order.max(2) & !1;
    (0..n / 2).map(|k| 1.0 / (2.0 * ((2 * k + 1) as f64 * PI / (2 * n) as f64).cos())).collect()
}

/// One biquad's state (transposed direct form II).
#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    pub fn process(&mut self, c: &Coefs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        *self = Biquad::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_hits_its_gain_at_centre() {
        let c = Coefs::peak(1000.0, 1.0, -6.0, 48000.0);
        assert!((c.magnitude_db(1000.0, 48000.0) + 6.0).abs() < 1e-9);
        assert!(c.magnitude_db(20.0, 48000.0).abs() < 0.05);
    }

    #[test]
    fn butterworth_highpass_is_3db_down_at_cutoff() {
        for order in [2, 4, 8] {
            let db: f64 = butterworth_qs(order).iter().map(|&q| Coefs::highpass(80.0, q, 48000.0).magnitude_db(80.0, 48000.0)).sum();
            assert!((db + 3.0103).abs() < 0.01, "order {order}: {db}");
        }
    }

    #[test]
    fn filter_matches_its_response() {
        let sr = 48000.0;
        let c = Coefs::low_shelf(200.0, 0.707, 4.0, sr);
        let mut f = Biquad::default();
        let (mut peak, n) = (0.0f64, 48000);
        for i in 0..n {
            let y = f.process(&c, (2.0 * PI * 100.0 * i as f64 / sr).sin());
            if i > n / 2 {
                peak = peak.max(y.abs());
            }
        }
        assert!((20.0 * peak.log10() - c.magnitude_db(100.0, sr)).abs() < 0.01);
    }
}
