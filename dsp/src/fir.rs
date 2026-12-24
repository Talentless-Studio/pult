//! FIR design helpers: Kaiser window, windowed-sinc low-pass.
use std::f64::consts::PI;

/// Zeroth-order modified Bessel function of the first kind.
pub fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    let q = x * x / 4.0;
    loop {
        term *= q / (k * k);
        sum += term;
        if term < sum * 1e-17 {
            return sum;
        }
        k += 1.0;
    }
}

/// Kaiser beta for a stop-band attenuation in dB.
pub fn kaiser_beta(atten_db: f64) -> f64 {
    if atten_db > 50.0 {
        0.1102 * (atten_db - 8.7)
    } else if atten_db >= 21.0 {
        0.5842 * (atten_db - 21.0).powf(0.4) + 0.07886 * (atten_db - 21.0)
    } else {
        0.0
    }
}

/// Kaiser window of `n` points (symmetric).
pub fn kaiser(n: usize, beta: f64) -> Vec<f64> {
    let d = bessel_i0(beta);
    let m = (n.max(2) - 1) as f64;
    (0..n)
        .map(|i| {
            let r = 2.0 * i as f64 / m - 1.0;
            bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / d
        })
        .collect()
}

#[inline]
pub fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Linear-phase low-pass of `n` taps (odd `n` puts a tap on the centre), cutoff in cycles per
/// sample (0..0.5), Kaiser window for `atten_db` of stop-band attenuation. DC gain is 1.
pub fn lowpass(n: usize, cutoff: f64, atten_db: f64) -> Vec<f64> {
    let w = kaiser(n, kaiser_beta(atten_db));
    let c = (n - 1) as f64 / 2.0;
    let mut h: Vec<f64> = (0..n).map(|i| 2.0 * cutoff * sinc(2.0 * cutoff * (i as f64 - c)) * w[i]).collect();
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= sum);
    h
}

/// Magnitude (dB) of an FIR at `freq` cycles per sample.
pub fn magnitude_db(h: &[f64], freq: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    for (i, &v) in h.iter().enumerate() {
        let (s, c) = (2.0 * PI * freq * i as f64).sin_cos();
        re += v * c;
        im -= v * s;
    }
    10.0 * (re * re + im * im).max(1e-40).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowpass_passes_and_stops() {
        let h = lowpass(101, 0.25, 90.0);
        assert!(magnitude_db(&h, 0.05).abs() < 0.01);
        assert!(magnitude_db(&h, 0.2).abs() < 0.05);
        assert!(magnitude_db(&h, 0.32) < -85.0);
        assert!((bessel_i0(1.0) - 1.2660658777520084).abs() < 1e-12);
    }
}
