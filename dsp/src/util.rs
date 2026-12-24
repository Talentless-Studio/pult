//! Small conversions used everywhere.

/// dB value used for "silence" in reports (JSON has no -inf).
pub const DB_FLOOR: f64 = -200.0;

#[inline]
pub fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Amplitude to dB, floored at [`DB_FLOOR`].
#[inline]
pub fn lin_to_db(x: f64) -> f64 {
    if x <= 1e-10 {
        DB_FLOOR
    } else {
        20.0 * x.log10()
    }
}

/// Power (mean square) to dB, floored at [`DB_FLOOR`].
#[inline]
pub fn pow_to_db(p: f64) -> f64 {
    if p <= 1e-20 {
        DB_FLOOR
    } else {
        10.0 * p.log10()
    }
}

/// Coefficient of `y += (x - y) * c` that reaches 1 - 1/e of a step after `seconds`.
/// 0 s (or less) gives 1.0: the filter follows its input at once.
#[inline]
pub fn tau_coef(seconds: f64, sr: f64) -> f64 {
    if seconds <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (seconds * sr)).exp()
    }
}

/// Milliseconds to a whole number of samples (nearest).
#[inline]
pub fn ms_to_samples(ms: f64, sr: f64) -> usize {
    (ms * 0.001 * sr).round().max(0.0) as usize
}

/// Round to `decimals` places: for numbers that go into reports.
#[inline]
pub fn round_to(x: f64, decimals: i32) -> f64 {
    let k = 10f64.powi(decimals);
    (x * k).round() / k
}
