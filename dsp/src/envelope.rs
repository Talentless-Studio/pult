//! Level detectors and ballistics for dynamics modules (compressor, de-esser, gate, expander).
//! Levels are linear amplitude or power on the way in; gain computers work in dB.
use crate::util::tau_coef;

/// One-pole smoother with separate attack (rising input) and release (falling input) times.
#[derive(Clone, Copy, Debug)]
pub struct AttackRelease {
    attack: f64,
    release: f64,
    y: f64,
}

impl AttackRelease {
    pub fn new(attack_s: f64, release_s: f64, sr: f64) -> Self {
        AttackRelease { attack: tau_coef(attack_s, sr), release: tau_coef(release_s, sr), y: 0.0 }
    }

    pub fn set_times(&mut self, attack_s: f64, release_s: f64, sr: f64) {
        self.attack = tau_coef(attack_s, sr);
        self.release = tau_coef(release_s, sr);
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let c = if x > self.y { self.attack } else { self.release };
        self.y += (x - self.y) * c;
        self.y
    }

    pub fn value(&self) -> f64 {
        self.y
    }

    pub fn set(&mut self, y: f64) {
        self.y = y;
    }
}

/// Running mean square with a one-pole window: `process(x)` returns the smoothed power.
#[derive(Clone, Copy, Debug)]
pub struct MeanSquare {
    coef: f64,
    y: f64,
}

impl MeanSquare {
    pub fn new(window_s: f64, sr: f64) -> Self {
        MeanSquare { coef: tau_coef(window_s, sr), y: 0.0 }
    }

    pub fn set_window(&mut self, window_s: f64, sr: f64) {
        self.coef = tau_coef(window_s, sr);
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.y += (x * x - self.y) * self.coef;
        self.y
    }

    pub fn reset(&mut self) {
        self.y = 0.0;
    }
}

/// Static curve of a downward compressor: gain change in dB (<= 0) for a detector level in dB.
/// `knee_db` is the full width of the soft knee centred on the threshold. `ratio` >= 1
/// (use a large value for limiting).
#[inline]
pub fn compressor_gain_db(level_db: f64, threshold_db: f64, ratio: f64, knee_db: f64) -> f64 {
    let over = level_db - threshold_db;
    let slope = 1.0 / ratio - 1.0;
    if knee_db > 0.0 && over.abs() * 2.0 <= knee_db {
        let t = over + knee_db / 2.0;
        slope * t * t / (2.0 * knee_db)
    } else if over > 0.0 {
        slope * over
    } else {
        0.0
    }
}

/// Static curve of a downward expander / gate: gain change in dB (<= 0, never below `-range_db`)
/// for a detector level in dB. `ratio` >= 1: 2 = gentle expander, 10+ = gate.
#[inline]
pub fn expander_gain_db(level_db: f64, threshold_db: f64, ratio: f64, knee_db: f64, range_db: f64) -> f64 {
    let under = threshold_db - level_db;
    let slope = 1.0 - ratio;
    let g = if knee_db > 0.0 && under.abs() * 2.0 <= knee_db {
        let t = under + knee_db / 2.0;
        slope * t * t / (2.0 * knee_db)
    } else if under > 0.0 {
        slope * under
    } else {
        0.0
    };
    g.max(-range_db.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressor_curve() {
        assert_eq!(compressor_gain_db(-30.0, -22.0, 2.0, 0.0), 0.0);
        assert!((compressor_gain_db(-12.0, -22.0, 2.0, 0.0) + 5.0).abs() < 1e-12);
        // the knee joins both straight segments
        let k = 6.0;
        assert!(compressor_gain_db(-25.0, -22.0, 4.0, k).abs() < 1e-12);
        assert!((compressor_gain_db(-19.0, -22.0, 4.0, k) - compressor_gain_db(-19.0, -22.0, 4.0, 0.0)).abs() < 1e-12);
        assert!(compressor_gain_db(-22.0, -22.0, 4.0, k) < 0.0);
    }

    #[test]
    fn expander_curve() {
        assert_eq!(expander_gain_db(-30.0, -40.0, 2.0, 0.0, 20.0), 0.0);
        assert!((expander_gain_db(-46.0, -40.0, 2.0, 0.0, 20.0) + 6.0).abs() < 1e-12);
        assert_eq!(expander_gain_db(-90.0, -40.0, 2.0, 0.0, 4.0), -4.0);
    }

    #[test]
    fn attack_release_times() {
        let sr = 48000.0;
        let mut e = AttackRelease::new(0.010, 0.100, sr);
        for _ in 0..480 {
            e.process(1.0);
        }
        assert!((e.value() - (1.0 - (-1.0f64).exp())).abs() < 1e-3);
        e.set(1.0);
        for _ in 0..4800 {
            e.process(0.0);
        }
        assert!((e.value() - (-1.0f64).exp()).abs() < 1e-3);
    }
}
