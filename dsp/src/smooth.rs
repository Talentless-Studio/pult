//! Parameter smoothing. A module smooths its own parameters with these (never with the host's
//! smoothers), so an offline render and a live one run the same code.
use crate::util::tau_coef;

/// One-pole glide towards a target; lands exactly on the target once it is within `snap`.
/// With a constant target the output is constant, so static settings stay bit-exact.
#[derive(Clone, Copy, Debug)]
pub struct Smoother {
    value: f64,
    target: f64,
    coef: f64,
    snap: f64,
}

impl Smoother {
    /// `seconds`: time constant. `snap`: distance at which the value jumps onto the target
    /// (pick ~1e-4 of the parameter's useful range).
    pub fn new(initial: f64, seconds: f64, sr: f64, snap: f64) -> Self {
        Smoother { value: initial, target: initial, coef: tau_coef(seconds, sr), snap }
    }

    pub fn set_time(&mut self, seconds: f64, sr: f64) {
        self.coef = tau_coef(seconds, sr);
    }

    pub fn set_target(&mut self, target: f64) {
        self.target = target;
    }

    /// Jump: use on reset / prepare so a render does not start with a glide.
    pub fn set_now(&mut self, value: f64) {
        self.value = value;
        self.target = value;
    }

    pub fn target(&self) -> f64 {
        self.target
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn is_settled(&self) -> bool {
        self.value == self.target
    }

    #[inline]
    pub fn next(&mut self) -> f64 {
        if self.value != self.target {
            self.value += (self.target - self.value) * self.coef;
            if (self.target - self.value).abs() <= self.snap {
                self.value = self.target;
            }
        }
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glides_and_lands() {
        let mut s = Smoother::new(0.0, 0.01, 48000.0, 1e-6);
        s.set_target(1.0);
        let first = s.next();
        assert!(first > 0.0 && first < 0.01);
        for _ in 0..48000 {
            s.next();
        }
        assert_eq!(s.value(), 1.0);
        assert!(s.is_settled());
    }
}
