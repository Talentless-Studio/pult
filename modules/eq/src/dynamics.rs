//! The dynamic part of a band, fitted to Pro-Q 4 (NOTES.md, "Dynamics"):
//!
//! ```text
//! input -> band detector (envelope of the band, in dB) -> gain computer (threshold, soft knee,
//!       range) -> [band hold: the gain computer's output is held at 0 for `bN.hold` ms after the
//!       band rises over its threshold] -> hold stage (instant attack, release `hold_ms(release)`)
//!       -> smoother (attack, release) -> dB
//! ```
//!
//! Two different holds: the "hold stage" is Pro-Q's (it keeps a peak for a few tens of ms before the
//! release smoother, fitted); the "band hold" (`bN.hold`, 2026-12-16, Zilkov's big-low-hit move) is
//! ours: it lets the start of a loud event through untouched and only then moves the band.
//!
//! - detector, bell: a state-variable band-pass at f0 with Q 1.09 x the band's Q; the envelope is
//!   k * sqrt(bp^2 + min(lp^2, hp^2)): a sine at f0 exactly, without ripple, and a band-pass's
//!   selectivity on both sides (Pro-Q: -5.6 / -12.5 / -24.8 dB at 1 / 2 / 4 octaves below,
//!   -5.6 / -12.7 / -29 above; ours -5.7 / -12.6 / -21.7 and -5.7 / -12.9 / -29.2).
//!   Shelves: a 2nd-order low/high-pass at f0 and a mean square over 2 x 5 ms.
//! - gain computer: the band moves by `range` as the level goes from below the threshold to
//!   |range| above it, with a soft knee whose width grows with |range| (Pro-Q: "infinite ratio"
//!   above the knee, the range is the only limit).
//! - auto threshold: the band's peak envelope with an instant rise and a 2.35 s decay of its
//!   power, never below -40 dBFS; the threshold sits |range| below it.
use pult_dsp::util::tau_coef;
use std::f64::consts::PI;

/// knee width (dB) as a function of |range| (dB), measured at 6/12/24/30 dB
const KNEE: [(f64, f64); 5] = [(0.0, 0.0), (6.0, 5.5), (12.0, 10.8), (24.0, 31.0), (30.0, 46.0)];
/// gain release (ms) -> release of the hold stage (ms), measured at Pro-Q's 0/10/25/50/75/90/100 %
const HOLD: [(f64, f64); 7] =
    [(111.0, 10.3), (112.7, 11.2), (143.6, 26.3), (234.5, 64.9), (359.5, 113.6), (503.6, 170.0), (598.0, 207.8)];
/// attack time scale by log2(Q): Q 0.25 -> x2.23, Q 1 -> x1, Q 4 -> x0.614
const ATTACK_Q: [(f64, f64); 3] = [(-2.0, 2.23), (0.0, 1.0), (2.0, 0.614)];
pub const AUTO_DECAY_S: f64 = 2.35;
pub const AUTO_FLOOR_DB: f64 = -40.0;
/// the floor as a power (sine-peak scale)
const AUTO_FLOOR2: f64 = 1e-4;
/// detector Q = this x the band's Q, within the limits Pro-Q's detector showed
const DETECTOR_Q: f64 = 1.09;
const DETECTOR_Q_MIN: f64 = 0.27;
const DETECTOR_Q_MAX: f64 = 7.3;
const SHELF_MS: f64 = 5.0;
/// band hold: the band counts as back under its threshold (and the next rise waits `hold` again)
/// once the gain computer has asked for nothing this long; a shorter dip keeps the count
pub const REARM_MS: f64 = 50.0;

fn interp(table: &[(f64, f64)], x: f64) -> f64 {
    if x <= table[0].0 {
        // below the table: proportional (hold) or flat (attack scale)
        return table[0].1;
    }
    for w in table.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    let ((x0, y0), (x1, y1)) = (table[table.len() - 2], table[table.len() - 1]);
    y1 + (y1 - y0) / (x1 - x0) * (x - x1)
}

pub fn knee_width(range_db: f64) -> f64 {
    interp(&KNEE, range_db.abs())
}

pub fn hold_ms(release_ms: f64) -> f64 {
    if release_ms < HOLD[0].0 {
        HOLD[0].1 * release_ms / HOLD[0].0
    } else {
        interp(&HOLD, release_ms)
    }
}

pub fn attack_scale(q: f64) -> f64 {
    let l = q.max(1e-3).log2();
    if l >= ATTACK_Q[2].0 {
        ATTACK_Q[2].1
    } else {
        interp(&ATTACK_Q, l)
    }
}

/// Gain (dB, signed like `range`) for a level `x_db` above the threshold.
#[inline]
pub fn static_gain(x_db: f64, range_db: f64, knee_db: f64) -> f64 {
    let r = range_db.abs();
    let k = if knee_db <= 1e-9 {
        x_db.max(0.0)
    } else if x_db <= -0.5 * knee_db {
        0.0
    } else if x_db < 0.5 * knee_db {
        let d = x_db + 0.5 * knee_db;
        d * d / (2.0 * knee_db)
    } else {
        x_db
    };
    k.min(r).copysign(range_db)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DetKind {
    Band,
    Low,
    High,
    /// the whole signal above `freq` (a 10 Hz high-pass in use), rectified: what Pro-Q's band
    /// hears from one channel of an external key when its placement is not stereo (measured:
    /// flat 60 Hz - 16 kHz)
    Wide,
}

/// Detector coefficients (TPT state-variable filter).
#[derive(Clone, Copy, Debug)]
pub struct DetCoefs {
    kind: DetKind,
    k: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    ms: f64,
}

impl DetCoefs {
    pub fn new(kind: DetKind, freq: f64, q: f64, sr: f64) -> Self {
        let g = (PI * freq.clamp(1.0, 0.49 * sr) / sr).tan();
        let k = match kind {
            DetKind::Band => 1.0 / (DETECTOR_Q * q).clamp(DETECTOR_Q_MIN, DETECTOR_Q_MAX),
            _ => std::f64::consts::SQRT_2,
        };
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        DetCoefs { kind, k, a1, a2, a3: g * a2, ms: tau_coef(SHELF_MS * 0.001, sr) }
    }
}

/// Detector state for one channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct Detector {
    ic1: f64,
    ic2: f64,
    m1: f64,
    m2: f64,
}

impl Detector {
    /// Envelope (linear, sine-peak scale) after this sample.
    #[inline]
    pub fn process(&mut self, c: &DetCoefs, x: f64) -> f64 {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        match c.kind {
            DetKind::Band => {
                // bp plus a quadrature term that falls off on BOTH sides of f0: the smaller of
                // lp and hp (each equals bp's quadrature scaled by (f0/f)^+-1). Exact for a sine
                // at f0; selectivity of a band-pass, as Pro-Q's detector measures.
                let hp = x - c.k * v1 - v2;
                c.k * (v1 * v1 + (v2 * v2).min(hp * hp)).sqrt()
            }
            DetKind::Wide => (x - c.k * v1 - v2).abs(),
            DetKind::Low | DetKind::High => {
                let y = if c.kind == DetKind::Low { v2 } else { x - c.k * v1 - v2 };
                self.m1 += (y * y - self.m1) * c.ms;
                self.m2 += (self.m1 - self.m2) * c.ms;
                (2.0 * self.m2).sqrt()
            }
        }
    }

    pub fn reset(&mut self) {
        *self = Detector::default();
    }

    /// Flush denormal-range state (the detector runs on silence for hours).
    #[inline]
    pub fn flush(&mut self) {
        for v in [&mut self.ic1, &mut self.ic2, &mut self.m1, &mut self.m2] {
            if v.abs() < 1e-30 {
                *v = 0.0;
            }
        }
    }
}

/// Time constants of the gain path, as per-sample coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub attack: f64,
    pub release: f64,
    /// release of Pro-Q's hold stage
    pub hold: f64,
    pub auto_decay: f64,
    /// band hold (`bN.hold`) and its re-arm time, in samples (0 = no band hold)
    pub wait: u32,
    pub rearm: u32,
}

impl Timing {
    pub fn new(attack_ms: f64, release_ms: f64, q: f64, sr: f64) -> Self {
        Timing {
            attack: tau_coef(attack_ms * attack_scale(q) * 0.001, sr),
            release: tau_coef(release_ms * 0.001, sr),
            hold: tau_coef(hold_ms(release_ms) * 0.001, sr),
            auto_decay: tau_coef(AUTO_DECAY_S, sr),
            wait: 0,
            rearm: (REARM_MS * 0.001 * sr).round() as u32,
        }
    }

    /// With a band hold of `hold_ms` (0 = none).
    pub fn with_hold(mut self, hold_ms: f64, sr: f64) -> Self {
        self.wait = (hold_ms.max(0.0) * 0.001 * sr).round() as u32;
        self
    }
}

/// Gain path state: auto-threshold tracker, hold stage, smoother.
#[derive(Clone, Copy, Debug)]
pub struct GainPath {
    peak2: f64,
    hold: f64,
    pub gain: f64,
    /// the detector level (dBFS, sine peak) and the threshold in use at the last sample
    pub level_db: f64,
    pub thr_db: f64,
    /// band hold: samples the gain computer has asked for a change since the band rose over its
    /// threshold (counts up to `Timing::wait`), samples it has asked for nothing since
    over: u32,
    under: u32,
    /// the last sample was held back by the band hold
    pub held: bool,
}

impl Default for GainPath {
    fn default() -> Self {
        GainPath { peak2: 0.0, hold: 0.0, gain: 0.0, level_db: -240.0, thr_db: 0.0, over: 0, under: 0, held: false }
    }
}

impl GainPath {
    /// The auto threshold (dB) this path would use now for `range_db`.
    pub fn auto_threshold(&self, range_db: f64) -> f64 {
        10.0 * self.peak2.max(AUTO_FLOOR2).log10() - range_db.abs()
    }

    /// One sample: `env` = detector envelope (linear). Returns the dynamic gain in dB.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn process(&mut self, env: f64, auto: bool, threshold_db: f64, range_db: f64, knee_db: f64, t: &Timing) -> f64 {
        let e2 = env * env;
        if e2 > self.peak2 {
            self.peak2 = e2;
        } else {
            self.peak2 += (e2 - self.peak2) * t.auto_decay;
        }
        let level = 10.0 * e2.max(1e-24).log10();
        let thr = if auto {
            10.0 * self.peak2.max(AUTO_FLOOR2).log10() - range_db.abs()
        } else {
            threshold_db
        };
        self.level_db = level;
        self.thr_db = thr;
        let mut target = static_gain(level - thr, range_db, knee_db);
        if t.wait > 0 {
            // band hold: the change waits `wait` samples from the rise over the threshold; the
            // band counts as back under it after `rearm` samples of no change asked for
            self.held = false;
            if target != 0.0 {
                self.under = 0;
                if self.over < t.wait {
                    self.over += 1;
                    self.held = true;
                    target = 0.0;
                }
            } else if self.under < t.rearm {
                self.under += 1;
            } else {
                self.over = 0;
            }
        }
        if target.abs() > self.hold.abs() {
            self.hold = target;
        } else {
            self.hold += (target - self.hold) * t.hold;
        }
        if self.hold.abs() > self.gain.abs() {
            self.gain += (self.hold - self.gain) * t.attack;
        } else {
            self.gain += (self.hold - self.gain) * t.release;
        }
        if self.gain.abs() < 1e-9 {
            self.gain = 0.0;
        }
        if self.hold.abs() < 1e-12 {
            self.hold = 0.0;
        }
        if self.peak2 < 1e-30 {
            self.peak2 = 0.0;
        }
        self.gain
    }

    /// One sample while the band is not dynamic (dyn turned off, range 0): the gain returns to 0
    /// with the release time instead of jumping; once there the path starts fresh.
    #[inline]
    pub fn release(&mut self, t: &Timing) -> f64 {
        self.hold = 0.0;
        self.held = false;
        self.gain -= self.gain * t.release;
        if self.gain.abs() < 1e-9 {
            self.reset();
        }
        self.gain
    }

    pub fn reset(&mut self) {
        *self = GainPath::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knee_matches_measured_points() {
        // Pro-Q, range -12, threshold -30: level -33/-30/-27/-24 -> -0.26/-1.35/-3.29/-6.04
        let k = knee_width(-12.0);
        for (l, g) in [(-33.0, -0.26), (-30.0, -1.35), (-27.0, -3.29), (-24.0, -6.04), (-15.0, -12.0)] {
            let s = static_gain(l + 30.0, -12.0, k);
            assert!((s - g).abs() < 0.06, "{l}: {s} vs {g}");
        }
        // range -30: -50/-40/-30/-20/-10 -> -0.1/-1.8/-5.8/-11.9/-20.1
        let k = knee_width(-30.0);
        for (l, g) in [(-50.0, -0.1), (-40.0, -1.8), (-30.0, -5.8), (-20.0, -11.9), (-10.0, -20.1)] {
            let s = static_gain(l + 30.0, -30.0, k);
            assert!((s - g).abs() < 0.1, "{l}: {s} vs {g}");
        }
    }

    #[test]
    fn tables() {
        assert!((hold_ms(234.5) - 64.9).abs() < 1e-9);
        assert!((attack_scale(1.0) - 1.0).abs() < 1e-12);
        assert!((attack_scale(4.0) - 0.614).abs() < 1e-12);
        assert!(hold_ms(50.0) > 0.0 && hold_ms(1000.0) > 207.8);
    }
}
