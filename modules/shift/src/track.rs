//! Pitch tracker for the shifter: a monophonic f0 every 5 ms, decided with a short look-ahead.
//!
//! The analysis signal (the mean of the channels) is low-passed by a linear-phase FIR (cutoff
//! 1.8 kHz, 3 ms) and decimated to about 12 kHz (`d` = round(rate / 12 kHz)); decimated sample j
//! belongs to input position j * d exactly (the FIR is centred, its delay is compensated). On that
//! signal a YIN frame (symmetric difference, window = the longest period) every 5 ms gives a period
//! and an aperiodicity; a frame is voiced when the aperiodicity is under AP_VOICED and the level is
//! within GATE_DB of a slowly falling peak. Frame f is DECIDED once frame f + 2 exists: isolated
//! voiced / unvoiced frames are smoothed away and the period is the median of the voiced frames
//! among f-2..f+2 (so a single octave slip does not reach the marks).
use std::f64::consts::PI;

/// lowest input f0 the tracker looks for (Hz): sets the frame length and the module's latency
pub const F_MIN: f64 = 70.0;
/// highest input f0 (Hz)
pub const F_MAX: f64 = 1300.0;
const DEC_RATE: f64 = 12000.0;
const FIR_CUTOFF: f64 = 1800.0;
const FIR_SECONDS: f64 = 0.003;
pub const HOP_SECONDS: f64 = 0.005;
/// YIN's absolute threshold (first dip under it is the period)
const YIN_THR: f64 = 0.15;
/// how much shallower than the global minimum an earlier (shorter period) dip may be and still win
const OCTAVE_TOL: f64 = 0.08;
/// a frame with a larger aperiodicity is unvoiced
const AP_VOICED: f64 = 0.25;
/// a frame more than this under the level peak is silence for the tracker
const GATE_DB: f64 = 45.0;
const FLOOR_DB: f64 = -80.0;
/// the level peak falls this fast (dB per second)
const PEAK_FALL_DB_S: f64 = 6.0;

/// Power-of-two ring indexed by absolute position (negative positions wrap like the others).
#[derive(Clone)]
pub struct Ring {
    buf: Vec<f64>,
    mask: usize,
}

impl Ring {
    pub fn new(min_len: usize) -> Ring {
        let len = min_len.next_power_of_two().max(16);
        Ring { buf: vec![0.0; len], mask: len - 1 }
    }
    #[inline]
    pub fn get(&self, pos: i64) -> f64 {
        self.buf[(pos as usize) & self.mask]
    }
    #[inline]
    pub fn set(&mut self, pos: i64, v: f64) {
        self.buf[(pos as usize) & self.mask] = v;
    }
    #[inline]
    pub fn add(&mut self, pos: i64, v: f64) {
        self.buf[(pos as usize) & self.mask] += v;
    }
    pub fn clear(&mut self) {
        self.buf.fill(0.0);
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
}

#[derive(Clone, Copy, Default)]
struct Raw {
    voiced: bool,
    active: bool,
    /// period in DECIMATED samples (fractional), 0 when nothing was found
    tau: f64,
}

/// A decided frame.
#[derive(Clone, Copy, Default)]
pub struct Frame {
    pub voiced: bool,
    pub active: bool,
    /// period in input samples (valid when voiced)
    pub period: f64,
}

const RAW_RING: usize = 8;
const DEC_RING: usize = 1024;

pub struct Tracker {
    /// decimation factor
    pub d: usize,
    fir: Vec<f64>,
    pub fir_half: usize,
    /// the decimated analysis signal
    md: Ring,
    /// number of decimated samples produced
    md_count: i64,
    hop_d: usize,
    w: usize,
    tau_min: usize,
    tau_max: usize,
    lin: Vec<f64>,
    diff: Vec<f64>,
    raw: [Raw; RAW_RING],
    dec: Vec<Frame>,
    /// next raw frame to compute, next frame to decide
    next_raw: i64,
    next_dec: i64,
    peak_db: f64,
    peak_fall: f64,
    prev_tau: f64,
}

impl Tracker {
    pub fn new(sr: f64) -> Tracker {
        let d = ((sr / DEC_RATE).round() as usize).max(1);
        let sr_d = sr / d as f64;
        let fir_half = ((FIR_SECONDS * sr / 2.0).round() as usize).max(1);
        let n = 2 * fir_half + 1;
        let mut fir: Vec<f64> = (0..n)
            .map(|k| {
                let x = k as f64 - fir_half as f64;
                let wc = 2.0 * FIR_CUTOFF / sr;
                let s = if x == 0.0 { wc } else { (PI * wc * x).sin() / (PI * x) };
                let w = 0.5 + 0.5 * (PI * x / (fir_half as f64 + 1.0)).cos();
                s * w
            })
            .collect();
        let sum: f64 = fir.iter().sum();
        fir.iter_mut().for_each(|v| *v /= sum);
        let tau_max = (sr_d / F_MIN).ceil() as usize;
        let tau_min = ((sr_d / F_MAX).floor() as usize).max(2);
        let w = tau_max;
        let hop_d = ((HOP_SECONDS * sr_d).round() as usize).max(1);
        Tracker {
            d,
            fir,
            fir_half,
            // the marks read the decimated signal well behind the newest sample (the latency)
            md: Ring::new(((0.4 * sr_d) as usize).max(4 * (w + tau_max))),
            md_count: 0,
            hop_d,
            w,
            tau_min,
            tau_max,
            lin: vec![0.0; w + tau_max + 4],
            diff: vec![0.0; tau_max + 2],
            raw: [Raw::default(); RAW_RING],
            dec: vec![Frame::default(); DEC_RING],
            next_raw: 0,
            next_dec: 0,
            peak_db: FLOOR_DB,
            peak_fall: PEAK_FALL_DB_S * HOP_SECONDS,
            prev_tau: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.md.clear();
        self.md_count = 0;
        self.raw = [Raw::default(); RAW_RING];
        self.dec.fill(Frame::default());
        self.next_raw = 0;
        self.next_dec = 0;
        self.peak_db = FLOOR_DB;
        self.prev_tau = 0.0;
    }

    /// Input samples per frame hop.
    pub fn hop(&self) -> usize {
        self.hop_d * self.d
    }

    /// Input position of frame f's centre.
    pub fn frame_pos(&self, f: i64) -> i64 {
        f * self.hop() as i64
    }

    /// The frame whose centre is nearest to input position t.
    pub fn frame_of(&self, t: f64) -> i64 {
        (t / self.hop() as f64).round() as i64
    }

    /// The last decided frame (-1: none yet).
    pub fn decided(&self) -> i64 {
        self.next_dec - 1
    }

    pub fn frame(&self, f: i64) -> Frame {
        if f < 0 {
            return Frame::default();
        }
        self.dec[(f as usize) % DEC_RING]
    }

    /// Voicing at input position t (nearest frame) and the period there (interpolated in log
    /// between the two frames around t when both are voiced).
    pub fn at(&self, t: f64) -> Frame {
        let x = t / self.hop() as f64;
        let f0 = x.floor() as i64;
        let (a, b) = (self.frame(f0), self.frame(f0 + 1));
        let near = if x - (f0 as f64) < 0.5 { a } else { b };
        if !near.voiced {
            return near;
        }
        let period = if a.voiced && b.voiced {
            let u = x - f0 as f64;
            (a.period.ln() * (1.0 - u) + b.period.ln() * u).exp()
        } else {
            near.period
        };
        Frame { period, ..near }
    }

    /// The decimated signal (index j = input position j * d).
    #[inline]
    pub fn md(&self, j: i64) -> f64 {
        self.md.get(j)
    }

    /// Number of decimated samples available (the last is md_count - 1).
    pub fn md_count(&self) -> i64 {
        self.md_count
    }

    /// Input position `n` of the analysis signal has just been written to `mono`.
    #[inline]
    pub fn push(&mut self, mono: &Ring, n: i64) -> bool {
        let c = n - self.fir_half as i64;
        if c < 0 || c % (self.d as i64) != 0 {
            return false;
        }
        let j = c / self.d as i64;
        let mut acc = 0.0;
        let start = c - self.fir_half as i64;
        for (k, h) in self.fir.iter().enumerate() {
            acc += h * mono.get(start + k as i64);
        }
        self.md.set(j, acc);
        self.md_count = j + 1;
        // a raw frame needs the decimated signal up to its centre + span
        let span = (self.w / 2 + self.tau_max / 2 + 2) as i64;
        let mut decided = false;
        while self.next_raw * self.hop_d as i64 + span <= j {
            self.raw_frame(self.next_raw);
            self.next_raw += 1;
            // frame f is decided once f + 2 exists
            while self.next_dec + 2 < self.next_raw {
                self.decide(self.next_dec);
                self.next_dec += 1;
                decided = true;
            }
        }
        decided
    }

    fn raw_frame(&mut self, f: i64) {
        let (w, tmax, tmin) = (self.w, self.tau_max, self.tau_min);
        let c = f * self.hop_d as i64;
        // lin[i] = md[c - w/2 - tmax/2 - 1 + i]
        let base = c - (w / 2) as i64 - (tmax / 2) as i64 - 1;
        // the last index the differences read is w + tmax (base + it = c + ceil(w/2) + ceil(tmax/2) - 1)
        for i in 0..=w + tmax {
            self.lin[i] = self.md.get(base + i as i64);
        }
        // window starts at offset o0 = 1 + tmax/2 for tau = 0; for tau: a = o0 + j - tau/2, b = a + tau
        let o0 = 1 + tmax / 2;
        let mut energy = 0.0;
        for j in 0..w {
            let v = self.lin[o0 + j];
            energy += v * v;
        }
        let level_db = 10.0 * (energy / w as f64 + 1e-30).log10();
        self.peak_db = (self.peak_db - self.peak_fall).max(level_db).max(FLOOR_DB);
        let active = level_db > FLOOR_DB && level_db > self.peak_db - GATE_DB;
        // cumulative mean normalized difference
        self.diff[0] = 1.0;
        let mut cum = 0.0;
        for tau in 1..=tmax {
            let a0 = o0 - tau / 2;
            let mut d = 0.0;
            for j in 0..w {
                let e = self.lin[a0 + j] - self.lin[a0 + j + tau];
                d += e * e;
            }
            cum += d;
            self.diff[tau] = if cum > 1e-12 * energy + 1e-30 { d * tau as f64 / cum } else { 1.0 };
        }
        // YIN: the first dip under the threshold, walked down to its minimum; else the global minimum
        let mut pick = 0usize;
        for tau in tmin..tmax {
            if self.diff[tau] < YIN_THR {
                let mut t = tau;
                while t + 1 < tmax && self.diff[t + 1] < self.diff[t] {
                    t += 1;
                }
                pick = t;
                break;
            }
        }
        if pick == 0 {
            let mut g = tmin;
            for tau in tmin..tmax {
                if self.diff[tau] < self.diff[g] {
                    g = tau;
                }
            }
            // the minimum at 2T is about as deep as at T: take the first local minimum nearly as
            // deep as the global one (fish 28.06 s: 100 Hz picked in a 202 Hz note)
            pick = g;
            for tau in tmin + 1..g {
                if self.diff[tau] <= self.diff[tau - 1] && self.diff[tau] <= self.diff[tau + 1] && self.diff[tau] < self.diff[g] + OCTAVE_TOL {
                    pick = tau;
                    break;
                }
            }
        }
        // continuity: stay near the previous period when a dip there is nearly as deep (octave slips)
        if self.prev_tau > 0.0 {
            let (lo, hi) = (((self.prev_tau / 1.25).floor() as usize).max(tmin), ((self.prev_tau * 1.25).ceil() as usize).min(tmax - 1));
            if (pick < lo || pick > hi) && lo < hi {
                let mut best = lo;
                for tau in lo..=hi {
                    if self.diff[tau] < self.diff[best] {
                        best = tau;
                    }
                }
                let local = best > lo && best < hi;
                // back to a longer period (an octave or more down) only when its dip is clearly
                // deeper: otherwise one wrong first frame keeps the whole note an octave low
                let ok = if (best as f64) > 1.5 * pick as f64 { self.diff[best] < 0.6 * self.diff[pick] } else { self.diff[best] < self.diff[pick] + 0.1 };
                if local && ok && self.diff[best] < AP_VOICED {
                    pick = best;
                }
            }
        }
        let ap = self.diff[pick];
        let mut tau = pick as f64;
        if pick > 1 && pick < tmax {
            let (y0, y1, y2) = (self.diff[pick - 1], self.diff[pick], self.diff[pick + 1]);
            let den = y0 - 2.0 * y1 + y2;
            if den.abs() > 1e-12 {
                tau += (0.5 * (y0 - y2) / den).clamp(-1.0, 1.0);
            }
        }
        let voiced = active && ap < AP_VOICED;
        self.prev_tau = if voiced { tau } else { 0.0 };
        self.raw[(f as usize) % RAW_RING] = Raw { voiced, active, tau: if voiced { tau } else { 0.0 } };
    }

    fn decide(&mut self, f: i64) {
        let raw = |k: i64| -> Raw {
            if k < 0 {
                Raw::default()
            } else {
                self.raw[(k as usize) % RAW_RING]
            }
        };
        let (p, c, n) = (raw(f - 1), raw(f), raw(f + 1));
        let voiced = (c.voiced && (p.voiced || n.voiced)) || (p.voiced && n.voiced);
        let mut period = 0.0;
        if voiced {
            let mut v = [0.0f64; 5];
            let mut m = 0;
            for k in f - 2..=f + 2 {
                let r = raw(k);
                if r.voiced {
                    v[m] = r.tau.ln();
                    m += 1;
                }
            }
            let s = &mut v[..m];
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = if m % 2 == 1 { s[m / 2] } else { 0.5 * (s[m / 2 - 1] + s[m / 2]) };
            period = med.exp() * self.d as f64;
        }
        self.dec[(f as usize) % DEC_RING] = Frame { voiced, active: c.active, period };
    }

    /// Input samples from a frame's centre to the newest input sample at the moment the frame is
    /// decided (the tracker's look-ahead).
    pub fn look_ahead(&self) -> usize {
        self.fir_half + (self.w / 2 + self.tau_max / 2 + 2) * self.d + 2 * self.hop() + self.d
    }

    /// Longest period the tracker reports, in input samples.
    pub fn max_period(&self) -> f64 {
        (self.tau_max as f64 + 1.0) * self.d as f64
    }
}
