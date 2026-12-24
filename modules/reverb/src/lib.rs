//! Pult Reverb: the plate / room behind a vocal (the FabFilter Pro-R 2 slot).
//!
//! Signal flow per sample (two halves A and B: A is fed by and feeds the left channel, B the
//! right; with one channel both are fed by it and the output is A's):
//!
//! ```text
//! in L/R --> predelay (glides) --+--> early reflections: fixed taps (style modern) -----------+
//!                                |                                                           |
//!                                +--> diffuser (4 allpasses) --+--> direct diffuse (plate) --+--> tone EQ --> width (M/S)
//!                                |                             |                             |    --> lowcut / highcut
//!                                +---------(1 - diffusion)-----+--> FDN 8 lines -> late -----+    --> duck --> mix law
//! ```
//!
//! The FDN: 8 delay lines of 17..56 ms per half (read with cubic interpolation, each length
//! modulated by a slow sine: deterministic from `reset`), a gain and two one-pole shelves per
//! line that set the decay time per frequency (T60 at 1 kHz = `decay`, longer below ~300 Hz,
//! shorter at 8 kHz by `bright` and `distance`), and an 8x8 Hadamard matrix (lossless). The two
//! halves are not coupled: a left-only input rings in the left channel only (Pro-R 2's Stereo
//! Width 100); a mono input gives two uncorrelated tails.
//!
//! Every time is in seconds and every filter is designed for the running rate, so the sound is
//! the same at 44.1 / 48 / 96 kHz. Control values (decay, distance, bright, style, filters) glide
//! and are turned into coefficients every 32 samples by a sample counter, never by block.
//!
//! The constants (`Tuning::default`) were fitted to Pro-R 2's Modern and Plate styles with the
//! tools in `tools/` (see NOTES.md).
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs};
use pult_dsp::smooth::Smoother;
use pult_dsp::svf::{Shape, Svf, SvfCoefs};
use pult_dsp::util::{db_to_lin, pow_to_db, round_to, tau_coef};
use serde_json::{json, Value};
use std::f64::consts::{FRAC_PI_2, PI};

pub const P_STYLE: usize = 0;
pub const P_DECAY: usize = 1;
pub const P_PREDELAY: usize = 2;
pub const P_DISTANCE: usize = 3;
pub const P_BRIGHT: usize = 4;
pub const P_WIDTH: usize = 5;
pub const P_LOWCUT: usize = 6;
pub const P_HIGHCUT: usize = 7;
pub const P_DUCK: usize = 8;
pub const P_MIX: usize = 9;
pub const P_OUT: usize = 10;
const N_PARAMS: usize = 11;

const LINES: usize = 8;
/// where the knob corrections are given: bright and distance in %
const NB: usize = 7;
const BRIGHT_PTS: [f64; NB] = [-100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 100.0];
const ND: usize = 6;
const DIST_PTS: [f64; ND] = [0.0, 15.0, 30.0, 55.0, 80.0, 100.0];

/// Piecewise linear: `y` at the points `x` (increasing), held at the ends.
fn interp(x: &[f64], y: &[f64], v: f64) -> f64 {
    if v <= x[0] {
        return y[0];
    }
    for i in 1..x.len() {
        if v <= x[i] {
            let t = (v - x[i - 1]) / (x[i] - x[i - 1]);
            return y[i - 1] + t * (y[i] - y[i - 1]);
        }
    }
    y[x.len() - 1]
}
const RAMP: usize = 8;
const ZERO: Coefs = Coefs { b0: 0.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };
const MAX_SIZE: f64 = 2.0;
/// how fast the room size may move while a tail rings: the pitch bend of the tail, cents per second
const SIZE_CENTS_PER_S: f64 = 60.0;
/// input below this (absolute, -80 dBFS) counts as silence for the size jump
const QUIET: f64 = 1e-4;
/// octave bands of the tone EQ
const GEQ: usize = 8;
const GEQ_HZ: [f64; GEQ] = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const GEQ_Q: f64 = 1.41;
const TONE: usize = GEQ + 4;
const AP: usize = 4;
/// control values become coefficients every this many samples (counted, not per block)
const CONTROL: u64 = 32;
const MAX_PREDELAY_MS: f64 = 500.0;
const LOWCUT_OFF: f64 = 20.0;
const HIGHCUT_OFF: f64 = 20000.0;
/// below this a value in the loops is zero (denormals live in reverb tails)
const TINY: f64 = 1e-25;

const HELP: &str = include_str!("help.txt");

/// One style's constants (times in ms, levels in dB). Fitted; see NOTES.md.
#[derive(Clone, Debug)]
pub struct Style {
    /// early reflections after the predelay, (ms, signed gain) for the left and the right channel
    pub er_l: Vec<(f64, f64)>,
    pub er_r: Vec<(f64, f64)>,
    /// level of the early reflections at distance 0, its change per 100 % of distance, and an
    /// extra change from 40 % to 100 % of distance (they fade out when far)
    pub er_db: f64,
    pub er_dist_db: f64,
    pub er_far_db: f64,
    /// the diffuser's output added to the wet signal directly (dense onset), dB
    pub direct_db: f64,
    pub direct_dist_db: f64,
    /// share of the FDN's input that goes through the diffuser (0..1)
    pub diffusion: f64,
    pub ap_ms: [f64; AP],
    pub ap_g: f64,
    pub lines_a: [f64; LINES],
    pub lines_b: [f64; LINES],
    /// the line lengths scale with (decay / 0.6 s) to this power (a longer reverb is a bigger,
    /// sparser space), at most x MAX_SIZE
    pub size_exp: f64,
    /// delay modulation: depth (ms, peak) and rates per line (Hz)
    pub mod_ms: f64,
    pub mod_hz: [f64; LINES],
    /// late level at decay 1 s, dB; per doubling of the decay, dB
    pub late_db: f64,
    pub late_per_oct_db: f64,
    pub late_dist_db: f64,
    /// and per (100 % of distance) squared
    pub late_dist2_db: f64,
    /// decay at low frequencies against 1 kHz (ratio), shelf corner Hz
    pub low_ratio: f64,
    pub low_hz: f64,
    /// the low ratio grows with the decay: x (decay / 1 s)^low_exp
    pub low_exp: f64,
    /// distance lengthens the decay (Pro-R's Plate): ratio 1 at 30 %, change per 100 % of distance
    /// below 30 % and above it
    pub decay_near: f64,
    pub decay_far: f64,
    /// decay at 8 kHz against 1 kHz: ratio at bright 0 / distance 0, change per 100 % of bright
    /// and of distance; corner of the one-pole shelf that sets it, Hz
    pub high_ratio: f64,
    pub high_bright: f64,
    pub high_dist: f64,
    pub high_hz: f64,
    /// the FDN's input: the predelayed signal at these delays (ms, gain): the late field builds up
    pub inject: Vec<(f64, f64)>,
    /// output tone: an octave graphic EQ (63 Hz .. 8 kHz, dB), a high shelf moved by bright and
    /// distance, an "air"
    /// shelf moved by distance
    pub geq_db: [f64; GEQ],
    pub hs_hz: f64,
    pub hs_db: f64,
    pub hs_bright_db: f64,
    pub hs_dist_db: f64,
    pub air_hz: f64,
    pub air_db: f64,
    pub air_dist_db: f64,
    /// at 44.1 kHz the tank's interpolation and the filters near Nyquist take more of the top than
    /// at 48 kHz (where the constants were fitted): a high shelf (Hz, dB at 44.1 kHz, scaled by
    /// log2 of the rate between 44.1 and 48 kHz) puts it back. Rates of 88.2 kHz and up run the
    /// reverb at half or a quarter (Decimator), so 96 kHz sounds like 48 and 88.2 like 44.1.
    pub rate_fix_hz: f64,
    pub rate_fix_db: f64,
    /// a 12 dB/oct low pass moved by bright (Pro-R's Plate): weight 0..1, and log2 of its corner
    /// (Hz) = c0 + c1 b + c2 b^2 for bright b < 0 (in -1..0), c0 + c3 b above
    pub bright_lp: f64,
    /// corrections over the knobs' range, dB, linear between the points (BRIGHT_PTS / DIST_PTS):
    /// the high shelf and the whole wet level (Pro-R's knobs are not straight lines)
    pub hs_bright_tab: [f64; NB],
    pub hs_dist_tab: [f64; ND],
    pub lvl_bright_tab: [f64; NB],
    pub lvl_dist_tab: [f64; ND],
    pub lp_log2: [f64; 4],
}

#[derive(Clone, Debug)]
pub struct Tuning {
    pub styles: [Style; 2],
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning { styles: [modern(), plate()] }
    }
}

fn modern() -> Style {
    Style {
        // Pro-R 2 Modern at Distance 0 (tools/NOTES: time, polarity and energy of each tap)
        er_l: vec![(6.65, 0.175), (11.30, -0.489), (18.32, -0.123), (28.43, 0.191), (34.40, 0.063), (42.87, 0.044), (50.96, -0.038), (55.49, -0.044)],
        er_r: vec![(8.28, 0.175), (12.47, 0.621), (21.11, -0.184), (24.83, -0.048), (32.39, -0.115), (36.58, 0.052), (47.72, 0.045)],
        er_db: 0.0,
        er_dist_db: -30.0,
        er_far_db: 5.353,
        direct_db: -200.0,
        direct_dist_db: 0.0,
        diffusion: 0.0,
        ap_ms: [1.37, 2.11, 3.27, 4.73],
        ap_g: 0.65,
        lines_a: [11.3, 14.9, 18.1, 22.7, 26.4, 31.3, 35.9, 41.1],
        lines_b: [12.7, 16.3, 19.9, 24.1, 28.2, 33.7, 37.3, 43.7],
        size_exp: 0.45,
        mod_ms: 0.28,
        mod_hz: [0.31, 0.43, 0.57, 0.67, 0.79, 0.91, 1.07, 1.19],
        late_db: -7.663,
        late_per_oct_db: -1.286,
        late_dist_db: 9.609,
        late_dist2_db: -5.149,
        low_ratio: 1.276,
        low_hz: 360.366,
        low_exp: 0.0,
        decay_near: 0.0,
        decay_far: 0.0,
        high_ratio: 0.727,
        high_bright: 0.227,
        high_dist: 0.25,
        high_hz: 2903.237,
        inject: vec![(0.0, 1.0), (7.3, 1.0), (15.1, 1.0), (22.9, 1.0), (31.7, 1.0), (40.3, 1.0), (49.9, 1.0), (59.3, 1.0)],
        geq_db: [16.641, 5.026, 3.508, 2.178, 3.1, 4.805, 8.844, 6.825],
        hs_hz: 5000.0,
        hs_db: -6.462,
        hs_bright_db: 18.447,
        hs_dist_db: -20.975,
        air_hz: 5622.688,
        air_db: 12.425,
        air_dist_db: 0.0,
        rate_fix_hz: 10916.0,
        rate_fix_db: 1.86,
        bright_lp: 0.0,
        hs_bright_tab: [-0.25, -1.45, -2.27, -1.83, -3.61, -6.69, -12.87],
        hs_dist_tab: [2.53, 2.32, 0.0, -1.4, 1.18, 3.23],
        lvl_bright_tab: [-0.83, 0.26, 0.71, 0.24, 0.03, -0.2, -0.66],
        lvl_dist_tab: [-3.31, -1.76, 0.0, -0.05, -1.94, -2.45],
        lp_log2: [14.3, 0.0, 0.0, 0.0],
    }
}

fn plate() -> Style {
    Style {
        er_l: vec![],
        er_r: vec![],
        er_db: -120.0,
        er_dist_db: 0.0,
        er_far_db: 0.0,
        direct_db: 4.719,
        direct_dist_db: -15.918,
        diffusion: 1.0,
        ap_ms: [1.37, 2.11, 3.27, 4.73],
        ap_g: 0.7,
        lines_a: [17.3, 21.9, 26.1, 31.7, 36.4, 41.3, 47.9, 53.1],
        lines_b: [18.7, 23.3, 27.9, 33.1, 38.2, 43.7, 49.3, 55.7],
        size_exp: 0.0,
        mod_ms: 0.25,
        mod_hz: [0.31, 0.43, 0.57, 0.67, 0.79, 0.91, 1.07, 1.19],
        late_db: 2.428,
        late_per_oct_db: 0.025,
        late_dist_db: 10.298,
        late_dist2_db: -8.782,
        low_ratio: 1.182,
        low_hz: 453.157,
        low_exp: 0.325,
        decay_near: 0.238,
        decay_far: 0.048,
        high_ratio: 0.989,
        high_bright: 0.0,
        high_dist: 0.0,
        high_hz: 3053.625,
        inject: vec![(0.0, 1.0)],
        geq_db: [-2.999, -1.284, -4.119, -4.154, -3.421, -2.241, -2.32, 3.42],
        hs_hz: 5000.0,
        hs_db: -0.639,
        hs_bright_db: -1.961,
        hs_dist_db: 3.523,
        air_hz: 6124.673,
        air_db: -9.433,
        air_dist_db: -1.205,
        rate_fix_hz: 14611.0,
        rate_fix_db: 9.44,
        bright_lp: 1.0,
        hs_bright_tab: [-0.72, -0.42, -0.28, 2.17, 2.08, 1.98, 1.79],
        hs_dist_tab: [1.57, 0.78, 0.0, -1.75, -3.74, -5.32],
        lvl_bright_tab: [4.33, 1.31, -0.2, -0.13, 0.07, 0.28, 0.69],
        lvl_dist_tab: [-1.96, -0.98, 0.0, -0.2, 0.06, 0.27],
        lp_log2: [12.897, 2.6, -2.4, 1.4],
    }
}

impl Style {
    /// Read the constants from JSON (fitting tools only): any field present replaces the value.
    pub fn patch(&mut self, v: &Value) {
        let f = |k: &str, x: &mut f64| {
            if let Some(n) = v.get(k).and_then(|n| n.as_f64()) {
                *x = n;
            }
        };
        let arr = |k: &str, x: &mut [f64]| {
            if let Some(a) = v.get(k).and_then(|a| a.as_array()) {
                for (d, s) in x.iter_mut().zip(a) {
                    *d = s.as_f64().unwrap_or(*d);
                }
            }
        };
        let taps = |k: &str, x: &mut Vec<(f64, f64)>| {
            if let Some(a) = v.get(k).and_then(|a| a.as_array()) {
                *x = a.iter().filter_map(|t| Some((t.get(0)?.as_f64()?, t.get(1)?.as_f64()?))).collect();
            }
        };
        taps("er_l", &mut self.er_l);
        taps("er_r", &mut self.er_r);
        arr("ap_ms", &mut self.ap_ms);
        arr("lines_a", &mut self.lines_a);
        arr("lines_b", &mut self.lines_b);
        arr("mod_hz", &mut self.mod_hz);
        arr("geq_db", &mut self.geq_db);
        arr("lp_log2", &mut self.lp_log2);
        arr("hs_bright_tab", &mut self.hs_bright_tab);
        arr("hs_dist_tab", &mut self.hs_dist_tab);
        arr("lvl_bright_tab", &mut self.lvl_bright_tab);
        arr("lvl_dist_tab", &mut self.lvl_dist_tab);
        taps("inject", &mut self.inject);
        for (k, x) in [
            ("er_db", &mut self.er_db),
            ("er_dist_db", &mut self.er_dist_db),
            ("er_far_db", &mut self.er_far_db),
            ("direct_db", &mut self.direct_db),
            ("direct_dist_db", &mut self.direct_dist_db),
            ("diffusion", &mut self.diffusion),
            ("ap_g", &mut self.ap_g),
            ("mod_ms", &mut self.mod_ms),
            ("size_exp", &mut self.size_exp),
            ("late_db", &mut self.late_db),
            ("late_per_oct_db", &mut self.late_per_oct_db),
            ("late_dist_db", &mut self.late_dist_db),
            ("late_dist2_db", &mut self.late_dist2_db),
            ("low_ratio", &mut self.low_ratio),
            ("low_hz", &mut self.low_hz),
            ("low_exp", &mut self.low_exp),
            ("decay_near", &mut self.decay_near),
            ("decay_far", &mut self.decay_far),
            ("high_ratio", &mut self.high_ratio),
            ("high_bright", &mut self.high_bright),
            ("high_dist", &mut self.high_dist),
            ("high_hz", &mut self.high_hz),
            ("hs_hz", &mut self.hs_hz),
            ("hs_db", &mut self.hs_db),
            ("hs_bright_db", &mut self.hs_bright_db),
            ("hs_dist_db", &mut self.hs_dist_db),
            ("air_hz", &mut self.air_hz),
            ("air_db", &mut self.air_db),
            ("air_dist_db", &mut self.air_dist_db),
            ("rate_fix_hz", &mut self.rate_fix_hz),
            ("rate_fix_db", &mut self.rate_fix_db),
            ("bright_lp", &mut self.bright_lp),
        ] {
            f(k, x);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// building blocks
// ---------------------------------------------------------------------------------------------

/// Delay line with a power-of-two buffer, read at a fractional delay (cubic Hermite).
#[derive(Clone, Debug, Default)]
struct Line {
    buf: Vec<f64>,
    mask: usize,
    w: usize,
}

impl Line {
    fn new(max_samples: usize) -> Self {
        let n = (max_samples + 4).next_power_of_two();
        Line { buf: vec![0.0; n], mask: n - 1, w: 0 }
    }
    #[inline]
    fn push(&mut self, x: f64) {
        self.buf[self.w] = x;
        self.w = (self.w + 1) & self.mask;
    }
    /// The sample pushed `d` pushes ago (d >= 1; whole delays are exact).
    #[inline]
    fn tap(&self, d: usize) -> f64 {
        self.buf[(self.w.wrapping_sub(d)) & self.mask]
    }
    /// Fractional delay `d` >= 2 samples.
    #[inline]
    fn read(&self, d: f64) -> f64 {
        let i = d.floor();
        let f = d - i;
        let i = i as usize;
        let ym1 = self.tap(i - 1);
        let y0 = self.tap(i);
        let y1 = self.tap(i + 1);
        let y2 = self.tap(i + 2);
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * f + c2) * f + c1) * f + y0
    }
    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.w = 0;
    }
}

/// One-pole shelf (TPT): `gain` at DC (low shelf) or at Nyquist (high shelf), 1 at the other end.
#[derive(Clone, Copy, Debug, Default)]
struct Shelf {
    s: f64,
}

impl Shelf {
    #[inline]
    fn low(&mut self, g: f64, gain: f64, x: f64) -> f64 {
        let v = (x - self.s) * g;
        let lp = v + self.s;
        self.s = lp + v;
        x + (gain - 1.0) * lp
    }
    #[inline]
    fn high(&mut self, g: f64, gain: f64, x: f64) -> f64 {
        let v = (x - self.s) * g;
        let lp = v + self.s;
        self.s = lp + v;
        x + (gain - 1.0) * (x - lp)
    }
    #[inline]
    fn lp(&mut self, g: f64, x: f64) -> f64 {
        let v = (x - self.s) * g;
        let lp = v + self.s;
        self.s = lp + v;
        if self.s.abs() < TINY {
            self.s = 0.0;
        }
        lp
    }
    fn flush(&mut self) {
        if self.s.abs() < TINY {
            self.s = 0.0;
        }
    }
}

/// TPT one-pole coefficient G = g / (1 + g), g = tan(pi f / sr).
fn one_pole(freq: f64, sr: f64) -> f64 {
    let g = (PI * freq.clamp(1.0, 0.49 * sr) / sr).tan();
    g / (1.0 + g)
}

/// Gain (dB) of a one-pole high shelf (TPT, `gain_db` at Nyquist) at `f`: for the report.
fn shelf_db(high: bool, corner: f64, gain_db: f64, f: f64, sr: f64) -> f64 {
    // bilinear: H(z) = 1 + (G - 1) * HP or LP part, evaluated on the unit circle
    let g = (PI * corner.clamp(1.0, 0.49 * sr) / sr).tan();
    let w = (PI * f / sr).tan(); // prewarped frequency, same mapping as the corner
    let (re_lp, im_lp) = {
        // LP(s) = g / (s + g) with s = j w
        let d = g * g + w * w;
        (g * g / d, -g * w / d)
    };
    let gl = db_to_lin(gain_db);
    let (re, im) = if high { (1.0 + (gl - 1.0) * (1.0 - re_lp), (gl - 1.0) * (-im_lp)) } else { (1.0 + (gl - 1.0) * re_lp, (gl - 1.0) * im_lp) };
    10.0 * (re * re + im * im).log10()
}

/// The gain (dB, at Nyquist) of a one-pole high shelf at `corner` that gives `want_db` at 8 kHz
/// (the decay ratio is specified at 8 kHz, so it is the same at every rate).
fn hi_shelf_for(want_db: f64, corner: f64, sr: f64) -> f64 {
    if want_db == 0.0 {
        return 0.0;
    }
    let mut x = want_db / (shelf_db(true, corner, -6.0, HIGH_REF_HZ, sr) / -6.0);
    for _ in 0..3 {
        let got = shelf_db(true, corner, x, HIGH_REF_HZ, sr);
        if got.abs() < 1e-12 {
            break;
        }
        x *= want_db / got;
    }
    x
}

/// where `high_ratio` is defined
const HIGH_REF_HZ: f64 = 8000.0;

/// What one fractional read of a line (cubic Hermite, `Line::read`) does to `f` Hz, dB, averaged
/// over the fraction (the modulation sweeps it): the tank loses this on every pass, so the line
/// filters give it back.
fn hermite_loss_db(f: f64, sr: f64) -> f64 {
    let w = 2.0 * PI * f / sr;
    let n = 32;
    let mut sum = 0.0;
    for k in 0..n {
        let t = (k as f64 + 0.5) / n as f64;
        // taps at delay i-1, i, i+1, i+2 (Line::read)
        let c = [-0.5 * t * t * t + t * t - 0.5 * t, 1.5 * t * t * t - 2.5 * t * t + 1.0, -1.5 * t * t * t + 2.0 * t * t + 0.5 * t, 0.5 * t * t * t - 0.5 * t * t];
        let (mut re, mut im) = (0.0, 0.0);
        for (j, ck) in c.iter().enumerate() {
            let d = j as f64 - 1.0;
            re += ck * (w * d).cos();
            im -= ck * (w * d).sin();
        }
        sum += 10.0 * (re * re + im * im).log10();
    }
    sum / n as f64
}

/// Modified Bessel function of the first kind, order 0 (Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
    }
    sum
}

/// Runs the reverb at a half or a quarter of the host's rate when that is 88.2 kHz or more: the
/// reverb's constants were fitted at 48 kHz, and its tank (interpolated reads) and tone filters
/// (near Nyquist) lose less top at 96 kHz, so 96 kHz would be several dB brighter above 10 kHz.
/// Down: a linear-phase Kaiser low pass (-6 dB at 0.46 of the core rate's Nyquist x 2, about
/// 22 kHz; 70 dB stopband from about 24 kHz), then every `factor`-th sample; up: zeros between
/// the core samples and the same low pass. Round trip: `len` full-rate samples of delay, taken
/// out of the predelay (Reverb::dec_comp).
#[derive(Clone, Debug, Default)]
struct Decimator {
    factor: usize,
    h: Vec<f64>,
    /// per channel: the last h.len() inputs, written twice (x[i] and x[i + len]) so the window is
    /// one slice; the same for the last core outputs
    x: [Vec<f64>; 2],
    u: [Vec<f64>; 2],
    xpos: usize,
    upos: usize,
    phase: usize,
    /// the next `factor` outputs per channel
    buf: [[f64; 4]; 2],
}

impl Decimator {
    fn new(factor: usize) -> Self {
        if factor <= 1 {
            return Decimator { factor: 1, ..Default::default() };
        }
        let l = 48 * factor + 1;
        let fc = 0.46 / factor as f64;
        let beta = 7.0;
        let mid = (l - 1) as f64 / 2.0;
        let mut h: Vec<f64> = (0..l)
            .map(|i| {
                let t = i as f64 - mid;
                let sinc = if t == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * t).sin() / (PI * t) };
                let r = t / mid;
                sinc * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / bessel_i0(beta)
            })
            .collect();
        let sum: f64 = h.iter().sum();
        for v in h.iter_mut() {
            *v /= sum;
        }
        let k = l.div_ceil(factor);
        Decimator { factor, x: [vec![0.0; 2 * l], vec![0.0; 2 * l]], u: [vec![0.0; 2 * k], vec![0.0; 2 * k]], h, xpos: 0, upos: 0, phase: 0, buf: [[0.0; 4]; 2] }
    }

    /// round trip in full-rate samples
    fn latency(&self) -> usize {
        if self.factor == 1 {
            0
        } else {
            self.h.len()
        }
    }

    fn reset(&mut self) {
        for c in 0..2 {
            self.x[c].iter_mut().for_each(|v| *v = 0.0);
            self.u[c].iter_mut().for_each(|v| *v = 0.0);
        }
        (self.xpos, self.upos, self.phase) = (0, 0, 0);
        self.buf = [[0.0; 4]; 2];
    }

    /// this full-rate sample's output (from the core sample before)
    #[inline]
    fn output(&self) -> [f64; 2] {
        [self.buf[0][self.phase], self.buf[1][self.phase]]
    }

    /// one full-rate input sample; true when a core sample is due (`down`, core, `up`)
    #[inline]
    fn input(&mut self, x: [f64; 2]) -> bool {
        let l = self.h.len();
        for (c, v) in x.iter().enumerate() {
            self.x[c][self.xpos] = *v;
            self.x[c][self.xpos + l] = *v;
        }
        self.xpos = (self.xpos + 1) % l;
        self.phase += 1;
        if self.phase == self.factor {
            self.phase = 0;
            true
        } else {
            false
        }
    }

    #[inline]
    fn down(&self) -> [f64; 2] {
        let l = self.h.len();
        // the window, oldest first (h is symmetric)
        [0, 1].map(|c| self.x[c][self.xpos..self.xpos + l].iter().zip(self.h.iter()).map(|(a, b)| a * b).sum())
    }

    #[inline]
    fn up(&mut self, y: [f64; 2]) {
        let k = self.u[0].len() / 2;
        for (c, v) in y.iter().enumerate() {
            self.u[c][self.upos] = *v;
            self.u[c][self.upos + k] = *v;
        }
        self.upos = (self.upos + 1) % k;
        // the window, oldest first: w[k - 1] is the newest core sample
        let (d, l) = (self.factor, self.h.len());
        for c in 0..2 {
            let w = &self.u[c][self.upos..self.upos + k];
            for p in 0..d {
                let mut acc = 0.0;
                let mut m = 0;
                while p + m * d < l {
                    acc += self.h[p + m * d] * w[k - 1 - m];
                    m += 1;
                }
                let v = acc * d as f64;
                self.buf[c][p] = if v.abs() < TINY { 0.0 } else { v };
            }
        }
    }
}

/// Schroeder allpass with a whole-sample delay.
#[derive(Clone, Debug, Default)]
struct Allpass {
    line: Line,
    len: usize,
}

impl Allpass {
    #[inline]
    fn process(&mut self, g: f64, x: f64) -> f64 {
        let d = self.line.tap(self.len);
        let v = x + g * d;
        let y = d - g * v;
        self.line.push(if v.abs() < TINY { 0.0 } else { v });
        y
    }
}

/// In-place orthonormal 8x8 Hadamard transform.
#[inline]
fn hadamard8(x: &mut [f64; LINES]) {
    let mut h = 1;
    while h < LINES {
        let mut i = 0;
        while i < LINES {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let s = 1.0 / (LINES as f64).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// signs of the input and output vectors of the FDN (different, so the first echoes do not all
/// add in phase)
const IN_SIGN: [f64; LINES] = [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0];
const OUT_SIGN: [f64; LINES] = [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0];

/// One half (one channel's tank).
#[derive(Clone, Debug, Default)]
struct Half {
    lines: Vec<Line>,
    lo: [Shelf; LINES],
    hi: [Shelf; LINES],
    phase: [f64; LINES],
    aps: Vec<Allpass>,
    /// per line, per style: nominal delay in samples
    len: [[f64; LINES]; 2],
    /// per line (control rate): broadband gain, low shelf gain, high shelf gain
    g0: [f64; LINES],
    glo: [f64; LINES],
    ghi: [f64; LINES],
    /// early taps per style (samples, linear gain)
    er: [Vec<(f64, f64)>; 2],
    /// injection taps per style (samples, gain)
    inj: [Vec<(f64, f64)>; 2],
}

/// The early reflections are smeared over a few samples in Pro-R 2 (a lowpass): ours go through
/// a one-pole lowpass at this frequency.
const ER_SMEAR_HZ: f64 = 9000.0;

pub struct Reverb {
    tuning: Tuning,
    values: [f64; N_PARAMS],
    /// the core rate (the host's, or a half / quarter of it: Decimator)
    sr: f64,
    /// the host's rate
    full_sr: f64,
    dec: Decimator,
    /// the decimator's round trip in core samples, taken out of the predelay
    dec_comp: f64,
    er_lp_g: f64,
    channels: usize,
    // smoothed controls
    style: Smoother,
    decay: Smoother,
    predelay: Smoother,
    distance: Smoother,
    bright: Smoother,
    width: Smoother,
    lowcut: Smoother,
    highcut: Smoother,
    duck_amt: Smoother,
    mix: Smoother,
    out: Smoother,
    // audio state
    pre: [Line; 2],
    halves: [Half; 2],
    er_lp: [Shelf; 2],
    er_g: f64,
    tone: [[Biquad; TONE]; 2],
    tone_c: [Coefs; TONE],
    /// the tone coefficients in use, gliding to tone_c sample by sample
    tone_cur: [Coefs; TONE],
    tone_inc: [Coefs; TONE],
    cut: [[Svf; 3]; 2],
    cut_c: [SvfCoefs; 3],
    cut_on: [bool; 2],
    // control-rate values
    late_g: f64,
    direct_g: f64,
    diff_mix: f64,
    mod_depth: [f64; 2],
    mod_inc: [[f64; LINES]; 2],
    g_lo_coef: f64,
    g_hi_coef: f64,
    pre_samples: f64,
    size: f64,
    size_target: f64,
    /// core samples since the input was last above QUIET
    quiet: u64,
    /// hermite_loss_db at 8 kHz for the running rate
    interp_loss_db: f64,
    interp_loss_1k_db: f64,
    /// values that glide sample by sample between two control points: [predelay samples, size,
    /// style, er gain, late gain, direct gain, low cut on, high cut on] and their steps
    ramp: [f64; RAMP],
    ramp_inc: [f64; RAMP],
    // ducking
    duck_env: f64,
    duck_det: f64,
    duck_att: f64,
    duck_rel: f64,
    duck_db: f64,
    n: u64,
    // statistics
    stats: Stats,
}

#[derive(Clone, Debug, Default)]
struct Stats {
    samples: u64,
    dry_e: f64,
    wet_e: f64,
    in_e: f64,
    in0_e: f64,
    wet0_e: f64,
    dry_band: [f64; 3],
    wet_band: [f64; 3],
    band_state: [[Biquad; 2]; 2],
    duck_sum: f64,
    duck_max: f64,
    wet_env: f64,
    wet_env_max: f64,
    dry_env: f64,
}

/// bands of the report's tone against the dry signal: below 250 Hz, above 6 kHz
const LOW_BAND_HZ: f64 = 250.0;
const HIGH_BAND_HZ: f64 = 6000.0;

impl Reverb {
    pub fn new() -> Self {
        Self::with_tuning(Tuning::default())
    }

    /// For the fitting tools: the same module with other constants.
    pub fn with_tuning(tuning: Tuning) -> Self {
        let sm = |v: f64, snap: f64| Smoother::new(v, 0.05, 48000.0, snap);
        let mut r = Reverb {
            tuning,
            values: [0.0; N_PARAMS],
            sr: 0.0,
            full_sr: 0.0,
            dec: Decimator::new(1),
            dec_comp: 0.0,
            er_lp_g: 0.0,
            channels: 0,
            style: sm(0.0, 1e-4),
            decay: sm(1.0, 1e-5),
            predelay: sm(0.0, 1e-4),
            distance: sm(0.0, 1e-3),
            bright: sm(0.0, 1e-3),
            width: sm(100.0, 1e-3),
            lowcut: sm(LOWCUT_OFF.ln(), 1e-5),
            highcut: sm(HIGHCUT_OFF.ln(), 1e-5),
            duck_amt: sm(0.0, 1e-4),
            mix: sm(0.0, 1e-6),
            out: sm(1.0, 1e-6),
            pre: [Line::default(), Line::default()],
            halves: [Half::default(), Half::default()],
            er_lp: [Shelf::default(); 2],
            er_g: 0.0,
            tone: [[Biquad::default(); TONE]; 2],
            tone_c: [Coefs::IDENTITY; TONE],
            tone_cur: [Coefs::IDENTITY; TONE],
            tone_inc: [ZERO; TONE],
            cut: [[Svf::default(); 3]; 2],
            cut_c: [SvfCoefs::IDENTITY; 3],
            cut_on: [false; 2],
            late_g: 0.0,
            direct_g: 0.0,
            diff_mix: 0.0,
            mod_depth: [0.0; 2],
            mod_inc: [[0.0; LINES]; 2],
            g_lo_coef: 0.0,
            g_hi_coef: 0.0,
            pre_samples: 0.0,
            size: 1.0,
            size_target: 1.0,
            quiet: 0,
            interp_loss_db: 0.0,
            interp_loss_1k_db: 0.0,
            ramp: [0.0; RAMP],
            ramp_inc: [0.0; RAMP],
            duck_env: 0.0,
            duck_det: 0.0,
            duck_att: 0.0,
            duck_rel: 0.0,
            duck_db: 0.0,
            n: 0,
            stats: Stats::default(),
        };
        for (i, s) in r.params().iter().enumerate() {
            r.set(i, s.quantize(s.default));
        }
        r
    }

    fn smoothers(&mut self) -> [&mut Smoother; N_PARAMS] {
        [
            &mut self.style,
            &mut self.decay,
            &mut self.predelay,
            &mut self.distance,
            &mut self.bright,
            &mut self.width,
            &mut self.lowcut,
            &mut self.highcut,
            &mut self.duck_amt,
            &mut self.mix,
            &mut self.out,
        ]
    }

    /// What a parameter value means to its smoother.
    fn target(index: usize, v: f64) -> f64 {
        match index {
            P_LOWCUT | P_HIGHCUT => v.ln(),
            P_OUT => db_to_lin(v),
            P_MIX => v / 100.0,
            _ => v,
        }
    }

    /// T60 (s) at `f` for the current controls: the design (what the line filters are set to).
    fn t60_at(&self, f: f64) -> f64 {
        let h = &self.halves[0];
        // average the per-line attenuation over the lines of half A
        let mut db = 0.0;
        let mut d = 0.0;
        let loss = hermite_loss_db(f, self.sr);
        for i in 0..LINES {
            let lo_db = 20.0 * h.glo[i].log10();
            let hi_db = 20.0 * h.ghi[i].log10();
            let a = loss + 20.0 * h.g0[i].log10() + shelf_db(false, self.tuning_lo_hz(), lo_db, f, self.sr) + shelf_db(true, self.tuning_hi_hz(), hi_db, f, self.sr);
            db += a;
            d += self.cur_len(0, i) / self.sr;
        }
        if db >= 0.0 {
            return f64::INFINITY;
        }
        -60.0 * d / db
    }

    fn lerp(&self, f: impl Fn(&Style) -> f64) -> f64 {
        let s = self.style.value();
        f(&self.tuning.styles[0]) * (1.0 - s) + f(&self.tuning.styles[1]) * s
    }

    fn tuning_lo_hz(&self) -> f64 {
        self.lerp(|s| s.low_hz)
    }
    fn tuning_hi_hz(&self) -> f64 {
        self.lerp(|s| s.high_hz)
    }
    fn cur_len(&self, half: usize, i: usize) -> f64 {
        let s = self.style.value();
        let h = &self.halves[half];
        (h.len[0][i] * (1.0 - s) + h.len[1][i] * s) * self.size
    }

    /// Recompute every coefficient from the (smoothed) controls.
    fn control(&mut self) {
        let sr = self.sr;
        let s = self.style.value();
        let dist = self.distance.value() / 100.0;
        let bright = self.bright.value() / 100.0;
        let lerp = |f: &dyn Fn(&Style) -> f64| f(&self.tuning.styles[0]) * (1.0 - s) + f(&self.tuning.styles[1]) * s;
        let near = lerp(&|t| t.decay_near);
        let far_ = lerp(&|t| t.decay_far);
        let dist_ratio = 1.0 + (dist - 0.3) * if dist < 0.3 { near } else { far_ };
        let decay = (self.decay.value() * dist_ratio.max(0.2)).max(0.05);
        // The room size (every line's length) follows the decay. Shortening the lines while a tail
        // rings raises its pitch: every pass through a line shifts it by that line's rate of
        // change, so a tail component's pitch moves as ln(size) does, whatever the line. While
        // there may be a tail the size moves at SIZE_CENTS_PER_S; once the input has been below
        // QUIET long enough for the tail to be gone (4 x decay) it jumps. The decay itself is
        // exact all the time (the gains follow the lengths as they are).
        self.size_target = (decay / 0.6).powf(lerp(&|t| t.size_exp)).clamp(1.0 / MAX_SIZE, MAX_SIZE);
        if self.n == 0 || self.quiet as f64 > (4.0 * decay + 0.2) * sr {
            self.size = self.size_target;
        } else if self.size != self.size_target {
            let step = SIZE_CENTS_PER_S / 1200.0 * std::f64::consts::LN_2 * CONTROL as f64 / sr;
            self.size *= (self.size_target / self.size).ln().clamp(-step, step).exp();
            if (self.size / self.size_target - 1.0).abs() < 1e-9 {
                self.size = self.size_target;
            }
        }
        let low_ratio = (lerp(&|t| t.low_ratio) * decay.powf(lerp(&|t| t.low_exp))).clamp(0.1, 4.0);
        let high_ratio = (lerp(&|t| t.high_ratio) + bright * lerp(&|t| t.high_bright) + dist * lerp(&|t| t.high_dist)).clamp(0.1, 2.0);
        let low_hz = lerp(&|t| t.low_hz);
        self.g_lo_coef = one_pole(low_hz, sr);
        let hi_hz = lerp(&|t| t.high_hz);
        self.g_hi_coef = one_pole(hi_hz, sr);
        for half in 0..2 {
            for i in 0..LINES {
                let d = self.cur_len(half, i) / sr;
                let a_mid = -60.0 * d / decay; // dB per pass at 1 kHz
                let lo_db = a_mid * (1.0 / low_ratio - 1.0);
                // the HF decay wanted at 8 kHz, plus what the fractional reads take; never a loop gain
                // over -0.05 dB at any frequency (the shelf tops out at its gain)
                let want = a_mid * (1.0 / high_ratio - 1.0) - self.interp_loss_db;
                let hi_db = hi_shelf_for(want, hi_hz, sr).min(-a_mid - 0.05);
                // the broadband gain makes the decay at exactly 1 kHz the knob's (the shelves and the
                // reads also act there); loop gain at DC and at the top stays under -0.02 dB
                let at_1k = shelf_db(false, low_hz, lo_db, 1000.0, sr) + shelf_db(true, hi_hz, hi_db, 1000.0, sr) + self.interp_loss_1k_db;
                let g0_db = (a_mid - at_1k).min(-0.02 - lo_db.max(0.0)).min(-0.02 - hi_db.max(0.0));
                let h = &mut self.halves[half];
                h.g0[i] = db_to_lin(g0_db);
                h.glo[i] = db_to_lin(lo_db);
                h.ghi[i] = db_to_lin(hi_db);
            }
        }
        // late level: normalized against the decay (an FDN's energy grows with its decay)
        let late_db = lerp(&|t| t.late_db) + lerp(&|t| t.late_per_oct_db) * decay.log2() + dist * lerp(&|t| t.late_dist_db) + dist * dist * lerp(&|t| t.late_dist2_db);
        // the knob tables (dB on the whole wet level)
        let lvl = lerp(&|t| interp(&BRIGHT_PTS, &t.lvl_bright_tab, bright * 100.0) + interp(&DIST_PTS, &t.lvl_dist_tab, dist * 100.0));
        self.late_g = db_to_lin(late_db + lvl);
        let far = ((dist - 0.4) / 0.6).max(0.0);
        self.er_g = db_to_lin(lerp(&|t| t.er_db + dist * t.er_dist_db + far * t.er_far_db) + lvl);
        self.direct_g = db_to_lin(lerp(&|t| t.direct_db + dist * t.direct_dist_db) + lvl);
        self.diff_mix = lerp(&|t| t.diffusion).clamp(0.0, 1.0);
        for st in 0..2 {
            self.mod_depth[st] = self.tuning.styles[st].mod_ms * 0.001 * sr;
            for i in 0..LINES {
                self.mod_inc[st][i] = self.tuning.styles[st].mod_hz[i] / sr;
            }
        }
        // tone
        for b in 0..GEQ {
            self.tone_c[b] = Coefs::peak(GEQ_HZ[b], GEQ_Q, lerp(&|t| t.geq_db[b]), sr);
        }
        let hs = Coefs::high_shelf(lerp(&|t| t.hs_hz), 0.7, lerp(&|t| t.hs_db + bright * t.hs_bright_db + dist * t.hs_dist_db + interp(&BRIGHT_PTS, &t.hs_bright_tab, bright * 100.0) + interp(&DIST_PTS, &t.hs_dist_tab, dist * 100.0)), sr);
        let air = Coefs::high_shelf(lerp(&|t| t.air_hz), 0.7, lerp(&|t| t.air_db + dist * t.air_dist_db), sr);
        self.tone_c[GEQ] = hs;
        self.tone_c[GEQ + 1] = air;
        // the bright low pass, blended with a wire by style (a convex blend of two stable sections is stable)
        let mut lp = Coefs::IDENTITY;
        for (st, w) in [(0usize, 1.0 - s), (1usize, s)] {
            let t = &self.tuning.styles[st];
            let w = w * t.bright_lp.clamp(0.0, 1.0);
            if w > 0.0 {
                let c = &t.lp_log2;
                let oct = if bright < 0.0 { c[0] + c[1] * bright + c[2] * bright * bright } else { c[0] + c[3] * bright };
                let k = Coefs::lowpass(2f64.powf(oct).clamp(20.0, 0.45 * sr), std::f64::consts::FRAC_1_SQRT_2, sr);
                lp.b0 += w * (k.b0 - 1.0);
                lp.b1 += w * k.b1;
                lp.b2 += w * k.b2;
                lp.a1 += w * k.a1;
                lp.a2 += w * k.a2;
            }
        }
        self.tone_c[GEQ + 2] = lp;
        // below 48 kHz: put back the top the rate takes (Style::rate_fix_db)
        let below = ((sr / 48000.0).log2() / (44100.0f64 / 48000.0).log2()).clamp(0.0, 1.0);
        self.tone_c[GEQ + 3] = Coefs::high_shelf(lerp(&|t| t.rate_fix_hz).min(0.45 * sr), 0.7, below * lerp(&|t| t.rate_fix_db), sr);
        // wet filters: low cut 24 dB/oct (two Butterworth sections), high cut 12 dB/oct
        let lc = self.lowcut.value().exp();
        let hc = self.highcut.value().exp();
        self.cut_on = [lc > LOWCUT_OFF * 1.0001, hc < HIGHCUT_OFF * 0.9999];
        // state-variable filters (they take a moving corner without transients); they always run,
        // off is a crossfade to the unfiltered signal (process)
        self.cut_c = [
            SvfCoefs::new(Shape::Highpass, lc, 0.541_196_100_146_197, 0.0, sr),
            SvfCoefs::new(Shape::Highpass, lc, 1.306_562_964_876_377, 0.0, sr),
            SvfCoefs::new(Shape::Lowpass, hc.min(0.45 * sr), std::f64::consts::FRAC_1_SQRT_2, 0.0, sr),
        ];
        self.pre_samples = self.predelay.value() * 0.001 * sr;
    }

    fn ramp_targets(&self) -> [f64; RAMP] {
        let on = |b: bool| if b { 1.0 } else { 0.0 };
        [self.pre_samples, self.size, self.style.value(), self.er_g, self.late_g, self.direct_g, on(self.cut_on[0]), on(self.cut_on[1])]
    }

    fn settled(&self) -> bool {
        [&self.style, &self.decay, &self.predelay, &self.distance, &self.bright, &self.lowcut, &self.highcut].iter().all(|s| s.is_settled()) && self.size == self.size_target
    }
}

impl Reverb {
    /// One sample of the reverb at the core rate (`self.sr`): the wet signal after width and the
    /// wet filters, before ducking and mix.
    #[inline]
    fn core(&mut self, xin: [f64; 2]) -> [f64; 2] {
        self.quiet = if xin[0].abs().max(xin[1].abs()) < QUIET { self.quiet.saturating_add(1) } else { 0 };
        if self.n % CONTROL == 0 && (self.n == 0 || !self.settled()) {
            for s in [&mut self.style, &mut self.decay, &mut self.predelay, &mut self.distance, &mut self.bright, &mut self.lowcut, &mut self.highcut] {
                for _ in 0..CONTROL {
                    s.next();
                }
            }
            self.control();
            let target = self.ramp_targets();
            let k = 1.0 / CONTROL as f64;
            for (b, t) in self.tone_c.iter().enumerate() {
                let c = if self.n == 0 { *t } else { self.tone_cur[b] };
                self.tone_cur[b] = c;
                self.tone_inc[b] = Coefs { b0: (t.b0 - c.b0) * k, b1: (t.b1 - c.b1) * k, b2: (t.b2 - c.b2) * k, a1: (t.a1 - c.a1) * k, a2: (t.a2 - c.a2) * k };
            }
            for r in 0..RAMP {
                if self.n == 0 {
                    self.ramp[r] = target[r];
                    self.ramp_inc[r] = 0.0;
                } else {
                    self.ramp_inc[r] = (target[r] - self.ramp[r]) / CONTROL as f64;
                }
            }
        } else if self.n % CONTROL == 0 {
            // settled: the ramps ended on their targets
            self.ramp_inc = [0.0; RAMP];
            self.tone_inc = [ZERO; TONE];
            self.tone_cur = self.tone_c;
            self.ramp = self.ramp_targets();
        }
        self.n += 1;
        for r in 0..RAMP {
            self.ramp[r] += self.ramp_inc[r];
        }
        for (c, d) in self.tone_cur.iter_mut().zip(self.tone_inc.iter()) {
            c.b0 += d.b0;
            c.b1 += d.b1;
            c.b2 += d.b2;
            c.a1 += d.a1;
            c.a2 += d.a2;
        }
        let [pd, size, s, er_g, late_g, direct_g, _, hc_on] = self.ramp;
        let pd = pd - self.dec_comp;
        let width = self.width.next() / 100.0;
        // predelay
        for c in 0..2 {
            self.pre[c].push(xin[c]);
        }
        let mut wet = [0.0f64; 2];
        for c in 0..2 {
            // early reflections and the FDN's injection: taps behind the predelay, crossfaded by style
            let (mut er, mut inj) = (0.0, 0.0);
            for (st, w) in [(0usize, 1.0 - s), (1usize, s)] {
                if w > 0.0 {
                    for &(d, g) in self.halves[c].er[st].iter() {
                        er += w * g * read_pre(&self.pre[c], (pd + d).max(0.0));
                    }
                    for &(d, g) in self.halves[c].inj[st].iter() {
                        inj += w * g * read_pre(&self.pre[c], (pd + d).max(0.0));
                    }
                }
            }
            let er = self.er_lp[c].lp(self.er_lp_g, er);
            // diffuser
            let h = &mut self.halves[c];
            let mut d = inj;
            let apg = self.tuning.styles[1].ap_g;
            for a in h.aps.iter_mut() {
                d = a.process(apg, d);
            }
            let fin = self.diff_mix * d + (1.0 - self.diff_mix) * inj;
            // the tank
            let mut z = [0.0f64; LINES];
            let depth = self.mod_depth[0] * (1.0 - s) + self.mod_depth[1] * s;
            for i in 0..LINES {
                let len = (h.len[0][i] * (1.0 - s) + h.len[1][i] * s) * size;
                let m = (2.0 * PI * h.phase[i]).sin();
                h.phase[i] += self.mod_inc[0][i] * (1.0 - s) + self.mod_inc[1][i] * s;
                if h.phase[i] >= 1.0 {
                    h.phase[i] -= 1.0;
                }
                let y = h.lines[i].read(len + depth * m);
                let y = h.lo[i].low(self.g_lo_coef, h.glo[i], y);
                let y = h.hi[i].high(self.g_hi_coef, h.ghi[i], y);
                z[i] = h.g0[i] * y;
            }
            let mut late = 0.0;
            for i in 0..LINES {
                late += OUT_SIGN[i] * z[i];
            }
            hadamard8(&mut z);
            let inj = fin / (LINES as f64).sqrt();
            for i in 0..LINES {
                let v = z[i] + IN_SIGN[i] * inj;
                h.lines[i].push(if v.abs() < TINY { 0.0 } else { v });
                h.lo[i].flush();
                h.hi[i].flush();
            }
            let mut w = er_g * er + direct_g * d + late_g * late / (LINES as f64).sqrt();
            for (b, c_) in self.tone[c].iter_mut().zip(self.tone_cur.iter()) {
                w = b.process(c_, w);
            }
            wet[c] = w;
        }
        // width (mid / side)
        let (m, sd) = (0.5 * (wet[0] + wet[1]), 0.5 * (wet[0] - wet[1]) * width);
        wet = [m + sd, m - sd];
        for c in 0..2 {
            let mut w = wet[c];
            let hp = self.cut[c][0].process(&self.cut_c[0], w);
            let hp = self.cut[c][1].process(&self.cut_c[1], hp);
            // the low cut is never switched off: at 20 Hz it only takes out subsonics (a switch
            // between its output and the input would click: their phases differ)
            w = hp;
            let lp = self.cut[c][2].process(&self.cut_c[2], w);
            w += (lp - w) * hc_on;
            wet[c] = if w.abs() < TINY { 0.0 } else { w };
        }
        wet
    }
}

impl Default for Reverb {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Reverb {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "reverb", name: "Reverb", summary: "plate / room reverb behind a vocal (the Pro-R 2 slot)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::choice("style", "Style", &["modern", "plate"], 0)
                .help("modern: sparse early reflections, then a smooth tail (Pro-R 2's default style, what the chains used); plate: dense from the first millisecond, darker top"),
            ParamSpec::log("decay", "Decay", "s", 0.2, 10.0, 0.59, 0.01).help("RT60 at 1 kHz at distance 30 % (lows ~1.25 x longer in modern). Pro-R 2 Space S: modern 0.85 x S, plate see the manual. The room size follows: at once in silence, at 60 cents/s of pitch bend while a tail rings"),
            ParamSpec::float("predelay", "Predelay", "ms", 0.0, MAX_PREDELAY_MS, 15.0, 0.1).help("delay before the reverb, as Pro-R 2's knob (modern adds its own 6.6 ms gap before the first reflection)"),
            ParamSpec::float("distance", "Distance", "%", 0.0, 100.0, 30.0, 0.1).help("Pro-R 2's Distance as it is: 0 = close (wet -3.7 dB, early reflections strong), 30 = -9.6 dB, 55 = -12 dB (reflections nearly gone), 100 = far (-15.2 dB, top 6 dB darker); modern, impulse, see the manual"),
            ParamSpec::float("bright", "Brightness", "%", -100.0, 100.0, -25.0, 0.1).help("Pro-R 2's Brightness as it is: 8 kHz against 1 kHz, relative to -25: -100 = -8.3 dB, 0 = +4.0, +50 = +7.9 (modern); plate: a low pass at about 300 Hz (-100) .. 15 kHz (+50); see the manual"),
            ParamSpec::float("width", "Width", "%", 0.0, 150.0, 100.0, 0.1).help("0 = mono tail, 100 = left and right tails uncorrelated, above 100 wider (anti-correlated)"),
            ParamSpec::log("lowcut", "Low cut", "Hz", LOWCUT_OFF, 2000.0, LOWCUT_OFF, 1.0).help("24 dB/oct high-pass on the wet signal; at 20 it only takes out subsonics (never bypassed)"),
            ParamSpec::log("highcut", "High cut", "Hz", 1000.0, HIGHCUT_OFF, HIGHCUT_OFF, 1.0).help("12 dB/oct low-pass on the wet signal; 20000 = off"),
            ParamSpec::float("duck", "Ducking", "dB", 0.0, 24.0, 0.0, 0.1).help("lower the wet while the input is loud: this many dB at 0 dBFS RMS, linear in dB of level to none at -38 dBFS (74 % at -10, half at -19); 5 ms level, 12 ms in, 110 ms out; = Pro-R 2's Ducking; 0 = off"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 6.0, 0.1).help("equal-power dry/wet: 6 % = dry -0.04 dB, wet -20.5 dB; 100 = wet only (a send)"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        // the core runs at 44.1 / 48 kHz-like rates (Decimator)
        let factor = if sample_rate >= 176_000.0 {
            4
        } else if sample_rate >= 88_000.0 {
            2
        } else {
            1
        };
        self.full_sr = sample_rate;
        self.sr = sample_rate / factor as f64;
        self.dec = Decimator::new(factor);
        // whole core samples: a fractional shift would move every tap's fraction, and the
        // interpolation's loss of top with it (half a host sample of onset is left)
        self.dec_comp = (self.dec.latency() / factor) as f64;
        self.channels = channels.clamp(1, 2);
        let sr = self.sr;
        self.interp_loss_db = hermite_loss_db(HIGH_REF_HZ, sr);
        self.interp_loss_1k_db = hermite_loss_db(1000.0, sr);
        self.er_lp_g = one_pole(ER_SMEAR_HZ, sr);
        let ms = |x: f64| x * 0.001 * sr;
        let max_er = self.tuning.styles.iter().flat_map(|s| s.er_l.iter().chain(&s.er_r).chain(&s.inject)).fold(0.0f64, |m, t| m.max(t.0)) * 1.07;
        for c in 0..2 {
            self.pre[c] = Line::new((ms(MAX_PREDELAY_MS + max_er) + 8.0) as usize);
        }
        for (half, h) in self.halves.iter_mut().enumerate() {
            let max_len = self.tuning.styles.iter().flat_map(|s| s.lines_a.iter().chain(&s.lines_b)).fold(0.0f64, |m, v| m.max(*v));
            let max_mod = self.tuning.styles.iter().fold(0.0f64, |m, s| m.max(s.mod_ms));
            h.lines = (0..LINES).map(|_| Line::new((ms(max_len * MAX_SIZE + max_mod) + 8.0) as usize)).collect();
            for st in 0..2 {
                let t = &self.tuning.styles[st];
                let lens = if half == 0 { &t.lines_a } else { &t.lines_b };
                for i in 0..LINES {
                    h.len[st][i] = ms(lens[i]).max(4.0 + ms(t.mod_ms));
                }
                let taps = if half == 0 { &t.er_l } else { &t.er_r };
                h.er[st] = taps.iter().map(|(t_ms, g)| (ms(*t_ms), *g)).collect();
                // the right half's injection times are 7 % longer (two different build-ups)
                let norm = t.inject.iter().map(|(_, g)| g * g).sum::<f64>().sqrt().max(1e-12);
                h.inj[st] = t.inject.iter().map(|(t_ms, g)| (ms(*t_ms) * if half == 0 { 1.0 } else { 1.07 }, g / norm)).collect();
            }
            // the diffuser: slightly different lengths per channel
            let t = &self.tuning.styles[1];
            h.aps = (0..AP)
                .map(|k| {
                    let len = (ms(t.ap_ms[k] * if half == 0 { 1.0 } else { 1.13 })).round().max(1.0) as usize;
                    Allpass { line: Line::new(len + 1), len }
                })
                .collect();
        }
        for (k, s) in self.smoothers().into_iter().enumerate() {
            // the core's controls step at the core rate, ducking, mix and output at the host's
            s.set_time(if k == P_PREDELAY { 0.08 } else { 0.03 }, if k >= P_DUCK { sample_rate } else { sr });
        }
        // ducking ballistics (fitted to Pro-R 2, see NOTES)
        self.duck_det = tau_coef(DUCK_DETECT_S, sample_rate);
        self.duck_att = tau_coef(DUCK_ATTACK_S, sample_rate);
        self.duck_rel = tau_coef(DUCK_RELEASE_S, sample_rate);
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        if index >= N_PARAMS {
            return;
        }
        self.values[index] = value;
        let t = Self::target(index, value);
        let now = self.sr == 0.0;
        let s = &mut self.smoothers()[index];
        s.set_target(t);
        if now {
            s.set_now(t);
        }
    }

    fn reset(&mut self) {
        for i in 0..N_PARAMS {
            let t = Self::target(i, self.values[i]);
            self.smoothers()[i].set_now(t);
        }
        for p in self.pre.iter_mut() {
            p.reset();
        }
        for h in self.halves.iter_mut() {
            for l in h.lines.iter_mut() {
                l.reset();
            }
            h.lo = [Shelf::default(); LINES];
            h.hi = [Shelf::default(); LINES];
            for (i, p) in h.phase.iter_mut().enumerate() {
                *p = i as f64 / LINES as f64;
            }
            for a in h.aps.iter_mut() {
                a.line.reset();
            }
        }
        self.er_lp = [Shelf::default(); 2];
        self.dec.reset();
        self.quiet = 0;
        self.tone = [[Biquad::default(); TONE]; 2];
        self.cut = [[Svf::default(); 3]; 2];
        self.duck_env = 0.0;
        self.duck_db = 0.0;
        self.n = 0;
        if self.sr > 0.0 {
            self.control();
        }
        self.clear_report();
        self.stats.band_state = Default::default();
        self.stats.wet_env = 0.0;
        self.stats.dry_env = 0.0;
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let chans = self.channels.min(io.len());
        let sr = self.full_sr;
        let band_lo = Coefs::lowpass(LOW_BAND_HZ, std::f64::consts::FRAC_1_SQRT_2, sr);
        let band_hi = Coefs::highpass(HIGH_BAND_HZ, std::f64::consts::FRAC_1_SQRT_2, sr);
        let env_c = tau_coef(0.05, sr);
        for k in 0..n {
            let duck_amt = self.duck_amt.next();
            let mix = self.mix.next();
            let out = self.out.next();
            let xin = [io[0][k] as f64, if chans == 2 { io[1][k] as f64 } else { io[0][k] as f64 }];
            let wet = if self.dec.factor == 1 {
                self.core(xin)
            } else {
                let w = self.dec.output();
                if self.dec.input(xin) {
                    let x = self.dec.down();
                    let y = self.core(x);
                    self.dec.up(y);
                }
                w
            };
            // ducking: the dry input's power (5 ms) -> reduction in dB -> attack / release glide
            let lvl = 0.5 * (xin[0] * xin[0] + xin[1] * xin[1]);
            self.duck_env += (lvl - self.duck_env) * self.duck_det;
            if self.duck_env < 1e-30 {
                self.duck_env = 0.0;
            }
            let target = duck_curve(duck_amt, pow_to_db(self.duck_env));
            let c = if target > self.duck_db { self.duck_att } else { self.duck_rel };
            self.duck_db += (target - self.duck_db) * c;
            if self.duck_db < 1e-9 {
                self.duck_db = 0.0;
            }
            let red_db = self.duck_db;
            let dg = if red_db > 0.0 { db_to_lin(-red_db) } else { 1.0 };
            // equal power; exactly 1 / 0 at the ends (mix 0 must be the input itself)
            let (gd, gw) = if mix >= 1.0 { (0.0, 1.0) } else if mix <= 0.0 { (1.0, 0.0) } else { ((FRAC_PI_2 * mix).cos(), (FRAC_PI_2 * mix).sin()) };
            for c in 0..chans {
                let dry = gd * xin[c];
                let w = gw * dg * wet[c];
                io[c][k] = ((dry + w) * out) as f32;
                self.stats.push_sample(c, xin[c], dry, w, &band_lo, &band_hi);
            }
            self.stats.duck_sum += red_db;
            self.stats.duck_max = self.stats.duck_max.max(red_db);
            self.stats.samples += 1;
            // tail at the end of the input
            let wl = gw * gw * dg * dg * (wet[0] * wet[0] + if chans == 2 { wet[1] * wet[1] } else { 0.0 });
            let dl = gd * gd * (xin[0] * xin[0] + if chans == 2 { xin[1] * xin[1] } else { 0.0 });
            self.stats.wet_env += (wl - self.stats.wet_env) * env_c;
            self.stats.dry_env += (dl - self.stats.dry_env) * env_c;
            if self.stats.wet_env < 1e-30 {
                self.stats.wet_env = 0.0;
            }
            if self.stats.dry_env < 1e-30 {
                self.stats.dry_env = 0.0;
            }
            self.stats.wet_env_max = self.stats.wet_env_max.max(self.stats.wet_env);
        }
    }

    fn clear_report(&mut self) {
        let keep = (self.stats.band_state, self.stats.wet_env, self.stats.dry_env);
        self.stats = Stats::default();
        (self.stats.band_state, self.stats.wet_env, self.stats.dry_env) = keep;
    }

    fn report(&self) -> Value {
        let st = &self.stats;
        if st.samples == 0 || self.sr == 0.0 {
            return json!({});
        }
        let rel = |a: f64, b: f64| if a > 0.0 && b > 0.0 { round_to(10.0 * (a / b).log10(), 2) } else { -200.0 };
        let wet_vs_dry = if st.dry_e > 0.0 { json!(rel(st.wet_e, st.dry_e)) } else { Value::Null };
        let wet_vs_input = rel(st.wet_e, st.in_e);
        // the wet signal's share of low / high energy against the dry signal's (+ = muddier / hissier than the dry)
        let low = if st.wet0_e > 0.0 && st.in0_e > 0.0 { rel(st.wet_band[0] / st.wet0_e, st.dry_band[0] / st.in0_e) } else { 0.0 };
        let high = if st.wet0_e > 0.0 && st.in0_e > 0.0 { rel(st.wet_band[2] / st.wet0_e, st.dry_band[2] / st.in0_e) } else { 0.0 };
        // whole dB: the value depends on where the render stops (a host runs a few more samples
        // through than the file has), and it is read against -60 dB
        let end_db = if st.wet_env_max > 0.0 { pow_to_db(st.wet_env / st.wet_env_max).round().max(-200.0) } else { -200.0 };
        json!({
            "wet_vs_dry_db": wet_vs_dry,
            "wet_vs_input_db": wet_vs_input,
            "decay_s": {"125": round_to(self.t60_at(125.0), 3), "1k": round_to(self.t60_at(1000.0), 3), "8k": round_to(self.t60_at(8000.0), 3)},
            "tail_tone_vs_dry_db": {"low_250": low, "high_6k": high},
            "duck_db": {"mean": round_to(st.duck_sum / st.samples as f64, 2), "max": round_to(st.duck_max, 2)},
            "tail_at_end_db": end_db,
            "tail_cut": end_db > -60.0 && st.wet_env_max > 0.0,
        })
    }
}

impl Stats {
    #[inline]
    fn push_sample(&mut self, c: usize, x: f64, dry: f64, wet: f64, lo: &Coefs, hi: &Coefs) {
        self.in_e += x * x;
        self.dry_e += dry * dry;
        self.wet_e += wet * wet;
        if c == 0 {
            self.in0_e += x * x;
            self.wet0_e += wet * wet;
            let dlo = self.band_state[0][0].process(lo, x);
            let dhi = self.band_state[0][1].process(hi, x);
            let wlo = self.band_state[1][0].process(lo, wet);
            let whi = self.band_state[1][1].process(hi, wet);
            self.dry_band[0] += dlo * dlo;
            self.dry_band[2] += dhi * dhi;
            self.wet_band[0] += wlo * wlo;
            self.wet_band[2] += whi * whi;
        }
    }
}

#[inline]
fn read_pre(line: &Line, d: f64) -> f64 {
    if d < 2.0 {
        // short predelay: whole samples (0 = the current input, pushed already)
        line.tap(d.round() as usize + 1)
    } else {
        line.read(d + 1.0)
    }
}

/// Ducking (fitted to Pro-R 2's Ducking, see NOTES): the reduction is `amount` dB for an input at
/// 0 dBFS RMS, falls linearly in dB of input level to nothing at -38 dBFS (half of it at -19); the
/// level is the mean square of the two channels over 5 ms, the reduction glides in with 12 ms and
/// out with 110 ms.
pub const DUCK_DETECT_S: f64 = 0.005;
pub const DUCK_ATTACK_S: f64 = 0.012;
pub const DUCK_RELEASE_S: f64 = 0.11;
pub const DUCK_FLOOR_DB: f64 = -38.0;

#[inline]
fn duck_curve(amount: f64, level_db: f64) -> f64 {
    if amount <= 0.0 {
        return 0.0;
    }
    amount * ((level_db - DUCK_FLOOR_DB) / -DUCK_FLOOR_DB).max(0.0)
}
