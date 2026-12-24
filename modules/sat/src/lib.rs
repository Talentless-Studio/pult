//! Pult Sat: tape and tube saturation (the FabFilter Saturn 2 slot: "Warm Tape" on the main voice
//! chain, "Warm Tube" on leads and parallel dirt buses).
//!
//! Signal flow per channel (the structure was measured on Saturn 2, see NOTES.md):
//!
//! ```text
//! x --+--> E (style EQ, base rate) --> [ 8x: v = c * T(g * u);  w = C(v) ] --> (tube: DC block) --> * wet --+
//!     |                                                                                                    * mix --> * out -> y
//!     +--> delay (latency) --------------------------------------------------------------------> * (1 - mix) -+
//! ```
//!
//! - `E`: the style's fixed tone (Saturn's, fitted: a low bump around 50 Hz, a small peak at
//!   1.2 kHz, a lift towards 15 kHz, a steep cut above 18 kHz; +1.9 dB at 1 kHz for tape). It is
//!   part of the wet signal even with no drive, as in Saturn.
//! - `g` = `drive` (dB) into the style's non-linearity `T`, `c` = the output compensation: -drive
//!   up to ~12 dB of drive, then easing off to a limit (Saturn does the same: at high drive the
//!   small-signal level rises).
//! - `C`: the output clipper every style ends in, v - 4/27 v^3 (+-1 from |v| = 1.5): this is what
//!   makes a drive-0 signal saturate at full scale, exactly as Saturn does.
//! - tape: `T` is a cubic soft clipper (odd harmonics only). tube: a biased hard knee plus a
//!   saturating square term (2nd harmonic growing 1 dB per dB of drive), then a 1.5 Hz DC blocker.
//! - the non-linear part runs at ~384 kHz (8x at 48 kHz, `pult_dsp::oversample`), the dry path is
//!   delayed by the oversampler's latency, so `mix` is phase-coherent (Saturn's is: it has no
//!   latency).
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::Coefs;
use pult_dsp::delay::Delay;
use pult_dsp::oversample::Oversampler;
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::DbHistogram;
use pult_dsp::util::{db_to_lin, round_to, tau_coef};
use serde_json::{json, Value};

/// Oversampling of the non-linear part: the factor that puts it at ~384 kHz (8x at 44.1 / 48 kHz,
/// 4x at 88.2 / 96, 2x above). Aliasing measured per factor: NOTES.md.
pub fn oversampling(sr: f64) -> usize {
    if sr < 64000.0 {
        8
    } else if sr < 128000.0 {
        4
    } else {
        2
    }
}

/// The latency is held at the 48 kHz value in milliseconds (the higher rates' oversamplers are
/// shorter in time): the dry and the wet path get the same extra delay.
fn latency_for(sr: f64) -> (usize, usize) {
    let os = Oversampler::new(oversampling(sr)).latency();
    let at48 = Oversampler::new(oversampling(48000.0)).latency();
    let total = os.max((at48 as f64 * sr / 48000.0).round() as usize);
    (os, total)
}
/// time constant of the parameter glides
const GLIDE_S: f64 = 0.02;
/// DC blocker on the tube's wet path (its even term makes DC): first order, as Saturn's (its DC
/// decays with tau 106 ms after a tone stops, measured on the probe)
const DC_HZ: f64 = 1.5;
/// release of the level detector behind the report (one cycle of 50 Hz)
const ENV_RELEASE_S: f64 = 0.02;
/// "the shaper is working": the static curve is this far (relative) from a straight line
const ONSET_DEVIATION: f64 = 0.01;
/// histogram offset: levels re onset are stored + this many dB (the histogram holds >= 0)
const HIST_OFFSET: f64 = 60.0;
/// below this the input counts as silence for the report (dBFS at the shaper input)
const SILENCE_DB: f64 = -80.0;

const P_STYLE: usize = 0;
const P_DRIVE: usize = 1;
const P_MIX: usize = 2;
const P_WET: usize = 3;
const P_OUT: usize = 4;

pub const STYLES: [&str; 2] = ["tape", "tube"];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Hp,
    Lp,
    Peak,
}

/// One EQ stage: kind, frequency (Hz), Q, gain (dB, peaks only). RBJ biquads.
type Stage = (Kind, f64, f64, f64);

/// A style's EQ fitted for one sample rate: overall gain, the stages, and the samples by which
/// the cascade lags the 48 kHz response (its steep low-passes near 20-24 kHz add a near-constant
/// group delay): the wet path's pre-delay is that much shorter.
struct EqTable {
    rate: f64,
    gain_db: f64,
    delay: usize,
    stages: &'static [Stage],
}

/// The table fitted for the rate nearest to `sr`.
fn eq_table(s: &Style, sr: f64) -> &'static EqTable {
    s.eq.iter().min_by(|a, b| (sr / a.rate).ln().abs().total_cmp(&(sr / b.rate).ln().abs())).unwrap()
}

/// Everything that makes a style, fitted to Saturn 2 (tools/satfit.py, 2026-12-10; the numbers
/// and the fit errors are in NOTES.md).
struct Style {
    eq: &'static [EqTable],
    /// cubic coefficient of the odd curve and where it turns into the approach to its ceiling
    k: f64,
    x1: f64,
    ceiling: f64,
    /// tube: bias of the odd curve (duty-cycle asymmetry) and the square term b t^2 / (1 + (t/B)^2)
    beta: f64,
    b: f64,
    big_b: f64,
    /// output compensation: -soft_min(drive, limit, knee) dB
    limit_db: f64,
    knee_db: f64,
    /// Saturn's Drive % in dB of this module's drive
    db_per_pct: f64,
}

/// The style EQ per sample rate. 48 kHz: the cascade fitted to Saturn 2. The other rates: the same
/// structure plus four free stages and a whole-sample delay, refitted to that 48 kHz digital
/// response (dB and phase to 20 kHz, its dive to 23.5 kHz, nothing over -40 dB above 24 kHz) (`tools/satfit.py
/// rates`; residuals per band in NOTES.md). A rate not in the table uses the nearest one.
const TAPE_EQ: [EqTable; 6] = [
    EqTable { rate: 48000.0, gain_db: 1.189512, delay: 0, stages: &[
    (Kind::Hp, 33.635459, 0.502144, 0.0),
    (Kind::Peak, 9.105515, 0.194089, 10.775945),
    (Kind::Peak, 1198.989208, 1.683157, 0.896768),
    (Kind::Peak, 17988.963621, 0.458588, 7.116317),
    (Kind::Lp, 18522.404199, 0.340084, 0.0),
    ] },
    EqTable { rate: 44100.0, gain_db: 1.194314, delay: 0, stages: &[(Kind::Hp, 33.661693, 0.503060, 0.000000), (Kind::Peak, 9.067682, 0.193897, 10.781586), (Kind::Peak, 1199.953938, 1.680852, 0.896269), (Kind::Peak, 20140.145464, 0.150556, 3.213184), (Kind::Lp, 19322.217749, 0.379196, 0.000000), (Kind::Peak, 16667.126529, 0.857348, 0.528092), (Kind::Lp, 21326.738105, 12.000000, 0.000000), (Kind::Lp, 21148.859495, 0.832006, 0.000000), (Kind::Peak, 19844.285008, 12.000000, -0.990171)] },
    EqTable { rate: 88200.0, gain_db: 1.187071, delay: 3, stages: &[(Kind::Hp, 32.859622, 0.495844, 0.000000), (Kind::Peak, 9.342520, 0.193503, 10.428701), (Kind::Peak, 1196.482580, 1.662977, 0.908352), (Kind::Peak, 22111.670358, 1.207346, 18.000000), (Kind::Lp, 9740.973899, 0.574260, 0.000000), (Kind::Peak, 24000.000000, 2.667459, -18.000000), (Kind::Lp, 18921.670135, 2.253552, 0.000000), (Kind::Lp, 14974.956618, 1.101311, 0.000000), (Kind::Peak, 23716.339084, 12.000000, -11.524617)] },
    EqTable { rate: 96000.0, gain_db: 1.193500, delay: 3, stages: &[(Kind::Hp, 33.311531, 0.500059, 0.000000), (Kind::Peak, 9.161878, 0.193337, 10.625659), (Kind::Peak, 1199.265048, 1.667417, 0.902604), (Kind::Peak, 22636.658362, 6.686524, 6.285358), (Kind::Lp, 14465.992917, 0.645870, 0.000000), (Kind::Peak, 24000.000000, 1.707962, -18.000000), (Kind::Lp, 20800.511144, 3.828923, 0.000000), (Kind::Lp, 17692.037293, 1.711443, 0.000000), (Kind::Peak, 23741.195651, 5.749733, -18.000000)] },
    EqTable { rate: 176400.0, gain_db: 1.153197, delay: 7, stages: &[(Kind::Hp, 31.698292, 0.484548, 0.000000), (Kind::Peak, 9.994610, 0.196542, 9.945855), (Kind::Peak, 1187.845997, 1.634632, 0.925678), (Kind::Peak, 21946.081067, 2.677792, 16.435325), (Kind::Lp, 9084.793429, 0.627053, 0.000000), (Kind::Peak, 24000.000000, 2.268138, -18.000000), (Kind::Lp, 18638.128396, 3.775425, 0.000000), (Kind::Lp, 14433.103769, 1.612915, 0.000000), (Kind::Peak, 23890.535544, 12.000000, -18.000000)] },
    EqTable { rate: 192000.0, gain_db: 1.159634, delay: 7, stages: &[(Kind::Hp, 32.121904, 0.487659, 0.000000), (Kind::Peak, 9.785226, 0.195560, 10.130608), (Kind::Peak, 1192.516308, 1.620118, 0.920313), (Kind::Peak, 22243.878665, 6.692574, 9.414430), (Kind::Lp, 11495.305876, 0.637700, 0.000000), (Kind::Peak, 24000.000000, 1.936949, -18.000000), (Kind::Lp, 19890.816901, 5.180860, 0.000000), (Kind::Lp, 16433.073586, 1.947063, 0.000000), (Kind::Peak, 23860.681784, 6.405719, -18.000000)] },
];

const TUBE_EQ: [EqTable; 6] = [
    EqTable { rate: 48000.0, gain_db: 0.725243, delay: 0, stages: &[
    (Kind::Hp, 35.872157, 0.521538, 0.0),
    (Kind::Peak, 10.783634, 0.242667, 11.234952),
    (Kind::Peak, 1203.825282, 1.577446, 1.377515),
    (Kind::Peak, 20222.594831, 1.817181, 12.0),
    (Kind::Lp, 17022.126542, 1.663226, 0.0),
    (Kind::Lp, 13213.059350, 0.739149, 0.0),
    (Kind::Lp, 18883.753014, 2.411451, 0.0),
    ] },
    EqTable { rate: 44100.0, gain_db: 0.716646, delay: 0, stages: &[(Kind::Hp, 35.608905, 0.515654, 0.000000), (Kind::Peak, 10.878949, 0.240379, 11.152783), (Kind::Peak, 1203.754435, 1.535487, 1.392524), (Kind::Peak, 19153.597075, 0.657934, 18.000000), (Kind::Lp, 20872.439070, 12.000000, 0.000000), (Kind::Lp, 11916.687933, 0.619858, 0.000000), (Kind::Lp, 17733.648597, 1.301776, 0.000000), (Kind::Peak, 20777.692711, 1.278840, 18.000000), (Kind::Lp, 20143.963146, 2.747876, 0.000000), (Kind::Lp, 16272.668761, 0.891126, 0.000000), (Kind::Peak, 20550.446744, 0.884050, 18.000000)] },
    EqTable { rate: 88200.0, gain_db: 0.742663, delay: 3, stages: &[(Kind::Hp, 35.942741, 0.526550, 0.000000), (Kind::Peak, 10.697590, 0.244298, 11.228412), (Kind::Peak, 1205.928113, 1.597170, 1.368590), (Kind::Peak, 20224.326346, 9.723871, 7.074542), (Kind::Lp, 17186.945374, 3.094433, 0.000000), (Kind::Lp, 13004.544031, 0.999632, 0.000000), (Kind::Lp, 19049.246608, 6.538659, 0.000000), (Kind::Peak, 21630.305015, 4.203983, -17.999998), (Kind::Lp, 23999.998613, 0.373089, 0.000000), (Kind::Lp, 23999.998707, 0.373089, 0.000000), (Kind::Peak, 21630.245594, 4.204461, -18.000000)] },
    EqTable { rate: 96000.0, gain_db: 0.728480, delay: 4, stages: &[(Kind::Hp, 35.814684, 0.521289, 0.000000), (Kind::Peak, 10.781565, 0.242378, 11.207566), (Kind::Peak, 1204.132966, 1.576718, 1.379755), (Kind::Peak, 20217.533453, 10.882505, 5.891606), (Kind::Lp, 17132.442983, 3.448748, 0.000000), (Kind::Lp, 13745.058857, 1.263292, 0.000000), (Kind::Lp, 19045.882048, 6.715904, 0.000000), (Kind::Peak, 21719.573255, 6.960215, -18.000000), (Kind::Lp, 11109.091679, 0.682431, 0.000000), (Kind::Lp, 22246.125698, 0.316371, 0.000000), (Kind::Peak, 21719.485108, 6.960204, -18.000000)] },
    EqTable { rate: 176400.0, gain_db: 0.722290, delay: 10, stages: &[(Kind::Hp, 35.768073, 0.519079, 0.000000), (Kind::Peak, 10.822714, 0.241732, 11.202352), (Kind::Peak, 1197.878708, 1.621763, 1.373663), (Kind::Peak, 20202.851174, 6.731307, 14.822739), (Kind::Lp, 16832.616074, 5.028391, 0.000000), (Kind::Lp, 13806.109594, 2.156490, 0.000000), (Kind::Lp, 18731.237307, 8.937219, 0.000000), (Kind::Peak, 21819.593506, 6.852958, -18.000000), (Kind::Lp, 9929.977262, 1.141564, 0.000000), (Kind::Lp, 6159.526819, 0.578363, 0.000000), (Kind::Peak, 21819.461382, 6.853918, -18.000000)] },
    EqTable { rate: 192000.0, gain_db: 0.721569, delay: 11, stages: &[(Kind::Hp, 35.767046, 0.518893, 0.000000), (Kind::Peak, 10.826424, 0.241687, 11.203414), (Kind::Peak, 1197.165009, 1.627360, 1.372559), (Kind::Peak, 20192.633332, 6.697714, 15.222118), (Kind::Lp, 16799.596440, 5.125661, 0.000000), (Kind::Lp, 13738.687965, 2.208264, 0.000000), (Kind::Lp, 18712.690569, 9.117215, 0.000000), (Kind::Peak, 21833.571335, 6.796087, -18.000000), (Kind::Lp, 9827.817136, 1.159533, 0.000000), (Kind::Lp, 6025.850882, 0.580930, 0.000000), (Kind::Peak, 21833.266258, 6.797964, -18.000000)] },
];

const TAPE: Style = Style {
    eq: &TAPE_EQ,
    k: 0.068118838,
    x1: f64::INFINITY, // clamped to just below the cubic's peak: a plain cubic soft clipper
    ceiling: 0.0,      // below the cubic's own peak: flat from there
    beta: 0.0,
    b: 0.0,
    big_b: 1.0,
    limit_db: 20.360222,
    knee_db: 2.253223,
    db_per_pct: 0.295937,
};

const TUBE: Style = Style {
    eq: &TUBE_EQ,
    k: 0.000594259,
    x1: 0.794087,
    ceiling: 1.639637,
    beta: 0.091928,
    b: 0.170966,
    big_b: 1.665374,
    limit_db: 15.054833,
    knee_db: 2.107064,
    db_per_pct: 0.232847,
};

fn style(index: usize) -> &'static Style {
    if index == 1 {
        &TUBE
    } else {
        &TAPE
    }
}

/// The odd curve, precomputed: x - k x^3 up to x1, then an exponential approach to the ceiling
/// with value and slope continuous (flat at the cubic's value if the ceiling is not above it).
#[derive(Clone, Copy)]
struct Knee {
    k: f64,
    x1: f64,
    h1: f64,
    rate: f64,
    room: f64,
}

impl Knee {
    fn new(k: f64, x1: f64, ceiling: f64) -> Knee {
        let x1 = x1.min(0.999 / (3.0 * k.max(1e-9)).sqrt());
        let h1 = x1 - k * x1 * x1 * x1;
        let s1 = 1.0 - 3.0 * k * x1 * x1;
        let room = (ceiling - h1).max(0.0);
        Knee { k, x1, h1, rate: if room > 0.0 { s1 / room } else { 0.0 }, room }
    }

    #[inline]
    fn apply(&self, x: f64) -> f64 {
        let a = x.abs();
        let y = if a <= self.x1 {
            a - self.k * a * a * a
        } else if self.room > 0.0 {
            self.h1 + self.room * (1.0 - (-(a - self.x1) * self.rate).exp())
        } else {
            self.h1
        };
        if x < 0.0 {
            -y
        } else {
            y
        }
    }
}

/// The non-linear part of one style at one drive: u (EQ'd input) -> wet sample.
#[derive(Clone, Copy)]
struct Shaper {
    knee: Knee,
    beta: f64,
    knee_beta: f64,
    b: f64,
    inv_b2: f64,
    /// the tube curve's positive side peaks here and would fall beyond (the square term outgrows
    /// the knee's approach to its ceiling): the input is held at this value, so the curve stays
    /// monotonic (infinite when it never turns)
    t_peak: f64,
}

impl Shaper {
    fn new(s: &Style) -> Shaper {
        let knee = Knee::new(s.k, s.x1, s.ceiling);
        let mut sh = Shaper { knee, beta: s.beta, knee_beta: knee.apply(s.beta), b: s.b, inv_b2: 1.0 / (s.big_b * s.big_b), t_peak: f64::INFINITY };
        if s.b > 0.0 {
            // first t > 0 where the curve stops rising (coarse scan, then bisection)
            let rise = |t: f64| sh.curve(t + 1e-6) - sh.curve(t - 1e-6);
            let mut t = 0.05;
            while t < 64.0 && rise(t) > 0.0 {
                t *= 1.05;
            }
            if t < 64.0 {
                let (mut lo, mut hi) = (t / 1.05, t);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if rise(mid) > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                sh.t_peak = lo;
            }
        }
        sh
    }

    /// The style's curve before the output stage.
    #[inline]
    fn curve(&self, t: f64) -> f64 {
        let mut v = self.knee.apply(t - self.beta) + self.knee_beta;
        if self.b != 0.0 {
            v -= self.b * t * t / (1.0 + t * t * self.inv_b2);
        }
        v
    }

    /// `t` = g * u (drive applied), `c` = output compensation. The even part is negative, as in
    /// Saturn's tube: the positive half-wave is the one squashed (H2 at 180 degrees to the
    /// fundamental, DC below zero). A sine cannot tell the sign by its harmonic levels; speech can.
    #[inline]
    fn apply(&self, t: f64, c: f64) -> f64 {
        clip_out(c * self.curve(t.min(self.t_peak)))
    }
}

/// The output clipper of every style: v - 4/27 v^3, +-1 beyond |v| = 1.5.
#[inline]
fn clip_out(v: f64) -> f64 {
    let v = v.clamp(-1.5, 1.5);
    v - (4.0 / 27.0) * v * v * v
}

fn soft_min(a: f64, b: f64, k: f64) -> f64 {
    // -k * logaddexp(-a/k, -b/k), stable
    let (x, y) = (-a / k, -b / k);
    let m = x.max(y);
    -k * (m + ((x - m).exp() + (y - m).exp()).ln())
}

/// Output compensation (dB) of a style at `drive_db`.
fn comp_db(s: &Style, drive_db: f64) -> f64 {
    -soft_min(drive_db, s.limit_db, s.knee_db)
}

/// Linear drive and compensation for a style at `drive_db`.
fn gains(s: &Style, drive_db: f64) -> (f64, f64) {
    (db_to_lin(drive_db), db_to_lin(comp_db(s, drive_db)))
}

/// Input level (dB re full scale, at the shaper input) where the static curve departs
/// `ONSET_DEVIATION` from a straight line, for a style at a drive.
fn onset_db(s: &Style, drive_db: f64) -> f64 {
    let sh = Shaper::new(s);
    let (g, c) = gains(s, drive_db);
    // both half-waves against the slope at 0: the tube's even part bends one of them first
    let f = |u: f64| sh.apply(g * u, c);
    let slope = (f(1e-6) - f(-1e-6)) / 2e-6;
    let dev = |u: f64| (1.0 - f(u) / (slope * u)).abs().max((1.0 - f(-u) / (-slope * u)).abs());
    let (mut lo, mut hi) = (1e-4f64, 16.0f64);
    if dev(hi) < ONSET_DEVIATION {
        return 20.0 * hi.log10();
    }
    for _ in 0..60 {
        let mid = (lo * hi).sqrt();
        if dev(mid) < ONSET_DEVIATION {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    20.0 * lo.log10()
}

/// A biquad with its coefficients and a state that is flushed to zero below 1e-30 (a long silence
/// must not leave denormals in the feedback path).
#[derive(Clone, Copy)]
struct Section {
    c: Coefs,
    z1: f64,
    z2: f64,
}

impl Section {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let c = &self.c;
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        if self.z1.abs() < 1e-30 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-30 {
            self.z2 = 0.0;
        }
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

const MAX_STAGES: usize = 11;

/// The style EQ for one channel.
#[derive(Clone, Copy)]
struct Eq {
    stages: [Section; MAX_STAGES],
    n: usize,
    gain: f64,
}

impl Eq {
    fn new() -> Eq {
        Eq { stages: [Section { c: Coefs::IDENTITY, z1: 0.0, z2: 0.0 }; MAX_STAGES], n: 0, gain: 1.0 }
    }

    /// The table fitted for the nearest rate (the same response as at 48 kHz over the audio band),
    /// designed at the actual rate.
    fn design(&mut self, s: &Style, sr: f64) {
        let t = eq_table(s, sr);
        self.n = t.stages.len();
        self.gain = db_to_lin(t.gain_db);
        for (i, &(kind, f, q, g)) in t.stages.iter().enumerate() {
            let f = f.min(0.49 * sr);
            self.stages[i].c = match kind {
                Kind::Hp => Coefs::highpass(f, q, sr),
                Kind::Lp => Coefs::lowpass(f, q, sr),
                Kind::Peak => Coefs::peak(f, q, g, sr),
            };
        }
    }

    /// Complex response at `f` Hz (re, im) at rate `sr`.
    fn response(&self, f: f64, sr: f64) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * f / sr;
        let (z1, z2) = ((w.cos(), -w.sin()), ((2.0 * w).cos(), -(2.0 * w).sin()));
        let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let mut h = (self.gain, 0.0);
        for s in &self.stages[..self.n] {
            let c = &s.c;
            let num = (c.b0 + c.b1 * z1.0 + c.b2 * z2.0, c.b1 * z1.1 + c.b2 * z2.1);
            let den = (1.0 + c.a1 * z1.0 + c.a2 * z2.0, c.a1 * z1.1 + c.a2 * z2.1);
            let d2 = den.0 * den.0 + den.1 * den.1;
            h = mul(h, mul(num, (den.0 / d2, -den.1 / d2)));
        }
        h
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mut y = x * self.gain;
        for s in self.stages[..self.n].iter_mut() {
            y = s.process(y);
        }
        y
    }

    fn reset(&mut self) {
        self.stages.iter_mut().for_each(Section::reset);
    }
}

/// First-order DC blocker state.
#[derive(Clone, Copy, Default)]
struct DcBlock {
    x: f64,
    y: f64,
}

impl DcBlock {
    #[inline]
    fn process(&mut self, x: f64, coef: f64) -> f64 {
        let y = x - self.x + coef * self.y;
        self.x = x;
        self.y = if y.abs() < 1e-30 { 0.0 } else { y };
        self.y
    }
}

/// `a` when the tube share is 0, `b` when it is 1, the blend between (exactly a or b at the ends).
#[inline]
fn blend(a: f64, b: f64, tube: f64) -> f64 {
    if tube == 0.0 {
        a
    } else if tube == 1.0 {
        b
    } else {
        a + tube * (b - a)
    }
}

/// Both styles' EQs run all the time (a style change crossfades between live filters instead of
/// restarting or replaying frozen ones); so does the DC blocker, applied in proportion to the tube.
struct Channel {
    eq_tape: Eq,
    eq_tube: Eq,
    /// after each EQ: what the other style's cascade lags more (see `EqTable::delay`)
    pad_tape: Delay<f64>,
    pad_tube: Delay<f64>,
    /// extra delay before the wet path (makes the latency the same in ms at every rate)
    pre: Delay<f64>,
    os: Oversampler,
    dry: Delay<f64>,
    /// the EQ'd input, delayed like the wet signal (for the harmonic estimate)
    lin: Delay<f64>,
    /// on the wet signal, and on the delayed EQ'd input (the harmonic estimate's linear reference)
    dc: DcBlock,
    dc_lin: DcBlock,
    env: f64,
}

impl Channel {
    fn new(sr: f64) -> Channel {
        let (os, total) = latency_for(sr);
        let spare = total - os;
        let (dt, du) = (eq_table(&TAPE, sr).delay.min(spare), eq_table(&TUBE, sr).delay.min(spare));
        let d = dt.max(du);
        Channel {
            eq_tape: Eq::new(),
            eq_tube: Eq::new(),
            pad_tape: Delay::new(d - dt),
            pad_tube: Delay::new(d - du),
            pre: Delay::new(spare - d),
            os: Oversampler::new(oversampling(sr)),
            dry: Delay::new(total),
            lin: Delay::new(os),
            dc: DcBlock::default(),
            dc_lin: DcBlock::default(),
            env: 0.0,
        }
    }

    fn reset(&mut self) {
        self.eq_tape.reset();
        self.eq_tube.reset();
        self.pad_tape.reset();
        self.pad_tube.reset();
        self.pre.reset();
        self.os.reset();
        self.dry.reset();
        self.lin.reset();
        self.dc = DcBlock::default();
        self.dc_lin = DcBlock::default();
        self.env = 0.0;
    }
}

pub struct Sat {
    // parameters, real units
    style: usize,
    drive_db: f64,
    mix: f64,
    wet_db: f64,
    out_db: f64,
    // prepared state
    sr: f64,
    channels: usize,
    latency: usize,
    tape: Shaper,
    tube: Shaper,
    /// drive and compensation glide in dB (their sum, the small-signal gain, moves monotonically)
    g_db: Smoother,
    c_db: Smoother,
    g_lin: f64,
    c_lin: f64,
    /// the style as a share of tube, 0..1: a style change is a 20 ms crossfade
    tube_share: Smoother,
    mix_s: Smoother,
    wet_s: Smoother,
    out_s: Smoother,
    dc_coef: f64,
    env_keep: f64,
    onset_db: f64,
    chans: Vec<Channel>,
    // statistics
    level: DbHistogram,
    sounding: u64,
    sww: f64,
    suu: f64,
    swu: f64,
    added: f64,
    syy: f64,
    samples: u64,
}

impl Sat {
    pub fn new() -> Self {
        let latency = latency_for(48000.0).1;
        let drive_db = 1.78;
        let (g, c) = gains(&TAPE, drive_db);
        let c_db = comp_db(&TAPE, drive_db);
        Sat {
            style: 0,
            drive_db,
            mix: 0.2,
            wet_db: -1.0,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            latency,
            tape: Shaper::new(&TAPE),
            tube: Shaper::new(&TUBE),
            g_db: Smoother::new(drive_db, GLIDE_S, 48000.0, 1e-6),
            c_db: Smoother::new(c_db, GLIDE_S, 48000.0, 1e-6),
            g_lin: g,
            c_lin: c,
            tube_share: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-6),
            mix_s: Smoother::new(0.2, GLIDE_S, 48000.0, 1e-7),
            wet_s: Smoother::new(db_to_lin(-1.0), GLIDE_S, 48000.0, 1e-7),
            out_s: Smoother::new(1.0, GLIDE_S, 48000.0, 1e-7),
            dc_coef: 0.0,
            env_keep: 0.0,
            onset_db: onset_db(&TAPE, drive_db),
            chans: Vec::new(),
            level: DbHistogram::new(0.1, 120.0),
            sounding: 0,
            sww: 0.0,
            suu: 0.0,
            swu: 0.0,
            added: 0.0,
            syy: 0.0,
            samples: 0,
        }
    }

    /// Targets of the smoothed values from the parameters; `now` jumps there.
    fn update_targets(&mut self, now: bool) {
        let s = style(self.style);
        (self.g_lin, self.c_lin) = gains(s, self.drive_db);
        let targets = [
            (&mut self.g_db, self.drive_db),
            (&mut self.c_db, comp_db(s, self.drive_db)),
            (&mut self.tube_share, self.style as f64),
            (&mut self.mix_s, self.mix),
            (&mut self.wet_s, db_to_lin(self.wet_db)),
            (&mut self.out_s, db_to_lin(self.out_db)),
        ];
        for (sm, t) in targets {
            if now || !self.sr.is_normal() {
                sm.set_now(t);
            } else {
                sm.set_target(t);
            }
        }
        self.onset_db = onset_db(s, self.drive_db);
    }


    fn clear_statistics(&mut self) {
        self.level.reset();
        self.sounding = 0;
        self.sww = 0.0;
        self.suu = 0.0;
        self.swu = 0.0;
        self.added = 0.0;
        self.syy = 0.0;
        self.samples = 0;
    }

    /// Saturn 2's Drive % in this module's `drive` dB, for a style ("tape" / "tube").
    pub fn drive_db_from_saturn(style_name: &str, pct: f64) -> f64 {
        let s = if style_name == "tube" { &TUBE } else { &TAPE };
        s.db_per_pct * pct
    }

    /// The style EQ as designed at `sr`: (dB, degrees) at `f` Hz. For tests.
    #[doc(hidden)]
    pub fn eq_response(style_index: usize, sr: f64, f: f64) -> (f64, f64) {
        // as the module applies it: the cascade, `delay` samples earlier
        let mut eq = Eq::new();
        eq.design(style(style_index), sr);
        let (re, im) = eq.response(f, sr);
        let d = 360.0 * f * eq_table(style(style_index), sr).delay as f64 / sr;
        (10.0 * (re * re + im * im).log10(), im.atan2(re).to_degrees() + d)
    }

    /// The static wet curve (no EQ): for tests and the manual. `u` = level at the shaper input.
    #[doc(hidden)]
    pub fn static_curve(style_index: usize, drive_db: f64, u: f64) -> f64 {
        let s = style(style_index);
        let (g, c) = gains(s, drive_db);
        Shaper::new(s).apply(g * u, c)
    }
}

impl Default for Sat {
    fn default() -> Self {
        Self::new()
    }
}

const HELP: &str = "\
Saturation: tape or tube colour, the FabFilter Saturn 2 slot ('Warm Tape' on the main voice chain,
'Warm Tube' on leads and parallel dirt buses). Matched to Saturn 2 by measurement: the same tone,
the same harmonics against level and drive, the same compression (NOTES.md has the numbers).

What it does: the signal is coloured by the style's EQ, driven into a soft clipper (`drive`),
turned back down by as much as it was driven, and mixed with the untouched signal (`mix`).
  tape: odd harmonics only (3rd, 5th): density and a rounder top. Tone: +2.5 dB at 100 Hz, +1.4
        at 300-500 Hz, +2.1 at 1.2 kHz, +1.3 at 3 kHz, +2 at 10-15 kHz, -0.2 at 18 kHz, -5.3 dB at
        20 kHz (wet, low level, against the dry signal; the 20 kHz third octave as a whole: -4.5).
  tube: a 2nd harmonic that grows with level and with drive (warmth, 'thickness'), little 3rd until
        it is pushed hard, then a harder knee than tape. The positive half-wave is the one
        squashed, as in Saturn. Tone: like tape, 0.4-0.5 dB less at 100-500 Hz, +2.6 at 15 kHz, a
        steeper top: -0.4 at 18 kHz, -15 dB at 20 kHz (the 20 kHz third octave as a whole: -6.6).
  The tone is the same at 44.1 to 192 kHz (each rate has the EQ refitted to the 48 kHz one).
  Both end in the same output clipper as Saturn: even at drive 0 a peak at full scale is rounded
  (3rd harmonic -22 dB at 0 dBFS, -34 dB at -6 dBFS).

Parameters:
  style  tape | tube.
  drive  dB of gain into the clipper (0..36), with the output turned down by the same amount up to
         ~12 dB, then less (like Saturn: past ~40 % of its knob the wet signal gets louder).
         Coming from Saturn 2: drive = 0.296 x Drive % for tape, 0.233 x Drive % for tube
         (tape: 6 % = 1.78 dB, 20 % = 5.9, 50 % = 14.8, 100 % = 29.6; tube: 6 % = 1.40,
         20 % = 4.7, 50 % = 11.6, 100 % = 23.3).
         Each dB of drive raises the tape's 3rd harmonic by ~1 dB at low drive and 2 dB per dB
         above ~10 dB; the tube's 2nd harmonic by 1 dB per dB.
  mix    % of the saturated signal; the rest is the dry signal, delayed to line up (no comb
         filtering at any mix). 0 = bypass (exactly the input, delayed by the latency).
  wet    dB on the saturated signal before the mix: Saturn's Output Gain (it acts on the wet
         signal only; its factory default and the main chain's value is -1 dB).
  out    dB on the whole output.

Main voice chain (Saturn 'Warm Tape', Drive 6 %, Mix 20 %, Output Gain -1 = this module's
defaults): style=tape drive=1.78 mix=20 wet=-1. On speech at -23 LUFS that adds harmonics about
45-55 dB under the voice and +0.3..0.5 dB of the style's tone: felt as density, not heard as
distortion. Song leads: 'Warm Tube' 20-50 % = drive 4.7-11.6, mix 100.

Report (`did`):
  onset_dbfs           level at the clipper's input (dBFS, after the style EQ) where the curve
                       (either half-wave: the tube bends one first) departs 1 % from a straight
                       line, at this drive
  level_re_onset       {p50_db, p95_db, max_db}: the input level (peak envelope, 20 ms release,
                       sounding parts only) relative to that onset. Below 0 = clean, p95 a few dB
                       over = audible density, p50 over = it saturates all the time.
  nonlinear_pct        % of the sounding time the level was over the onset
  sounding_pct         % of the time the input was above -80 dBFS (the base of the two above)
  harmonics_db         what the saturation added (the wet signal minus its best straight-line fit
                       to the EQ'd input), dB under the wet signal; harmonics_in_output_db: the
                       same under the whole output (after mix and wet level). Light colour:
                       -40..-50 dB in the output; -25 dB and above is plain distortion.
  wet_gain_db          level of the wet signal against the EQ'd input (compression shows here)
Changes glide over ~20 ms: drive in dB (no overshoot), style as a crossfade of the two styles.
Not modelled: Saturn's Dynamics knob (its default 0.020 lifts quiet parts by up to ~0.5 dB; on
the main chain the difference nulls at -52 dB), its other 26 styles, bands and modulation. Aliasing
is lower than Saturn's default (HQ off): 8x oversampling.
Latency: 55 samples at 44.1 and 48 kHz, 110 at 96 kHz (the oversampler; ~1.15 ms), reported to the host.";

impl Module for Sat {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "sat", name: "Sat", summary: "tape and tube saturation (the Saturn 2 slot)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::choice("style", "Style", &STYLES, 0).help("tape: odd harmonics, rounder top; tube: 2nd harmonic, warmer, harder knee"),
            ParamSpec::float("drive", "Drive", "dB", 0.0, 36.0, 1.78, 0.01).help("gain into the clipper, compensated at the output; Saturn Drive %: x0.296 (tape), x0.233 (tube)"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 20.0, 0.1).help("share of the saturated signal; 0 = bypass"),
            ParamSpec::float("wet", "Wet Level", "dB", -24.0, 12.0, -1.0, 0.01).help("level of the saturated signal before the mix (Saturn's Output Gain)"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        self.latency = latency_for(sample_rate).1;
        self.chans = (0..channels).map(|_| Channel::new(sample_rate)).collect();
        for sm in [&mut self.g_db, &mut self.c_db, &mut self.tube_share, &mut self.mix_s, &mut self.wet_s, &mut self.out_s] {
            sm.set_time(GLIDE_S, sample_rate);
        }
        self.dc_coef = 1.0 - tau_coef(1.0 / (2.0 * std::f64::consts::PI * DC_HZ), sample_rate);
        self.env_keep = 1.0 - tau_coef(ENV_RELEASE_S, sample_rate);
        for ch in self.chans.iter_mut() {
            ch.eq_tape.design(&TAPE, sample_rate);
            ch.eq_tube.design(&TUBE, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_STYLE => {
                self.style = (value.round() as usize).min(STYLES.len() - 1);
            }
            P_DRIVE => self.drive_db = value,
            P_MIX => self.mix = value / 100.0,
            P_WET => self.wet_db = value,
            P_OUT => self.out_db = value,
            _ => return,
        }
        self.update_targets(false);
    }

    fn reset(&mut self) {
        self.update_targets(true);
        for ch in self.chans.iter_mut() {
            ch.reset();
        }
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len());
        let (tape, tube) = (self.tape, self.tube);
        let silence = db_to_lin(SILENCE_DB);
        for i in 0..n {
            let (gd, cd) = (self.g_db.next(), self.c_db.next());
            let g = if self.g_db.is_settled() { self.g_lin } else { db_to_lin(gd) };
            let c = if self.c_db.is_settled() { self.c_lin } else { db_to_lin(cd) };
            let t = self.tube_share.next();
            let mix = self.mix_s.next();
            let wet_gain = self.wet_s.next() * mix;
            let dry_gain = (1.0 - mix) * self.out_s.next();
            let out = self.out_s.value();
            let mut level = 0.0f64;
            for (ch, buf) in self.chans.iter_mut().zip(io.iter_mut()).take(nch) {
                let x = buf[i] as f64;
                let xp = ch.pre.process(x);
                let u = blend(ch.pad_tape.process(ch.eq_tape.process(xp)), ch.pad_tube.process(ch.eq_tube.process(xp)), t);
                let w = if t == 0.0 {
                    ch.os.process(u, &mut |s| tape.apply(g * s, c))
                } else if t == 1.0 {
                    ch.os.process(u, &mut |s| tube.apply(g * s, c))
                } else {
                    ch.os.process(u, &mut |s| blend(tape.apply(g * s, c), tube.apply(g * s, c), t))
                };
                let w = blend(w, ch.dc.process(w, self.dc_coef), t);
                let dry = ch.dry.process(x);
                let y = dry * dry_gain + w * wet_gain * out;
                buf[i] = y as f32;
                // statistics
                let ul = ch.lin.process(u);
                let ul = blend(ul, ch.dc_lin.process(ul, self.dc_coef), t);
                self.sww += w * w;
                self.suu += ul * ul;
                self.swu += w * ul;
                self.syy += y * y;
                let a = u.abs();
                ch.env = if a > ch.env { a } else { ch.env * self.env_keep };
                if ch.env < 1e-30 {
                    ch.env = 0.0;
                }
                level = level.max(ch.env);
            }
            self.added += (wet_gain * out) * (wet_gain * out);
            if level > silence {
                self.sounding += 1;
                self.level.push(20.0 * level.log10() - self.onset_db + HIST_OFFSET);
            }
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        if self.sounding == 0 || self.suu <= 0.0 || self.sww <= 0.0 {
            return json!({"onset_dbfs": round_to(self.onset_db, 2), "sounding_pct": 0.0});
        }
        let a = self.swu / self.suu;
        let residual = (self.sww - self.swu * a).max(self.sww * 1e-12);
        let frac = residual / self.sww;
        let n = self.samples.max(1) as f64;
        // the wet path's share of the output power: residual scaled by the mean (wet * mix * out)^2
        let in_out = residual * (self.added / n) / self.syy.max(1e-30);
        let p = |q: f64| round_to(self.level.percentile_above(q, 0.0) - HIST_OFFSET, 2);
        json!({
            "onset_dbfs": round_to(self.onset_db, 2),
            "level_re_onset": {"p50_db": p(50.0), "p95_db": p(95.0), "max_db": round_to(self.level.max() - HIST_OFFSET, 2)},
            "nonlinear_pct": round_to(100.0 * self.level.share_above(HIST_OFFSET), 2),
            "sounding_pct": round_to(100.0 * self.sounding as f64 / n, 2),
            "harmonics_db": round_to(10.0 * frac.log10(), 1),
            "harmonics_in_output_db": round_to(10.0 * in_out.max(1e-15).log10(), 1),
            "wet_gain_db": round_to(20.0 * a.abs().max(1e-9).log10(), 2),
        })
    }
}
