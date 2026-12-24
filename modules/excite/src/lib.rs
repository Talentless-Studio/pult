//! Pult Excite: harmonic exciter for the top end (the Waves "Aphex Vintage Exciter" slot: last
//! before the limiter on a song lead, "to warm the top back up" after the cuts).
//!
//! Signal flow per channel (the structure was measured on the Aphex, see NOTES.md):
//!
//! ```text
//! x --+--> delay (latency) -------------------------------------------------------------+--> * out -> y
//!     |                                                                                 |
//!     +--> P: high-pass 600 Hz (4th order) -> FIR (the Aphex side chain) -> u            |
//!              -> [ 8x: v = f(drive * u) / drive ] -> DC block (9.6 Hz) -> * mix --------+
//! ```
//!
//! - `P` is the Aphex's side chain filter as measured (Mode AX at low level, magnitude and phase):
//!   a steep high-pass around 400-1000 Hz and a slow rise to +9.8 dB at 12.5 kHz. Its phase turns
//!   through a full circle over the band: added to the dry signal that makes the dip near 1-1.6
//!   kHz, as in the original. The FIR is the 48 kHz measurement; at other rates it is resampled
//!   (windowed sinc), so the response is the same at every rate below ~20 kHz.
//! - `f` is a memoryless curve fitted to the Aphex's harmonics (one curve for every frequency:
//!   all the filtering is before it): an even term with a sign (H2 at 180 degrees to twice the
//!   fundamental), growing a little faster than a square and saturating, an expanding signed
//!   square u|u| (H3), then a symmetric soft clip. f'(0) = 1: below about -27 dBFS of `u` the
//!   side chain is linear and level-independent.
//! - `mix` is the side chain's gain, in dB of the band against the dry signal at 10 kHz (small
//!   signal). The Aphex's AX Mix knob is exactly such a scalar (`mix_db_from_ax`).
//! - the dry path is delayed by the side path's latency (the FIR's resampling margin plus the
//!   oversampler): `mix` at its minimum is exactly the delayed input.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::Coefs;
use pult_dsp::delay::Delay;
use pult_dsp::oversample::Oversampler;
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::DbHistogram;
use pult_dsp::util::{db_to_lin, round_to, tau_coef};
use serde_json::{json, Value};

mod tables;
pub use tables::{AX_TAPER, SIDE_FIR_48K};

/// The rate the FIR was measured at.
const FIR_RATE: f64 = 48000.0;
/// Half-length of the resampling kernel in 48 kHz samples: also the FIR's offset in time at every
/// rate (0.33 ms), so the latency in ms does not depend on the rate.
const RESAMPLE_HALF: usize = 16;
/// The high-pass in front of the FIR (the FIR holds the rest of the side chain's shape).
const HP_HZ: f64 = 600.0;
const HP_QS: [f64; 2] = [0.541196, 1.306563];
/// Level of the side chain at 10 kHz (dB, 48 kHz, high-pass x FIR): `mix` is quoted against it.
pub const SIDE_DB_AT_10K: f64 = 9.446850;
/// The DC removal after the curve (the Aphex: first order, ~9.6 Hz, on its whole output).
const DC_HZ: f64 = 9.6;
/// `mix` at or below this is off: the output is exactly the delayed input.
pub const MIX_OFF_DB: f64 = -60.0;

/// The generator's curve (tools/exfit.py `curve`, form M3, fitted on the Mode AX staircases):
/// w = u + A e / (1 + e / B) + K u|u|, e = |u|^P;  f = w / (1 + |w / L|^N)^(1/N).
const CURVE_A: f64 = -0.7120947540460169;
const CURVE_P: f64 = 2.1407972535689135;
const CURVE_K: f64 = 0.14180835379818799;
const CURVE_L: f64 = 0.80941810703509;
const CURVE_N: f64 = 2.8874381119372927;
const CURVE_B: f64 = 0.3878317032553192;
/// Level of `u` (a sine's peak, dBFS) where the curve's harmonics reach -40 dBc (at drive 0):
/// "where the generator starts to work" in the report.
pub const ONSET_DBFS: f64 = -27.23;

/// time constant of the parameter glides
const GLIDE_S: f64 = 0.02;
/// release of the level detector behind the report
const ENV_RELEASE_S: f64 = 0.02;
/// histogram offset: levels re onset are stored + this many dB (the histogram holds >= 0)
const HIST_OFFSET: f64 = 60.0;
/// below this the input counts as silence for the report (dBFS of `u`)
const SILENCE_DB: f64 = -90.0;
/// the report's regions: "1k" is a band-pass at 1.2 kHz (where the dip sits), "top" above 5 kHz
const DIP_HZ: f64 = 1200.0;
const DIP_Q: f64 = 1.2;
const TOP_HZ: f64 = 5000.0;

const P_MIX: usize = 0;
const P_DRIVE: usize = 1;
const P_OUT: usize = 2;

/// The generator's static curve; `f'(0) = 1`.
#[inline]
pub fn curve(u: f64) -> f64 {
    let u = u.clamp(-1.0e6, 1.0e6);
    let a = u.abs();
    let e = a.powf(CURVE_P);
    let w = u + CURVE_A * e / (1.0 + e / CURVE_B) + CURVE_K * u * a;
    let r = w.abs() / CURVE_L;
    if r < 1.0e-12 {
        return w;
    }
    if r > 1.0e6 {
        return CURVE_L.copysign(w);
    }
    w / (1.0 + r.powf(CURVE_N)).powf(1.0 / CURVE_N)
}

/// Oversampling of the curve: ~384 kHz (8x at 44.1 / 48 kHz, 4x at 88.2 / 96, 2x above).
pub fn oversampling(sr: f64) -> usize {
    if sr < 64000.0 {
        8
    } else if sr < 128000.0 {
        4
    } else {
        2
    }
}

/// (FIR offset, oversampler latency, total latency) in samples at `sr`; the total is held at the
/// 48 kHz value in ms (the higher rates' oversamplers are shorter in time).
fn latency_for(sr: f64) -> (usize, usize, usize) {
    let off = (RESAMPLE_HALF as f64 * sr / FIR_RATE).ceil() as usize;
    let os = Oversampler::new(oversampling(sr)).latency();
    let at48 = RESAMPLE_HALF + Oversampler::new(oversampling(FIR_RATE)).latency();
    let total = (off + os).max((at48 as f64 * sr / FIR_RATE).round() as usize);
    (off, os, total)
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..40 {
        term *= (x / (2.0 * k as f64)) * (x / (2.0 * k as f64));
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// The side chain FIR for rate `sr`, `off` samples late: the 48 kHz table itself (shifted), or
/// the table resampled with a Kaiser-windowed sinc (beta 5, band limit the lower Nyquist: at 44.1
/// kHz 20 kHz is 0.16 dB under 48 kHz, ripple below it 0.01 dB), scaled
/// so the frequency response stays the same.
pub fn side_fir(sr: f64) -> Vec<f64> {
    let off = latency_for(sr).0;
    let n48 = SIDE_FIR_48K.len();
    if sr == FIR_RATE {
        let mut h = vec![0.0; off];
        h.extend_from_slice(&SIDE_FIR_48K);
        return h;
    }
    let rho = FIR_RATE / sr;
    let c = 1.0 * (sr / FIR_RATE).min(1.0);
    let half = RESAMPLE_HALF as f64;
    let beta = 5.0;
    let i0b = bessel_i0(beta);
    let len = off + ((n48 - 1) as f64 / rho).ceil() as usize + off + 1;
    let mut h = vec![0.0; len];
    for (n, out) in h.iter_mut().enumerate() {
        let t = (n as f64 - off as f64) * rho; // in 48 kHz samples
        let mut acc = 0.0;
        let lo = (t - half).ceil().max(0.0) as usize;
        let hi = ((t + half).floor().min((n48 - 1) as f64)).max(-1.0);
        if hi < lo as f64 {
            continue;
        }
        for (m, hm) in SIDE_FIR_48K.iter().enumerate().take(hi as usize + 1).skip(lo) {
            let x = t - m as f64;
            let r = x / half;
            let win = if r.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * (1.0 - r * r).sqrt()) / i0b };
            let y = std::f64::consts::PI * c * x;
            let sinc = if y.abs() < 1e-12 { 1.0 } else { y.sin() / y };
            acc += hm * c * sinc * win;
        }
        *out = rho * acc;
    }
    h
}

/// Waves Aphex AX Mix (0..10, as the plugin displays it) -> this module's `mix` in dB.
/// Interpolated in dB between the measured points; below the first point the gain is linear in
/// the knob, as measured (0 = off).
pub fn mix_db_from_ax(ax: f64) -> f64 {
    let t = &AX_TAPER;
    if ax <= 0.0 {
        return MIX_OFF_DB;
    }
    let beta_db = if ax <= t[0].0 {
        t[0].1 + 20.0 * (ax / t[0].0).log10()
    } else if ax >= t[t.len() - 1].0 {
        t[t.len() - 1].1
    } else {
        let i = t.iter().position(|p| p.0 >= ax).unwrap();
        let (a, b) = (t[i - 1], t[i]);
        a.1 + (b.1 - a.1) * (ax - a.0) / (b.0 - a.0)
    };
    (beta_db + SIDE_DB_AT_10K).max(MIX_OFF_DB)
}

/// Linear side chain gain for `mix` dB (exactly 0 at or below `MIX_OFF_DB`).
fn mix_gain(mix_db: f64) -> f64 {
    if mix_db <= MIX_OFF_DB {
        0.0
    } else {
        db_to_lin(mix_db - SIDE_DB_AT_10K)
    }
}

/// First-order DC blocker.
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

/// A cascade of two biquads (transposed direct form II), state flushed to zero below 1e-30 (a
/// long silence must not leave denormals in the feedback path).
#[derive(Clone, Copy)]
struct Pair {
    c: [Coefs; 2],
    z: [[f64; 2]; 2],
}

impl Pair {
    fn new(c: [Coefs; 2]) -> Pair {
        Pair { c, z: [[0.0; 2]; 2] }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let mut y = x;
        for (c, z) in self.c.iter().zip(self.z.iter_mut()) {
            let o = c.b0 * y + z[0];
            z[0] = c.b1 * y - c.a1 * o + z[1];
            z[1] = c.b2 * y - c.a2 * o;
            for v in z.iter_mut() {
                if v.abs() < 1e-30 {
                    *v = 0.0;
                }
            }
            y = o;
        }
        y
    }

    fn reset(&mut self) {
        self.z = [[0.0; 2]; 2];
    }
}

struct Channel {
    dry: Delay<f64>,
    hp: Pair,
    /// FIR history (circular, twice the length so a window is contiguous)
    hist: Vec<f64>,
    pos: usize,
    /// what the oversampler's latency leaves to the total
    pad: Delay<f64>,
    os: Oversampler,
    dc: DcBlock,
    /// the same oversampler around nothing, and the same DC removal: the band's linear part as it
    /// reaches the output (the report's harmonics are the band minus a gain times this)
    lin: Oversampler,
    dc_h: DcBlock,
    env: f64,
    // report filters: input and output in the dip band and above 5 kHz, the side above 5 kHz
    in_dip: Pair,
    out_dip: Pair,
    in_top: Pair,
    out_top: Pair,
    side_top: Pair,
}

impl Channel {
    fn new(sr: f64, fir_len: usize) -> Channel {
        let (off, os, total) = latency_for(sr);
        let hp = [Coefs::highpass(HP_HZ, HP_QS[0], sr), Coefs::highpass(HP_HZ, HP_QS[1], sr)];
        let dip = Coefs::bandpass(DIP_HZ, DIP_Q, sr);
        let top = [Coefs::highpass(TOP_HZ, HP_QS[0], sr), Coefs::highpass(TOP_HZ, HP_QS[1], sr)];
        Channel {
            dry: Delay::new(total),
            hp: Pair::new(hp),
            hist: vec![0.0; 2 * fir_len],
            pos: 0,
            pad: Delay::new(total - off - os),
            os: Oversampler::new(oversampling(sr)),
            lin: Oversampler::new(oversampling(sr)),
            dc_h: DcBlock::default(),
            dc: DcBlock::default(),
            env: 0.0,
            in_dip: Pair::new([dip, dip]),
            out_dip: Pair::new([dip, dip]),
            in_top: Pair::new(top),
            out_top: Pair::new(top),
            side_top: Pair::new(top),
        }
    }

    fn reset(&mut self) {
        self.dry.reset();
        self.hp.reset();
        self.hist.iter_mut().for_each(|v| *v = 0.0);
        self.pos = 0;
        self.pad.reset();
        self.os.reset();
        self.lin.reset();
        self.dc_h = DcBlock::default();
        self.dc = DcBlock::default();
        self.env = 0.0;
        for p in [&mut self.in_dip, &mut self.out_dip, &mut self.in_top, &mut self.out_top, &mut self.side_top] {
            p.reset();
        }
    }

    /// One sample through the high-pass and the FIR.
    #[inline]
    fn side_filter(&mut self, x: f64, fir: &[f64]) -> f64 {
        let n = fir.len();
        let v = self.hp.process(x);
        // newest sample at pos and pos + n; the window hist[pos .. pos + n] runs newest -> oldest
        self.pos = if self.pos == 0 { n - 1 } else { self.pos - 1 };
        self.hist[self.pos] = v;
        self.hist[self.pos + n] = v;
        let w = &self.hist[self.pos..self.pos + n];
        let mut acc = 0.0;
        for (h, s) in fir.iter().zip(w) {
            acc += h * s;
        }
        if acc.abs() < 1e-30 {
            0.0
        } else {
            acc
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Sums {
    input: f64,
    output: f64,
    side: f64,
    /// the band after the curve (vd) and its linear part (ld), both after the oversampler, without
    /// DC, times mix: sums of vd^2, vd ld, ld^2. Harmonics = what one gain on ld cannot explain
    /// (the curve's compression of the fundamental is not a harmonic: a tone at 13 kHz has none
    /// below Nyquist)
    harm_vv: f64,
    harm_vl: f64,
    harm_ll: f64,
    in_dip: f64,
    out_dip: f64,
    in_top: f64,
    out_top: f64,
    side_top: f64,
}

pub struct Excite {
    // parameters, real units
    mix_db: f64,
    drive_db: f64,
    out_db: f64,
    // prepared state
    sr: f64,
    channels: usize,
    latency: usize,
    fir: Vec<f64>,
    /// the band's gain INCLUDING `out` (mix x out), glided as one value: two linear gains gliding
    /// separately overshoot (mix up while out comes down: the product rises first)
    band_s: Smoother,
    drive_s: Smoother,
    out_s: Smoother,
    dc_coef: f64,
    env_keep: f64,

    chans: Vec<Channel>,
    // statistics
    level: DbHistogram,
    sounding: u64,
    sums: Sums,
    samples: u64,
}

const DEFAULT_MIX_DB: f64 = -13.27;

impl Excite {
    pub fn new() -> Self {
        Excite {
            mix_db: DEFAULT_MIX_DB,
            drive_db: 0.0,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            latency: latency_for(FIR_RATE).2,
            fir: Vec::new(),
            band_s: Smoother::new(mix_gain(DEFAULT_MIX_DB), GLIDE_S, 48000.0, 1e-7),
            drive_s: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-6),
            out_s: Smoother::new(1.0, GLIDE_S, 48000.0, 1e-7),
            dc_coef: 0.0,
            env_keep: 0.0,

            chans: Vec::new(),
            level: DbHistogram::new(0.1, 140.0),
            sounding: 0,
            sums: Sums::default(),
            samples: 0,
        }
    }

    fn update_targets(&mut self, now: bool) {
        let out = db_to_lin(self.out_db);
        let targets = [(&mut self.band_s, mix_gain(self.mix_db) * out), (&mut self.drive_s, self.drive_db), (&mut self.out_s, out)];
        for (sm, t) in targets {
            if now || !self.sr.is_normal() {
                sm.set_now(t);
            } else {
                sm.set_target(t);
            }
        }
    }

    fn clear_statistics(&mut self) {
        self.level.reset();
        self.sounding = 0;
        self.sums = Sums::default();
        self.samples = 0;
    }

    /// The side chain's linear response (high-pass x FIR) at `f` Hz, as designed at `sr`: (dB,
    /// degrees, against the delayed dry path). For tests and the manual.
    #[doc(hidden)]
    pub fn side_response(sr: f64, f: f64) -> (f64, f64) {
        let fir = side_fir(sr);
        let w = 2.0 * std::f64::consts::PI * f / sr;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, h) in fir.iter().enumerate() {
            re += h * (w * n as f64).cos();
            im -= h * (w * n as f64).sin();
        }
        let (mut hr, mut hi) = (re, im);
        for q in HP_QS {
            let (m, p) = Coefs::highpass(HP_HZ, q, sr).response(f, sr);
            let (cr, ci) = (m * p.cos(), m * p.sin());
            (hr, hi) = (hr * cr - hi * ci, hr * ci + hi * cr);
        }
        // against the dry path, which is delayed by the FIR's offset plus the oversampler (the
        // oversampler delays the side path by the same amount, so only the offset counts here)
        let off = latency_for(sr).0 as f64;
        let ph = hi.atan2(hr) + w * off;
        (10.0 * (hr * hr + hi * hi).log10(), ((ph.to_degrees() + 180.0).rem_euclid(360.0)) - 180.0)
    }
}

impl Default for Excite {
    fn default() -> Self {
        Self::new()
    }
}

const HELP: &str = "\
Exciter: adds a band of the signal's own top, slightly distorted, back to it. The Waves 'Aphex
Vintage Exciter' slot (song chains: last before the limiter on the lead, 'to warm the top back up'
after the cuts). Matched to the Aphex by measurement: the same side chain filter (magnitude and
phase), the same harmonics against level, the same knob (NOTES.md has the numbers).

What it does: a copy of the signal goes through a fixed filter (a steep high-pass around 400 Hz-1
kHz rising slowly to +9.8 dB at 12.5 kHz) and a gently distorting curve (2nd harmonic first, then
3rd, then a soft clip), and is added to the untouched signal at `mix`. The band's phase turns
through a full circle, so the sum is not just 'more top': at the chain's setting it is +1.2..1.7
dB at 5-16 kHz AND -0.8 dB around 1.25 kHz (a hole that deepens fast with mix: -7.8 dB at mix +8).

Parameters:
  mix    dB: the band's level against the dry signal at 10 kHz (small signal). -60 = off (exactly
         the input, delayed by the latency). Coming from the Aphex (Mode Mix1, Input 0):
           AX Mix  1     2     3     4     4.49   5     6     7     8     9     10
           mix   -47.2 -32.0 -23.5 -17.6 -13.3  -9.0  -3.5  +2.9  +8.1  +12.1 +13.2
         The knob is steep: 4.5 -> 5 is +4.3 dB of band, 5 -> 8 is +17 dB.
         What the sum does (third octaves, output - input, on a lead):
           mix -13.3 (AX 4.5): 1k -0.6, 1.25k -0.8, 1.6k -0.7, 5k +1.2, 10k +1.7, 16k +1.6 dB
           mix  -9.0 (AX 5):   1k -1.0, 1.25k -1.4, 1.6k -1.2, 5k +2.0, 10k +2.6, 16k +2.6 dB
           mix  +8.1 (AX 8):   1k -7.2, 1.25k -7.8, 1.6k +0.5, 5k +9.8, 10k +10.9, 16k +11.7 dB
         (lead at -23 LUFS; the Aphex at the same settings is within 0.15 dB of these, 0.35 dB in
         the hole at AX 8)
  drive  dB into the curve, taken off again after it: more or less harmonics, the same linear
         band. 0 = the Aphex. The Aphex's Input knob is a plain gain on everything:
         Input +X dB = drive X, out X.
  out    dB on the whole output (the Aphex's Output; the chains use +2.5).

Level: the band's linear part does not depend on the input level until the band itself gets near
-15 dBFS (the curve is linear to 0.15 dB below that); then it compresses: AX Mix 5 on a lead
gives +2.45 dB at 8 kHz at -23 LUFS, +2.17 at -16, +1.59 at -9 (the Aphex: 0.11 dB more at each).
A hotter input gives LESS top, not more. Harmonics grow ~1.2 dB per dB of level (2nd harmonic
-59 dBc of the band at -43 dBFS, -38 at -25, -23 at -7).

Song chain (rzhavy / grustno: Aphex Mode Mix1, AX Mix 4.5, Output +2.5): mix=-13.27 out=2.5.

Report (`did`):
  band_db              power of the added band against the input (dB, negative = under it)
  band_top_db          the same above 5 kHz (the band against the input's own top)
  change_dip_db        output against input in a band around 1.2 kHz (the hole: below 0)
  change_top_db        output against input above 5 kHz (the lift)
                       (all of these before `out`: they describe the exciter, not the gain)
  harmonics_db         what the curve added that reaches the output: the band minus the best
                       single gain times its linear part (after the oversampler, without DC; the
                       curve's compression of the fundamental is not counted; the DC step a loud
                       top makes as it starts, gone in ~17 ms, is), dB under the output
  onset_dbfs           level of the band (a sine's peak, dBFS, before the curve) where its
                       harmonics reach -40 dBc, at this drive
  band_level_re_onset  {p50_db, p95_db, max_db}: the band's level (peak envelope, 20 ms
                       release, sounding parts) against that onset: below 0 = clean
  working_pct          % of the sounding time the band was over the onset
  sounding_pct         % of the time the band (before the curve, with drive) was above -90 dBFS
A band_top_db near 0 or above, or a change_dip_db under -3, means a mix far past the chains'.
Changes glide over ~20 ms. Not modelled: the Aphex's Noise and Mains (hiss and hum, off by
default there), its Mode Mix2 / AX / BP, its 10 Hz high-pass and +0.1..0.2 dB at 5-12 kHz on the
dry path (here the dry path is untouched). Aliasing is lower than the Aphex's (8x oversampling).
Latency: 71 samples at 48 kHz, 70 at 44.1, 142 at 96 (~1.5 ms), reported to the host.";

impl Module for Excite {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "excite", name: "Excite", summary: "harmonic exciter for the top end (the Aphex slot)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("mix", "Mix", "dB", MIX_OFF_DB, 15.0, DEFAULT_MIX_DB, 0.01).help("level of the added band against the dry signal at 10 kHz; -60 = off; Aphex AX Mix 4.5 = -13.3, 5 = -9.0"),
            ParamSpec::float("drive", "Drive", "dB", -24.0, 24.0, 0.0, 0.01).help("level into the harmonic curve, compensated after it: more or fewer harmonics, same band"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        self.latency = latency_for(sample_rate).2;
        self.fir = side_fir(sample_rate);
        self.chans = (0..channels).map(|_| Channel::new(sample_rate, self.fir.len())).collect();
        for sm in [&mut self.band_s, &mut self.drive_s, &mut self.out_s] {
            sm.set_time(GLIDE_S, sample_rate);
        }
        self.dc_coef = 1.0 - tau_coef(1.0 / (2.0 * std::f64::consts::PI * DC_HZ), sample_rate);
        self.env_keep = 1.0 - tau_coef(ENV_RELEASE_S, sample_rate);
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_MIX => self.mix_db = value,
            P_DRIVE => self.drive_db = value,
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
        let silence = db_to_lin(SILENCE_DB);
        let fir = &self.fir;
        let mut sums = self.sums;
        for i in 0..n {
            let side_gain = self.band_s.next();
            let dd = self.drive_s.next();
            let out = self.out_s.next();
            // the band's gain before `out`, for the report (`out` is never 0: -24 dB at least)
            let mix = side_gain / out;
            let (g, inv) = if dd == 0.0 { (1.0, 1.0) } else { (db_to_lin(dd), db_to_lin(-dd)) };
            let mut level = 0.0f64;
            for (ch, buf) in self.chans.iter_mut().zip(io.iter_mut()).take(nch) {
                let x = buf[i] as f64;
                let s = ch.side_filter(x, fir);
                let u = ch.pad.process(s);
                let vr = ch.os.process(u, &mut |s| curve(g * s) * inv);
                let ld = ch.dc_h.process(ch.lin.process(u, &mut |s| s), self.dc_coef) * mix;
                let v = ch.dc.process(vr, self.dc_coef);
                let dry = ch.dry.process(x);
                let side = v * side_gain;
                let y = dry * out + side;
                buf[i] = y as f32;
                // statistics
                // (before `out`: the report describes the exciter, not the output gain)
                let band = v * mix;
                let yp = dry + band;
                sums.input += x * x;
                sums.output += yp * yp;
                sums.side += band * band;
                let vd = v * mix;
                sums.harm_vv += vd * vd;
                sums.harm_vl += vd * ld;
                sums.harm_ll += ld * ld;
                let (a, b) = (ch.in_dip.process(x), ch.out_dip.process(yp));
                sums.in_dip += a * a;
                sums.out_dip += b * b;
                let (a, b, c) = (ch.in_top.process(x), ch.out_top.process(yp), ch.side_top.process(band));
                sums.in_top += a * a;
                sums.out_top += b * b;
                sums.side_top += c * c;
                let au = (u * g).abs();
                ch.env = if au > ch.env { au } else { ch.env * self.env_keep };
                if ch.env < 1e-30 {
                    ch.env = 0.0;
                }
                level = level.max(ch.env);
            }
            if level > silence {
                self.sounding += 1;
                self.level.push(20.0 * level.log10() - ONSET_DBFS + HIST_OFFSET);
            }
        }
        self.sums = sums;
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let onset = round_to(ONSET_DBFS - self.drive_db, 2);
        let s = &self.sums;
        if self.sounding == 0 || s.input <= 0.0 {
            return json!({"onset_dbfs": onset, "sounding_pct": 0.0});
        }
        let ratio = |a: f64, b: f64| round_to(10.0 * (a.max(1e-30) / b.max(1e-30)).log10(), 2);
        let p = |q: f64| round_to(self.level.percentile_above(q, 0.0) - HIST_OFFSET, 2);
        let n = self.samples.max(1) as f64;
        json!({
            "band_db": ratio(s.side, s.input),
            "band_top_db": ratio(s.side_top, s.in_top),
            "change_dip_db": ratio(s.out_dip, s.in_dip),
            "change_top_db": ratio(s.out_top, s.in_top),
            "harmonics_db": ratio(if s.harm_ll > 0.0 { (s.harm_vv - s.harm_vl * s.harm_vl / s.harm_ll).max(0.0) } else { 0.0 }, s.output),
            "onset_dbfs": onset,
            "band_level_re_onset": {"p50_db": p(50.0), "p95_db": p(95.0), "max_db": round_to(self.level.max() - HIST_OFFSET, 2)},
            "working_pct": round_to(100.0 * self.level.share_above(HIST_OFFSET), 2),
            "sounding_pct": round_to(100.0 * self.sounding as f64 / n, 2),
        })
    }
}
