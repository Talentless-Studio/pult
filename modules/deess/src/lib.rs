//! Pult DeEss: split-band de-esser (the FabFilter Pro-DS slot: after the compressor on every
//! voice). Fitted to Pro-DS "Single Vocal" by measurement: `NOTES.md`.
//!
//! Signal flow per sample (stereo: one detector on the mid, the same gain on both channels):
//!
//! ```text
//! x --+--> [ring] --> centre x_c, low_c = L * x (zero-phase low part) --> delay ----------+
//!     |                                                                                   v
//!     |                       split:  y = low + g * (x - low)     wide:  y = g * x   <--- g
//!     |                                                                                   ^
//!     +--> mid -> side chain: HP 24 dB/oct at `lo`, LP 12 dB/oct at `hi` = e              |
//!                 D = peak(|e|, hold 4.6 ms, release 0.9 ms) in dB + 6.3                  |
//!                 s = (D - thr) / -thr, 0..1      (range reached when D reads 0 dBFS)     |
//!                 trigger: on at D >= thr + 7.9, off below thr + 0.9 (hysteresis)         |
//!                 w = how much of the signal is in the band (band vs whole, 0..1)         |
//!                 r = range * s * w while on -> three 2.9 ms one-poles -> delay ----------+
//! ```
//!
//! The low part `L` is the two-sided exponential kernel `a^|n|` (normalised), i.e. a first-order
//! low-pass run forwards and backwards: zero phase, `|L| = 1 / (1 + (f/fc)^2)`, `fc = lo / 4`.
//! So the band `x - low` is `(f/fc)^2 / (1 + (f/fc)^2)` of the signal and the split sums back to
//! the input EXACTLY (`g = 1` gives `y = x` bit for bit). This is the shape Pro-DS's "Split Band"
//! has (measured to 0.05 dB). The detector's audio runs `lookahead` behind the side chain; the
//! module's latency is `max(lookahead, the kernel's half length)`.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs};
use pult_dsp::delay::Delay;
use pult_dsp::sliding::SlidingMin;
use pult_dsp::stats::DbHistogram;
use pult_dsp::util::{db_to_lin, ms_to_samples, round_to, tau_coef};
use serde_json::{json, Value};

// ---- the detector, fitted to Pro-DS "Single Vocal" (tools/fitgain.py, NOTES.md) -------------
/// dB added to the peak of the side-chain band: the detector reads `thr` for a band peak of
/// `thr - DET_OFFSET_DB` dBFS
const DET_OFFSET_DB: f64 = 6.31;
/// peak detector: hold, then exponential release
const DET_HOLD_MS: f64 = 4.65;
const DET_RELEASE_MS: f64 = 0.92;
/// the reduction switches on once the detector reads this far above `thr`, off below `T_OFF`
const TRIGGER_ON_DB: f64 = 7.89;
const TRIGGER_OFF_DB: f64 = 0.87;
/// band vs whole signal (mean squares over REL_TAU_MS): no reduction below REL_FLOOR_DB, full
/// reduction from REL_FLOOR_DB + REL_SPAN_DB up
const REL_TAU_MS: f64 = 3.28;
const REL_FLOOR_DB: f64 = -7.7;
const REL_SPAN_DB: f64 = 5.36;
/// the reduction (dB) is smoothed by three one-poles of this time constant
const SMOOTH_MS: f64 = 2.93;
const SMOOTH_STAGES: usize = 3;
// ---- the rest -----------------------------------------------------------------------------
/// split kernel: `a^|n|` is cut where it falls under this (relative to its centre)
const KERNEL_TAIL: f64 = 1e-5;
/// lowest `lo`: sets the room for the kernel (and so the shortest latency)
const LO_MIN: f64 = 2000.0;
const MAX_LOOKAHEAD_MS: f64 = 20.0;
/// below this much reduction (dB) a decaying envelope is exactly 0 again
const SNAP_DB: f64 = 1e-6;
/// a `mode` switch crossfades split <-> wide over this time constant; a `lo` change crossfades
/// the old split kernel into the new one linearly over KERNEL_FADE_MS
const MODE_MS: f64 = 5.0;
const KERNEL_FADE_MS: f64 = 10.0;
/// the side-chain band passing less than this (its best gain, dB) is reported as a problem
const NARROW_DB: f64 = -3.0;
/// reduction at or above this counts as "working"
const ACTIVE_DB: f64 = 0.1;
/// "voiced": the input's mean square over VOICED_TAU_MS above -50 dBFS (speech at -23 LUFS:
/// pauses and room noise stay under it)
const VOICED_TAU_MS: f64 = 10.0;
/// (-50 dBFS as a mean square)
const VOICED_MS: f64 = 1e-5;

const P_THR: usize = 0;
const P_RANGE: usize = 1;
const P_LO: usize = 2;
const P_HI: usize = 3;
const P_MODE: usize = 4;
const P_LOOKAHEAD: usize = 5;
const P_LISTEN: usize = 6;

const MODE_SPLIT: usize = 0;
const LISTEN_OFF: usize = 0;
const LISTEN_BAND: usize = 1;

const HELP: &str = "\
De-esser: turns down sibilants (s, sh, ts, ch) and nothing else. The replacement for FabFilter
Pro-DS in 'Single Vocal' mode: with the same Threshold, Range and side-chain band it does what
Pro-DS does on the user's voice (fitted on their takes, see modules/deess/NOTES.md), so a Pro-DS
setting carries over number for number.

How it decides (one detector on the mid of a stereo signal, the same gain on both channels):
  - it listens to the sibilance band `lo`..`hi` (24 dB/oct below `lo`, 12 dB/oct above `hi`);
  - the reduction is range x (P + 6.3 - thr) / -thr, P = the band's peak level in dBFS, capped at
    `range`: it grows with the level and reaches `range` when the band peaks near -6.3 dBFS;
  - it switches ON only once P reaches thr + 1.6 dB (so the first step is ~a third of `range`)
    and OFF when P falls under thr - 5.4 dB: a sibilant is taken as a whole, quiet hiss is not;
  - only while the band carries most of the signal (the band within ~2 dB of the whole signal
    counts fully, 7.7 dB or more under it not at all): bright vowels and 'sh' under a loud vowel
    are left alone. This is what Pro-DS calls 'Single Vocal'.
  - the gain moves with three 2.9 ms smoothing stages; `lookahead` lets it start before the
    sibilant (default 12 ms: most of the reduction is in place when the sibilant starts).

Parameters:
  thr        threshold (dB, as Pro-DS shows it). Lower = more de-essing. -22 for speech / vocals
             at -23 LUFS. On the user's takes 8 dB lower (-22 -> -30) made it work 1.4-1.9 x
             as often.
  range      the most it takes off (dB). 3-5 for a voice; 8+ is a lisp.
  lo, hi     the side-chain band (Hz). 7000 / 14000 = Pro-DS's defaults; a darker voice or
             'sh' sounds: lo 5000. `lo` also sets the split: what goes down is a gentle shelf
             (amplitude share of the reduction (f/fc)^2 / (1 + (f/fc)^2), fc = lo/4): half at
             lo/4 (1.75 kHz for 7 kHz), 0.8 at lo/2, 0.94 at lo, and still a quarter at 1 kHz
             (range 4 takes ~0.8 dB off 1 kHz while it works). A change of `lo` while it works
             crossfades to the new shelf over 10 ms. If lo >= hi or the band is so narrow that it
             passes under -3 dB anywhere, the report carries a `problem`.
  mode       split (default): only the shelf above ~lo/4 goes down, exactly the input when idle.
             wide: the whole signal goes down (Pro-DS's default; dulls the voice more audibly).
             A switch while it works crossfades over ~5 ms.
  lookahead  how far the detector runs ahead of the audio (ms); sets the latency
             (latency = max(lookahead, 3.67 ms at 48 kHz)). A change that moves the latency
             clears the audio state (a short gap); one that moves no sample does nothing.
  listen     off | band (hear the side-chain band the detector listens to) | removed (hear only
             what is taken out). For checking by ear; never leave it on in a chain.

Report (`did`):
  reduction {active_pct, median_db, p95_db, max_db, mean_db}: of the sibilance band over the run
    (median and p95 while active, i.e. at 0.1 dB or more);
  voiced {time_pct, active_pct, mean_db}: time_pct = share of the run with voice (input above
    -50 dBFS as a 10 ms average), active_pct = share of THAT time it was working, mean_db = the mean
    reduction over that time;
  band_loss_db: how much energy the output has lost in the side-chain band (`lo`..`hi`, so it
    follows the band you set) over the whole run, in dB: the band of the output against the band
    of the input. This is what the ear hears as a duller voice and what the session's
    `change.tone` shows at 6-16 kHz;
  problem (only when there is one): the band as set cannot work (lo >= hi, or too narrow).

How to read it (speech at -23 LUFS, raw P120 takes):
  well set (thr -22, range 4): voiced.active_pct 4-6 %, reduction.median ~1.3 dB, max ~3 dB,
    band_loss_db 1.2-1.8 dB, change.tone of the slot -1..-2 dB at 8-12.5 kHz, -0.6..-1 at 6.3k,
    under 0.3 dB at 4 kHz and below;
  mis-set (Pro-DS's own defaults: wide, -36, range 6 = `mode=wide thr=-36 range=6`):
    voiced.active_pct ~11 %, reduction.median ~2.6 dB, band_loss_db 3.2-3.8 dB, change.tone
    -3..-4 dB at 8-12.5 kHz, -1.9..-2.8 at 6.3k AND -0.5..-1.6 dB at 5 kHz: the voice is duller.
    That is the failure that started Pult.
  The share of time is small either way: sibilants carry most of the energy above 5 kHz, so
  band_loss_db (and change.tone), not active_pct, says whether the voice got duller.";

/// The detector side: side-chain band, peak detector, trigger, relative weight, smoothing.
struct Detector {
    hp: [Biquad; 2],
    lp: Biquad,
    hold: SlidingMin,
    peak: f64,
    on: bool,
    band_ms: f64,
    full_ms: f64,
    smooth: [f64; SMOOTH_STAGES],
}

impl Detector {
    fn new(hold_window: usize) -> Self {
        Detector { hp: [Biquad::default(); 2], lp: Biquad::default(), hold: SlidingMin::new(hold_window), peak: 0.0, on: false, band_ms: 0.0, full_ms: 0.0, smooth: [0.0; SMOOTH_STAGES] }
    }

    fn reset(&mut self) {
        self.hp.iter_mut().for_each(Biquad::reset);
        self.lp.reset();
        self.hold.reset();
        self.peak = 0.0;
        self.on = false;
        self.band_ms = 0.0;
        self.full_ms = 0.0;
        self.smooth = [0.0; SMOOTH_STAGES];
    }
}

/// Per-sample constants derived from the parameters and the sample rate.
#[derive(Clone, Copy)]
struct Coefs2 {
    hp: [Coefs; 2],
    lp: Coefs,
    release: f64,
    rel: f64,
    smooth: f64,
    voiced: f64,
    mode: f64,
    fade: f64,
}

pub struct Deess {
    // parameters, real units
    thr: f64,
    range: f64,
    lo: f64,
    hi: f64,
    mode: usize,
    lookahead_ms: f64,
    listen: usize,
    // prepared state
    sr: f64,
    channels: usize,
    k: Coefs2,
    /// split kernel l[0..=half_used] (one side, l[0] = centre), normalised over both sides
    kernel: Vec<f64>,
    half_used: usize,
    /// the kernel before the last `lo` change, faded out over KERNEL_FADE_MS (`fade` 0 -> 1)
    kernel_old: Vec<f64>,
    half_used_old: usize,
    fade: f64,
    /// split share of the output: 1 = split, 0 = wide, moving towards `mode` (MODE_MS)
    split_mix: f64,
    /// the side chain's best gain (dB): under NARROW_DB the band is reported as a problem
    band_peak_db: f64,
    /// `configure` ran at the current rate (a look-ahead change that moves no sample is skipped)
    configured: bool,
    /// room for the kernel: the ring holds 2 * half + 1 samples, the centre is `half` behind
    half: usize,
    latency: usize,
    lookahead: usize,
    det: Detector,
    /// per channel: the last 2 * half + 1 input samples, written twice (contiguous reads)
    rings: Vec<Vec<f64>>,
    ring_pos: usize,
    /// per channel: delays from the kernel centre to the output (latency - half)
    x_delays: Vec<Delay<f64>>,
    low_delays: Vec<Delay<f64>>,
    /// gain (reduction dB) from the detector to the audio (latency - lookahead)
    gain_delay: Delay<f64>,
    /// side-chain band from the detector to the audio (latency), for `listen=band` and statistics
    band_delay: Delay<f64>,
    /// the side-chain band filters again, on the mid of the output (for band_loss_db)
    out_hp: [Biquad; 2],
    out_lp: Biquad,
    // statistics
    reduction: DbHistogram,
    voiced_env: f64,
    voiced_n: u64,
    voiced_active: u64,
    voiced_sum_db: f64,
    band_in: f64,
    band_out: f64,
    samples: u64,
}

impl Deess {
    pub fn new() -> Self {
        let id = Coefs::IDENTITY;
        Deess {
            thr: -22.0,
            range: 4.0,
            lo: 7000.0,
            hi: 14000.0,
            mode: MODE_SPLIT,
            lookahead_ms: 12.0,
            listen: LISTEN_OFF,
            sr: 0.0,
            channels: 0,
            k: Coefs2 { hp: [id; 2], lp: id, release: 0.0, rel: 1.0, smooth: 1.0, voiced: 1.0, mode: 1.0, fade: 1.0 },
            band_peak_db: 0.0,
            kernel: Vec::new(),
            half_used: 0,
            kernel_old: Vec::new(),
            half_used_old: 0,
            fade: 1.0,
            split_mix: 1.0,
            configured: false,
            half: 0,
            latency: 0,
            lookahead: 0,
            det: Detector::new(1),
            rings: Vec::new(),
            ring_pos: 0,
            x_delays: Vec::new(),
            low_delays: Vec::new(),
            gain_delay: Delay::new(0),
            band_delay: Delay::new(0),
            out_hp: [Biquad::default(); 2],
            out_lp: Biquad::default(),
            reduction: DbHistogram::gain_reduction(),
            voiced_env: 0.0,
            voiced_n: 0,
            voiced_active: 0,
            voiced_sum_db: 0.0,
            band_in: 0.0,
            band_out: 0.0,
            samples: 0,
        }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn mode_target(&self) -> f64 {
        if self.mode == MODE_SPLIT { 1.0 } else { 0.0 }
    }

    /// Side-chain filters and the time constants (no allocation).
    fn update_filters(&mut self) {
        if !self.prepared() {
            return;
        }
        let sr = self.sr;
        // 4th-order Butterworth: Q of the two sections (biquad::butterworth_qs(4), without allocating)
        let qs = [1.0 / (2.0 * (std::f64::consts::PI / 8.0).cos()), 1.0 / (2.0 * (3.0 * std::f64::consts::PI / 8.0).cos())];
        let hi = self.hi.min(0.45 * sr);
        self.k = Coefs2 {
            hp: [Coefs::highpass(self.lo, qs[0], sr), Coefs::highpass(self.lo, qs[1], sr)],
            lp: Coefs::lowpass(hi, std::f64::consts::FRAC_1_SQRT_2, sr),
            release: (-1000.0 / (DET_RELEASE_MS * sr)).exp(),
            rel: tau_coef(REL_TAU_MS * 0.001, sr),
            smooth: tau_coef(SMOOTH_MS * 0.001, sr),
            voiced: tau_coef(VOICED_TAU_MS * 0.001, sr),
            mode: tau_coef(MODE_MS * 0.001, sr),
            fade: 1.0 / (KERNEL_FADE_MS * 0.001 * sr),
        };
        // the band's best gain: a scan over 1 kHz .. 0.45 sr, 1/24 octave apart
        let mut best = f64::NEG_INFINITY;
        let mut f = 1000.0;
        while f <= 0.45 * sr {
            let g = self.k.hp[0].magnitude_db(f, sr) + self.k.hp[1].magnitude_db(f, sr) + self.k.lp.magnitude_db(f, sr);
            best = best.max(g);
            f *= 2f64.powf(1.0 / 24.0);
        }
        self.band_peak_db = best;
    }

    /// The split kernel a^|n|, fc = lo / 4, cut at KERNEL_TAIL, normalised to unit sum (no
    /// allocation). `fade`: the kernel in use so far fades out over KERNEL_FADE_MS (a run-time
    /// `lo` change); otherwise the new one applies at once.
    fn update_kernel(&mut self, fade: bool) {
        if !self.prepared() {
            return;
        }
        if fade {
            // what is heard now: old and new blended at `fade` (a blend of kernels is a kernel)
            let x = self.fade;
            for (o, &k) in self.kernel_old.iter_mut().zip(self.kernel.iter()) {
                *o = (1.0 - x) * *o + x * k;
            }
            self.half_used_old = if x < 1.0 { self.half_used_old.max(self.half_used) } else { self.half_used };
            self.fade = 0.0;
        } else {
            self.fade = 1.0;
        }
        let a = (-2.0 * std::f64::consts::PI * (self.lo / 4.0) / self.sr).exp();
        let used = ((KERNEL_TAIL.ln() / a.ln()).ceil() as usize).min(self.half);
        let mut sum = 0.0;
        for n in 0..=self.half {
            let v = if n <= used { a.powi(n as i32) } else { 0.0 };
            self.kernel[n] = v;
            sum += if n == 0 { v } else { 2.0 * v };
        }
        for v in self.kernel.iter_mut() {
            *v /= sum;
        }
        self.half_used = used;
    }

    /// Look-ahead changed: new delays, cleared audio state. Skipped when no sample moves (e.g.
    /// 12.00 -> 12.01 ms): clearing the delays would punch a hole of silence into running audio.
    fn configure(&mut self) {
        if !self.prepared() {
            return;
        }
        let lookahead = ms_to_samples(self.lookahead_ms, self.sr);
        let latency = lookahead.max(self.half);
        if self.configured && lookahead == self.lookahead && latency == self.latency {
            return;
        }
        self.configured = true;
        self.lookahead = lookahead;
        self.latency = latency;
        for c in 0..self.channels {
            self.x_delays[c].set_len(self.latency - self.half);
            self.low_delays[c].set_len(self.latency - self.half);
        }
        self.gain_delay.set_len(self.latency - self.lookahead);
        self.band_delay.set_len(self.latency);
        self.clear_audio();
    }

    fn clear_audio(&mut self) {
        self.det.reset();
        for r in self.rings.iter_mut() {
            r.fill(0.0);
        }
        self.ring_pos = 0;
        for d in self.x_delays.iter_mut().chain(self.low_delays.iter_mut()) {
            d.reset();
        }
        self.gain_delay.reset();
        self.band_delay.reset();
        self.out_hp.iter_mut().for_each(Biquad::reset);
        self.out_lp.reset();
        self.voiced_env = 0.0;
        self.split_mix = self.mode_target();
        self.fade = 1.0;
    }

    fn clear_statistics(&mut self) {
        self.reduction.reset();
        self.voiced_n = 0;
        self.voiced_active = 0;
        self.voiced_sum_db = 0.0;
        self.band_in = 0.0;
        self.band_out = 0.0;
        self.samples = 0;
    }

    /// One detector step on the mid signal: (side-chain band sample, reduction in dB).
    #[inline]
    fn detect(&mut self, mid: f64) -> (f64, f64) {
        let k = &self.k;
        let d = &mut self.det;
        let h0 = d.hp[0].process(&k.hp[0], mid);
        let h1 = d.hp[1].process(&k.hp[1], h0);
        let e = d.lp.process(&k.lp, h1);
        // peak: hold over DET_HOLD_MS, then exponential release
        let held = -d.hold.process(-e.abs());
        d.peak = held.max(d.peak * k.release);
        if d.peak < 1e-15 {
            d.peak = 0.0;
        }
        // band vs whole
        d.band_ms += (e * e - d.band_ms) * k.rel;
        d.full_ms += (mid * mid - d.full_ms) * k.rel;
        if d.full_ms < 1e-30 {
            d.full_ms = 0.0;
            d.band_ms = 0.0;
        }
        let mut target = 0.0;
        if d.peak > 0.0 && self.range > 0.0 {
            let level = 20.0 * d.peak.log10() + DET_OFFSET_DB - self.thr;
            d.on = if d.on { level >= TRIGGER_OFF_DB } else { level >= TRIGGER_ON_DB };
            if d.on && d.band_ms > 0.0 {
                let s = (level / -self.thr).clamp(0.0, 1.0);
                let rel_db = 10.0 * (d.band_ms / d.full_ms).log10();
                let w = ((rel_db - REL_FLOOR_DB) / REL_SPAN_DB).clamp(0.0, 1.0);
                target = self.range * s * w;
            }
        } else {
            d.on = false;
        }
        // smoothing (dB); a decayed tail snaps to exactly 0
        let mut v = target;
        for st in d.smooth.iter_mut() {
            *st += (v - *st) * k.smooth;
            v = *st;
        }
        if target == 0.0 && d.smooth.iter().all(|&s| s < SNAP_DB) {
            d.smooth = [0.0; SMOOTH_STAGES];
            v = 0.0;
        }
        (e, v)
    }

    /// A side-chain band that cannot work as set (lo at or above hi, or too narrow to pass a
    /// sibilant at full level): the detector then reads low and the de-esser hardly works.
    fn problem(&self) -> Option<String> {
        if !self.prepared() {
            return None;
        }
        let hi = self.hi.min(0.45 * self.sr);
        if self.lo >= hi {
            Some(format!(
                "lo {} Hz >= hi {} Hz: the side-chain band is empty (it passes at most {:.1} dB), so the de-esser hardly ever works; set lo below hi",
                self.lo, hi, self.band_peak_db
            ))
        } else if self.band_peak_db < NARROW_DB {
            Some(format!(
                "side-chain band {}..{} Hz is too narrow: it passes at most {:.1} dB, so the detector reads that much low and the reduction stays under range; widen the band or lower thr by as much",
                self.lo, hi, self.band_peak_db
            ))
        } else {
            None
        }
    }
}

impl Default for Deess {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Deess {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "deess", name: "DeEss", summary: "split-band de-esser: turns down sibilants, nothing else", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("thr", "Threshold", "dB", -60.0, -1.0, -22.0, 0.01).help("as Pro-DS's Threshold: lower = more de-essing; -22 for a voice at -23 LUFS"),
            ParamSpec::float("range", "Range", "dB", 0.0, 24.0, 4.0, 0.01).help("the most it takes off the sibilance band; 0 = off"),
            ParamSpec::log("lo", "Band Low", "Hz", LO_MIN, 16000.0, 7000.0, 1.0).help("low edge of the side-chain band the detector listens to; the split shelf is half way down at lo/4"),
            ParamSpec::log("hi", "Band High", "Hz", 4000.0, 20000.0, 14000.0, 1.0).help("high edge of the side-chain band"),
            ParamSpec::choice("mode", "Mode", &["split", "wide"], MODE_SPLIT).help("split: only the top (a shelf from ~lo/4 up) goes down; wide: the whole signal goes down"),
            ParamSpec::float("lookahead", "Lookahead", "ms", 0.0, MAX_LOOKAHEAD_MS, 12.0, 0.01).help("how far the detector runs ahead of the audio; latency = max(lookahead, 3.7 ms)"),
            ParamSpec::choice("listen", "Listen", &["off", "band", "removed"], LISTEN_OFF).help("band: hear the side-chain band; removed: hear only what is taken out; off for use"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        // room for the longest kernel (lo = LO_MIN)
        let a_min = (-2.0 * std::f64::consts::PI * (LO_MIN / 4.0) / sample_rate).exp();
        self.half = (KERNEL_TAIL.ln() / a_min.ln()).ceil() as usize;
        self.kernel = vec![0.0; self.half + 1];
        self.kernel_old = vec![0.0; self.half + 1];
        let span = 2 * self.half + 1;
        self.rings = (0..channels).map(|_| vec![0.0; 2 * span]).collect();
        let max_lookahead = ms_to_samples(MAX_LOOKAHEAD_MS, sample_rate);
        let max_latency = max_lookahead.max(self.half);
        self.x_delays = (0..channels).map(|_| Delay::with_capacity(max_latency)).collect();
        self.low_delays = (0..channels).map(|_| Delay::with_capacity(max_latency)).collect();
        self.gain_delay = Delay::with_capacity(max_latency);
        self.band_delay = Delay::with_capacity(max_latency);
        self.det = Detector::new(ms_to_samples(DET_HOLD_MS, sample_rate).max(1));
        self.update_filters();
        self.update_kernel(false);
        self.configured = false;
        self.configure();
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        let lo_before = self.lo;
        match index {
            P_THR => self.thr = value.min(-1.0),
            P_RANGE => self.range = value.max(0.0),
            P_LO => self.lo = value.max(LO_MIN),
            P_HI => self.hi = value,
            P_MODE => self.mode = value.round() as usize,
            P_LOOKAHEAD => self.lookahead_ms = value,
            P_LISTEN => self.listen = value.round() as usize,
            _ => return,
        }
        match index {
            P_LO if self.lo != lo_before => {
                self.update_filters();
                self.update_kernel(true);
            }
            P_HI => self.update_filters(),
            P_LOOKAHEAD => self.configure(),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.clear_audio();
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len());
        let span = 2 * self.half + 1;
        let inv = 1.0 / nch.max(1) as f64;
        let mode_target = self.mode_target();
        for i in 0..n {
            // detector on the mid
            let mut mid = 0.0;
            for ch in io.iter().take(nch) {
                mid += ch[i] as f64;
            }
            let (e, r_now) = self.detect(mid * inv);
            let r = self.gain_delay.process(r_now);
            let e_out = self.band_delay.process(e);
            let g = if r > 0.0 { db_to_lin(-r) } else { 1.0 };
            if self.split_mix != mode_target {
                self.split_mix += (mode_target - self.split_mix) * self.k.mode;
                if (self.split_mix - mode_target).abs() < 1e-6 {
                    self.split_mix = mode_target;
                }
            }
            let split = self.split_mix;
            let fade = self.fade;
            // audio: ring -> kernel centre -> delays -> gain
            let pos = self.ring_pos;
            let mut mid_out = 0.0;
            let mut mid_y = 0.0;
            for c in 0..nch {
                let x = io[c][i] as f64;
                let ring = &mut self.rings[c];
                ring[pos] = x;
                ring[pos + span] = x;
                // the last `span` samples, oldest first, contiguous
                let w = &ring[pos + 1..pos + 1 + span];
                let centre = self.half;
                let mut low = self.kernel[0] * w[centre];
                for t in 1..=self.half_used {
                    low += self.kernel[t] * (w[centre - t] + w[centre + t]);
                }
                if fade < 1.0 {
                    let mut old = self.kernel_old[0] * w[centre];
                    for t in 1..=self.half_used_old {
                        old += self.kernel_old[t] * (w[centre - t] + w[centre + t]);
                    }
                    low = old + fade * (low - old);
                }
                let xc = self.x_delays[c].process(w[centre]);
                let lc = self.low_delays[c].process(low);
                // split: low + g * (x - low); wide: g * x; a mode switch crossfades the two
                let y = if r <= 0.0 { xc } else { g * xc + (1.0 - g) * split * lc };
                mid_out += xc;
                mid_y += y;
                io[c][i] = match self.listen {
                    LISTEN_OFF => y,
                    LISTEN_BAND => e_out,
                    _ => xc - y,
                } as f32;
            }
            self.ring_pos = if pos + 1 == span { 0 } else { pos + 1 };
            if fade < 1.0 {
                self.fade = (fade + self.k.fade).min(1.0);
            }
            // the output's side-chain band (the input's is e_out: the same filters, delayed)
            let o0 = self.out_hp[0].process(&self.k.hp[0], mid_y * inv);
            let o1 = self.out_hp[1].process(&self.k.hp[1], o0);
            let eo = self.out_lp.process(&self.k.lp, o1);
            // statistics, aligned with the audio
            let m = mid_out * inv;
            self.voiced_env += (m * m - self.voiced_env) * self.k.voiced;
            if self.voiced_env < 1e-30 {
                self.voiced_env = 0.0;
            }
            self.reduction.push(r);
            if self.voiced_env > VOICED_MS {
                self.voiced_n += 1;
                self.voiced_sum_db += r;
                if r >= ACTIVE_DB {
                    self.voiced_active += 1;
                }
            }
            self.band_in += e_out * e_out;
            self.band_out += eo * eo;
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let r = self.reduction.report(ACTIVE_DB);
        let n = self.samples.max(1) as f64;
        let v = self.voiced_n.max(1) as f64;
        let loss = if self.band_in > 0.0 && self.band_out > 0.0 { -10.0 * (self.band_out / self.band_in).log10() } else { 0.0 };
        let mut out = json!({
            "reduction": {"active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db, "max_db": r.max_db, "mean_db": r.mean_db},
            "voiced": {
                "time_pct": round_to(100.0 * self.voiced_n as f64 / n, 2),
                "active_pct": round_to(100.0 * self.voiced_active as f64 / v, 2),
                "mean_db": round_to(self.voiced_sum_db / v, 3),
            },
            "band_loss_db": round_to(loss.max(0.0), 3),
        });
        if let Some(p) = self.problem() {
            out["problem"] = json!(p);
        }
        out
    }
}
