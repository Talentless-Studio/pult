//! Pult Limiter: true-peak look-ahead limiter (the Pro-L 2 slot: last on every voice and on the
//! master). This is the reference module: a new module copies its layout.
//!
//! Signal flow per sample:
//!
//! ```text
//! x --*pre--+--> delay (latency) ----------------------------------------> * gain -> * ceiling -> y
//!           |                                                                 ^
//!           +--> peak (true-peak detector) -> required gain r = 1/max(1,peak)  |
//!                 -> sliding minimum (look-ahead window)                       |
//!                 -> release: slow stage + fast stage (dB)                     |
//!                 -> two moving averages (the attack ramp) --------------------+
//! ```
//!
//! `pre` = gain - ceiling, so the limiter itself always works against 1.0 and the ceiling is a
//! plain output gain. Why the ceiling holds: every value entering the moving averages is <= the
//! required gain of every sample inside the look-ahead window, and an average of such values is
//! too. With `truepeak` on, "required gain" covers the inter-sample peaks on both sides of a
//! sample.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::delay::Delay;
use pult_dsp::sliding::{Boxcar, SlidingMin};
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::DbHistogram;
use pult_dsp::truepeak::TruePeakDetector;
use pult_dsp::util::{db_to_lin, ms_to_samples, round_to, tau_coef};
use serde_json::{json, Value};

const MAX_LOOKAHEAD_MS: f64 = 10.0;
/// time constant of the gain / ceiling glide after a parameter change
const PARAM_GLIDE_S: f64 = 0.02;
/// attack of the slow release stage: how long a level must stay over the ceiling before the slow
/// stage takes it over from the fast one
const SLOW_ATTACK_S: f64 = 0.06;
/// below this much reduction an envelope is exactly 0 dB again (so the untouched signal is bit-exact)
const SNAP_DB: f64 = 1e-4;
/// True-peak detector: taps per phase (its latency is half of this) and stop-band attenuation.
/// Chosen with `tests/explore.rs` (2026-12-10): with 24 taps / 60 dB the output of programme
/// material reads within 0.005 dB of the ceiling on 4x, 8x and 16x meters and a sine sweep to
/// 20 kHz within 0.01 dB on an 8x meter; 16 taps / 90 dB under-read tones above ~0.35 fs
/// (+0.15 dB). Making a sample respect its neighbours' peaks too (tried 1 and 2 on each side)
/// changed nothing measurable, so it is not done.
const TP_TAPS: usize = 24;
const TP_ATTEN_DB: f64 = 60.0;
/// gain reduction at or above this counts as "the limiter is working"
const ACTIVE_DB: f64 = 0.1;

const P_GAIN: usize = 0;
const P_CEILING: usize = 1;
const P_LOOKAHEAD: usize = 2;
const P_RELEASE: usize = 3;
const P_SLOW: usize = 4;
const P_LINK: usize = 5;
const P_TRUEPEAK: usize = 6;

const HELP: &str = "\
Brick-wall limiter. `gain` drives the signal into the `ceiling`; nothing leaves above the ceiling
(inter-sample peaks included while `truepeak` is on). Below the ceiling it is exactly unity plus
`gain`: the ceiling is a limit, not an output trim.

How it reacts: the gain comes down over `lookahead` ms before a peak and is exactly low enough at
the peak: no clipping, no overshoot. Two stages let go afterwards. The fast one returns after
`release` (0 = as fast as it came down). The slow one (`slow`) takes over within ~0.1 s when the
signal STAYS over the ceiling, so a sustained passage is turned down steadily and the fast stage
stops working on every wave crest.

Two characters, same knobs:
  fast (default: lookahead=0.18 release=0 slow=170): each wave crest over the ceiling is shaved
    in ~0.5 ms. Loudest, no pumping, the level between crests is untouched; costs distortion
    while it works, like a soft clipper (a steady tone 3 dB over: THD -39 dB at 1 kHz, -25 dB
    at 100 Hz; the slow stage takes about two thirds of it, the rest is shaved every cycle).
    This is what Pro-L 2 'Transparent' does at its defaults (its THD on the same tones: -31 and
    -25 dB): on the user's vocal takes the two null to -50..-56 dB at 1-3 dB of reduction and
    -37 dB at 6-8 dB.
  clean (lookahead=1.5 release=60 slow=500): the gain rides the envelope, 1-3 dB down for
    ~0.1 s after a peak. No distortion (THD below -100 dB), but about 1 LU quieter for the same
    drive at a few dB of reduction, and loud syllables are leveled. For bass-heavy material and
    steady tones, or when the limiter works hard and must not add harmonics.

Coming from Pro-L 2: gain = its Gain + its Output Level, ceiling = its Output Level (Pro-L trims
the whole signal by the output level, Pult does not; Gain 3 / Output -1 is gain=2 ceiling=-1, and
Gain 0 / Output -1, a plain 1 dB trim that only catches peaks, is gain=-1 ceiling=-1),
lookahead = its Lookahead, slow = its Release / 2.35 (it shows a 90 % time, this is a time
constant).

Typical: a voice that should peak at -1 dBTP: `gain` so that the report shows 1-3 dB of
reduction on the loudest words (max_db), active under ~1 % of the time in the fast character.
A master: ceiling=-1 (-2 before mp3), watch `gain_reduction`: median above ~3 dB or active
above ~30 % is audible squash; a large `slow_stage_db` means the whole passage is being turned
down: lower the gain instead.

Report (`did`): gain_reduction {active_pct, median_db, p95_db, max_db, mean_db} over the run
(median and p95 are taken while active, i.e. at 0.1 dB of reduction or more); `slow_stage_db` =
how much of the mean reduction the slow stage carried; `over_ceiling_pct` = share of samples
above the ceiling after gain. Loudness gained = `change.lufs` of the slot. The latency is
lookahead + 11 samples with truepeak on (lookahead - 1 sample with it off) and is reported to
the host.

Accuracy of the ceiling: on voice and music the output reads within 0.01 dB of the ceiling on any
true-peak meter. Full-band white noise and clipped square waves read differently on every meter
(up to +0.8 dB on a short-kernel BS.1770 meter for noise): that is the meters disagreeing about
signals that have no single true peak, not the limiter letting peaks through.";

/// One gain computer: required gain in, smooth gain out. One per channel (they are linked by
/// what is fed to them).
struct GainComputer {
    hold: SlidingMin,
    slow_db: f64,
    fast_db: f64,
    ramp1: Boxcar,
    ramp2: Boxcar,
}

impl GainComputer {
    fn new(max_window: usize) -> Self {
        GainComputer { hold: SlidingMin::new(max_window), slow_db: 0.0, fast_db: 0.0, ramp1: Boxcar::new(max_window, 1.0), ramp2: Boxcar::new(max_window, 1.0) }
    }

    /// `window`: the look-ahead in samples (>= 1).
    fn configure(&mut self, window: usize) {
        self.hold.set_window(window);
        // two averages whose combined support is exactly `window` samples: an S-shaped ramp
        let w1 = (window + 1) / 2;
        self.ramp1.set_window(w1);
        self.ramp2.set_window(window + 1 - w1);
        self.reset();
    }

    fn reset(&mut self) {
        self.hold.reset();
        self.ramp1.reset();
        self.ramp2.reset();
        self.slow_db = 0.0;
        self.fast_db = 0.0;
    }

    /// `required`: linear gain (<= 1) that keeps the newest sample under the ceiling.
    /// Returns (gain to apply to the delayed audio, the slow stage's share in dB).
    #[inline]
    fn process(&mut self, required: f64, k: &Coefs) -> (f64, f64) {
        let held = self.hold.process(required);
        let need_db = if held < 1.0 { 20.0 * held.log10() } else { 0.0 };
        if need_db == 0.0 && self.slow_db == 0.0 && self.fast_db == 0.0 {
            // idle: nothing to release, the ramps settle on exactly 1.0
            return (self.ramp2.process(self.ramp1.process(1.0)), 0.0);
        }
        // slow stage: drifts towards the need, quickly down, slowly up
        if k.slow_on {
            let c = if need_db < self.slow_db { k.slow_attack } else { k.slow_release };
            self.slow_db += (need_db - self.slow_db) * c;
            if self.slow_db > -SNAP_DB {
                self.slow_db = 0.0;
            }
        } else {
            self.slow_db = 0.0;
        }
        // fast stage: whatever the slow stage does not cover, at once; lets go exponentially
        // (release = 0: fast_keep is 0 and the fast stage is just the held need)
        let rest = (need_db - self.slow_db).min(0.0);
        self.fast_db = rest.min(self.fast_db * k.fast_keep);
        if rest == 0.0 && self.fast_db > -SNAP_DB {
            // only a releasing tail may snap: a need, however small, is never rounded away
            self.fast_db = 0.0;
        }
        let total_db = self.slow_db + self.fast_db;
        let target = if total_db < 0.0 { db_to_lin(total_db) } else { 1.0 };
        (self.ramp2.process(self.ramp1.process(target)), self.slow_db)
    }
}

/// Per-sample constants derived from the parameters and the sample rate.
#[derive(Clone, Copy)]
struct Coefs {
    fast_keep: f64,
    slow_on: bool,
    slow_attack: f64,
    slow_release: f64,
}

pub struct Limiter {
    // parameters, real units
    gain_db: f64,
    ceiling_db: f64,
    lookahead_ms: f64,
    release_ms: f64,
    slow_ms: f64,
    link: f64,
    truepeak: bool,
    tp_taps: usize,
    tp_atten: f64,
    // prepared state
    sr: f64,
    channels: usize,
    window: usize,
    latency: usize,
    /// delays and windows are built for `window` / `latency` (false until the first configure
    /// after `prepare`)
    configured: bool,
    coefs: Coefs,
    pre_db: Smoother,
    ceiling: Smoother,
    detectors: Vec<TruePeakDetector>,
    prev_peak: Vec<f64>,
    delays: Vec<Delay<f64>>,
    computers: Vec<GainComputer>,
    // statistics
    reduction: DbHistogram,
    slow_sum_db: f64,
    over: u64,
    samples: u64,
}

impl Limiter {
    pub fn new() -> Self {
        Limiter {
            gain_db: 0.0,
            ceiling_db: -1.0,
            lookahead_ms: 0.18,
            release_ms: 0.0,
            slow_ms: 170.0,
            link: 1.0,
            truepeak: true,
            tp_taps: TP_TAPS,
            tp_atten: TP_ATTEN_DB,
            sr: 0.0,
            channels: 0,
            window: 1,
            latency: 0,
            configured: false,
            coefs: Coefs { fast_keep: 0.0, slow_on: false, slow_attack: 1.0, slow_release: 1.0 },
            pre_db: Smoother::new(0.0, PARAM_GLIDE_S, 48000.0, 1e-4),
            ceiling: Smoother::new(1.0, PARAM_GLIDE_S, 48000.0, 1e-6),
            detectors: Vec::new(),
            prev_peak: Vec::new(),
            delays: Vec::new(),
            computers: Vec::new(),
            reduction: DbHistogram::gain_reduction(),
            slow_sum_db: 0.0,
            over: 0,
            samples: 0,
        }
    }

    /// For `tests/explore.rs` only (not a parameter): another true-peak detector kernel.
    #[doc(hidden)]
    pub fn with_detector(taps: usize, atten_db: f64) -> Self {
        Limiter { tp_taps: taps, tp_atten: atten_db, ..Self::new() }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn update_coefs(&mut self) {
        if !self.prepared() {
            return;
        }
        self.coefs = Coefs {
            fast_keep: 1.0 - tau_coef(self.release_ms * 0.001, self.sr),
            slow_on: self.slow_ms > 0.0,
            slow_attack: tau_coef(SLOW_ATTACK_S, self.sr),
            slow_release: tau_coef(self.slow_ms * 0.001, self.sr),
        };
    }

    /// Look-ahead or detector changed: new window, new delay, cleared gain computers.
    fn configure(&mut self) {
        if !self.prepared() {
            return;
        }
        let window = ms_to_samples(self.lookahead_ms, self.sr).max(1);
        let det_latency = if self.truepeak { self.detectors[0].latency() } else { 0 };
        let latency = det_latency + window - 1;
        if self.configured && window == self.window && latency == self.latency {
            // the same number of samples (10.00 -> 10.01 ms): nothing to rebuild, and clearing
            // the delay line here would punch a hole of silence into running audio
            return;
        }
        self.configured = true;
        self.window = window;
        self.latency = latency;
        for c in 0..self.channels {
            self.computers[c].configure(self.window);
            self.delays[c].set_len(self.latency);
            self.detectors[c].reset();
            self.prev_peak[c] = 0.0;
        }
    }

    fn clear_statistics(&mut self) {
        self.reduction.reset();
        self.slow_sum_db = 0.0;
        self.over = 0;
        self.samples = 0;
    }
}

impl Default for Limiter {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Limiter {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "limiter", name: "Limiter", summary: "true-peak look-ahead limiter: nothing leaves above the ceiling", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("gain", "Gain", "dB", -30.0, 36.0, 0.0, 0.01).help("drive into the limiter; the output is louder by this much minus the reduction. Negative = a trim before the limiter (Pro-L 2 with more Output Level cut than Gain)"),
            ParamSpec::float("ceiling", "Ceiling", "dB", -30.0, 0.0, -1.0, 0.01).help("highest output peak (dBTP with truepeak on, dBFS sample peak with it off)"),
            ParamSpec::log("lookahead", "Lookahead", "ms", 0.1, MAX_LOOKAHEAD_MS, 0.18, 0.01).help("how early the gain starts to come down before a peak: 0.2 = shaves single wave crests (loud, no pumping), 1.5+ = rides the envelope (no distortion); sets the latency"),
            ParamSpec::log("release", "Release", "ms", 0.0, 1000.0, 0.0, 0.01).help("fast stage: extra hold-and-return time after a single peak; 0 = the gain comes back as fast as it went down"),
            ParamSpec::log("slow", "Slow Release", "ms", 0.0, 5000.0, 170.0, 1.0).help("slow stage: release time constant for sustained loudness; 0 = fast stage only"),
            ParamSpec::float("link", "Stereo Link", "%", 0.0, 100.0, 100.0, 1.0).help("100 = both channels get the same gain (stable image); 0 = each channel on its own"),
            ParamSpec::boolean("truepeak", "True Peak", true).help("limit inter-sample peaks too (adds 12 samples of latency)"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let max_window = ms_to_samples(MAX_LOOKAHEAD_MS, sample_rate).max(1);
        self.detectors = (0..channels).map(|_| TruePeakDetector::for_rate(sample_rate, self.tp_taps, self.tp_atten)).collect();
        let max_latency = self.detectors[0].latency() + max_window;
        self.delays = (0..channels).map(|_| Delay::with_capacity(max_latency)).collect();
        self.computers = (0..channels).map(|_| GainComputer::new(max_window)).collect();
        self.prev_peak = vec![0.0; channels];
        self.pre_db.set_time(PARAM_GLIDE_S, sample_rate);
        self.ceiling.set_time(PARAM_GLIDE_S, sample_rate);
        self.update_coefs();
        self.configured = false;
        self.configure();
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_GAIN => self.gain_db = value,
            P_CEILING => self.ceiling_db = value,
            P_LOOKAHEAD => self.lookahead_ms = value,
            P_RELEASE => self.release_ms = value,
            P_SLOW => self.slow_ms = value,
            P_LINK => self.link = value / 100.0,
            P_TRUEPEAK => self.truepeak = value >= 0.5,
            _ => return,
        }
        match index {
            P_GAIN | P_CEILING => {
                self.pre_db.set_target(self.gain_db - self.ceiling_db);
                self.ceiling.set_target(db_to_lin(self.ceiling_db));
                if !self.prepared() {
                    self.pre_db.set_now(self.gain_db - self.ceiling_db);
                    self.ceiling.set_now(db_to_lin(self.ceiling_db));
                }
            }
            P_LOOKAHEAD | P_TRUEPEAK => self.configure(),
            P_RELEASE | P_SLOW => self.update_coefs(),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.pre_db.set_now(self.gain_db - self.ceiling_db);
        self.ceiling.set_now(db_to_lin(self.ceiling_db));
        for c in 0..self.channels {
            self.detectors[c].reset();
            self.delays[c].reset();
            self.computers[c].reset();
            self.prev_peak[c] = 0.0;
        }
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len());
        let k = self.coefs;
        let mut required = [1.0f64; 2];
        for i in 0..n {
            let pre_db = self.pre_db.next();
            let pre = if pre_db == 0.0 { 1.0 } else { db_to_lin(pre_db) };
            let ceiling = self.ceiling.next();
            // detection: the gain each channel needs on its own
            let mut linked = 1.0f64;
            let mut x = [0.0f64; 2];
            for c in 0..nch {
                x[c] = io[c][i] as f64 * pre;
                let peak = if self.truepeak {
                    // the detector's value covers the interval after a sample; a sample must respect
                    // the peaks on both of its sides
                    let p = self.detectors[c].process(x[c]);
                    let both = p.max(self.prev_peak[c]);
                    self.prev_peak[c] = p;
                    both
                } else {
                    x[c].abs()
                };
                required[c] = if peak > 1.0 { 1.0 / peak } else { 1.0 };
                linked = linked.min(required[c]);
            }
            if linked < 1.0 {
                self.over += 1;
            }
            // gain: stereo link mixes the channel's own need with the common one (in dB)
            let (mut deepest, mut slow) = (1.0f64, 0.0f64);
            for c in 0..nch {
                let r = if self.link >= 1.0 || nch == 1 || required[c] == linked {
                    linked
                } else if self.link <= 0.0 {
                    required[c]
                } else {
                    linked.powf(self.link) * required[c].powf(1.0 - self.link)
                };
                let (g, slow_db) = self.computers[c].process(r, &k);
                io[c][i] = (self.delays[c].process(x[c]) * g * ceiling) as f32;
                if g < deepest {
                    deepest = g;
                    slow = slow_db;
                }
            }
            self.reduction.push(if deepest < 1.0 { -20.0 * deepest.log10() } else { 0.0 });
            self.slow_sum_db -= slow;
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let r = self.reduction.report(ACTIVE_DB);
        let n = self.samples.max(1) as f64;
        json!({
            "gain_reduction": {"active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db, "max_db": r.max_db, "mean_db": r.mean_db},
            "slow_stage_db": round_to(self.slow_sum_db / n, 3),
            "over_ceiling_pct": round_to(100.0 * self.over as f64 / n, 3),
        })
    }
}
