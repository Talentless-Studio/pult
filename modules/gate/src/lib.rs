//! Pult Gate: level-based gate / downward expander with range, hold, hysteresis and look-ahead
//! (the VoiceGate2 slot of the main voice chain, and FabFilter Pro-G on vocals in song chains).
//!
//! Signal flow per sample and channel:
//!
//! ```text
//! x --+--------------------------------------------------------> delay (lookahead) --> * gain --> y
//!     |                                                                                  ^
//!     +-> detector high-pass -> RMS (20 ms) or peak -> level dB  (stereo link: max of channels)|
//!           -> state: opens above thr, closes below thr - hyst after `hold`               |
//!           -> target: open = 0 dB exactly; closed = expander curve (ratio, knee, range)  |
//!           -> sliding max over the look-ahead window (opens early, never closes early)   |
//!           -> attack / release (one pole in dB) -------------------------------------------+
//! ```
//!
//! Above the threshold the gain is exactly 1.0 (the target is 0 dB and the smoother snaps onto
//! it), so whatever the gate lets through is bit-exact.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs as Bq};
use pult_dsp::delay::Delay;
use pult_dsp::envelope::expander_gain_db;
use pult_dsp::sliding::SlidingMin;
use pult_dsp::stats::DbHistogram;
use pult_dsp::util::{db_to_lin, ms_to_samples, round_to, tau_coef};
use serde_json::{json, Value};

const MAX_LOOKAHEAD_MS: f64 = 20.0;
/// release time constant of the peak detector (Pro-G-like). NOTES.md ("detector").
const PEAK_RELEASE_MS: f64 = 10.0;
/// time constant of the RMS detector (voice). NOTES.md ("detector").
const RMS_MS: f64 = 20.0;
/// an RMS level reads like the peak of a sine of the same power
const RMS_TO_SINE_PEAK_DB: f64 = 3.010_299_956_639_812;
/// level reported for (and assumed in) digital silence
const FLOOR_DB: f64 = -140.0;
/// a releasing gain this close to 0 dB is exactly 0 dB again
const SNAP_DB: f64 = 1e-5;
/// reduction at or above this counts as "the gate is working"
const ACTIVE_DB: f64 = 0.1;
/// input samples below this (-200 dBFS) are silence: the detector high-pass may be cleared
const SILENT_INPUT: f64 = 1e-10;
/// detector levels below this are "silence" and stay out of the level percentiles
const SILENT_DB: f64 = -120.0;

const P_THR: usize = 0;
const P_RATIO: usize = 1;
const P_RANGE: usize = 2;
const P_ATTACK: usize = 3;
const P_HOLD: usize = 4;
const P_RELEASE: usize = 5;
const P_KNEE: usize = 6;
const P_HYST: usize = 7;
const P_LOOKAHEAD: usize = 8;
const P_DETECTOR: usize = 9;
const P_HPF: usize = 10;
const P_LINK: usize = 11;

const HELP: &str = "\
Gate / downward expander. Turns the signal down while its level is below the threshold, by at
most `range` dB. Once open and settled it is exactly unity (bit-exact): the opening reaches 0 dB
within 1e-5 dB after about 13 `attack` time constants (13 ms at the defaults; the first ~3 ms of a
word after a pause are up to 2e-4 dB low) and then snaps to 1.0. For a voice: takes the room tone
in the pauses a few dB down and leaves the words alone. A render starts at the gain its first
sample calls for (a take that starts in a pause starts closed, no fade-down).

How it decides: a detector reads the level (`detector`: rms = power over 20 ms, steady on a
voice; peak = the waveform's peaks with a 10 ms release, like Pro-G), after a high-pass (`hpf`)
so rumble and plosive thumps do not count. Levels are dBFS as a sine's peak reads. The gate OPENS
when the level rises above `thr` and stays open until it falls under `thr - hyst` for longer
than `hold` ms; then it CLOSES. Open = 0 dB. Closed = the expander curve: under `thr` the gain
falls (ratio - 1) dB per dB (ratio 2 = gentle expander, 10+ = gate), with a soft `knee` lying
wholly under the threshold, never deeper than `range`. The gain moves to its target with
`attack` (opening) and `release` (closing) time constants, in dB: no clicks. `lookahead` delays
the audio so the gate is open when a word starts; it opens earlier, it never closes earlier. It
is the latency.

Main voice chain, the VoiceGate2 'Reduction 4' slot: the defaults (thr=-40 ratio=2 range=4
attack=1 hold=10 release=30 hyst=3 lookahead=10 detector=rms hpf=100). On raw P120 takes at
-23 LUFS the pauses go 2.3-3.7 dB down on average (VoiceGate2: 3.7-3.9; the 2.3 is a rumbly room
where thr -37 gives 3.0), the words are not touched (mean gain over the words -0.00..-0.03 dB),
opens and closes ~55-90 times a minute like VoiceGate2 (45-65).
VoiceGate2 recognises the voice and adapts to the room; this gate goes by level, so `thr` must
sit between the room and the voice of the take: check `detector_db` and move `thr`.
Song vocals in front of the chain (the Pro-G slot): ratio=2, range 6-12, release 80-150.

Placing the threshold from numbers: run once, read `detector_db`. p10 is the room in the pauses
(if at least a tenth of the take is pauses), p50 and up the voice. Put `thr` about 6-7 dB above
p10 and no higher than p50 - 15. Measured on the user's takes (-23 LUFS, rms, hpf 100): room
p10 -44..-62, voice p50 -22..-26: thr -40 fits a quiet room, a noisy one (p10 -44) wants -37.
Too high: `attenuated_energy_pct` rises (the voice is being turned down). Too low: `open_pct`
near 100 and little reduction in the pauses.

Coming from Pro-G (Classic style; measured, NOTES.md). Its gate opens at its Threshold T, closes
~7.5 dB lower, and its closed curve is the expander curve shifted 8 dB up. The same here with
detector=peak lookahead=0 hpf=0 and thr = T - 8/(R-1), hyst = 7.5 - 8/(R-1), 0 if negative
(R = its Ratio; R 2: thr = T - 8, hyst = 0): static curves agree within 0.4 dB. Its Vocal
style: thr = T, hyst = 7 (its own detector differs: it opens on white noise 37 dB lower). Times (fitted on its bursts within
~0.5 dB): attack = its Attack / 4; release = 25 * (its Release / 20)^0.71 (20 -> 25, 100 -> 80,
500 -> 250 ms); hold = its Hold / 2 + 0.17 * its Release (its detector holds the gate open that
much longer).

Report (`did`): reduction {active_pct, median_db, p95_db, max_db, mean_db} (median and p95 while
active, i.e. at 0.1 dB of reduction or more); `open_pct` = share of time open; `transitions_per_min`
= opens + closes per minute (speech ~50-90; hundreds = chatter: raise `hyst` or `hold`);
`detector_db` {p10, p25, p50, p75, p90} = the detector's level percentiles over the non-silent
part (see above); `attenuated_energy_pct` = share of the input's energy that passed while the
gate was reducing: pauses only stay under ~0.5 % (the defaults on the user's takes: 0.03-0.12);
more means it eats into the voice (word tails, soft syllables): lower `thr`, raise `hyst`;
`removed_energy_pct` = share of the input energy taken out.";

/// One channel's detector, state and gain.
struct Channel {
    hpf: [Biquad; 2],
    env: f64,
    open: bool,
    hold_left: usize,
    /// sliding max of the target (as a minimum of its negation)
    ahead: SlidingMin,
    gain_db: f64,
    gain_lin: f64,
    /// false after `reset`: the first sample sets the gain to its target without smoothing, so a
    /// render that starts in a pause starts closed (no fade-down of the room tone)
    primed: bool,
    delay: Delay<f64>,
}

impl Channel {
    fn new(max_window: usize) -> Self {
        Channel { hpf: [Biquad::default(); 2], env: 0.0, open: false, hold_left: 0, ahead: SlidingMin::new(max_window), gain_db: 0.0, gain_lin: 1.0, primed: false, delay: Delay::with_capacity(max_window) }
    }

    fn reset(&mut self) {
        self.hpf = [Biquad::default(); 2];
        self.env = 0.0;
        self.open = false;
        self.hold_left = 0;
        self.ahead.reset();
        self.gain_db = 0.0;
        self.gain_lin = 1.0;
        self.primed = false;
        self.delay.reset();
    }
}

/// Per-sample constants from the parameters and the rate.
#[derive(Clone, Copy)]
struct Coefs {
    det_keep: f64,
    rms: f64,
    attack: f64,
    release: f64,
    hold: usize,
}

pub struct Gate {
    // parameters, real units
    thr_db: f64,
    ratio: f64,
    range_db: f64,
    attack_ms: f64,
    hold_ms: f64,
    release_ms: f64,
    knee_db: f64,
    hyst_db: f64,
    lookahead_ms: f64,
    rms: bool,
    hpf_hz: f64,
    link: f64,
    peak_release_ms: f64,
    rms_ms: f64,
    // prepared state
    sr: f64,
    channels: usize,
    latency: usize,
    coefs: Coefs,
    hpf: [Bq; 2],
    chans: Vec<Channel>,
    // statistics
    reduction: DbHistogram,
    /// detector level, stored as dB under full scale
    level: DbHistogram,
    open_samples: u64,
    transitions: u64,
    energy_in: f64,
    energy_reduced: f64,
    energy_removed: f64,
    samples: u64,
}

impl Gate {
    pub fn new() -> Self {
        Gate {
            thr_db: -40.0,
            ratio: 2.0,
            range_db: 4.0,
            attack_ms: 1.0,
            hold_ms: 10.0,
            release_ms: 30.0,
            knee_db: 0.0,
            hyst_db: 3.0,
            lookahead_ms: 10.0,
            rms: true,
            hpf_hz: 100.0,
            link: 1.0,
            peak_release_ms: PEAK_RELEASE_MS,
            rms_ms: RMS_MS,
            sr: 0.0,
            channels: 0,
            latency: 0,
            coefs: Coefs { det_keep: 0.0, rms: 1.0, attack: 1.0, release: 1.0, hold: 0 },
            hpf: [Bq::IDENTITY; 2],
            chans: Vec::new(),
            // range goes to 80 dB (gain_reduction() ends at 60)
            reduction: DbHistogram::new(0.05, 100.0),
            level: DbHistogram::new(0.25, -FLOOR_DB),
            open_samples: 0,
            transitions: 0,
            energy_in: 0.0,
            energy_reduced: 0.0,
            energy_removed: 0.0,
            samples: 0,
        }
    }

    /// For exploration only (not parameters): other detector times.
    #[doc(hidden)]
    pub fn with_detector_times(peak_release_ms: f64, rms_ms: f64) -> Self {
        Gate { peak_release_ms, rms_ms, ..Self::new() }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn update_coefs(&mut self) {
        if !self.prepared() {
            return;
        }
        self.coefs = Coefs {
            det_keep: 1.0 - tau_coef(self.peak_release_ms * 0.001, self.sr),
            rms: tau_coef(self.rms_ms * 0.001, self.sr),
            attack: tau_coef(self.attack_ms * 0.001, self.sr),
            release: tau_coef(self.release_ms * 0.001, self.sr),
            hold: ms_to_samples(self.hold_ms, self.sr),
        };
        // detector high-pass: 4th-order Butterworth (24 dB/oct), off at 0 Hz
        self.hpf = if self.hpf_hz > 0.0 {
            [Bq::highpass(self.hpf_hz, 0.541_196_100_146_197, self.sr), Bq::highpass(self.hpf_hz, 1.306_562_964_876_376_6, self.sr)]
        } else {
            [Bq::IDENTITY; 2]
        };
    }

    fn configure(&mut self, force: bool) {
        if !self.prepared() {
            return;
        }
        let latency = ms_to_samples(self.lookahead_ms, self.sr);
        if !force && latency == self.latency {
            // the same number of samples (10.00 -> 10.01 ms): nothing to rebuild, and clearing
            // the delay line here would punch a hole of silence into running audio
            return;
        }
        self.latency = latency;
        for c in self.chans.iter_mut() {
            c.ahead.set_window(self.latency + 1);
            c.delay.set_len(self.latency);
        }
    }

    fn clear_statistics(&mut self) {
        self.reduction.reset();
        self.level.reset();
        self.open_samples = 0;
        self.transitions = 0;
        self.energy_in = 0.0;
        self.energy_reduced = 0.0;
        self.energy_removed = 0.0;
        self.samples = 0;
    }

    /// Gain target in dB for a closed gate at detector level `level_db`.
    #[inline]
    fn closed_target(&self, level_db: f64) -> f64 {
        if self.range_db <= 0.0 || self.ratio <= 1.0 {
            return 0.0;
        }
        // the knee lies wholly under the threshold: the curve is 0 dB at `thr` and above
        expander_gain_db(level_db, self.thr_db - 0.5 * self.knee_db, self.ratio, self.knee_db, self.range_db).min(0.0)
    }
}

impl Default for Gate {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Gate {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "gate", name: "Gate", summary: "gate / downward expander: turns pauses down, words untouched", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("thr", "Threshold", "dB", -90.0, 0.0, -40.0, 0.1).help("detector level (dBFS, a sine reads its peak) above which the gate opens; below it the expander curve works"),
            ParamSpec::log("ratio", "Ratio", ":1", 1.0, 100.0, 2.0, 0.01).help("closed-gate slope: 2 = gentle expander (1 dB more per dB under the threshold), 10+ = gate; 1 = off"),
            ParamSpec::float("range", "Range", "dB", 0.0, 80.0, 4.0, 0.1).help("the most it turns down; 0 = off"),
            ParamSpec::log("attack", "Attack", "ms", 0.05, 100.0, 1.0, 0.01).help("time constant of opening"),
            ParamSpec::log("hold", "Hold", "ms", 0.0, 2000.0, 10.0, 0.1).help("how long the gate stays open after the level fell under thr - hyst"),
            ParamSpec::log("release", "Release", "ms", 1.0, 5000.0, 30.0, 0.1).help("time constant of closing"),
            ParamSpec::float("knee", "Knee", "dB", 0.0, 24.0, 0.0, 0.1).help("soft bend of the closed curve, lying wholly under the threshold"),
            ParamSpec::float("hyst", "Hysteresis", "dB", 0.0, 24.0, 3.0, 0.1).help("the gate closes only below thr minus this: quiet word endings stay open, no chatter"),
            ParamSpec::float("lookahead", "Lookahead", "ms", 0.0, MAX_LOOKAHEAD_MS, 10.0, 0.01).help("opens this much before a word starts; it is the latency"),
            ParamSpec::choice("detector", "Detector", &["rms", "peak"], 0).help("rms = power over ~20 ms (voice: pauses and words far apart, steady); peak = the waveform's peaks, 10 ms release (Pro-G; drums, fast material)"),
            ParamSpec::float("hpf", "Detector HPF", "Hz", 0.0, 500.0, 100.0, 1.0).help("high-pass on the detector only (24 dB/oct), so rumble and plosive thumps do not open the gate; 0 = off"),
            ParamSpec::float("link", "Stereo Link", "%", 0.0, 100.0, 100.0, 1.0).help("100 = both channels gated by the louder one; 0 = each on its own"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let max_window = ms_to_samples(MAX_LOOKAHEAD_MS, sample_rate) + 1;
        self.chans = (0..channels).map(|_| Channel::new(max_window)).collect();
        self.update_coefs();
        self.configure(true);
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_THR => self.thr_db = value,
            P_RATIO => self.ratio = value,
            P_RANGE => self.range_db = value,
            P_ATTACK => self.attack_ms = value,
            P_HOLD => self.hold_ms = value,
            P_RELEASE => self.release_ms = value,
            P_KNEE => self.knee_db = value,
            P_HYST => self.hyst_db = value,
            P_LOOKAHEAD => self.lookahead_ms = value,
            P_DETECTOR => {
                let rms = value < 0.5;
                if rms != self.rms {
                    // power <-> amplitude, so the reading stays where it was (a sine's peak a
                    // reads a^2 / 2 of power): no false opening or closing on the switch
                    for c in self.chans.iter_mut() {
                        c.env = if rms { 0.5 * c.env * c.env } else { (2.0 * c.env).sqrt() };
                    }
                }
                self.rms = rms;
            }
            P_HPF => self.hpf_hz = value,
            P_LINK => self.link = value / 100.0,
            _ => return,
        }
        match index {
            P_ATTACK | P_HOLD | P_RELEASE | P_HPF => self.update_coefs(),
            P_LOOKAHEAD => self.configure(false),
            _ => {}
        }
    }

    fn reset(&mut self) {
        for c in self.chans.iter_mut() {
            c.reset();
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
        let hpf_on = self.hpf_hz > 0.0;
        let (open_db, close_db) = (self.thr_db, self.thr_db - self.hyst_db);
        for i in 0..n {
            // detection: each channel's level
            let mut lv = [FLOOR_DB; 2];
            let mut loudest = FLOOR_DB;
            for c in 0..nch {
                let ch = &mut self.chans[c];
                let mut d = io[c][i] as f64;
                if hpf_on {
                    let first = ch.hpf[0].process(&self.hpf[0], d);
                    d = ch.hpf[1].process(&self.hpf[1], first);
                }
                if self.rms {
                    ch.env += (d * d - ch.env) * k.rms;
                } else {
                    let a = d.abs();
                    ch.env = if a > ch.env * k.det_keep { a } else { ch.env * k.det_keep };
                }
                if ch.env < 1e-20 {
                    // silence (-200 dBFS peak, -200 dB power): no denormals in the follower
                    ch.env = 0.0;
                    // nor in the filters, but only on a silent INPUT: a constant (DC) input also
                    // leaves the high-pass output near 0, and clearing its state there would
                    // turn the next sample into a full step that opens the gate
                    if hpf_on && (io[c][i] as f64).abs() < SILENT_INPUT {
                        ch.hpf = [Biquad::default(); 2];
                    }
                }
                lv[c] = if ch.env <= 0.0 {
                    FLOOR_DB
                } else if self.rms {
                    (10.0 * ch.env.log10() + RMS_TO_SINE_PEAK_DB).max(FLOOR_DB)
                } else {
                    (20.0 * ch.env.log10()).max(FLOOR_DB)
                };
                loudest = loudest.max(lv[c]);
            }
            if loudest > SILENT_DB {
                self.level.push(-loudest);
            }
            // gain per channel
            let mut deepest = 0.0f64;
            let mut opens = 0u64;
            for c in 0..nch {
                let level = if self.link >= 1.0 || nch == 1 { loudest } else { self.link * loudest + (1.0 - self.link) * lv[c] };
                let closed_target = self.closed_target(level);
                let ch = &mut self.chans[c];
                let was_open = ch.open;
                if level > open_db {
                    ch.open = true;
                    ch.hold_left = k.hold;
                } else if ch.open {
                    if level >= close_db {
                        ch.hold_left = k.hold;
                    } else if ch.hold_left > 0 {
                        ch.hold_left -= 1;
                    } else {
                        ch.open = false;
                    }
                }
                if ch.open != was_open {
                    self.transitions += 1;
                }
                if ch.open {
                    opens += 1;
                }
                let target = if ch.open { 0.0 } else { closed_target };
                // look-ahead: the most open target of the samples about to be played
                let target = -ch.ahead.process(-target);
                let g = ch.gain_db;
                let mut g = if ch.primed { g + (target - g) * if target > g { k.attack } else { k.release } } else { target };
                ch.primed = true;
                if target == 0.0 && g > -SNAP_DB {
                    g = 0.0;
                }
                if g != ch.gain_db {
                    ch.gain_db = g;
                    ch.gain_lin = if g == 0.0 { 1.0 } else { db_to_lin(g) };
                }
                let x = ch.delay.process(io[c][i] as f64);
                let y = x * ch.gain_lin;
                io[c][i] = y as f32;
                let e = x * x;
                self.energy_in += e;
                if -g >= ACTIVE_DB {
                    self.energy_reduced += e;
                }
                self.energy_removed += e - y * y;
                deepest = deepest.min(g);
            }
            self.reduction.push(-deepest);
            if opens * 2 >= nch as u64 && opens > 0 {
                self.open_samples += 1;
            }
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let r = self.reduction.report(ACTIVE_DB);
        let n = self.samples.max(1) as f64;
        let minutes = self.samples as f64 / self.sr.max(1.0) / 60.0;
        let pct = |p: f64| -> f64 {
            if self.level.total() == 0 {
                FLOOR_DB
            } else {
                round_to(-self.level.percentile_above(100.0 - p, 0.0), 2)
            }
        };
        let share = |e: f64| if self.energy_in > 0.0 { round_to(100.0 * e / self.energy_in, 3) } else { 0.0 };
        json!({
            "reduction": {"active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db, "max_db": r.max_db, "mean_db": r.mean_db},
            "open_pct": round_to(100.0 * self.open_samples as f64 / n, 2),
            "transitions_per_min": if minutes > 0.0 { round_to(self.transitions as f64 / self.channels.max(1) as f64 / minutes, 2) } else { 0.0 },
            "detector_db": {"p10": pct(10.0), "p25": pct(25.0), "p50": pct(50.0), "p75": pct(75.0), "p90": pct(90.0)},
            "attenuated_energy_pct": share(self.energy_reduced),
            "removed_energy_pct": share(self.energy_removed),
        })
    }
}
