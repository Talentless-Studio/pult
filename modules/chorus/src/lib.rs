//! Pult Chorus: a modulated-delay chorus (the Fruity Chorus slot of the Gothviolence chain; the
//! law of REAPER's stock JS "Chorus" for one voice).
//!
//! Signal flow per sample (two lines, L and R; NOTES.md has the JS measurements):
//!
//! ```text
//! in L,R --> + --> line L/R --read by every voice at delay + depth x sin(LFO + voice + side)--> sum / sqrt(N) = wet
//!            ^                                                                              |
//!            +------------------------- feedback x (average of the voices) -----------------+
//! out = (cos(mix) x in + sin(mix) x wet) x out      (one channel: the wet of both sides, averaged)
//! ```
//!
//! Voice k of N reads its line at the LFO phase k / N; the right line's voices sit width / (2 N)
//! of a cycle further (at width 100 exactly between the left's): a mono input becomes stereo.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::smooth::Smoother;
use pult_dsp::util::{db_to_lin, pow_to_db, round_to, DB_FLOOR};
use serde_json::{json, Value};
use std::f64::consts::{FRAC_PI_2, TAU};

/// most voices
pub const MAX_VOICES: usize = 8;
/// the shortest delay a voice ever reads at (ms): `depth` is limited to `delay - MIN_DELAY_MS`
pub const MIN_DELAY_MS: f64 = 0.1;
/// longest centre delay and widest swing (ms); the lines hold MAX_DELAY_MS x (1 + STAGGER) + MAX_DEPTH_MS
pub const MAX_DELAY_MS: f64 = 50.0;
pub const MAX_DEPTH_MS: f64 = 20.0;
/// with two or more voices their centres are spread evenly over delay x (1 -+ STAGGER): with one
/// centre for all, the voices add up coherently at the bottom and the wet gets a static J0(w depth)
/// comb (-12 dB at 250 Hz with 4 voices at 12 / 1.5 ms); spread, the wet stays within a few dB of
/// the input (NOTES.md, `tools/twin.py stagger`)
pub const STAGGER: f64 = 0.25;
/// the LFO starts here (cycles): voice 0 starts at the centre delay going DOWN, as the JS Chorus
/// (its single voice starts at phase pi)
pub const START_PHASE: f64 = 0.5;
/// glide of delay, depth and the voices' LFO offsets (a change bends the wet's pitch for a moment,
/// never jumps)
pub const MOD_GLIDE_S: f64 = 0.1;
/// glide of rate, feedback, mix, output and a voice's level
const GLIDE_S: f64 = 0.02;
const RATE_GLIDE_S: f64 = 0.05;
/// safety net: the line input never leaves +-16 (+24 dBFS)
const LOOP_LIMIT: f64 = 16.0;
/// the 4-point interpolation needs two samples behind the read point
const MIN_READ_SAMPLES: f64 = 2.0;

const P_VOICES: usize = 0;
const P_RATE: usize = 1;
const P_DEPTH: usize = 2;
const P_DELAY: usize = 3;
const P_FEEDBACK: usize = 4;
const P_WIDTH: usize = 5;
const P_MIX: usize = 6;
const P_OUT: usize = 7;

const HELP: &str = "\
Chorus: copies of the signal (voices), each delayed by a time that swings slowly up and down, mixed
under the dry. The swing detunes each copy by a few cents and moves it in time, so the sum sounds
like several voices / a wider, softer voice. A genre / stylized-cover effect (the last slot of the
Gothviolence lead chain, Fruity Chorus in FL): never a default on the user's voice.

Parameters:
  voices    1..8 delayed copies per side, spread evenly over the LFO cycle (voice k at k/voices of
            a cycle). With 2 or more their centre delays spread evenly over delay x (1 -+ 0.25)
            (12 ms, 2 voices: 9 and 15 ms; report: centres_ms): at one shared centre they add up
            at the bottom and the wet gets a fixed notch (-12 dB at 250 Hz with 4 voices); spread,
            the wet's third octaves stay within ~2 dB of the input up to 4 voices at 12-18 ms
            (3 dB worst over 8-25 ms; 8 voices: up to +4 dB at 100-600 Hz, where they overlap). The wet is their sum x 1/sqrt(voices): its
            loudness on the user's lead is within 0.1 LU from 1 to 3 voices, +0.6 / +1.5 / +2.0 LU
            at 4 / 6 / 8 (1/voices, as the JS, would lose 3 to 7 LU).
  rate      Hz, LFO speed (0.01..10). 0.3-1 Hz for a voice; faster is a vibrato / warble.
  depth     ms, how far each voice's delay swings either side of `delay` (peak, not peak-to-peak).
            The same for every voice. Limited so the shortest centre minus depth stays >= 0.1 ms
            (report: depth_used_ms, depth_limited). A voice's pitch swings by +-2 pi x rate x
            depth: 0.6 Hz x 1.5 ms = 9.8 cents (report: pitch_swing_cents). A light vocal chorus: 5-15 cents; above ~25 it sounds seasick.
  delay     ms, centre delay of the voices (1..50; one voice sits exactly there, more spread
            -+25 % around it). Under ~7 ms the voices comb against the dry (flanger-like); 10-25 ms
            is a chorus / doubler; 30-50 ms a slapback double.
  feedback  %, -90..90: the average of the voices fed back into the lines (negative = inverted).
            Resonance / a metallic edge (a flanger with a short delay). The loop gain is at most
            |feedback|, so it never runs away. 0 for a vocal chorus.
  width     %, 0..100. 0: the right side's voices move exactly as the left's (a mono input gives a
            mono wet; a stereo input keeps its own image). 100: the right side's voices sit
            between the left's in the LFO cycle (1 voice: the opposite swing) and take the centre
            delays in reverse order, so the two sides of the wet are different signals: on the
            user's lead the wet's L/R correlation is within -0.07..0.07 for 1 to 8 voices and its
            mono fold-down 2.7-3.3 dB under its stereo level (as unrelated signals; TiaR Ze Big
            Chorus, the wide reference: 0.05 and 2.8 dB). The dry stays in the centre, so the
            whole output loses only 0.4-0.5 dB in mono at mix 30 (out_mono_fold_db), 1.2 dB at
            mix 50 with 3 voices.
  mix       %, the wet's share, EQUAL POWER: dry x cos(mix x 90 deg), wet x sin(mix x 90 deg).
            0 = dry only (exact), 30 = dry -1.0 dB / wet -6.9 dB, 50 = both -3 dB, 100 = wet only
            (a send). Measured on the user's lead: the loudness stays within 0.2 LU from 0 to 100
            (a linear crossfade loses 3 LU at 50). Ze Big Chorus's Dry/Wet is also equal power (a sqrt
            law: the same at 50).
  out       dB, output gain.

Typical:
  light vocal chorus, last in a lead chain (Gothviolence / Fruity Chorus slot): the defaults,
      voices=2 rate=0.6 depth=1.5 delay=12 width=100 mix=30  (9.8 cents, wet -6.9 dB). Dry and wet
      first cancel near 1000 / (2 x delay) Hz (42 Hz at 12 ms: -4 dB at 40-50 Hz on the raw lead,
      where higher up the combing moves with the LFO): put it after the chain's low cut.
  wide doubler on a send (100 % wet, the send level sets it): voices=3 rate=0.4 depth=2.5
      delay=18 mix=100.
  JS Chorus at its defaults (one voice, 15 ms length, 0.5 Hz): voices=1 rate=0.5 depth=5.145
      delay=5.25 width=0 mix=50 out=-3.01 (28 cents: a warble, not a vocal chorus).

Mapping from REAPER's JS \"Chorus\" (guitar/chorus; its law measured, NOTES.md): length L ms,
  voices n, rate r, pitch fudge p, wet W dB, dry D dB (its \"dB\" is 2^(x/6)).
  Its voice i (1..n) swings around 0.5 x i x p x L / n by 0.49 x i x p x L / n at r Hz, starting at
  the centre going down: its swing is always 98 % of its centre (deep), and it sums its voices
  x 1/n. Several voices: no exact equivalent here (centres -+25 %, one depth).
  n = 1: voices=1 rate=r delay=0.5 p L depth=0.49 p L width=0; with w = 2^(W/6), d = 2^(D/6):
  mix = 100 x atan(w / d) / 90 deg, out = 20 log10(d / cos(mix x 90 deg)). Its interpolation is
  linear (duller top in the wet), ours 4-point.
  JS \"Chorus (Improved Shaping)\" and \"Chorus (Stereo)\" [Stillwell]: their swing DIES OUT (a 1/t
  sinc: 3.5 ms in the first second, 0.1 ms after 10 s at the defaults), so after a few seconds they
  are a fixed delay of 0.5 x i x p x L / n: voices=1 depth=0 delay=that, a comb. \"Chorus (Stereo)\"
  also takes its wet from the RIGHT input only, the same on both sides (measured: no wet at all
  from a left-only input, no width).

One channel (a mono file without --stereo): both lines get the input and the wet is the AVERAGE of
the two sides, i.e. exactly the stereo version folded to mono ((L + R) / 2). At width 100 that
fold is ~3 dB quieter in the wet than either side of the stereo version. The report says `channels`.

Changes do not click: delay, depth and the voices' places and centres glide over ~0.1 s through two
one-pole stages (the delay starts and stops moving smoothly: the wet bends in pitch for that
moment, never jumps or kinks), rate over ~50 ms, feedback / mix / output and a voice coming or going
over ~20 ms. Nothing is reallocated while running; the latency is 0.

Report (`did`):
  centres_ms {left, right}: each voice's centre delay on each side.
  delay_range_ms [lo, hi]: where the voices' delays swing (shortest centre - depth_used_ms ..
    longest centre + depth_used_ms).
  depth_used_ms, depth_limited: the swing in use, and whether the 0.1 ms floor cut it down.
  pitch_swing_cents: the largest detune of a voice (null: the swing is so fast that a voice runs
    backwards). 5-15 is a light chorus.
  wet_vs_input_db: level of the wet in the output (after mix) against the input over the run:
    -6.9 at mix 30, 0 at mix 100 (give or take the combing on a real voice).
  wet_correlation: the wet's left / right correlation: 1 = mono wet (width 0), ~0 = as wide as
    unrelated signals, negative = the two sides cancel in mono.
  wet_mono_fold_db: the wet's level in a mono fold-down against its stereo level (0 = same, -3 =
    unrelated); out_mono_fold_db: the same for the whole output (stereo only): what a mono
    playback loses. The Lil Krain check (wide doubles louder in stereo than in mono): keep it
    within ~-1 dB on a lead, or narrow `width`.
  tail_s: how long it still sounds after the input stops (the longest delay plus the feedback's
    repeats down to -60 dB): render with --tail at least this.
  loop_clamped_pct: % of samples where the loop's safety net (+24 dBFS) acted: 0 unless the
    input itself is far over full scale.";

/// Third-order Lagrange interpolation weights for the taps x[j-1], x[j], x[j+1], x[j+2] at the
/// position j + t (0 <= t <= 1). Exact for cubics; magnitude response never above 1.
#[inline]
pub fn lagrange(t: f64) -> [f64; 4] {
    let (tm1, tm2, tp1) = (t - 1.0, t - 2.0, t + 1.0);
    [-t * tm1 * tm2 / 6.0, tp1 * tm1 * tm2 / 2.0, -tp1 * t * tm2 / 2.0, tp1 * t * tm1 / 6.0]
}

/// Centre delay of voice k of n, as a factor of `delay`.
pub fn centre_factor(k: usize, n: usize) -> f64 {
    if n < 2 {
        1.0
    } else {
        1.0 + STAGGER * (2.0 * k as f64 / (n - 1) as f64 - 1.0)
    }
}

/// The depth actually used for a setting: the swing never takes a voice (the one with the
/// shortest centre) under MIN_DELAY_MS.
pub fn depth_used(depth_ms: f64, delay_ms: f64, voices: usize) -> f64 {
    depth_ms.min(delay_ms * centre_factor(0, voices) - MIN_DELAY_MS).max(0.0)
}

/// Largest pitch deviation (cents) of a voice whose delay swings by `depth_ms` at `rate_hz`:
/// the read point moves at 1 - d'(t), d'(t) up to 2 pi rate depth. None when the swing is so fast
/// that the read point stops or runs backwards.
pub fn pitch_swing_cents(rate_hz: f64, depth_ms: f64) -> Option<f64> {
    let a = TAU * rate_hz * depth_ms / 1000.0;
    if a >= 0.999 {
        None
    } else {
        Some(-1200.0 * (1.0 - a).log2())
    }
}

/// Two one-pole glides in series: what moves a voice's delay (delay, depth, a voice's LFO place
/// and centre). A single one-pole starts at full speed, so the delay's slope (the wet's pitch)
/// would jump at the start of every change: a kink in the waveform, a tick on a sine. Two start
/// at zero slope. Each stage has half the time constant; a constant target stays bit-exact.
#[derive(Clone, Copy)]
struct Glide2 {
    a: Smoother,
    b: Smoother,
}

impl Glide2 {
    fn new(v: f64, seconds: f64, snap: f64) -> Self {
        Glide2 { a: Smoother::new(v, seconds / 2.0, 48000.0, snap), b: Smoother::new(v, seconds / 2.0, 48000.0, snap) }
    }

    fn set_time(&mut self, seconds: f64, sr: f64) {
        self.a.set_time(seconds / 2.0, sr);
        self.b.set_time(seconds / 2.0, sr);
    }

    fn set_now(&mut self, v: f64) {
        self.a.set_now(v);
        self.b.set_now(v);
    }

    fn set_target(&mut self, v: f64) {
        self.a.set_target(v);
    }

    #[inline]
    fn next(&mut self) -> f64 {
        let v = self.a.next();
        self.b.set_target(v);
        self.b.next()
    }
}

/// One line per side: a circular buffer of what went in (input + feedback), read at a fractional
/// distance.
struct Line {
    buf: Vec<f64>,
    mask: usize,
}

impl Line {
    fn new(min_len: usize) -> Self {
        let n = min_len.next_power_of_two();
        Line { buf: vec![0.0; n], mask: n - 1 }
    }

    /// What went in `d` samples ago (d >= 2, fractional), before this sample is written at `pos`.
    #[inline]
    fn read(&self, pos: usize, d: f64) -> f64 {
        let a = d.floor();
        let w = lagrange(1.0 - (d - a));
        let a = a as usize;
        let at = |age: usize| self.buf[pos.wrapping_sub(age) & self.mask];
        w[0] * at(a + 2) + w[1] * at(a + 1) + w[2] * at(a) + w[3] * at(a - 1)
    }
}

pub struct Chorus {
    // parameters, real units
    voices: usize,
    rate_hz: f64,
    depth_ms: f64,
    delay_ms: f64,
    feedback: f64,
    width: f64,
    mix: f64,
    out_db: f64,
    // prepared state
    sr: f64,
    channels: usize,
    lines: Vec<Line>,
    pos: usize,
    phase: f64,
    rate_s: Smoother,
    depth_s: Glide2,
    delay_s: Glide2,
    fb_s: Smoother,
    dry_s: Smoother,
    wet_s: Smoother,
    out_s: Smoother,
    /// per voice slot: its LFO offset (cycles) on the left and right line, and its level
    offs: [[Glide2; 2]; MAX_VOICES],
    gains: [Smoother; MAX_VOICES],
    /// per voice slot: its centre delay as a factor of `delay`, on the left and right line
    centres: [[Glide2; 2]; MAX_VOICES],
    // statistics
    samples: u64,
    in_energy: f64,
    wet_out_energy: f64,
    wet_ll: f64,
    wet_rr: f64,
    wet_lr: f64,
    out_ll: f64,
    out_rr: f64,
    out_lr: f64,
    clamped: u64,
}

impl Chorus {
    pub fn new() -> Self {
        let s = |v: f64, t: f64, snap: f64| Smoother::new(v, t, 48000.0, snap);
        let mut c = Chorus {
            voices: 2,
            rate_hz: 0.6,
            depth_ms: 1.5,
            delay_ms: 12.0,
            feedback: 0.0,
            width: 100.0,
            mix: 30.0,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            lines: Vec::new(),
            pos: 0,
            phase: START_PHASE,
            rate_s: s(0.6, RATE_GLIDE_S, 1e-7),
            depth_s: Glide2::new(1.5, MOD_GLIDE_S, 1e-7),
            delay_s: Glide2::new(12.0, MOD_GLIDE_S, 1e-7),
            fb_s: s(0.0, GLIDE_S, 1e-7),
            dry_s: s(1.0, GLIDE_S, 1e-7),
            wet_s: s(0.0, GLIDE_S, 1e-7),
            out_s: s(1.0, GLIDE_S, 1e-7),
            offs: [[Glide2::new(0.0, MOD_GLIDE_S, 1e-9); 2]; MAX_VOICES],
            gains: [s(0.0, GLIDE_S, 1e-7); MAX_VOICES],
            centres: [[Glide2::new(1.0, MOD_GLIDE_S, 1e-9); 2]; MAX_VOICES],
            samples: 0,
            in_energy: 0.0,
            wet_out_energy: 0.0,
            wet_ll: 0.0,
            wet_rr: 0.0,
            wet_lr: 0.0,
            out_ll: 0.0,
            out_rr: 0.0,
            out_lr: 0.0,
            clamped: 0,
        };
        c.update_targets(true);
        c
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    /// The voices' LFO offset (cycles) for slot k on side c.
    fn offset(&self, k: usize, c: usize) -> f64 {
        let n = self.voices as f64;
        k as f64 / n + c as f64 * self.width / 100.0 / (2.0 * n)
    }

    /// Centre factor of slot k on side c: the right side takes the centres in reverse order as
    /// width goes to 100 (with many voices, half a voice spacing in the LFO alone leaves the sides
    /// alike: 8 voices correlated 0.54; reversed 0.06).
    fn centre(&self, k: usize, c: usize) -> f64 {
        let (a, b) = (centre_factor(k, self.voices), centre_factor(self.voices - 1 - k, self.voices));
        if c == 0 {
            a
        } else {
            a + self.width / 100.0 * (b - a)
        }
    }

    /// Targets of every smoother from the parameters; `now`: jump there (before audio, reset).
    fn update_targets(&mut self, now: bool) {
        let m = self.mix / 100.0 * FRAC_PI_2;
        let (dry, wet) = if self.mix <= 0.0 { (1.0, 0.0) } else if self.mix >= 100.0 { (0.0, 1.0) } else { (m.cos(), m.sin()) };
        let targets = [
            (&mut self.rate_s, self.rate_hz),
            (&mut self.fb_s, self.feedback / 100.0),
            (&mut self.dry_s, dry),
            (&mut self.wet_s, wet),
            (&mut self.out_s, db_to_lin(self.out_db)),
        ];
        for (s, v) in targets {
            if now {
                s.set_now(v);
            } else {
                s.set_target(v);
            }
        }
        for (s, v) in [(&mut self.depth_s, depth_used(self.depth_ms, self.delay_ms, self.voices)), (&mut self.delay_s, self.delay_ms)] {
            if now {
                s.set_now(v);
            } else {
                s.set_target(v);
            }
        }
        let g = 1.0 / (self.voices as f64).sqrt();
        for k in 0..MAX_VOICES {
            let on = k < self.voices;
            if on {
                // a slot that is coming back from silence starts at its place (no glide from
                // wherever it was left)
                let silent = self.gains[k].value() == 0.0 && self.gains[k].target() == 0.0;
                for c in 0..2 {
                    let o = self.offset(k, c);
                    if now || silent {
                        self.offs[k][c].set_now(o);
                    } else {
                        self.offs[k][c].set_target(o);
                    }
                }
                for c in 0..2 {
                    let f = self.centre(k, c);
                    if now || silent {
                        self.centres[k][c].set_now(f);
                    } else {
                        self.centres[k][c].set_target(f);
                    }
                }
            }
            let v = if on { g } else { 0.0 };
            if now {
                self.gains[k].set_now(v);
            } else {
                self.gains[k].set_target(v);
            }
        }
    }

    fn clear_statistics(&mut self) {
        self.samples = 0;
        self.in_energy = 0.0;
        self.wet_out_energy = 0.0;
        self.wet_ll = 0.0;
        self.wet_rr = 0.0;
        self.wet_lr = 0.0;
        self.out_ll = 0.0;
        self.out_rr = 0.0;
        self.out_lr = 0.0;
        self.clamped = 0;
    }

    /// How long the chorus still sounds after the input stops (s): the longest delay, plus the
    /// feedback's repeats until they are 60 dB down.
    fn tail_s(&self) -> f64 {
        let longest = (self.delay_ms * centre_factor(self.voices - 1, self.voices) + depth_used(self.depth_ms, self.delay_ms, self.voices)) / 1000.0;
        let fb = (self.feedback / 100.0).abs();
        if fb == 0.0 {
            longest
        } else {
            longest * (1.0 + 3.0 / (1.0 / fb).log10())
        }
    }
}

impl Default for Chorus {
    fn default() -> Self {
        Self::new()
    }
}

/// 10 log10 of the mono fold-down's power against the stereo power per channel: 0 = the two sides
/// are the same, -3 = unrelated, lower = they cancel in mono.
fn mono_fold_db(ll: f64, rr: f64, lr: f64) -> Value {
    if ll + rr <= 0.0 {
        return Value::Null;
    }
    json!(round_to(pow_to_db(((ll + rr + 2.0 * lr) / (2.0 * (ll + rr))).max(1e-20)), 2))
}

fn correlation(ll: f64, rr: f64, lr: f64) -> Value {
    if ll <= 0.0 || rr <= 0.0 {
        return Value::Null;
    }
    json!(round_to(lr / (ll * rr).sqrt(), 3))
}

impl Module for Chorus {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "chorus", name: "Chorus", summary: "modulated-delay chorus: voices, rate, depth, width (a mono voice spreads to stereo)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::int("voices", "Voices", "", 1, MAX_VOICES as i64, 2).help("delayed copies per side, spread evenly over the LFO cycle; their sum is scaled by 1/sqrt(voices), so the wet keeps its loudness"),
            ParamSpec::log("rate", "Rate", "Hz", 0.01, 10.0, 0.6, 0.01).help("LFO speed: how often a voice's delay swings and back per second"),
            ParamSpec::float("depth", "Depth", "ms", 0.0, MAX_DEPTH_MS, 1.5, 0.001).help("how far each voice's delay swings either side of `delay` (peak); limited to delay - 0.1 ms. Pitch swing in the report"),
            ParamSpec::float("delay", "Delay", "ms", 1.0, MAX_DELAY_MS, 12.0, 0.001).help("centre delay of the voices: under ~7 ms it combs (flanger-like), 10-25 ms is a chorus / doubler"),
            ParamSpec::float("feedback", "Feedback", "%", -90.0, 90.0, 0.0, 0.1).help("the voices' average fed back into the lines (negative = inverted): resonance, a metallic edge; 0 for a vocal chorus"),
            ParamSpec::float("width", "Width", "%", 0.0, 100.0, 100.0, 0.1).help("stereo: 0 = both sides' voices move together (a mono input stays mono), 100 = the right side's voices sit between the left's in the LFO cycle"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 30.0, 0.1).help("wet share, equal power: dry x cos, wet x sin of mix x 90 degrees (0 = dry only, 50 = both at -3 dB, 100 = wet only, for a send)"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let len = ((MAX_DELAY_MS * (1.0 + STAGGER) + MAX_DEPTH_MS) / 1000.0 * sample_rate).ceil() as usize + 8;
        self.lines = (0..2).map(|_| Line::new(len)).collect();
        for s in [&mut self.fb_s, &mut self.dry_s, &mut self.wet_s, &mut self.out_s] {
            s.set_time(GLIDE_S, sample_rate);
        }
        self.rate_s.set_time(RATE_GLIDE_S, sample_rate);
        self.depth_s.set_time(MOD_GLIDE_S, sample_rate);
        self.delay_s.set_time(MOD_GLIDE_S, sample_rate);
        for k in 0..MAX_VOICES {
            self.gains[k].set_time(GLIDE_S, sample_rate);
            for c in 0..2 {
                self.centres[k][c].set_time(MOD_GLIDE_S, sample_rate);
            }
            for c in 0..2 {
                self.offs[k][c].set_time(MOD_GLIDE_S, sample_rate);
            }
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_VOICES => self.voices = (value.round() as usize).clamp(1, MAX_VOICES),
            P_RATE => self.rate_hz = value,
            P_DEPTH => self.depth_ms = value,
            P_DELAY => self.delay_ms = value,
            P_FEEDBACK => self.feedback = value,
            P_WIDTH => self.width = value,
            P_MIX => self.mix = value,
            P_OUT => self.out_db = value,
            _ => return,
        }
        let now = !self.prepared();
        self.update_targets(now);
    }

    fn reset(&mut self) {
        // every slot from silence: offsets jump to their places
        for g in self.gains.iter_mut() {
            g.set_now(0.0);
        }
        self.update_targets(true);
        for l in self.lines.iter_mut() {
            l.buf.fill(0.0);
        }
        self.pos = 0;
        self.phase = START_PHASE;
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let mono = self.channels.min(io.len()) == 1;
        let ms = self.sr / 1000.0;
        let min_read = (MIN_DELAY_MS * ms).max(MIN_READ_SAMPLES);
        for i in 0..n {
            let rate = self.rate_s.next();
            let depth = self.depth_s.next();
            let delay = self.delay_s.next();
            let fb = self.fb_s.next();
            let dry = self.dry_s.next();
            let wet = self.wet_s.next();
            let out = self.out_s.next();
            let xl = io[0][i] as f64;
            let xr = if mono { xl } else { io[1][i] as f64 };
            // the voices, read before this sample goes in
            let mut raw = [0.0f64; 2];
            let mut gsum = 0.0;
            for k in 0..MAX_VOICES {
                let g = self.gains[k].next();
                if g == 0.0 && self.gains[k].target() == 0.0 {
                    continue;
                }
                gsum += g;
                for c in 0..2 {
                    let off = self.offs[k][c].next();
                    let centre = delay * self.centres[k][c].next();
                    let d = ((centre + depth * (TAU * (self.phase + off)).sin()) * ms).max(min_read);
                    raw[c] += g * self.lines[c].read(self.pos, d);
                }
            }
            // into the lines: the input and the voices' average
            let back = if gsum > 0.0 { fb / gsum } else { 0.0 };
            for (c, x) in [xl, xr].into_iter().enumerate() {
                let mut u = x + back * raw[c];
                if u.abs() > LOOP_LIMIT {
                    u = LOOP_LIMIT.copysign(u);
                    self.clamped += 1;
                } else if u.abs() < 1e-30 {
                    u = 0.0;
                }
                self.lines[c].buf[self.pos] = u;
            }
            self.pos = (self.pos + 1) & self.lines[0].mask;
            self.phase += rate / self.sr;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
            // out
            let (wl, wr) = (wet * raw[0], wet * raw[1]);
            self.wet_ll += wl * wl;
            self.wet_rr += wr * wr;
            self.wet_lr += wl * wr;
            if mono {
                let w = 0.5 * (wl + wr);
                io[0][i] = ((dry * xl + w) * out) as f32;
                self.in_energy += xl * xl;
                self.wet_out_energy += w * w;
            } else {
                let (yl, yr) = ((dry * xl + wl) * out, (dry * xr + wr) * out);
                io[0][i] = yl as f32;
                io[1][i] = yr as f32;
                self.in_energy += xl * xl + xr * xr;
                self.wet_out_energy += wl * wl + wr * wr;
                self.out_ll += yl * yl;
                self.out_rr += yr * yr;
                self.out_lr += yl * yr;
            }
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        if !self.prepared() {
            return json!({});
        }
        let depth = depth_used(self.depth_ms, self.delay_ms, self.voices);
        let stereo = self.channels >= 2;
        let centres = |c: usize| -> Vec<f64> { (0..self.voices).map(|k| round_to(self.delay_ms * self.centre(k, c), 3)).collect() };
        json!({
            "channels": if stereo { "stereo" } else { "mono: the wet of both sides, averaged (the stereo version folded to mono)" },
            "voices": self.voices,
            "centres_ms": { "left": centres(0), "right": centres(1) },
            "delay_range_ms": [round_to(self.delay_ms * centre_factor(0, self.voices) - depth, 3), round_to(self.delay_ms * centre_factor(self.voices - 1, self.voices) + depth, 3)],
            "depth_used_ms": round_to(depth, 3),
            "depth_limited": depth < self.depth_ms,
            "pitch_swing_cents": pitch_swing_cents(self.rate_hz, depth).map(|c| round_to(c, 2)),
            "wet_vs_input_db": if self.in_energy > 0.0 && self.wet_out_energy > 0.0 { round_to(pow_to_db(self.wet_out_energy / self.in_energy), 2) } else { DB_FLOOR },
            "wet_correlation": correlation(self.wet_ll, self.wet_rr, self.wet_lr),
            "wet_mono_fold_db": mono_fold_db(self.wet_ll, self.wet_rr, self.wet_lr),
            "out_mono_fold_db": if stereo { mono_fold_db(self.out_ll, self.out_rr, self.out_lr) } else { Value::Null },
            "tail_s": round_to(self.tail_s(), 3),
            "loop_clamped_pct": if self.samples > 0 { round_to(100.0 * self.clamped as f64 / self.samples as f64, 3) } else { 0.0 },
        })
    }
}
