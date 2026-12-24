//! Pult Vocoder: a channel vocoder. The input (a voice) is the modulator, a carrier (an internal
//! sawtooth stack at a chord or at the voice's own pitch, noise, or the key input: a synth stem)
//! is the sound: the voice's spectral envelope, band by band, is put onto the carrier.
//!
//! Signal flow per sample and channel (no latency):
//!
//! ```text
//! x --+-------------------------------------------------------------------------- * dry --+--> y
//!     |                                                                                    |
//!     +--> analysis bank: band b = two band-pass sections at f_b -> y_b and its power without
//!     |      ripple (y^2 + |low x high|) -> attack / release follower -> e_b (the voice in band b)
//!     +--> unvoiced detector: power over 3.5 kHz against under 2.5 kHz -> u (0 vowel .. 1 "s")
//!     +--> pitch tracker (YIN at ~8 kHz, every 5 ms) -> the follow carrier's note
//! carrier: saws (chord / follow) | noise | key, then (1 - n u) carrier + n u noise
//!     --> synthesis bank: the same bands at f_b x 2^(formant/12), alternating signs
//!           -> c_b / its own level (+ how much of the carrier's own tone is kept: `flatten`)
//!           -> * e_b -> sum of the bands -> * fade (layout / carrier switches) -> * wet --------+
//! ```
//!
//! The band constants (two sections of Q 0.7 / (2^(s/2) - 2^(-s/2)) for a spacing of s octaves,
//! alternating signs) come from `tools/bankfit.py`: equal band gains then sum to within ~1.3 dB.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs as BqCoefs};
use pult_dsp::smooth::Smoother;
use pult_dsp::util::{db_to_lin, round_to, tau_coef};
use serde_json::{json, Value};
use std::f64::consts::PI;

const P_KEY: usize = 0;
const P_ROOT: usize = 1;
const P_CHORD: usize = 2;
const P_OCTAVE: usize = 3;
const P_TRANSPOSE: usize = 4;
const P_TUNE: usize = 5;
const P_SNAP: usize = 6;
const P_GLIDE: usize = 7;
const P_BANDS: usize = 8;
const P_LO: usize = 9;
const P_HI: usize = 10;
const P_ATTACK: usize = 11;
const P_RELEASE: usize = 12;
const P_NOISE: usize = 13;
const P_FLATTEN: usize = 14;
const P_FORMANT: usize = 15;
const P_MIX: usize = 16;
const P_OUT: usize = 17;

const KEYS: [&str; 4] = ["follow", "chord", "noise", "ext"];
const K_FOLLOW: usize = 0;
const K_CHORD: usize = 1;
const K_NOISE: usize = 2;
const K_EXT: usize = 3;

/// Note names (flats: a `#` starts a comment in a chain file).
pub const ROOTS: [&str; 12] = ["c", "db", "d", "eb", "e", "f", "gb", "g", "ab", "a", "bb", "b"];
const NOTE_NAMES: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

pub const CHORDS: [&str; 10] = ["single", "octave", "fifth", "major", "minor", "sus2", "sus4", "maj7", "min7", "dom7"];
/// Intervals of each chord in semitones above the root (at most MAX_VOICES).
const CHORD_INTERVALS: [&[f64]; 10] = [
    &[0.0],
    &[0.0, 12.0],
    &[0.0, 7.0, 12.0],
    &[0.0, 4.0, 7.0],
    &[0.0, 3.0, 7.0],
    &[0.0, 2.0, 7.0],
    &[0.0, 5.0, 7.0],
    &[0.0, 4.0, 7.0, 11.0],
    &[0.0, 3.0, 7.0, 10.0],
    &[0.0, 4.0, 7.0, 10.0],
];
const MAX_VOICES: usize = 4;
pub const MAX_BANDS: usize = 48;

/// Q of each of the two band-pass sections of a band = SECTION_Q / (2^(s/2) - 2^(-s/2)), s = the
/// spacing in octaves (tools/bankfit.py: 0.7 is the flattest sum with alternating signs, 1.2-1.3
/// dB of ripple, against 0.9 dB for 0.6 with much less separation between bands).
pub const SECTION_Q: f64 = 0.7;
/// Level calibration of the wet sum, set so the wet signal of a sung take has the take's loudness
/// at the default 16 bands (voice_g of tools/cases.py through a chord, a stem and the follow
/// carrier: -0.5..+0.1 LU, NOTES.md). On white noise it then reads +0.8 dB at 16 bands, +2.5 at 4,
/// +0.2 at 48: the band followers (fast attack, slower release) ride over the mean of a noisy
/// band, more so the wider the band (tests/vocoder.rs holds both).
const WET_CAL: f64 = 0.866;
/// The carrier's own level per band: a symmetric follower with this time constant (s)...
const CARRIER_TAU_S: f64 = 0.01;
/// ...and never less than this share of the band's instantaneous power, so a sudden carrier
/// cannot be divided by a level that has not caught up yet (|normalized band| <= 2)
const CARRIER_INST: f64 = 0.25;
/// Under this in-range carrier level (dBFS RMS) the output falls with the carrier instead of
/// being normalized up: a synth's release tail or noise floor is not lifted to the voice's level.
const CARRIER_FLOOR_DB: f64 = -50.0;
/// The largest lift `flatten` gives a band the carrier hardly reaches (dB)
const FLATTEN_MAX_DB: f64 = 24.0;
/// Unvoiced detector: high band from this (Hz, 2nd-order high-pass), low band up to this (Hz)
const UV_HP_HZ: f64 = 3500.0;
const UV_LP_HZ: f64 = 2500.0;
/// ...power followers (s)
const UV_ATTACK_S: f64 = 0.002;
const UV_RELEASE_S: f64 = 0.02;
/// ...u = 0 at or below this share of high-band power, 1 at or above the next
const UV_R0: f64 = 0.25;
const UV_R1: f64 = 0.55;
/// Pitch tracker: decimated rate about this (Hz), pitch range, window, hop, thresholds
const YIN_RATE: f64 = 8000.0;
const YIN_LP_HZ: f64 = 1800.0;
const YIN_HP_HZ: f64 = 50.0;
const F0_MIN: f64 = 55.0;
const F0_MAX: f64 = 1100.0;
const YIN_WINDOW_S: f64 = 0.025;
const YIN_HOP_S: f64 = 0.005;
const YIN_THRESHOLD: f64 = 0.15;
const YIN_VOICED_MAX: f64 = 0.3;
/// window power under this (dBFS) is silence for the tracker
const YIN_GATE_DB: f64 = -55.0;
/// a snapped note changes only when the voice is this many semitones past the half-way point
const SNAP_HYSTERESIS: f64 = 0.15;
/// glide of mix / output / noise / flatten / formant changes (s)
const PARAM_GLIDE_S: f64 = 0.02;
/// a chord voice that starts or stops fades over this (s)
const VOICE_FADE_S: f64 = 0.01;
/// a change of carrier or band layout while audio runs: the wet signal fades out over this
/// time, the change is made, it fades back in over the same time (s)
const SWITCH_FADE_S: f64 = 0.005;
/// per-band carrier tone and coefficient updates every SUB samples (on the stream's own clock)
const SUB: u32 = 16;
/// the modulator in range under this (dBFS) is silence for the statistics
const ACTIVE_DB: f64 = -60.0;
/// tiny value added under square roots and divisions
const TINY: f64 = 1e-30;

const HELP: &str = "\
Vocoder (REAPER's ReaVocode slot, and the robot layer of a vocal: VocalSynth / Vox-style): the
voice is the modulator, a synth is the carrier; the result is the carrier saying the voice's
words, band by band. For layers and sends: a robot double under the lead, a robot voice mixed under
a scream (Lil Krain's «Тёмный Принц» trick), a chord sung by a synth, the voice talking through a
synth or music stem. Not a corrective tool: it replaces the voice's pitch and harmonics.

The carrier (`key`):
  follow (default): a sawtooth at the voice's own pitch (a tracker at ~8 kHz, every 5 ms, 55-1100
    Hz), snapped to semitones (`snap`), moved by `transpose`, with `chord` stacked on it: the robot
    double. The tracker hears the voice ~15-20 ms late (zero latency): a new note starts on the
    previous pitch for that long, then glides (`glide`). Until the voice gives a pitch, and on
    unpitched sound (a scream, breath), it holds the last note (at first: root / octave).
  chord: sawtooth stack at `root` `octave` (C3 = 130.8 Hz, A2 = 110 Hz) + `transpose`, the chord
    `chord` (single, octave, fifth = 0/7/12, major, minor, sus2, sus4, maj7, min7, dom7), tuned by
    `tune` (cents of the record against A440). Chord changes glide; added / removed tones fade in
    10 ms. Roots are flats: c db d eb e f gb g ab a bb b (write F# as gb: a `#` starts a comment in
    a chain file).
  noise: white noise: a whisper of the voice.
  ext: the key input (plugin side chain: REAPER channels 3/4; `pult run --key synth.wav`; a key
    send in `pult mix`): a synth or a music stem. Only the carrier's pitch and timing come from it;
    the words and the tone come from the voice. A carrier quieter than -50 dBFS (in the band range)
    is not lifted: the output falls with it (a synth's release tail stays a tail). With key=ext and
    nothing connected the wet signal is silent and the report says key: missing.
Consonants (`noise`): on unvoiced sounds (s, sh, f, t: power over 3.5 kHz against under 2.5 kHz,
  u = 0 for a vowel .. 1 for an s) noise replaces that share of the carrier, so an s is a hiss and
  not a buzz: noise=0 buzzes through consonants, 100 = a clear s. Works for every carrier.
Bands: `bands` (4-48) log-spaced from `lo` to `hi` (centres; 8-12 = vintage and vague, 16-24 =
  intelligible, 32+ = close to the voice). Each band is two band-pass sections (12 dB/oct skirts),
  as wide as the spacing. `attack` / `release`: how fast a band opens (ms to 90 % of a step up) and
  closes (ms for 20 dB down) after the voice; the band filter adds its own time (about Q / (pi f):
  ~8 ms at 150 Hz, ~1 ms at 1.5 kHz with 16 bands). Fast (1-3 / 10-30) = crisp words, slower
  (10 / 100+) = a smeared, pad-like robot. `flatten`: 100 = every band of the carrier is brought to
  the same level, so the result has the voice's tone whatever the carrier's (a dark saw or a bright
  synth sound the same); 0 = the carrier's own tone stays (a saw then sounds darker than the voice,
  noise brighter: ReaVocode works so). A band the carrier hardly reaches is lifted 24 dB at most.
  `formant` (semitones): moves the synthesis bands against the analysis bands: -3..-5 = a bigger,
  deeper robot, +3..+5 = smaller; 0 = the voice's own formants.
Level: with flatten 100 the wet signal has about the voice's level in the band range, so `mix`
  trades them evenly: `mix` is equal-power (0 = dry only, bit-exact; 25 = robot about 8 dB under the
  voice; 50 = equal; 100 = robot only: a send or a duplicated track). `out` = output gain.
Typical settings:
  robot double under the lead (default): key=follow snap=on mix=25, or on a send mix=100 at -8..-12 dB.
  Daft Punk chord under a chorus: key=chord root=a chord=minor octave=2 (A minor) bands=20 mix=100.
  a fifth robot layer: key=follow chord=fifth; an octave-down monster: key=follow transpose=-12 formant=-4.
  the voice through a synth stem: key=ext flatten=100 noise=60 bands=24 mix=100.
Coming from ReaVocode (measured, NOTES.md): its channels 1/2 are the modulator and 3/4 the carrier,
  as here (ours: the input and the key). Band count -> bands (its default 8; its range grows with the
  count: about 140 Hz-5.4 kHz at 8, to 8 kHz at 144), Wet / Dry (dB) -> mix (ours is one equal-power
  control; on a send mix=100), ModDry -> mix as well. Its bands rise 10-90 % in 8 ms and fall 20 dB
  in 9-10 ms, at every band count: attack=8 release=10. It does not flatten the carrier (flatten=0),
  has no noise for consonants (noise=0), no internal carrier, no formant, and it is about 8 LU
  quieter than the voice with a saw carrier (ours: about the voice's loudness).
Report (`did`): carrier, key (internal / ext / missing), bands_hz (the centres in use), active_pct
  (time the voice is over -60 dBFS in the band range), wet_vs_in_db (the wet signal against the
  input over that time: about 0 with flatten 100; very negative = the carrier is missing or quiet),
  unvoiced_pct (active time with u > 0.5: consonants), carrier_quiet_pct (active time the carrier was
  under -50 dBFS: the output fell with it; for ext = the stem is silent or too quiet there), notes
  (chord: the carrier's notes; follow: the intervals over the voice), pitch (follow only:
  voiced_pct of the tracker frames with signal, median_note / median_hz, p10_note / p90_note of the
  notes it heard; a voiced_pct under ~50 on singing = the tracker struggles: use chord).";

// ---------------------------------------------------------------------------------------------
// band-pass section with a quadrature output
// ---------------------------------------------------------------------------------------------

/// A second-order SVF band-pass (trapezoidal, as `pult_dsp::svf`) that returns its band output
/// y (0 dB at the centre) and its power p = y^2 + |l h|, l and h its low- and high-pass outputs
/// scaled the same way. l = y w0 / (j w) and h = y j w / w0 (exactly, with the bilinear
/// pre-warping), so for a sine |l h| = |y|^2 shifted by 90 degrees: p is the sine's squared
/// amplitude at ANY frequency, without the ripple at twice the frequency y^2 alone has, and
/// without the leak the low-pass alone (y^2 + l^2) lets in from below the band.
#[derive(Clone, Copy, Debug, Default)]
struct SecCoefs {
    a1: f64,
    a2: f64,
    a3: f64,
    k: f64,
}

impl SecCoefs {
    fn bandpass(freq: f64, q: f64, sr: f64) -> SecCoefs {
        let g = (PI * freq.clamp(1.0, sr * 0.49) / sr).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        SecCoefs { a1, a2, a3, k }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Sec {
    ic1: f64,
    ic2: f64,
}

impl Sec {
    /// (band output, low-pass state scaled by k)
    #[inline]
    fn process(&mut self, c: &SecCoefs, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (c.k * v1, c.k * v2)
    }

    /// (band output, its power: y^2 + |l h|)
    #[inline]
    fn process_power(&mut self, c: &SecCoefs, x: f64) -> (f64, f64) {
        let v3 = x - self.ic2;
        let v1 = c.a1 * self.ic1 + c.a2 * v3;
        let v2 = self.ic2 + c.a2 * self.ic1 + c.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        let y = c.k * v1;
        let l = c.k * v2;
        let h = c.k * (x - c.k * v1 - v2);
        (y, y * y + (l * h).abs())
    }

    fn flush(&mut self) {
        if self.ic1.abs() < 1e-25 && self.ic2.abs() < 1e-25 {
            self.ic1 = 0.0;
            self.ic2 = 0.0;
        }
    }
}

/// Band centres: `n` log-spaced from `lo` to `hi` (Hz), and the sections' Q.
pub fn band_layout(n: usize, lo: f64, hi: f64) -> (Vec<f64>, f64) {
    let hi = hi.max(lo * 2.0);
    let n = n.clamp(2, MAX_BANDS);
    let spacing = (hi / lo).log2() / (n - 1) as f64;
    let q = SECTION_Q / (2f64.powf(spacing / 2.0) - 2f64.powf(-spacing / 2.0));
    ((0..n).map(|b| lo * (hi / lo).powf(b as f64 / (n - 1) as f64)).collect(), q)
}

// ---------------------------------------------------------------------------------------------
// pitch tracker
// ---------------------------------------------------------------------------------------------

/// YIN on a decimated copy of the voice (anti-alias low-pass, high-pass against rumble), one
/// estimate every hop. Streaming, deterministic, no allocation after `new`.
struct Yin {
    lp1: Biquad,
    lp2: Biquad,
    hp: Biquad,
    c_lp1: BqCoefs,
    c_lp2: BqCoefs,
    c_hp: BqCoefs,
    dec: usize,
    dec_phase: usize,
    fd: f64,
    ring: Vec<f64>,
    pos: usize,
    filled: usize,
    window: usize,
    tau_min: usize,
    tau_max: usize,
    hop: usize,
    hop_phase: usize,
    diff: Vec<f64>,
    /// the last voiced estimate (MIDI note, fractional); None before the first one
    note: Option<f64>,
    /// statistics: frames over the gate, voiced frames, voiced notes by semitone
    frames: u64,
    voiced: u64,
    hist: [u32; 128],
}

impl Yin {
    fn new(sr: f64) -> Yin {
        let dec = ((sr / YIN_RATE).round() as usize).max(1);
        let fd = sr / dec as f64;
        let window = (YIN_WINDOW_S * fd).round() as usize;
        let tau_max = (fd / F0_MIN).ceil() as usize;
        let tau_min = ((fd / F0_MAX).ceil() as usize).max(2);
        let hop = (YIN_HOP_S * fd).round().max(1.0) as usize;
        let qs = pult_dsp::biquad::butterworth_qs(4);
        Yin {
            lp1: Biquad::default(),
            lp2: Biquad::default(),
            hp: Biquad::default(),
            c_lp1: BqCoefs::lowpass(YIN_LP_HZ, qs[0], sr),
            c_lp2: BqCoefs::lowpass(YIN_LP_HZ, qs[1], sr),
            c_hp: BqCoefs::highpass(YIN_HP_HZ, std::f64::consts::FRAC_1_SQRT_2, sr),
            dec,
            dec_phase: 0,
            fd,
            ring: vec![0.0; window + tau_max + 2],
            pos: 0,
            filled: 0,
            window,
            tau_min,
            tau_max,
            hop,
            hop_phase: 0,
            diff: vec![0.0; tau_max + 2],
            note: None,
            frames: 0,
            voiced: 0,
            hist: [0; 128],
        }
    }

    fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
        self.hp.reset();
        self.dec_phase = 0;
        self.ring.fill(0.0);
        self.pos = 0;
        self.filled = 0;
        self.hop_phase = 0;
        self.note = None;
        self.clear_stats();
    }

    fn clear_stats(&mut self) {
        self.frames = 0;
        self.voiced = 0;
        self.hist = [0; 128];
    }

    /// Feed one sample; returns true when a new estimate was made (`analyse`: run the analysis,
    /// otherwise only keep the buffer filled).
    #[inline]
    fn push(&mut self, x: f64, analyse: bool) -> bool {
        let z = self.hp.process(&self.c_hp, self.lp2.process(&self.c_lp2, self.lp1.process(&self.c_lp1, x)));
        self.dec_phase += 1;
        if self.dec_phase < self.dec {
            return false;
        }
        self.dec_phase = 0;
        let len = self.ring.len();
        self.ring[self.pos] = z;
        self.pos = (self.pos + 1) % len;
        self.filled = (self.filled + 1).min(len);
        self.hop_phase += 1;
        if self.hop_phase < self.hop {
            return false;
        }
        self.hop_phase = 0;
        if analyse && self.filled == len {
            self.analyse();
            return true;
        }
        false
    }

    /// sample `back` steps before the newest (0 = newest)
    #[inline]
    fn at(&self, back: usize) -> f64 {
        let len = self.ring.len();
        self.ring[(self.pos + len - 1 - back) % len]
    }

    fn analyse(&mut self) {
        let w = self.window;
        let mut energy = 0.0;
        for j in 0..w {
            let v = self.at(j);
            energy += v * v;
        }
        if energy / (w as f64) < db_to_lin(YIN_GATE_DB).powi(2) {
            return;
        }
        self.frames += 1;
        // difference function and its cumulative mean normalisation
        let mut running = 0.0;
        self.diff[0] = 1.0;
        let mut best = (0usize, f64::MAX);
        let mut chosen = 0usize;
        for tau in 1..=self.tau_max {
            let mut d = 0.0;
            for j in 0..w {
                let e = self.at(j) - self.at(j + tau);
                d += e * e;
            }
            running += d;
            let dn = if running > 0.0 { d * tau as f64 / running } else { 1.0 };
            self.diff[tau] = dn;
            if tau >= self.tau_min && dn < best.1 {
                best = (tau, dn);
            }
        }
        // the first dip whose minimum is under the threshold. The minimum of a dip is read from
        // the parabola through its lowest three points: at ~8 kHz a period falls between two lags
        // (33.4 samples for 220 Hz at 7350 Hz), and the value at the nearest whole lag can sit
        // over the threshold while the dip one period later is under it (an octave error)
        let mut tau = self.tau_min.max(2);
        while tau < self.tau_max {
            let (a, b, c) = (self.diff[tau - 1], self.diff[tau], self.diff[tau + 1]);
            if b <= a && b <= c {
                let den = a - 2.0 * b + c;
                let floor = if den > 1e-12 { b - (a - c) * (a - c) / (8.0 * den) } else { b };
                if floor < YIN_THRESHOLD {
                    chosen = tau;
                    break;
                }
            }
            tau += 1;
        }
        if chosen == 0 {
            chosen = best.0;
        }
        if chosen == 0 || self.diff[chosen] > YIN_VOICED_MAX {
            return;
        }
        // parabolic interpolation around the minimum
        let t = chosen as f64;
        let refined = if chosen > 1 && chosen < self.tau_max {
            let (a, b, c) = (self.diff[chosen - 1], self.diff[chosen], self.diff[chosen + 1]);
            let den = a - 2.0 * b + c;
            if den.abs() > 1e-12 {
                t + (0.5 * (a - c) / den).clamp(-0.5, 0.5)
            } else {
                t
            }
        } else {
            t
        };
        let f0 = self.fd / refined;
        let note = 69.0 + 12.0 * (f0 / 440.0).log2();
        self.note = Some(note);
        self.voiced += 1;
        let bin = note.round().clamp(0.0, 127.0) as usize;
        self.hist[bin] += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// carrier oscillators
// ---------------------------------------------------------------------------------------------

#[inline]
fn poly_blep(t: f64, dt: f64) -> f64 {
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

#[derive(Clone, Copy)]
struct Voice {
    phase: f64,
    /// MIDI note (fractional), glided
    note: Smoother,
    /// 0..1, fades a voice in and out
    amp: Smoother,
    /// cached increment for the current note
    inc: f64,
    inc_note: f64,
}

impl Voice {
    fn new() -> Voice {
        Voice { phase: 0.0, note: Smoother::new(48.0, 0.02, 48000.0, 1e-4), amp: Smoother::new(0.0, VOICE_FADE_S, 48000.0, 1e-5), inc: 0.0, inc_note: f64::NAN }
    }

    /// band-limited sawtooth (PolyBLEP), -1..1
    #[inline]
    fn next(&mut self, sr: f64) -> f64 {
        let n = self.note.next();
        if n != self.inc_note {
            self.inc_note = n;
            self.inc = (440.0 * ((n - 69.0) / 12.0).exp2() / sr).min(0.45);
        }
        let a = self.amp.next();
        let dt = self.inc;
        let out = 2.0 * self.phase - 1.0 - poly_blep(self.phase, dt);
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        out * a
    }
}

// ---------------------------------------------------------------------------------------------
// per-channel state
// ---------------------------------------------------------------------------------------------

struct Chan {
    ana: Vec<[Sec; 2]>,
    syn: Vec<[Sec; 2]>,
    /// voice power per band (follower), carrier power per band (follower)
    pm: Vec<f64>,
    pc: Vec<f64>,
    /// the carrier tone factor per band, interpolated over SUB samples
    tilt: Vec<f64>,
    tilt_step: Vec<f64>,
    uv_hp: Sec2,
    uv_lp: Sec2,
    uv_ph: f64,
    uv_pl: f64,
    /// broadband power of the pitched / external carrier (the noise follows its level)
    car_pow: f64,
    voices: [Voice; MAX_VOICES],
    rng: u32,
    /// the noise is defined on a 48 kHz grid and read with linear interpolation, so every
    /// sample rate hears the same noise (position between grid points, the two points)
    nz_pos: f64,
    nz_a: f64,
    nz_b: f64,
    yin: Yin,
    /// the snapped note in use (follow), None before the first
    snapped: Option<f64>,
}

/// A plain second-order SVF (low or high pass) for the unvoiced detector.
#[derive(Clone, Copy, Default)]
struct Sec2 {
    s: Sec,
    c: SecCoefs,
    high: bool,
}

impl Sec2 {
    fn new(freq: f64, sr: f64, high: bool) -> Sec2 {
        Sec2 { s: Sec::default(), c: SecCoefs::bandpass(freq, std::f64::consts::FRAC_1_SQRT_2, sr), high }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        // band output = k v1, low = v2 (scaled by k in Sec::process: undo it)
        let (bp, lp_k) = self.s.process(&self.c, x);
        let lp = lp_k / self.c.k;
        if self.high {
            x - bp - lp
        } else {
            lp
        }
    }
}

const NOISE_SEED: u32 = 0x9E37_79B9;

impl Chan {
    fn new(sr: f64) -> Chan {
        Chan {
            ana: vec![[Sec::default(); 2]; MAX_BANDS],
            syn: vec![[Sec::default(); 2]; MAX_BANDS],
            pm: vec![0.0; MAX_BANDS],
            pc: vec![0.0; MAX_BANDS],
            tilt: vec![1.0; MAX_BANDS],
            tilt_step: vec![0.0; MAX_BANDS],
            uv_hp: Sec2::new(UV_HP_HZ, sr, true),
            uv_lp: Sec2::new(UV_LP_HZ, sr, false),
            uv_ph: 0.0,
            uv_pl: 0.0,
            car_pow: 0.0,
            voices: [Voice::new(); MAX_VOICES],
            rng: NOISE_SEED,
            nz_pos: 0.0,
            nz_a: 0.0,
            nz_b: 0.0,
            yin: Yin::new(sr),
            snapped: None,
        }
    }

    fn reset_audio(&mut self) {
        for b in self.ana.iter_mut().chain(self.syn.iter_mut()) {
            *b = [Sec::default(); 2];
        }
        self.pm.fill(0.0);
        self.pc.fill(0.0);
        self.tilt.fill(1.0);
        self.tilt_step.fill(0.0);
        self.uv_hp.s = Sec::default();
        self.uv_lp.s = Sec::default();
        self.uv_ph = 0.0;
        self.uv_pl = 0.0;
        self.car_pow = 0.0;
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.phase = (i as f64 * 0.37).fract();
            v.inc_note = f64::NAN;
        }
        self.rng = NOISE_SEED;
        self.nz_a = self.uniform();
        self.nz_b = self.uniform();
        self.nz_pos = 0.0;
        self.yin.reset();
        self.snapped = None;
    }

    /// uniform white noise, -1..1 (xorshift32), one value per 48 kHz grid point
    #[inline]
    fn uniform(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x as f64 / u32::MAX as f64) * 2.0 - 1.0
    }

    /// The noise at this sample: the 48 kHz grid read with linear interpolation (`step` = 48000 /
    /// sr; at 48 kHz exactly the grid values), RMS about 0.58 (1 / sqrt 3 at the grid points).
    #[inline]
    fn noise(&mut self, step: f64) -> f64 {
        let v = self.nz_a + (self.nz_b - self.nz_a) * self.nz_pos;
        self.nz_pos += step;
        while self.nz_pos >= 1.0 {
            self.nz_pos -= 1.0;
            self.nz_a = self.nz_b;
            self.nz_b = self.uniform();
        }
        v
    }
}

// ---------------------------------------------------------------------------------------------
// the module
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
struct Layout {
    key: usize,
    bands: usize,
    lo: f64,
    hi: f64,
}

pub struct Vocoder {
    // parameter values (as set)
    key: usize,
    root: usize,
    chord: usize,
    octave: i64,
    transpose: i64,
    tune: f64,
    snap: bool,
    glide_ms: f64,
    bands: usize,
    lo: f64,
    hi: f64,
    attack_ms: f64,
    release_ms: f64,
    noise_pct: f64,
    flatten_pct: f64,
    formant: f64,
    mix_pct: f64,
    out_db: f64,

    sr: f64,
    channels: usize,
    chans: Vec<Chan>,
    /// the layout in use (changes wait for the switch fade while audio runs)
    active: Layout,
    centres: Vec<f64>,
    section_q: f64,
    ana_c: Vec<SecCoefs>,
    syn_c: Vec<SecCoefs>,
    /// synthesis band gain: sign (alternating) x a fade towards Nyquist
    syn_g: Vec<f64>,
    syn_formant: f64,
    att_c: f64,
    rel_c: f64,
    car_c: f64,
    uv_att: f64,
    uv_rel: f64,
    mix: Smoother,
    out: Smoother,
    noise_s: Smoother,
    flatten_s: Smoother,
    formant_s: Smoother,
    /// switch fade: gain 0..1 and its direction (-1 going down to a change, +1 coming back, 0 idle)
    fade: f64,
    fade_dir: i8,
    fade_step: f64,
    running: bool,
    clock: u32,

    // statistics
    n_active: u64,
    n_total: u64,
    n_unvoiced: u64,
    n_quiet: u64,
    in_pow: f64,
    wet_pow: f64,
    key_missing: u64,
}

impl Vocoder {
    pub fn new() -> Self {
        let mut v = Vocoder {
            key: K_FOLLOW,
            root: 0,
            chord: 0,
            octave: 3,
            transpose: 0,
            tune: 0.0,
            snap: true,
            glide_ms: 20.0,
            bands: 16,
            lo: 120.0,
            hi: 8000.0,
            attack_ms: 2.0,
            release_ms: 25.0,
            noise_pct: 60.0,
            flatten_pct: 100.0,
            formant: 0.0,
            mix_pct: 25.0,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            chans: Vec::new(),
            active: Layout { key: K_FOLLOW, bands: 16, lo: 120.0, hi: 8000.0 },
            centres: Vec::new(),
            section_q: 1.0,
            ana_c: vec![SecCoefs::default(); MAX_BANDS],
            syn_c: vec![SecCoefs::default(); MAX_BANDS],
            syn_g: vec![0.0; MAX_BANDS],
            syn_formant: f64::NAN,
            att_c: 1.0,
            rel_c: 1.0,
            car_c: 1.0,
            uv_att: 1.0,
            uv_rel: 1.0,
            mix: Smoother::new(0.0, PARAM_GLIDE_S, 48000.0, 1e-6),
            out: Smoother::new(1.0, PARAM_GLIDE_S, 48000.0, 1e-6),
            noise_s: Smoother::new(0.6, PARAM_GLIDE_S, 48000.0, 1e-6),
            flatten_s: Smoother::new(1.0, PARAM_GLIDE_S, 48000.0, 1e-6),
            formant_s: Smoother::new(0.0, PARAM_GLIDE_S, 48000.0, 1e-5),
            fade: 1.0,
            fade_dir: 0,
            fade_step: 0.0,
            running: false,
            clock: 0,
            n_active: 0,
            n_total: 0,
            n_unvoiced: 0,
            n_quiet: 0,
            in_pow: 0.0,
            wet_pow: 0.0,
            key_missing: 0,
        };
        v.centres.reserve(MAX_BANDS);
        v
    }

    fn requested(&self) -> Layout {
        Layout { key: self.key, bands: self.bands, lo: self.lo, hi: self.hi }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    /// The band centres in use (Hz).
    pub fn centres(&self) -> &[f64] {
        &self.centres
    }

    /// Recompute the analysis bank for the active layout (no allocation: `centres` has room).
    fn apply_layout(&mut self) {
        let Layout { bands, lo, hi, .. } = self.active;
        let hi = hi.max(lo * 2.0);
        let n = bands.clamp(2, MAX_BANDS);
        let spacing = (hi / lo).log2() / (n - 1) as f64;
        self.section_q = SECTION_Q / (2f64.powf(spacing / 2.0) - 2f64.powf(-spacing / 2.0));
        self.centres.clear();
        for b in 0..n {
            let f = lo * (hi / lo).powf(b as f64 / (n - 1) as f64);
            self.centres.push(f);
            self.ana_c[b] = SecCoefs::bandpass(f, self.section_q, self.sr);
        }
        self.syn_formant = f64::NAN;
        self.update_synthesis(self.formant_s.value());
    }

    fn update_synthesis(&mut self, formant: f64) {
        if formant == self.syn_formant {
            return;
        }
        self.syn_formant = formant;
        let shift = (formant / 12.0).exp2();
        let (top, end) = (0.40 * self.sr, 0.45 * self.sr);
        for b in 0..self.centres.len() {
            let f = self.centres[b] * shift;
            self.syn_c[b] = SecCoefs::bandpass(f.min(end), self.section_q, self.sr);
            let edge = ((end - f) / (end - top)).clamp(0.0, 1.0);
            self.syn_g[b] = if b % 2 == 0 { edge } else { -edge };
        }
    }

    fn update_times(&mut self) {
        if !self.prepared() {
            return;
        }
        // attack: 90 % of a step in amplitude = power at 0.81: t = tau ln(1 / 0.19);
        // release: 20 dB down = power x 0.01: t = tau ln 100
        self.att_c = tau_coef(self.attack_ms * 0.001 / (1.0f64 / 0.19).ln(), self.sr);
        self.rel_c = tau_coef(self.release_ms * 0.001 / 100f64.ln(), self.sr);
    }

    /// Equal-power dry / wet gains; exactly (1, 0) at 0 % and (0, 1) at 100 %.
    fn mix_gains(mix_pct: f64) -> (f64, f64) {
        if mix_pct <= 0.0 {
            return (1.0, 0.0);
        }
        if mix_pct >= 100.0 {
            return (0.0, 1.0);
        }
        let a = mix_pct * 0.01 * PI * 0.5;
        (a.cos(), a.sin())
    }

    /// The MIDI note of the chord carrier's root.
    fn chord_root(&self) -> f64 {
        12.0 * (self.octave + 1) as f64 + self.root as f64 + self.transpose as f64 + self.tune * 0.01
    }

    /// Set every voice's target note and amplitude from a base note (`now`: jump there).
    fn set_voices(chan: &mut Chan, base: f64, chord: usize, now: bool) {
        let iv = CHORD_INTERVALS[chord];
        let n = iv.len();
        let amp = 1.0 / (n as f64).sqrt();
        for (i, v) in chan.voices.iter_mut().enumerate() {
            if i < n {
                v.note.set_target(base + iv[i]);
                v.amp.set_target(amp);
                if now || v.amp.value() == 0.0 {
                    // a voice that was silent starts on its note (no glide from wherever it was)
                    v.note.set_now(base + iv[i]);
                }
                if now {
                    v.amp.set_now(amp);
                }
            } else {
                v.amp.set_target(0.0);
                if now {
                    v.amp.set_now(0.0);
                }
            }
        }
    }

    /// The follow carrier's base note from the tracker's estimate (None: hold).
    fn follow_base(&self, chan: &mut Chan) -> Option<f64> {
        let raw = chan.yin.note?;
        let off = self.tune * 0.01;
        let note = if self.snap {
            let rel = raw - off;
            let cur = match chan.snapped {
                Some(c) if (rel - c).abs() <= 0.5 + SNAP_HYSTERESIS => c,
                _ => rel.round(),
            };
            chan.snapped = Some(cur);
            cur + off
        } else {
            chan.snapped = None;
            raw
        };
        Some(note + self.transpose as f64)
    }

    /// Voices of every channel to the current settings (chord mode, or follow's held note).
    fn retarget_voices(&mut self, now: bool) {
        let chord = self.chord;
        let root = self.chord_root();
        for c in 0..self.chans.len() {
            let mut chan = std::mem::replace(&mut self.chans[c], Chan::placeholder());
            let base = if self.active.key == K_FOLLOW { self.follow_base(&mut chan).unwrap_or(root) } else { root };
            Self::set_voices(&mut chan, base, chord, now);
            self.chans[c] = chan;
        }
    }

    fn clear_statistics(&mut self) {
        self.n_active = 0;
        self.n_total = 0;
        self.n_unvoiced = 0;
        self.n_quiet = 0;
        self.in_pow = 0.0;
        self.wet_pow = 0.0;
        self.key_missing = 0;
        for c in self.chans.iter_mut() {
            c.yin.clear_stats();
        }
    }

    fn note_name(note: f64) -> String {
        let n = note.round() as i64;
        format!("{}{}", NOTE_NAMES[n.rem_euclid(12) as usize], n.div_euclid(12) - 1)
    }
}

impl Chan {
    /// An empty stand-in while a channel is borrowed out of the module (no allocation: empty
    /// vectors do not allocate, the Yin buffers are empty too).
    fn placeholder() -> Chan {
        Chan {
            ana: Vec::new(),
            syn: Vec::new(),
            pm: Vec::new(),
            pc: Vec::new(),
            tilt: Vec::new(),
            tilt_step: Vec::new(),
            uv_hp: Sec2::default(),
            uv_lp: Sec2::default(),
            uv_ph: 0.0,
            uv_pl: 0.0,
            car_pow: 0.0,
            voices: [Voice::new(); MAX_VOICES],
            rng: NOISE_SEED,
            nz_pos: 0.0,
            nz_a: 0.0,
            nz_b: 0.0,
            yin: Yin::empty(),
            snapped: None,
        }
    }
}

impl Yin {
    fn empty() -> Yin {
        Yin {
            lp1: Biquad::default(),
            lp2: Biquad::default(),
            hp: Biquad::default(),
            c_lp1: BqCoefs::IDENTITY,
            c_lp2: BqCoefs::IDENTITY,
            c_hp: BqCoefs::IDENTITY,
            dec: 1,
            dec_phase: 0,
            fd: 1.0,
            ring: Vec::new(),
            pos: 0,
            filled: 0,
            window: 0,
            tau_min: 0,
            tau_max: 0,
            hop: 1,
            hop_phase: 0,
            diff: Vec::new(),
            note: None,
            frames: 0,
            voiced: 0,
            hist: [0; 128],
        }
    }
}

impl Default for Vocoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Vocoder {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "vocoder", name: "Vocoder", summary: "channel vocoder: the voice shapes a synth carrier (robot voice)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::choice("key", "Carrier", &KEYS, K_FOLLOW).help("the sound the voice shapes: follow = a saw at the voice's own pitch (robot double), chord = a saw chord at root / octave, noise = a whisper, ext = the key input (a synth stem)"),
            ParamSpec::choice("root", "Root", &ROOTS, 0).help("chord carrier's root note (flats: c db d eb e f gb g ab a bb b); follow: the note before the voice gives one"),
            ParamSpec::choice("chord", "Chord", &CHORDS, 0).help("tones stacked on the root (chord) or on the voice's note (follow): single, octave (0/12), fifth (0/7/12), major, minor, sus2, sus4, maj7, min7, dom7"),
            ParamSpec::int("octave", "Octave", "", 1, 5, 3).help("octave of the root: C3 = 130.8 Hz, A2 = 110 Hz (chord carrier)"),
            ParamSpec::int("transpose", "Transpose", "st", -24, 24, 0).help("semitones added to the carrier: follow = the robot an interval off the voice (+7 a fifth, -12 an octave down); chord = the chord moved"),
            ParamSpec::float("tune", "Tuning", "cents", -50.0, 50.0, 0.0, 0.1).help("the record's tuning against A440 (chord carrier, follow's snapped notes)"),
            ParamSpec::boolean("snap", "Snap", true).help("follow: the carrier jumps to the nearest semitone (robotic steps); off = it follows the voice's pitch as sung"),
            ParamSpec::float("glide", "Glide", "ms", 0.0, 500.0, 20.0, 0.1).help("time constant of the carrier's pitch moves (follow's notes, chord changes)"),
            ParamSpec::int("bands", "Bands", "", 4, MAX_BANDS as i64, 16).help("number of bands from lo to hi: 8-12 vintage and vague, 16-24 intelligible, 32+ close to the voice"),
            ParamSpec::log("lo", "Low Band", "Hz", 50.0, 1000.0, 120.0, 1.0).help("centre of the lowest band"),
            ParamSpec::log("hi", "High Band", "Hz", 1000.0, 16000.0, 8000.0, 1.0).help("centre of the highest band (at least 2 x lo)"),
            ParamSpec::log("attack", "Attack", "ms", 0.5, 100.0, 2.0, 0.1).help("how fast a band opens after the voice (ms to 90 % of a step)"),
            ParamSpec::log("release", "Release", "ms", 2.0, 1000.0, 25.0, 0.1).help("how fast a band closes (ms for 20 dB)"),
            ParamSpec::float("noise", "Consonants", "%", 0.0, 100.0, 60.0, 0.1).help("share of the carrier replaced by noise on unvoiced sounds (s, sh, f, t): 0 = consonants buzz, 100 = a clear s"),
            ParamSpec::float("flatten", "Flatten", "%", 0.0, 100.0, 100.0, 0.1).help("100 = every band of the carrier at one level (the voice's tone whatever the carrier); 0 = the carrier's own tone stays (ReaVocode)"),
            ParamSpec::float("formant", "Formant", "st", -12.0, 12.0, 0.0, 0.01).help("moves the synthesis bands against the voice's: negative = bigger, deeper robot; positive = smaller"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 25.0, 0.1).help("equal-power: 0 = dry only, 25 = robot ~8 dB under the voice, 100 = robot only (a send)"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        self.chans = (0..channels).map(|_| Chan::new(sample_rate)).collect();
        for s in [&mut self.mix, &mut self.out, &mut self.noise_s, &mut self.flatten_s, &mut self.formant_s] {
            s.set_time(PARAM_GLIDE_S, sample_rate);
        }
        for c in self.chans.iter_mut() {
            for v in c.voices.iter_mut() {
                v.note.set_time(self.glide_ms * 0.001, sample_rate);
                v.amp.set_time(VOICE_FADE_S, sample_rate);
            }
        }
        self.car_c = tau_coef(CARRIER_TAU_S, sample_rate);
        self.uv_att = tau_coef(UV_ATTACK_S, sample_rate);
        self.uv_rel = tau_coef(UV_RELEASE_S, sample_rate);
        self.fade_step = 1.0 / (SWITCH_FADE_S * sample_rate).max(1.0);
        self.update_times();
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_KEY => self.key = (value.round() as usize).min(KEYS.len() - 1),
            P_ROOT => self.root = (value.round() as usize).min(11),
            P_CHORD => self.chord = (value.round() as usize).min(CHORDS.len() - 1),
            P_OCTAVE => self.octave = value.round() as i64,
            P_TRANSPOSE => self.transpose = value.round() as i64,
            P_TUNE => self.tune = value,
            P_SNAP => self.snap = value >= 0.5,
            P_GLIDE => {
                self.glide_ms = value;
                if self.prepared() {
                    for c in self.chans.iter_mut() {
                        for v in c.voices.iter_mut() {
                            v.note.set_time(value * 0.001, self.sr);
                        }
                    }
                }
            }
            P_BANDS => self.bands = value.round() as usize,
            P_LO => self.lo = value,
            P_HI => self.hi = value,
            P_ATTACK => {
                self.attack_ms = value;
                self.update_times();
            }
            P_RELEASE => {
                self.release_ms = value;
                self.update_times();
            }
            P_NOISE => {
                self.noise_pct = value;
                self.noise_s.set_target(value * 0.01);
            }
            P_FLATTEN => {
                self.flatten_pct = value;
                self.flatten_s.set_target(value * 0.01);
            }
            P_FORMANT => {
                self.formant = value;
                self.formant_s.set_target(value);
            }
            P_MIX => {
                self.mix_pct = value;
                self.mix.set_target(value);
            }
            P_OUT => {
                self.out_db = value;
                self.out.set_target(db_to_lin(value));
            }
            _ => {}
        }
        if !self.prepared() {
            return;
        }
        if !self.running {
            // before any audio (or right after reset): everything at once
            self.reset();
            return;
        }
        if self.requested() != self.active && self.fade_dir == 0 {
            self.fade_dir = -1;
        }
        if matches!(index, P_ROOT | P_CHORD | P_OCTAVE | P_TRANSPOSE | P_TUNE | P_SNAP) {
            self.retarget_voices(false);
        }
    }

    fn reset(&mut self) {
        for s in [&mut self.mix, &mut self.out, &mut self.noise_s, &mut self.flatten_s, &mut self.formant_s] {
            let t = s.target();
            s.set_now(t);
        }
        // the targets may never have been set (constructed values): from the parameters
        self.mix.set_now(self.mix_pct);
        self.out.set_now(db_to_lin(self.out_db));
        self.noise_s.set_now(self.noise_pct * 0.01);
        self.flatten_s.set_now(self.flatten_pct * 0.01);
        self.formant_s.set_now(self.formant);
        self.fade = 1.0;
        self.fade_dir = 0;
        self.running = false;
        self.clock = 0;
        if self.prepared() {
            self.active = self.requested();
            self.apply_layout();
            for c in self.chans.iter_mut() {
                c.reset_audio();
            }
            self.retarget_voices(true);
        }
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        self.process_keyed(io, None)
    }

    fn keyed(&self) -> bool {
        true
    }

    fn process_keyed(&mut self, io: &mut [&mut [f32]], key: Option<&[&[f32]]>) {
        let n = io.first().map_or(0, |c| c.len());
        if n == 0 || !self.prepared() {
            return;
        }
        let key = key.filter(|k| !k.is_empty());
        if self.active.key == K_EXT && key.is_none() {
            self.key_missing += n as u64;
        }
        self.running = true;
        let channels = io.len().min(self.chans.len());
        let nb = self.centres.len();
        let floor_pow = db_to_lin(CARRIER_FLOOR_DB).powi(2);
        let active_pow = db_to_lin(ACTIVE_DB).powi(2);
        let r_min = db_to_lin(-FLATTEN_MAX_DB).powi(2);
        let sr = self.sr;
        let noise_step = 48000.0 / sr;
        let noise_scale = 3f64.sqrt(); // uniform noise has variance 1/3
        for i in 0..n {
            // ---- shared per-sample values
            let mix = self.mix.next();
            let (dry_g, wet_g) = Self::mix_gains(mix);
            let out_g = self.out.next();
            let noise_m = self.noise_s.next();
            let flatten = self.flatten_s.next();
            let formant = self.formant_s.next();
            // switch fade
            if self.fade_dir < 0 {
                self.fade -= self.fade_step;
                if self.fade <= 0.0 {
                    self.fade = 0.0;
                    let req = self.requested();
                    let carrier_changed = req.key != self.active.key;
                    self.active = req;
                    self.apply_layout();
                    for c in self.chans.iter_mut() {
                        for b in 0..nb.max(self.centres.len()) {
                            c.ana[b] = [Sec::default(); 2];
                            c.syn[b] = [Sec::default(); 2];
                            c.pc[b] = 0.0;
                            c.tilt[b] = 1.0;
                            c.tilt_step[b] = 0.0;
                        }
                        if carrier_changed {
                            c.car_pow = 0.0;
                        }
                    }
                    self.retarget_voices(false);
                    self.fade_dir = 1;
                }
            } else if self.fade_dir > 0 {
                self.fade += self.fade_step;
                if self.fade >= 1.0 {
                    self.fade = 1.0;
                    self.fade_dir = if self.requested() != self.active { -1 } else { 0 };
                }
            }
            let nb = self.centres.len();
            let sub_tick = self.clock % SUB == 0;
            if sub_tick && !self.formant_s.is_settled() || formant != self.syn_formant && sub_tick {
                self.update_synthesis(formant);
            }
            self.clock = self.clock.wrapping_add(1);
            let key_mode = self.active.key;
            let fade = self.fade;
            let follow = key_mode == K_FOLLOW;
            let mut stat_in = 0.0;
            let mut stat_wet = 0.0;
            let mut stat_u = 0.0;
            let mut stat_quiet = false;
            let mut stat_active = false;
            for c in 0..channels {
                let x = io[c][i] as f64;
                let mut chan = std::mem::replace(&mut self.chans[c], Chan::placeholder());
                // ---- analysis
                let mut in_range = 0.0;
                for b in 0..nb {
                    let (y1, _) = chan.ana[b][0].process(&self.ana_c[b], x);
                    let (_, p) = chan.ana[b][1].process_power(&self.ana_c[b], y1);
                    let pm = chan.pm[b];
                    chan.pm[b] = pm + (p - pm) * if p > pm { self.att_c } else { self.rel_c };
                    in_range += chan.pm[b];
                }
                // ---- unvoiced detector
                let h = chan.uv_hp.process(x);
                let l = chan.uv_lp.process(x);
                let (hp, lp) = (h * h, l * l);
                chan.uv_ph += (hp - chan.uv_ph) * if hp > chan.uv_ph { self.uv_att } else { self.uv_rel };
                chan.uv_pl += (lp - chan.uv_pl) * if lp > chan.uv_pl { self.uv_att } else { self.uv_rel };
                let ratio = chan.uv_ph / (chan.uv_ph + chan.uv_pl + TINY);
                let u = ((ratio - UV_R0) / (UV_R1 - UV_R0)).clamp(0.0, 1.0);
                // ---- pitch tracker -> follow carrier
                if chan.yin.push(x, follow) {
                    if let Some(base) = self.follow_base(&mut chan) {
                        Self::set_voices(&mut chan, base, self.chord, false);
                    }
                }
                // ---- carrier
                let pitched = match key_mode {
                    K_FOLLOW | K_CHORD => {
                        let mut s = 0.0;
                        for v in chan.voices.iter_mut() {
                            if v.amp.value() > 0.0 || v.amp.target() > 0.0 {
                                s += v.next(sr);
                            }
                        }
                        s * 0.5
                    }
                    K_NOISE => 0.0,
                    _ => key.map_or(0.0, |k| k[c.min(k.len() - 1)][i] as f64),
                };
                let pp = pitched * pitched;
                chan.car_pow += (pp - chan.car_pow) * self.car_c;
                let nz = chan.noise(noise_step) * noise_scale;
                let carrier = if key_mode == K_NOISE {
                    nz * 0.25
                } else {
                    let share = noise_m * u;
                    pitched * (1.0 - share) + nz * share * chan.car_pow.sqrt()
                };
                // ---- synthesis
                let mut wet = 0.0;
                let mut p_sum = 0.0;
                for b in 0..nb {
                    let (s1, _) = chan.syn[b][0].process(&self.syn_c[b], carrier);
                    let (s, p) = chan.syn[b][1].process_power(&self.syn_c[b], s1);
                    let pc = chan.pc[b] + (p - chan.pc[b]) * self.car_c;
                    chan.pc[b] = pc;
                    p_sum += pc;
                    let unit = s / (pc.max(CARRIER_INST * p) + TINY).sqrt();
                    chan.tilt[b] += chan.tilt_step[b];
                    wet += self.syn_g[b] * unit * chan.pm[b].sqrt() * chan.tilt[b];
                }
                let p_mean = p_sum / nb as f64;
                // in-range carrier RMS = sqrt(sum pc / 2): under the floor the output falls with it
                let floor = 2.0 * floor_pow / nb as f64;
                let level = if p_mean >= floor { 1.0 } else { (p_mean / floor).sqrt() };
                let wet = wet * level * WET_CAL * fade;
                // ---- per-band carrier tone at sub-rate (interpolated over the next SUB samples)
                if sub_tick {
                    for b in 0..nb {
                        let r = if p_mean > TINY { chan.pc[b] / p_mean } else { 1.0 };
                        let target = r.sqrt() * r.max(r_min).powf(-0.5 * flatten);
                        chan.tilt_step[b] = (target - chan.tilt[b]) / SUB as f64;
                        chan.ana[b][0].flush();
                        chan.ana[b][1].flush();
                        chan.syn[b][0].flush();
                        chan.syn[b][1].flush();
                        if chan.pm[b] < 1e-30 {
                            chan.pm[b] = 0.0;
                        }
                        if chan.pc[b] < 1e-30 {
                            chan.pc[b] = 0.0;
                        }
                    }
                    if chan.car_pow < 1e-30 {
                        chan.car_pow = 0.0;
                    }
                }
                io[c][i] = ((x * dry_g + wet * wet_g) * out_g) as f32;
                // statistics (the louder channel counts)
                let in_pow = in_range * 0.5;
                if in_pow > active_pow {
                    stat_active = true;
                    stat_in = f64::max(stat_in, x * x);
                    stat_wet = f64::max(stat_wet, wet * wet);
                    stat_u = f64::max(stat_u, u);
                    if p_mean < floor {
                        stat_quiet = true;
                    }
                }
                self.chans[c] = chan;
            }
            self.n_total += 1;
            if stat_active {
                self.n_active += 1;
                self.in_pow += stat_in;
                self.wet_pow += stat_wet;
                if stat_u > 0.5 {
                    self.n_unvoiced += 1;
                }
                if stat_quiet {
                    self.n_quiet += 1;
                }
            }
        }
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let pct = |k: u64| if self.n_active == 0 { 0.0 } else { round_to(100.0 * k as f64 / self.n_active as f64, 1) };
        let key = if self.active.key != K_EXT { "internal" } else if self.key_missing > 0 { "missing" } else { "ext" };
        let wet_vs_in = if self.in_pow > 0.0 && self.wet_pow > 0.0 { round_to(10.0 * (self.wet_pow / self.in_pow).log10(), 2) } else { -200.0 };
        let mut r = json!({
            "carrier": KEYS[self.active.key],
            "key": key,
            "bands_hz": self.centres.iter().map(|f| f.round()).collect::<Vec<_>>(),
            "active_pct": if self.n_total == 0 { 0.0 } else { round_to(100.0 * self.n_active as f64 / self.n_total as f64, 1) },
            "wet_vs_in_db": wet_vs_in,
            "unvoiced_pct": pct(self.n_unvoiced),
            "carrier_quiet_pct": pct(self.n_quiet),
        });
        let iv = CHORD_INTERVALS[self.chord];
        match self.active.key {
            K_CHORD => {
                let root = self.chord_root();
                let named = root - self.tune * 0.01;
                r["notes"] = json!(iv.iter().map(|i| Self::note_name(named + i)).collect::<Vec<_>>());
                r["notes_hz"] = json!(iv.iter().map(|i| round_to(440.0 * ((root + i - 69.0) / 12.0).exp2(), 2)).collect::<Vec<_>>());
            }
            K_FOLLOW => {
                r["notes"] = json!(iv.iter().map(|i| format!("{:+}", (*i as i64) + self.transpose)).collect::<Vec<_>>());
                if let Some(c) = self.chans.first() {
                    let y = &c.yin;
                    let total: u64 = y.hist.iter().map(|&h| h as u64).sum();
                    let pctl = |p: f64| -> Option<usize> {
                        if total == 0 {
                            return None;
                        }
                        let want = (p * total as f64).ceil().max(1.0) as u64;
                        let mut acc = 0u64;
                        for (k, &h) in y.hist.iter().enumerate() {
                            acc += h as u64;
                            if acc >= want {
                                return Some(k);
                            }
                        }
                        None
                    };
                    let name = |k: Option<usize>| k.map_or(Value::Null, |k| json!(Self::note_name(k as f64)));
                    r["pitch"] = json!({
                        "voiced_pct": if y.frames == 0 { 0.0 } else { round_to(100.0 * y.voiced as f64 / y.frames as f64, 1) },
                        "median_note": name(pctl(0.5)),
                        "median_hz": pctl(0.5).map_or(Value::Null, |k| json!(round_to(440.0 * ((k as f64 - 69.0) / 12.0).exp2(), 1))),
                        "p10_note": name(pctl(0.1)),
                        "p90_note": name(pctl(0.9)),
                    });
                }
            }
            _ => {}
        }
        r
    }
}
