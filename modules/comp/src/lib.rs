//! Pult Comp: a feed-forward compressor with three characters (the FabFilter Pro-C 2 slot).
//!
//! Signal flow per sample and channel:
//!
//! ```text
//! x --+----------------------------------------------------------------> * g * wet --+--> y
//!     |                                                                               |
//!     +--> detector: |x| or x^2, attack/release follower (linear) -> dB + offset      |
//!           (vocal: and a slow detector `sd_*`; the louder of the two counts)         |
//!           -> stereo link (dB) -> static curve: need (dB <= 0)                       |
//!           -> slow stage S: carries `gs_frac` of the need, slow attack / release     |
//!           -> fast stage F: the rest of the need, `attack` / `release`               |
//!           -> (opto, vocal) a slower parallel branch M, mixed in by `mix_w`          |
//!           -> g = S + F (dB)                                                         |
//! x * (1 - mix) ----------------------------------------------------------------------+
//! ```
//!
//! A style is a set of constants for that one flow (`Style`): where the attack and release
//! act (on the detector level or on the gain), how much a slow stage carries, the shape of the
//! curve. They were fitted to Pro-C 2 renders of a probe signal and of two speech takes
//! (`tools/cprobe.py`, `tools/fit.py`; numbers in NOTES.md). Another character (an 1176 or an
//! LA-2A for phase 2) is another `Style`, or one more stage if the measurements ask for it.
pub mod sc;

use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs as BqCoefs};
use pult_dsp::gainstage::{TwoStageCoefs, TwoStageGain};
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::SignedDbHistogram;
use pult_dsp::util::{db_to_lin, round_to, tau_coef};
use serde_json::{json, Value};

/// time constant of the makeup / mix glide after a parameter change
const PARAM_GLIDE_S: f64 = 0.02;
/// reduction at or above this counts as "the compressor is working" (dB)
const ACTIVE_DB: f64 = 0.5;
/// detector levels below this (dBFS) are silence and stay out of the level statistics
const LEVEL_FLOOR_DB: f64 = -70.0;
/// below this much reduction the gain is exactly unity (so an untouched signal is bit-exact)
const SNAP_DB: f64 = 1e-6;
/// after a change of style, thr, ratio, knee or link while audio runs, the step it makes in the
/// curve's output (the need) is spread out: the need carries an offset (old need - new need at
/// the change) that decays with this time constant, so the gain stages see no step (opto's are
/// ~1 ms fast: a step would click)...
const CHANGE_GLIDE_S: f64 = 0.01;
/// ...for this long (15 time constants: what is left of the step then is 3e-7 of it)
const CHANGE_GLIDE_LEN_S: f64 = 0.15;
/// a change of the detector filter while audio runs crossfades the detector's input over this (s)
const SC_FADE_S: f64 = 0.05;
/// the report's level statistic: peak envelope of the input, instant attack, this release (s)
const STAT_PEAK_RELEASE_S: f64 = 0.1;
/// signal / silence for the statistics: a faster peak envelope over LEVEL_FLOOR_DB
const STAT_GATE_RELEASE_S: f64 = 0.01;

const P_STYLE: usize = 0;
const P_THR: usize = 1;
const P_RATIO: usize = 2;
const P_KNEE: usize = 3;
const P_ATTACK: usize = 4;
const P_RELEASE: usize = 5;
const P_MAKEUP: usize = 6;
const P_AUTOGAIN: usize = 7;
const P_MIX: usize = 8;
const P_LINK: usize = 9;
const P_KEY: usize = 10;
/// the detector filter (2026-12-16), appended
const P_SC_LO: usize = 11;
const P_SC_HI: usize = 12;
const P_SC_LO_SLOPE: usize = 13;
const P_SC_HI_SLOPE: usize = 14;

const STYLES: [&str; 5] = ["opto", "vocal", "clean", "fet", "la2a"];

/// The constants of one character (= NAMES in tools/fit.py). Times are time constants in ms; a
/// time "k * knob + 0" scales with the attack or release knob.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    /// dB added to the detector level before the curve (Pro-C's calibration of its threshold)
    pub lvl_off: f64,
    /// detect power (x^2) instead of amplitude
    pub det_pow: bool,
    /// detector follower (linear domain): attack = det_att + det_attk * attack,
    /// release = det_rel0 + det_relk * release
    pub det_att: f64,
    pub det_attk: f64,
    pub det_rel0: f64,
    pub det_relk: f64,
    /// a second, slow detector (attack, release, level offset in dB); the louder of the two counts
    pub sd_on: bool,
    pub sd_att: f64,
    pub sd_rel: f64,
    pub sd_off: f64,
    /// fast gain stage (dB domain): attack = att_k * attack + att_0, release = rel_k * release + rel_0
    pub att_k: f64,
    pub att_0: f64,
    pub rel_k: f64,
    pub rel_0: f64,
    /// slow gain stage: carries `gs_frac` of the need with its own attack / release
    pub gs_frac: f64,
    pub gs_att: f64,
    pub gs_rel: f64,
    /// slower parallel branch: weight (0 = none), its attack as a multiple of the fast one
    pub mix_w: f64,
    pub mix_k: f64,
    /// the knee is `knee * knee_k + knee_0` wide
    pub knee_k: f64,
    pub knee_0: f64,
    /// vocal curve: ratio and knee are ignored; need = -v_s * v_w * softplus((level - thr) / v_w)
    pub vocal: bool,
    pub v_w: f64,
    pub v_s: f64,
    /// auto gain = ag_k * |thr| * (1 - 1/ratio) (vocal: ag_k * |thr|)
    pub ag_k: f64,
    /// (phase 2) the slow detector's release grows with the release knob: sd_rel + sd_relk * release
    pub sd_relk: f64,
    /// a bell in the detector's path (a side-chain emphasis): centre Hz, gain dB (0 = none), Q
    pub sc_f: f64,
    pub sc_db: f64,
    pub sc_q: f64,
    /// colour: a static shaper on the compressed signal (0 = none): d = sh_h2 * h^2 / sqrt(1 + h^2 /
    /// sh_s2^2) + sh_h3 * s|s| / sqrt(1 + s^2 / sh_s3^2), h = s through a first-order high-pass at
    /// `sh_hp` Hz (0 = none), d through a 5 Hz DC blocker, added to the wet signal
    pub sh_h2: f64,
    pub sh_h3: f64,
    pub sh_s2: f64,
    pub sh_s3: f64,
    pub sh_hp: f64,
    /// the shaper's input s: false = the compressed signal against `thr` (1.0 at the threshold: the
    /// 1176's amplifier sits behind its Input knob, which sets the threshold); true = the output
    /// after make-up (the LA-2A's tubes sit behind its Gain knob)
    pub sh_out: bool,
    /// (la2a) the gain stages move the LINEAR gain, like an opto cell: fast stage att_0 / rel_0
    /// ms, slow stage gs_att / gs_rel ms carrying gs_frac of the gain (att_k, rel_k, mix_w unused)
    pub lin_gain: bool,
    /// a bell on the wet output (the unit's frequency response): centre Hz, gain dB (0 = none), Q
    pub eq_f: f64,
    pub eq_db: f64,
    pub eq_q: f64,
    /// (fet) the knobs are the real times of the combined detector: `attack` = the fast part's
    /// 90 % time (floor ln10 x det_att), `release` = the time the level read (the louder of the
    /// two detectors) takes to fall 20 dB (floor ln10 x sd_rel); see `knob_times`
    pub times_real: bool,
    /// (fet) the colour's drive follows the 1176's Input, not `thr`: the ratio buttons raise the
    /// threshold by FET_RATIO_THR dB at the same Input, so the drive is thr minus that
    pub sh_ratio: bool,
}

/// Fitted to Pro-C 2 with tools/fit.py (NOTES.md).
pub const OPTO: Style = Style {
    lvl_off: 0.4198, det_pow: false, det_att: 1.4554, det_attk: 0.482, det_rel0: 0.0, det_relk: 0.3888,
    sd_on: false, sd_att: 100.0, sd_rel: 100.0, sd_off: 0.0,
    att_k: 0.02, att_0: 0.0, rel_k: 0.0, rel_0: 0.0, gs_frac: 0.0, gs_att: 500.0, gs_rel: 200.0,
    mix_w: 0.2113, mix_k: 50.0, knee_k: 0.6621, knee_0: 10.0064, vocal: false, v_w: 7.0, v_s: 0.97, ag_k: 0.147,
    sd_relk: 0.0, sc_f: 1000.0, sc_db: 0.0, sc_q: 0.7, sh_h2: 0.0, sh_h3: 0.0, sh_s2: 1.0, sh_s3: 1.0, sh_hp: 0.0, sh_out: false,
    lin_gain: false,
    eq_f: 1000.0, eq_db: 0.0, eq_q: 0.7,
    times_real: false, sh_ratio: false,
};
pub const VOCAL: Style = Style {
    lvl_off: 1.9511, det_pow: false, det_att: 0.0971, det_attk: 0.0, det_rel0: 0.3433, det_relk: 0.0,
    sd_on: true, sd_att: 139.2689, sd_rel: 110.8296, sd_off: 0.5183,
    att_k: 1.2136, att_0: 0.0002, rel_k: 0.2095, rel_0: 0.5158, gs_frac: 0.4397, gs_att: 843.2662, gs_rel: 13.3822,
    mix_w: 0.2079, mix_k: 18.0333, knee_k: 1.0, knee_0: 0.0, vocal: true, v_w: 7.4186, v_s: 1.0, ag_k: 0.2645,
    sd_relk: 0.0, sc_f: 1000.0, sc_db: 0.0, sc_q: 0.7, sh_h2: 0.0, sh_h3: 0.0, sh_s2: 1.0, sh_s3: 1.0, sh_hp: 0.0, sh_out: false,
    lin_gain: false,
    eq_f: 1000.0, eq_db: 0.0, eq_q: 0.7,
    times_real: false, sh_ratio: false,
};
pub const CLEAN: Style = Style {
    lvl_off: -0.8017, det_pow: false, det_att: 0.0004, det_attk: 0.0, det_rel0: 0.0001, det_relk: 0.0,
    sd_on: false, sd_att: 100.0, sd_rel: 100.0, sd_off: 0.0,
    att_k: 0.3822, att_0: 0.5468, rel_k: 0.4186, rel_0: 2.8944, gs_frac: 1.0, gs_att: 4025.4955, gs_rel: 3554.5707,
    mix_w: 0.0, mix_k: 4.0, knee_k: 1.0391, knee_0: 0.0, vocal: false, v_w: 7.0, v_s: 0.97, ag_k: 0.147,
    sd_relk: 0.0, sc_f: 1000.0, sc_db: 0.0, sc_q: 0.7, sh_h2: 0.0, sh_h3: 0.0, sh_s2: 1.0, sh_s3: 1.0, sh_hp: 0.0, sh_out: false,
    lin_gain: false,
    eq_f: 1000.0, eq_db: 0.0, eq_q: 0.7,
    times_real: false, sh_ratio: false,
};

/// The 1176 slot, fitted to Waves CLA-76 (Blacky) with tools/fitch.py and tools/fitcolour.py (NOTES.md).
/// The knobs are times of the fast detector: attack = its 90 % time, release = the time its level
/// falls 20 dB (det_attk = det_relk = 1 / ln 10).
pub const FET: Style = Style {
    lvl_off: -1.3303, det_pow: false, det_att: 0.1225, det_attk: 0.4343, det_rel0: 0.0034, det_relk: 0.4343,
    sd_on: true, sd_att: 5.4891, sd_rel: 181.3295, sd_off: 1.9495,
    att_k: 0.0, att_0: 0.0, rel_k: 0.0, rel_0: 0.0, gs_frac: 0.0, gs_att: 500.0, gs_rel: 3000.0,
    mix_w: 0.0, mix_k: 4.0, knee_k: 1.0, knee_0: 0.0, vocal: false, v_w: 7.0, v_s: 0.97, ag_k: 0.0,
    sd_relk: 0.3293, sc_f: 1000.0, sc_db: 0.0, sc_q: 0.7,
    sh_h2: 0.00545, sh_h3: 0.00532, sh_s2: 14.995, sh_s3: 4.0269, sh_hp: 133.89, sh_out: false,
    lin_gain: false,
    eq_f: 1000.0, eq_db: 0.0, eq_q: 0.7,
    times_real: true, sh_ratio: true,
};
/// The LA-2A slot, fitted to Waves CLA-2A (Compress, Hi Freq 50) the same way. No time knobs.
pub const LA2A: Style = Style {
    lvl_off: 1.4993, det_pow: true, det_att: 0.1385, det_attk: 0.0, det_rel0: 0.0526, det_relk: 0.0,
    sd_on: false, sd_att: 0.0, sd_rel: 0.0, sd_off: 0.0,
    att_k: 0.0, att_0: 2.978, rel_k: 0.0, rel_0: 234.7984, gs_frac: 0.2328, gs_att: 29.3772, gs_rel: 3244.0996,
    mix_w: 0.0, mix_k: 4.0, knee_k: 1.0, knee_0: 0.0, vocal: false, v_w: 7.0, v_s: 0.97, ag_k: 0.0,
    sd_relk: 0.0, sc_f: 6848.7198, sc_db: 8.4306, sc_q: 0.4211,
    sh_h2: 0.0217, sh_h3: 0.03346, sh_s2: 0.38233, sh_s3: 0.4644, sh_hp: 0.0, sh_out: true,
    lin_gain: true,
    eq_f: 13219.6, eq_db: -0.6741, eq_q: 0.3179,
    times_real: false, sh_ratio: false,
};

pub fn style(index: usize) -> &'static Style {
    match index {
        1 => &VOCAL,
        2 => &CLEAN,
        3 => &FET,
        4 => &LA2A,
        _ => &OPTO,
    }
}

impl Style {
    fn shaper(&self) -> bool {
        self.sh_h2 != 0.0 || self.sh_h3 != 0.0
    }

    /// The gain stages follow the need at once (fet): nothing but the change glide keeps the
    /// gain continuous at a style switch.
    fn instant_gain(&self) -> bool {
        !self.lin_gain && self.att_k == 0.0 && self.att_0 == 0.0 && self.rel_k == 0.0 && self.rel_0 == 0.0 && self.gs_frac == 0.0 && self.mix_w == 0.0
    }

    /// (attack, release) knobs -> the detector's own knob values (ms). With `times_real` the knobs
    /// are what the detector does: attack = the fast detector's 90 % time, release = the time the
    /// level (the louder of the fast detector and the slow one, `sd_off` higher) falls 20 dB after
    /// a steady level: the fast one falls (20 - sd_off) dB, the slow one 20 dB.
    pub fn knob_times(&self, attack: f64, release: f64) -> (f64, f64) {
        if !self.times_real {
            return (attack, release);
        }
        let l10 = std::f64::consts::LN_10;
        let att = ((attack - l10 * self.det_att) / (l10 * self.det_attk)).max(0.0);
        let fast = (release / (l10 * (20.0 - self.sd_off) / 20.0) - self.det_rel0) / self.det_relk;
        let slow = (release / l10 - self.sd_rel) / self.sd_relk;
        // the fast detector's release never goes below the 1176's fastest (50 ms): instant, it
        // would ride the waveform
        (att, fast.min(slow).max(FET_REL_MIN_MS))
    }
}

/// CLA-76's ratio buttons at the same Input: (ratio fitted, threshold raised dB) for 4 / 8 / 12 /
/// 20 (NOTES.md); between them linear in ln(ratio), outside them the end values.
const FET_RATIO_THR: [(f64, f64); 4] = [(5.892, 0.0), (9.10, 1.89), (14.57, 2.80), (21.99, 4.13)];

fn fet_ratio_thr(ratio: f64) -> f64 {
    let t = &FET_RATIO_THR;
    if ratio <= t[0].0 {
        return t[0].1;
    }
    for w in t.windows(2) {
        if ratio <= w[1].0 {
            let u = (ratio / w[0].0).ln() / (w[1].0 / w[0].0).ln();
            return w[0].1 + u * (w[1].1 - w[0].1);
        }
    }
    t[3].1
}

/// fet: the fast detector's shortest release (ms of its own knob): the release floor is then
/// ln10 x (sd_rel + sd_relk x 50) = 455 ms.
const FET_REL_MIN_MS: f64 = 50.0;

/// Window (samples) of the colour statistic: the shaper's output minus its part in phase with the
/// wet signal (the fundamental), per window, is the harmonics added.
const COLOUR_WIN: u32 = 1024;

/// The shaper's even term h^2 / sqrt(1 + h^2/c^2) and its antiderivative.
#[inline]
fn sat2(x: f64, c: f64) -> f64 {
    x * x / (1.0 + x * x / (c * c)).sqrt()
}

#[inline]
fn sat2_int(x: f64, c: f64) -> f64 {
    if x.abs() < 0.01 * c {
        // the series (the closed form cancels for small x)
        let x3 = x * x * x;
        x3 / 3.0 - x3 * x * x / (10.0 * c * c)
    } else {
        0.5 * c * (x * (x * x + c * c).sqrt() - c * c * (x / c).asinh())
    }
}

/// The odd term x|x| / sqrt(1 + x^2/c^2) and its antiderivative (even).
#[inline]
fn sat3(x: f64, c: f64) -> f64 {
    x * x.abs() / (1.0 + x * x / (c * c)).sqrt()
}

#[inline]
fn sat3_int(x: f64, c: f64) -> f64 {
    let a = x.abs();
    if a < 0.01 * c {
        let a3 = a * a * a;
        a3 / 3.0 - a3 * a * a / (10.0 * c * c)
    } else {
        0.5 * c * (a * (a * a + c * c).sqrt() - c * c * (a / c).asinh())
    }
}

/// First-order ADAA of f: (F(x) - F(x1)) / (x - x1), f at the midpoint for a tiny step.
#[inline]
fn adaa(x: f64, x1: f64, c: f64, f: fn(f64, f64) -> f64, int: fn(f64, f64) -> f64) -> f64 {
    let dx = x - x1;
    if dx.abs() < 1e-7 * (1.0 + x.abs()) {
        f(0.5 * (x + x1), c)
    } else {
        (int(x, c) - int(x1, c)) / dx
    }
}

/// (harmonic energy, wet energy) of one colour window: the shaper's output less its least-squares
/// part along the wet signal (its fundamental: the x|x| term's is 5x its H3).
fn colour_window(cw: &[f64; 3]) -> (f64, f64) {
    if cw[2] <= 0.0 {
        return (0.0, 0.0);
    }
    ((cw[0] - cw[1] * cw[1] / cw[2]).max(0.0), cw[2])
}

/// The DC blocker after the shaper (Hz).
const SH_DC_HZ: f64 = 5.0;

const HELP: &str = "\
Compressor for a voice (the FabFilter Pro-C 2 slot, and the 1176 / LA-2A slots): levels loud words
against quiet ones. Five characters: opto, vocal and clean fitted to Pro-C 2's styles of the same
names, fet to Waves CLA-76 (Blacky), la2a to Waves CLA-2A, by measurement (NOTES.md has the numbers):
  opto  (default): the reduction starts at once and comes in over about `attack` (the detector
    follows a rising level with ~0.5 x attack, a slower part adds the last dB); the release is on
    the LEVEL: the deeper the reduction, the longer it takes to let go (the level falls 20 dB in
    about `release`). The knee is never hard: 0.66 x knee + 10 dB wide. Smooth leveling; the
    main voice chain's setting: style=opto thr=-22 ratio=2 knee=18 attack=20 release=250
    (speech at -23 LUFS: median 1-2 dB).
  vocal: a very soft automatic curve that only `thr` moves: it already works 10-15 dB under the
    threshold (-1.3 dB 14 dB below, -5 dB at it, about 20:1 from 20 dB over, a limiter further
    up). `ratio` and `knee` do nothing, as in Pro-C 2. The release is mostly automatic (a few
    hundred ms after long phrases, fast after short peaks). For the same average reduction as
    opto set `thr` higher: on two speech takes opto -22 2:1 = vocal -12, opto -32 3:1 = vocal -26.
  clean: attack and release both on the gain, neutral and fast; the release slows down after
    long compression (program dependent). For peaks: style=clean thr=-30 ratio=4 knee=6 attack=5
    release=100.
  fet: the 1176 slot: a peak detector in two parts: a fast one (`attack` = its 90 % time,
    0.28 ms at least; the 1176's knob covers 0.3-4.2 ms) brings in all but the last ~1.5 dB, a
    slow one (5.5 ms time constant, ~13 ms to 90 %, whatever `attack` says) the rest and holds
    the level, so the release is slower after long loud passages than after a short peak.
    `release` = the time the level read falls 20 dB after a steady loud part (as in opto); 455 ms
    at least (the slow part's own time; below that the knob changes nothing). Then the FET
    amplifier's colour: 2nd and 3rd harmonics that grow with the level against the threshold
    the 1176's Input sets (`thr`, less what the ratio buttons add: see below): H2 / H3 about
    -52 / -62 dB at the threshold, -40 / -54 dB 12 dB over it (CLA-76's hard clipping 18 dB
    over is not modelled). `thr`, `ratio`, `knee`, `attack`, `release`, `makeup` work as
    above; autogain adds nothing. The user's chain (CLA-76 Input -27, Output -27, Attack 6,
    Release 6, 4:1): style=fet thr=-21.77 ratio=5.89 knee=4.71 attack=0.42 release=880.8
    makeup=-2.02 (speech at -23 LUFS: median 4-6 dB).
  la2a: the LA-2A slot: an opto cell (attack about 10 ms; the release is fast for the first few
    dB, then slow: about half in 100 ms, the rest over seconds, slower after long compression),
    a detector that hears 5-10 kHz about 8 dB louder than the mids (the Hi Freq control at 50),
    and the tube colour (H2 / H3 about -71 / -77 dB at -32 dBFS out, -49 / -59 dB at -2 dBFS out:
    they follow the OUTPUT level, so `makeup` drives them). `thr`, `ratio`, `knee`, `makeup`
    work; `attack` and `release` do nothing (the cell sets them, as on the unit); autogain adds nothing. The user's chain (CLA-2A
    Compress, Peak Reduction 72, Gain 40, after the 1176): style=la2a thr=-34.74 ratio=4.01
    knee=6.52 makeup=8.4.
How close to Pro-C 2 (speech takes at -23 LUFS, NOTES.md): the gain curve differs by a median
0.1 dB in opto and clean (null -33..-40 dB, loudness within 0.2 LU), 0.2-0.3 dB in vocal (null
about -27 dB, ~0.3 dB less reduction). To Waves (speech takes, the chain settings above):
fet's gain curve differs by a median 0.25-0.5 dB (null about -25 dB: the FET colour and sub-ms
details differ), la2a's by 0.3-0.4 dB (null about -22 dB; CLA-2A's gain ripples more on low notes
under heavy compression, so it adds 1-3 dB more 10-20 kHz grit there than ours).

Side chain (`key=ext`): the detector listens to the key input instead of the signal, so the
signal is turned down while the KEY is loud: a bed under a voice, a beat under the vocal bus
(thr relative to the KEY's level; `level_vs_thr_db` and `signal_pct` then describe the key). The
key is the plugin's side chain input (REAPER: a send to channels 3/4 of the track), `--key
key.wav` of `pult run`, a `key` send in `pult mix`. With key=ext and nothing connected nothing is
reduced and the report says `key: missing` (offline; in a host an unrouted side chain is
silence: `key: ext` and a compressor that never moves). The colour of fet / la2a stays on the
signal.

Detector filter (`sc_lo`, `sc_hi`, Pro-C 2's side chain low / high cut): a low cut and a high cut
on what the detector hears, the signal or the key (key=ext: the key is filtered); the signal
itself is not filtered. sc_lo 10 Hz and sc_hi 20000 Hz are off (the defaults: then nothing
changes, bit for bit). Slopes `sc_lo_slope` / `sc_hi_slope`: 6, 12, 18, 24 (default), 30, 36, 48,
72, 96 dB/oct, Butterworth (-3 dB at the frequency, as Pro-C 2's). Uses (Zilkov):
  sc_lo=100..150: the compressor stops pumping on the bass and low hits (Zilkov: it chokes on the
    bass otherwise; a beat, a bassy voice, plosives);
  sc_lo=2000 sc_hi=5500: the detector reacts to the audible bursts (consonants, attacks) rather
    than to the energy, which sits low.
`thr` is against the FILTERED level: a filter that takes energy away means less reduction at the
same `thr` (lower it; the report's sc_db says how much the filter took, the energy out / in
over the run, e.g. -4 means the detector hears 4 dB less; null when off), and level_vs_thr_db /
signal_pct describe the filtered level. Changing the filter while audio runs crossfades the
detector from the old filter to the new over 50 ms (no click).
Coming from Pro-C 2: its side chain EQ acts only in Expert mode (otherwise its filters are
ignored): copy Low / High Frequency and Slope when Expert is on and the cut is Enabled. Its Mid
band at 0 dB (the default) does nothing; other Mid settings and Side Chain Level are not here.
Its Mid band's Auto switch (on by default, even with the Mid band disabled) adds gain when both
cuts are on and close: +1.8 dB nearly flat at 2000-5500 Hz (set `thr` 1.8 dB lower to match), a
resonant peak when closer (+5.7 dB at 1000-2000, +19 dB at 1000-1000); 500-8000 and wider bands
and single cuts are not touched; with Auto at Manual Pro-C 2's band is ours. Ours is Pro-C 2's
filter within 0.03 dB for even slopes up to a corner of 5 kHz at 44.1 / 48 kHz (all corners
measured at 96 kHz); odd high cuts (6, 18, 30 dB/oct) are within 0.12 dB to the corner and up to
1 dB less steep at the top. Corners in the top two octaves differ: a 5 / 10 kHz low cut by
0.16 / 0.5 dB, a 15 kHz high cut at 44.1 / 48 kHz takes 0.6-2.4 dB more around 10 kHz in Pro-C 2
than in ours (12-48 dB/oct).

Coming from Pro-C 2: LOOK AT ITS AUTO GAIN BUTTON. Pult's `autogain` is off unless you write
autogain=on; a Pro-C 2 that nobody touched has it ON (the main voice chain: +1.61 dB), the user's
song mixes switch it OFF. Copying a chain with the wrong one is a level error of several dB
(thr -24 ratio 3: 2.35 dB per compressor) that every later module then works on.

Parameters: `thr` (dBFS peak; the middle of the knee), `ratio` (x:1), `knee` (dB wide), `attack` /
`release` (ms, FabFilter's scale), `makeup` (dB on the compressed signal), `sc_lo` / `sc_hi`
(Hz) and their slopes (the detector filter, above), `autogain` (on: add
Pro-C 2's static make-up, 0.147 x |thr| x (1 - 1/ratio) dB, vocal 0.26 x |thr|; the report says
how much; default off), `mix` (% compressed, the rest dry: parallel compression), `link` (stereo, % of the
louder channel's level both channels use). No latency. Changing style, thr, ratio, knee or link
while audio runs spreads the step it makes over ~30 ms (no click); settings made before the
audio starts apply at once.

Coming from Pro-C 2: same names and units for style, threshold, ratio, knee, attack, release, mix
(0-100 %) and auto gain (on is Pro-C's default, and the user's chain leaves it on: copy it, or
the level differs by the auto gain). Attack and release are FabFilter's 90 % times (the change
is 90 % done, 20 dB of a level fall, in the displayed time; a time constant is time / 2.3): type
Pro-C's numbers as they are. Pro-C's Vocal ignores ratio and knee, and so does ours. Pro-C's
Lookahead and Hold 0 and Oversampling off are what this module always does; there is no Range
(Pro-C's default 60 dB is never reached on a voice). Its other styles (Classic, Mastering, Bus,
Punch, Pumping) are not here.

Coming from Waves CLA-76 (Blacky; measured at Input -27 / Output -27, NOTES.md): the ratio button
sets thr / ratio / knee: 4 -> -21.77 / 5.89 / 4.71, 8 -> -19.88 / 9.10 / 3.14, 12 -> -18.97 /
14.57 / 2.26, 20 -> -17.64 / 21.99 / 0.24 (All is not modelled). Input moves the threshold the
other way, dB for dB (Input -39 -> thr about -9, -15 -> -33, -6 -> -41 at 4:1), and the gain below
the threshold, makeup, is -2.02 + (Input + 27) + o, where Output's display is not dB for dB: o =
-5.7 at Output -30, 0 at -27, +15.4 at -15 (Input -21 / Output -30 -> makeup about -1.8). The
ratio buttons raise the threshold at the same Input (by 0 / 1.89 / 2.80 / 4.13 dB for 4 / 8 / 12
/ 20) but not the amplifier's level, so the colour's threshold is `thr` less that amount
(between the buttons by ln ratio). Attack knob -> attack ms: 1 4.2, 2 2.31, 3 2.03, 4 1.48,
5 0.95, 6 0.42, 7 0.31. Release knob -> release ms: 1 6791, 2 6105, 3 4438, 4 2744, 5 1973,
6 880.8, 7 466. Comp Off = style=fet ratio=1 (the colour stays, as on the plugin); Mix = mix.
Analog (noise and hum) is not modelled; Blue is not here.
Coming from Waves CLA-2A (Compress, Hi Freq 50): Peak Reduction -> thr (ratio about 4, knee about
6.4): 50 -> -21.07, 60 -> -27.31, 72 -> -34.74, 85 -> -39.87; Gain -> makeup: 20 -> -18.1,
40 -> +8.4 (0 -> -48.6 and 60 -> +24.7 are past makeup's +-24 dB: Gain 16-59 fits; between the
points about 1.5 dB per Gain step below 40, 0.8 above). Hi Freq at 0 / 100 is about thr 6 dB higher / lower (-28.6 /
-40.5 at Peak Reduction 72) with a different detector tone. Limit (a harder knee) is not
modelled; ratio=8 knee=3 is near it.

Report (`did`): gain_reduction {active_pct, median_db, p95_db, max_db, mean_db}: the reduction of
the compressed (wet) path, before make-up and before `mix` (at mix 50 the level lost is less:
see the slot's `change.lufs`); active = 0.5 dB of reduction or more, median and p95 while
active. level_vs_thr_db {p10, p50, p90, p99, max, over_pct}: the input's PEAK level (instant
attack, 100 ms release, the same in every style) against `thr`, over the time with signal;
signal_pct: that time (peak level over -70 dBFS) as a share; key: self / ext / missing (ext
asked for, nothing connected); sc_db (the detector filter's energy out / in, dB; null when
off); autogain_db; colour_db (fet, la2a:
the energy of the harmonics the colour adds, against the wet signal's: the colour's output
less its part in phase with the signal, per ~21 ms; null in the other styles).
How to read it: a voice leveled gently shows median 1-3 dB, p95 under ~6, active 20-60 %.
The curve starts below `thr`: opto from about thr - (0.33 x knee + 5), clean from thr - knee/2,
vocal ~15 dB under thr. level_vs_thr max under that start means nothing happens (lower `thr`).
Above it, the peaks get at most (level over the start) x (1 - 1/ratio); speech peaks sit well
above its average level, so level_vs_thr p50 of +3..+6 dB is a gentle leveling and
over_pct says how often the peaks reach `thr`. mean_db is the average level lost before
make-up; with autogain on, the loudness change of the slot (`change.lufs`) is the net result.";

/// The static curve: gain change in dB (<= 0) for a detector level in dB.
#[inline]
pub fn curve_db(st: &Style, level_db: f64, thr: f64, ratio: f64, knee: f64) -> f64 {
    if st.vocal {
        let o = (level_db - thr) / st.v_w;
        // softplus without overflow
        let sp = if o > 0.0 { o + (-o).exp().ln_1p() } else { o.exp().ln_1p() };
        return -st.v_s * st.v_w * sp;
    }
    let knee = knee * st.knee_k + st.knee_0;
    let over = level_db - thr;
    let slope = 1.0 / ratio - 1.0;
    if knee > 0.0 && 2.0 * over.abs() <= knee {
        let t = over + knee / 2.0;
        slope * t * t / (2.0 * knee)
    } else if over > 0.0 {
        slope * over
    } else {
        0.0
    }
}

/// Auto gain (dB) for these settings: what Pro-C 2 adds with "Auto Gain" on.
pub fn auto_gain_db(st: &Style, thr: f64, ratio: f64) -> f64 {
    if st.vocal {
        st.ag_k * (-thr).max(0.0)
    } else {
        st.ag_k * (-thr).max(0.0) * (1.0 - 1.0 / ratio)
    }
}

/// Per-sample coefficients for the current parameters and rate.
#[derive(Clone, Copy)]
struct Coefs {
    det_a: f64,
    det_r: f64,
    sd_a: f64,
    sd_r: f64,
    /// side-chain bell; the shaper's high-pass and DC blocker (pole of y = c (y1 + x - x1))
    sc: BqCoefs,
    eq: BqCoefs,
    sh_hp: f64,
    sh_dc: f64,
    /// the linear (opto) gain stages: fast attack / release, slow attack / release
    lg: [f64; 4],
    /// the gain stages (slow, fast, parallel): `pult_dsp::gainstage`
    gain: TwoStageCoefs,
}

impl Default for Coefs {
    fn default() -> Self {
        Coefs { det_a: 0.0, det_r: 0.0, sd_a: 0.0, sd_r: 0.0, sc: BqCoefs::IDENTITY, eq: BqCoefs::IDENTITY, sh_hp: 0.0, sh_dc: 0.0, lg: [0.0; 4], gain: TwoStageCoefs::default() }
    }
}

/// One first-order high-pass `y = c (y1 + x - x1)`.
#[derive(Clone, Copy, Default)]
struct Hp1 {
    x1: f64,
    y1: f64,
}

impl Hp1 {
    #[inline]
    fn process(&mut self, c: f64, x: f64) -> f64 {
        let y = c * (self.y1 + x - self.x1);
        self.x1 = x;
        self.y1 = if y.abs() < 1e-30 { 0.0 } else { y };
        self.y1
    }
}

/// The linear gain stages of an opto cell (la2a): 1.0 = no reduction.
#[derive(Clone, Copy)]
struct LinGain {
    fast: f64,
    slow: f64,
}

impl Default for LinGain {
    fn default() -> Self {
        LinGain { fast: 1.0, slow: 1.0 }
    }
}

impl LinGain {
    /// `need` in dB (<= 0); returns the gain in dB, exactly 0 once idle.
    #[inline]
    fn process(&mut self, need: f64, frac: f64, k: &[f64; 4], snap_db: f64) -> f64 {
        let t = if need == 0.0 { 1.0 } else { db_to_lin(need) };
        self.fast += (t - self.fast) * if t < self.fast { k[0] } else { k[1] };
        self.slow += (t - self.slow) * if t < self.slow { k[2] } else { k[3] };
        let snap = 1.0 - db_to_lin(-snap_db);
        if need == 0.0 && 1.0 - self.fast < snap && 1.0 - self.slow < snap {
            *self = Self::default();
            return 0.0;
        }
        (20.0 * ((1.0 - frac) * self.fast + frac * self.slow).log10()).min(0.0)
    }
}

/// Envelope state of one channel.
#[derive(Clone, Copy, Default)]
struct Chan {
    env: f64,
    senv: f64,
    gain: TwoStageGain,
    lin: LinGain,
    /// the detector filter (`sc_lo`, `sc_hi`), and the one it fades from after a change
    sc_now: sc::FilterState,
    sc_old: sc::FilterState,
    /// side-chain bell, the shaper's high-pass and DC blocker
    sc: Biquad,
    eq: Biquad,
    sh_hp: Hp1,
    sh_dc: Hp1,
    /// the shaper's last inputs (anti-aliasing)
    sh_h1: f64,
    sh_s1: f64,
    /// the gain applied last (dB); the need of the last sample and a change glide's offset (dB)
    gout: f64,
    nlast: f64,
    noff: f64,
    /// report only: peak envelopes of the input (level statistic, signal gate)
    peak: f64,
    gate: f64,
}

pub struct Comp {
    // parameters, real units
    style: usize,
    thr: f64,
    ratio: f64,
    knee: f64,
    attack: f64,
    release: f64,
    makeup: f64,
    autogain: bool,
    mix: f64,
    link: f64,
    /// the detector listens to the key input instead of the signal
    key_ext: bool,
    /// the detector filter: low cut / high cut (Hz; the ends of the ranges = off) and their slopes
    /// (index into `sc::SLOPES`)
    sc_lo: f64,
    sc_hi: f64,
    sc_lo_slope: usize,
    sc_hi_slope: usize,
    // prepared state
    /// the detector filter's sections (n = 0: off); after a change while audio runs the detector
    /// hears a crossfade from the old filter to the new one over SC_FADE_S (`sc_fade_left` samples
    /// to go): a filter switched in or out moves the level the detector reads like a fade, not a
    /// step (fet's sub-ms detector would follow a step at once)
    sc_filter: sc::Filter,
    sc_prev: sc::Filter,
    sc_fade_left: u32,
    sr: f64,
    channels: usize,
    k: Coefs,
    /// samples left of a change glide (and whether it starts with the next sample), its per-sample
    /// decay, and whether audio ran since the last reset
    glide_left: u32,
    glide_start: bool,
    glide_decay: f64,
    running: bool,
    /// per-sample decay of the statistics' peak envelopes
    peak_decay: f64,
    gate_decay: f64,
    wet: Smoother,
    dry: Smoother,
    /// the shaper's input gain (fet: 1 / threshold, la2a: the make-up), smoothed like the make-up
    drive: Smoother,
    chans: Vec<Chan>,
    // statistics
    /// samples processed with key=ext and no key connected
    key_missing: u64,
    /// energy the detector filter took in and let through (the report's sc_db)
    sc_in: f64,
    sc_out: f64,
    reduction: pult_dsp::stats::DbHistogram,
    level: SignedDbHistogram,
    samples: u64,
    /// energy of the shaper's added part and of the wet output (the report's colour_db)
    colour_e: f64,
    wet_e: f64,
    /// the current colour window: sums of d^2, d w, w^2 and its length
    cw: [f64; 3],
    cw_n: u32,
    /// the next change glide starts from the gain applied (a switch into a style whose gain
    /// stages are instant), not from the last need
    glide_from_gain: bool,
}

impl Comp {
    pub fn new() -> Self {
        let mut c = Comp {
            style: 0,
            thr: -22.0,
            ratio: 2.0,
            knee: 18.0,
            attack: 20.0,
            release: 250.0,
            makeup: 0.0,
            autogain: false,
            mix: 1.0,
            link: 1.0,
            key_ext: false,
            sc_lo: sc::LO_OFF,
            sc_hi: sc::HI_OFF,
            sc_lo_slope: sc::SLOPE_DEFAULT,
            sc_hi_slope: sc::SLOPE_DEFAULT,
            sc_filter: sc::Filter::NONE,
            sc_prev: sc::Filter::NONE,
            sc_fade_left: 0,
            sr: 0.0,
            channels: 0,
            k: Coefs::default(),
            glide_left: 0,
            glide_start: false,
            glide_decay: 0.0,
            running: false,
            peak_decay: 0.0,
            gate_decay: 0.0,
            wet: Smoother::new(1.0, PARAM_GLIDE_S, 48000.0, 1e-7),
            dry: Smoother::new(0.0, PARAM_GLIDE_S, 48000.0, 1e-7),
            drive: Smoother::new(1.0, PARAM_GLIDE_S, 48000.0, 1e-9),
            chans: Vec::new(),
            key_missing: 0,
            sc_in: 0.0,
            sc_out: 0.0,
            reduction: pult_dsp::stats::DbHistogram::gain_reduction(),
            level: SignedDbHistogram::new(-100.0, 60.0, 0.1),
            samples: 0,
            colour_e: 0.0,
            wet_e: 0.0,
            cw: [0.0; 3],
            cw_n: 0,
            glide_from_gain: false,
        };
        c.update_gains(true);
        c
    }

    fn st(&self) -> &'static Style {
        style(self.style)
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    /// The auto gain in force now (dB).
    pub fn auto_gain(&self) -> f64 {
        if self.autogain {
            auto_gain_db(self.st(), self.thr, self.ratio)
        } else {
            0.0
        }
    }

    fn update_gains(&mut self, now: bool) {
        let wet = db_to_lin(self.makeup + self.auto_gain()) * self.mix;
        let dry = 1.0 - self.mix;
        let st = self.st();
        let drive = if st.sh_out {
            db_to_lin(self.makeup + self.auto_gain())
        } else if st.sh_ratio {
            db_to_lin(-(self.thr - fet_ratio_thr(self.ratio)))
        } else {
            db_to_lin(-self.thr)
        };
        self.wet.set_target(wet);
        self.dry.set_target(dry);
        self.drive.set_target(drive);
        if now || !self.prepared() {
            self.wet.set_now(wet);
            self.dry.set_now(dry);
            self.drive.set_now(drive);
        }
    }

    fn update_coefs(&mut self) {
        if !self.prepared() {
            return;
        }
        let st = self.st();
        let c = |ms: f64| tau_coef(ms * 0.001, self.sr);
        let ms = |ms: f64| ms * 0.001;
        let fast_att = st.att_k * self.attack + st.att_0;
        let (k_att, k_rel) = st.knob_times(self.attack, self.release);
        self.k = Coefs {
            det_a: c(st.det_att + st.det_attk * k_att),
            det_r: c(st.det_rel0 + st.det_relk * k_rel),
            sd_a: c(st.sd_att),
            sd_r: c(st.sd_rel + st.sd_relk * k_rel),
            sc: BqCoefs::peak(st.sc_f, st.sc_q, st.sc_db, self.sr),
            eq: BqCoefs::peak(st.eq_f, st.eq_q, st.eq_db, self.sr),
            sh_hp: if st.sh_hp > 0.0 { (-2.0 * std::f64::consts::PI * st.sh_hp / self.sr).exp() } else { 1.0 },
            sh_dc: (-2.0 * std::f64::consts::PI * SH_DC_HZ / self.sr).exp(),
            lg: [c(st.att_0), c(st.rel_0), c(st.gs_att), c(st.gs_rel)],
            gain: TwoStageCoefs::new(ms(fast_att), ms(st.rel_k * self.release + st.rel_0), ms(st.gs_att), ms(st.gs_rel), ms(st.mix_k * fast_att), self.sr),
        };
    }

    /// The detector filter's sections for the current settings and rate. While audio runs the
    /// detector fades from the filter in use to the new one (the old one keeps its state); a
    /// cascade of the same order keeps its state, one that turns on or changes order starts at rest.
    fn update_sc(&mut self) {
        if !self.prepared() {
            return;
        }
        let lo = if self.sc_lo <= sc::LO_OFF + sc::OFF_SLACK { sc::Cascade::NONE } else { sc::design(false, self.sc_lo, sc::SLOPES[self.sc_lo_slope], self.sr) };
        let hi = if self.sc_hi >= sc::HI_OFF - sc::OFF_SLACK { sc::Cascade::NONE } else { sc::design(true, self.sc_hi, sc::SLOPES[self.sc_hi_slope], self.sr) };
        let new = sc::Filter { lo, hi };
        let old = self.sc_filter;
        let fade = self.running && (old.on() || new.on());
        for ch in self.chans.iter_mut() {
            if fade {
                ch.sc_old = ch.sc_now;
            }
            if lo.n != old.lo.n {
                ch.sc_now.lo.reset();
            }
            if hi.n != old.hi.n {
                ch.sc_now.hi.reset();
            }
        }
        if fade {
            self.sc_prev = old;
            self.sc_fade_left = (SC_FADE_S * self.sr).round().max(1.0) as u32;
        }
        self.sc_filter = new;
    }

    fn clear_statistics(&mut self) {
        self.reduction.reset();
        self.level.reset();
        self.key_missing = 0;
        self.sc_in = 0.0;
        self.sc_out = 0.0;
        self.samples = 0;
        self.colour_e = 0.0;
        self.wet_e = 0.0;
        self.cw = [0.0; 3];
        self.cw_n = 0;
    }
}

impl Default for Comp {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Comp {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "comp", name: "Comp", summary: "compressor with opto, vocal, clean, fet (1176) and la2a (LA-2A) characters", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::choice("style", "Style", &STYLES, 0).help("character: opto = level-dependent release, gentle on peaks (main voice chain); vocal = very soft automatic curve, threshold only (ratio and knee are ignored); clean = fast and neutral, program-dependent release; fet = the 1176 (Waves CLA-76): sub-ms attack, FET colour; la2a = the LA-2A (Waves CLA-2A): opto cell, attack and release fixed, tube colour"),
            ParamSpec::float("thr", "Threshold", "dB", -60.0, 0.0, -22.0, 0.01).help("level (dBFS peak) where compression starts (the middle of the knee)"),
            ParamSpec::log("ratio", "Ratio", "", 1.0, 100.0, 2.0, 0.01).help("x:1 above the knee; 1 = off (not used by the vocal style)"),
            ParamSpec::float("knee", "Knee", "dB", 0.0, 72.0, 18.0, 0.01).help("width of the soft knee around the threshold; 0 = hard (opto: never hard, 0.66 x knee + 10 dB; not used by the vocal style)"),
            ParamSpec::log("attack", "Attack", "ms", 0.01, 250.0, 20.0, 0.01).help("how fast the reduction comes in (fet: the fast detector's 90 % time, 0.28 ms at least; la2a: not used)"),
            ParamSpec::log("release", "Release", "ms", 10.0, 10000.0, 250.0, 0.1).help("how fast it lets go (opto, fet: the time the level read takes to fall 20 dB, fet 455 ms at least; la2a: not used)"),
            ParamSpec::float("makeup", "Makeup", "dB", -24.0, 24.0, 0.0, 0.01).help("gain on the compressed signal, on top of autogain"),
            ParamSpec::boolean("autogain", "Auto Gain", false).help("add Pro-C 2's static make-up for this threshold and ratio (the report says how much). OFF by default; Pro-C 2's own default is ON"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 100.0, 0.1).help("share of the compressed signal; the rest is the dry signal (parallel compression)"),
            ParamSpec::float("link", "Stereo Link", "%", 0.0, 100.0, 100.0, 1.0).help("100 = both channels get the same gain; 0 = each channel on its own"),
            ParamSpec::choice("key", "Key", &["self", "ext"], 0).help("what the detector listens to: self = the signal itself; ext = the key input (the plugin's side chain, `pult run --key`, a key send in `pult mix`): the signal is turned down when the KEY is loud (ducking)"),
            ParamSpec::log("sc_lo", "Side Chain Low Cut", "Hz", sc::LO_OFF, 20000.0, sc::LO_OFF, 0.1).help("low cut (high-pass) on what the detector hears, the signal or the key (Pro-C 2's side chain low cut); 10 Hz = off. 100-150 Hz: the compressor stops pumping on bass and low hits"),
            ParamSpec::log("sc_hi", "Side Chain High Cut", "Hz", 20.0, sc::HI_OFF, sc::HI_OFF, 0.1).help("high cut (low-pass) on what the detector hears (Pro-C 2's side chain high cut); 20000 Hz = off. With sc_lo: a band, e.g. 2000-5500 Hz reacts to the audible bursts, not to the energy"),
            ParamSpec::choice("sc_lo_slope", "Side Chain Low Slope", &sc::SLOPE_NAMES, sc::SLOPE_DEFAULT).help("dB/oct of sc_lo (Pro-C 2's choices, its default 24)"),
            ParamSpec::choice("sc_hi_slope", "Side Chain High Slope", &sc::SLOPE_NAMES, sc::SLOPE_DEFAULT).help("dB/oct of sc_hi (Pro-C 2's choices, its default 24)"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        self.chans = vec![Chan::default(); channels];
        self.glide_decay = (-1.0 / (CHANGE_GLIDE_S * sample_rate)).exp();
        self.peak_decay = (-1.0 / (STAT_PEAK_RELEASE_S * sample_rate)).exp();
        self.gate_decay = (-1.0 / (STAT_GATE_RELEASE_S * sample_rate)).exp();
        self.wet.set_time(PARAM_GLIDE_S, sample_rate);
        self.dry.set_time(PARAM_GLIDE_S, sample_rate);
        self.drive.set_time(PARAM_GLIDE_S, sample_rate);
        self.update_coefs();
        self.sc_filter = sc::Filter::NONE;
        self.running = false;
        self.update_sc();
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        let (old_style, before) = (self.style, (self.style, self.thr, self.ratio, self.knee, self.link, self.key_ext, (self.sc_lo, self.sc_hi, self.sc_lo_slope, self.sc_hi_slope)));
        match index {
            P_STYLE => self.style = (value.round().max(0.0) as usize).min(STYLES.len() - 1),
            P_THR => self.thr = value,
            P_RATIO => self.ratio = value.max(1.0),
            P_KNEE => self.knee = value,
            P_ATTACK => self.attack = value,
            P_RELEASE => self.release = value,
            P_MAKEUP => self.makeup = value,
            P_AUTOGAIN => self.autogain = value >= 0.5,
            P_MIX => self.mix = value / 100.0,
            P_LINK => self.link = value / 100.0,
            P_KEY => self.key_ext = value >= 0.5,
            P_SC_LO => self.sc_lo = value,
            P_SC_HI => self.sc_hi = value,
            P_SC_LO_SLOPE => self.sc_lo_slope = (value.round().max(0.0) as usize).min(sc::SLOPES.len() - 1),
            P_SC_HI_SLOPE => self.sc_hi_slope = (value.round().max(0.0) as usize).min(sc::SLOPES.len() - 1),
            _ => return,
        }
        match index {
            P_STYLE | P_ATTACK | P_RELEASE => self.update_coefs(),
            P_SC_LO | P_SC_HI | P_SC_LO_SLOPE | P_SC_HI_SLOPE => self.update_sc(),
            _ => {}
        }
        if self.style != old_style {
            // what the new style does not use must not linger (a stale parallel branch would keep
            // the idle snap from firing): the gain stages start again at the gain applied now,
            // split the new style's way (one step with instant stages), the slow detector at the
            // fast one
            let st = self.st();
            let old_pow = style(old_style).det_pow;
            let instant = TwoStageCoefs::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
            self.glide_from_gain = st.instant_gain() && self.running;
            for ch in self.chans.iter_mut() {
                // the detector keeps the level it read, in the new style's measure
                if old_pow != st.det_pow {
                    ch.env = if st.det_pow { ch.env * ch.env } else { ch.env.sqrt() };
                }
                ch.gain.reset();
                ch.gain.process(ch.gout, st.gs_frac, st.mix_w, &instant, SNAP_DB);
                let gl = if ch.gout == 0.0 { 1.0 } else { db_to_lin(ch.gout) };
                ch.lin = if st.lin_gain { LinGain { fast: gl, slow: gl } } else { LinGain::default() };
                ch.senv = if st.sd_on { ch.env } else { 0.0 };
                // filters of the old style's side chain and colour start from rest
                ch.sc.reset();
                ch.eq.reset();
                ch.sh_hp = Hp1::default();
                ch.sh_dc = Hp1::default();
                ch.sh_h1 = 0.0;
                ch.sh_s1 = 0.0;
            }
        }
        if self.running && before != (self.style, self.thr, self.ratio, self.knee, self.link, self.key_ext, (self.sc_lo, self.sc_hi, self.sc_lo_slope, self.sc_hi_slope)) {
            self.glide_left = (CHANGE_GLIDE_LEN_S * self.sr).round() as u32;
            self.glide_start = true;
        }
        if matches!(index, P_STYLE | P_THR | P_RATIO | P_MAKEUP | P_AUTOGAIN | P_MIX) {
            self.update_gains(false);
        }
    }

    fn reset(&mut self) {
        self.glide_left = 0;
        self.glide_start = false;
        self.running = false;
        self.sc_fade_left = 0;
        self.update_gains(true);
        self.chans.iter_mut().for_each(|c| *c = Chan::default());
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
        let nch = self.channels.min(io.len()).min(2);
        // key=ext: the detector (and the report's level statistics) read the key; nothing
        // connected = silence, and the report says so
        let ext = self.key_ext;
        let key = key.filter(|k| !k.is_empty());
        if ext && key.is_none() {
            self.key_missing += n as u64;
        }
        let st = *self.st();
        let k = self.k;
        let (thr, ratio, knee) = (self.thr, self.ratio, self.knee);
        let pow = st.det_pow;
        let to_db = if pow { 10.0 } else { 20.0 };
        let sc_on = st.sc_db != 0.0;
        // the detector filter (copies: the channel state is borrowed mutably below)
        let (filter, prev) = (self.sc_filter, self.sc_prev);
        let fade_step = 1.0 / (SC_FADE_S * self.sr).round().max(1.0);
        let shaper = st.shaper();
        let eq_on = st.eq_db != 0.0;
        if n > 0 {
            self.running = true;
        }
        for i in 0..n {
            // the share of the new detector filter while fading from the old one
            let fade = if self.sc_fade_left > 0 {
                self.sc_fade_left -= 1;
                Some(1.0 - self.sc_fade_left as f64 * fade_step)
            } else {
                None
            };
            let filt = filter.on() || fade.is_some();
            let wet = self.wet.next();
            let dry = self.dry.next();
            let drive = self.drive.next();
            // detector, per channel
            let mut lv = [f64::MIN; 2];
            let (mut peak, mut gate) = (0.0f64, 0.0f64);
            for c in 0..nch {
                let x = match (ext, key) {
                    (false, _) => io[c][i] as f64,
                    (true, Some(k)) => k[c.min(k.len() - 1)][i] as f64,
                    (true, None) => 0.0,
                };
                let ch = &mut self.chans[c];
                let mut xs = x;
                if filt {
                    // what the user's detector filter lets through; the statistics read this too
                    xs = filter.process(&mut ch.sc_now, x);
                    if let Some(t) = fade {
                        let old = prev.process(&mut ch.sc_old, x);
                        xs = old + t * (xs - old);
                    }
                    self.sc_in += x * x;
                    self.sc_out += xs * xs;
                }
                let x = xs;
                if sc_on {
                    xs = ch.sc.process(&k.sc, x);
                    if xs.abs() < 1e-30 {
                        xs = 0.0;
                        ch.sc.reset();
                    }
                }
                let r = if pow { xs * xs } else { xs.abs() };
                ch.peak = x.abs().max(ch.peak * self.peak_decay);
                ch.gate = x.abs().max(ch.gate * self.gate_decay);
                peak = peak.max(ch.peak);
                gate = gate.max(ch.gate);
                ch.env += (r - ch.env) * if r > ch.env { k.det_a } else { k.det_r };
                if ch.env < 1e-30 {
                    ch.env = 0.0;
                }
                let mut l = if ch.env > 0.0 { to_db * ch.env.log10() } else { -600.0 };
                if st.sd_on {
                    // the slow detector: the louder of the two counts
                    ch.senv += (r - ch.senv) * if r > ch.senv { k.sd_a } else { k.sd_r };
                    if ch.senv < 1e-30 {
                        ch.senv = 0.0;
                    }
                    if ch.senv > 0.0 {
                        l = l.max(to_db * ch.senv.log10() + st.sd_off);
                    }
                }
                lv[c] = l + st.lvl_off;
            }
            let linked = if nch == 2 { lv[0].max(lv[1]) } else { lv[0] };
            if gate > 0.0 && 20.0 * gate.log10() > LEVEL_FLOOR_DB {
                self.level.push(20.0 * peak.log10() - thr);
            }
            let gliding = self.glide_left > 0;
            let start = self.glide_start;
            let from_gain = start && self.glide_from_gain;
            if start {
                self.glide_from_gain = false;
            }
            self.glide_start = false;
            if gliding {
                self.glide_left -= 1;
            }
            let mut deepest = 0.0f64;
            for c in 0..nch {
                // (lv == linked: exactly linked, so dual mono == mono at any link)
                let level = if nch == 1 || self.link >= 1.0 || lv[c] == linked { linked } else { self.link * linked + (1.0 - self.link) * lv[c] };
                let mut need = if ratio <= 1.0 && !st.vocal { 0.0 } else { curve_db(&st, level, thr, ratio, knee) };
                let ch = &mut self.chans[c];
                if gliding {
                    if start {
                        ch.noff = if from_gain { ch.gout - need } else { ch.nlast - need };
                    } else {
                        ch.noff *= self.glide_decay;
                    }
                    need = (need + ch.noff).min(0.0);
                }
                ch.nlast = need;
                // slow + fast + parallel stages; exactly 0 once idle, so the gain is exactly unity
                let g = if st.lin_gain { ch.lin.process(need, st.gs_frac, &k.lg, SNAP_DB) } else { ch.gain.process(need, st.gs_frac, st.mix_w, &k.gain, SNAP_DB) };
                ch.gout = g;
                deepest = deepest.min(g);
                let gl = if g == 0.0 { 1.0 } else { db_to_lin(g) };
                let x = io[c][i] as f64;
                let mut w = x * gl * wet;
                if shaper {
                    // the colour: on the compressed signal scaled to the shaper's level, added back
                    // at the wet path's level (at mix < 100 the dry part stays clean)
                    let (s, back) = (x * gl * drive, wet / drive);
                    let h = if st.sh_hp > 0.0 { ch.sh_hp.process(k.sh_hp, s) } else { s };
                    // first-order antiderivative anti-aliasing: the shaper's mean over the last
                    // sample step (half a sample later than the signal, on a part ~45 dB down)
                    let d = st.sh_h2 * adaa(h, ch.sh_h1, st.sh_s2, sat2, sat2_int) + st.sh_h3 * adaa(s, ch.sh_s1, st.sh_s3, sat3, sat3_int);
                    ch.sh_h1 = h;
                    ch.sh_s1 = s;
                    let d = ch.sh_dc.process(k.sh_dc, d) * back;
                    self.cw[0] += d * d;
                    self.cw[1] += d * w;
                    self.cw[2] += w * w;
                    w += d;
                }
                if eq_on {
                    w = ch.eq.process(&k.eq, w);
                    if w.abs() < 1e-30 {
                        // the tail of a stopped signal: no subnormals out of the bell
                        w = 0.0;
                        ch.eq.reset();
                    }
                }
                io[c][i] = (w + x * dry) as f32;
            }
            self.reduction.push(-deepest);
            if shaper {
                self.cw_n += 1;
                if self.cw_n == COLOUR_WIN {
                    let (e, w) = colour_window(&self.cw);
                    self.colour_e += e;
                    self.wet_e += w;
                    self.cw = [0.0; 3];
                    self.cw_n = 0;
                }
            }
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let r = self.reduction.report(ACTIVE_DB);
        let lv = &self.level;
        let (e, w) = colour_window(&self.cw);
        let (e, w) = (self.colour_e + e, self.wet_e + w);
        let colour_db = if self.st().shaper() && e > 0.0 && w > 0.0 { json!(round_to(10.0 * (e / w).log10(), 1)) } else { Value::Null };
        let signal_pct = if self.samples > 0 { 100.0 * lv.total() as f64 / self.samples as f64 } else { 0.0 };
        json!({
            "gain_reduction": {"active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db, "max_db": r.max_db, "mean_db": r.mean_db},
            "level_vs_thr_db": if lv.total() > 0 {
                json!({"p10": round_to(lv.percentile(10.0), 1), "p50": round_to(lv.percentile(50.0), 1), "p90": round_to(lv.percentile(90.0), 1),
                       "p99": round_to(lv.percentile(99.0), 1), "max": round_to(lv.max(), 1), "over_pct": round_to(100.0 * lv.share_above(0.0), 2)})
            } else { Value::Null },
            "signal_pct": round_to(signal_pct, 2),
            "autogain_db": round_to(self.auto_gain(), 2),
            "colour_db": colour_db,
            "key": if !self.key_ext { "self" } else if self.key_missing > 0 { "missing" } else { "ext" },
            "sc_db": if self.sc_filter.on() && self.sc_in > 0.0 { json!(round_to(10.0 * (self.sc_out.max(1e-300) / self.sc_in).log10(), 1)) } else { Value::Null },
        })
    }
}
