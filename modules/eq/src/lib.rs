//! Pult EQ: 8 bands, static and dynamic (the FabFilter Pro-Q 4 slot).
//!
//! Signal flow per sample:
//!
//! ```text
//! x --+--> band 1 --> band 2 --> ... --> band 8 --> * out --> y      (bands in series, biquads)
//!     |       ^ gain = static gain + dynamic gain (dynamic bands only)
//!     +--> detector of each dynamic band (hears the EQ's INPUT, like Pro-Q)
//! ```
//!
//! Static shapes are Pro-Q 4's own designs (`design.rs`), the dynamic behaviour is fitted to it
//! (`dynamics.rs`); what was measured and how close it is: NOTES.md.
//!
//! Coefficients are recomputed only when something moves: right after `set`, every
//! `UPDATE_EVERY` samples while a parameter glides, and on the same grid while a dynamic band's
//! gain changes. The grid counts samples since `reset`, so the output does not depend on the
//! block size. A band at rest keeps its coefficients: static settings are bit-stable.
pub mod design;
pub mod dynamics;

use design::{Cascade, Shape, MAX_SECTIONS, SLOPES, SLOPE_NAMES};
use dynamics::{DetCoefs, DetKind, Detector, GainPath, Timing};
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::Coefs;
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::{DbHistogram, SignedDbHistogram};
use pult_dsp::util::{db_to_lin, round_to};
use serde_json::{json, Value};

/// One TDF-II biquad section of the main path (`pult_dsp::biquad::Biquad` with a flush: its
/// state is private, and a band's tail must not decay into denormals).
#[derive(Clone, Copy, Debug, Default)]
struct Section {
    z1: f64,
    z2: f64,
}

impl Section {
    #[inline]
    fn process(&mut self, c: &Coefs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }

    fn reset(&mut self) {
        *self = Section::default();
    }

    #[inline]
    fn flush(&mut self) {
        if self.z1.abs() < 1e-30 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-30 {
            self.z2 = 0.0;
        }
    }
}

pub const BANDS: usize = 8;
/// parameters per band, in this order (index = 1 + band * PER_BAND + P_*)
const PER_BAND: usize = 12;
const P_ON: usize = 0;
const P_SHAPE: usize = 1;
const P_FREQ: usize = 2;
const P_GAIN: usize = 3;
const P_Q: usize = 4;
const P_SLOPE: usize = 5;
const P_DYN: usize = 6;
const P_RANGE: usize = 7;
const P_THR: usize = 8;
const P_AUTO: usize = 9;
const P_ATTACK: usize = 10;
const P_RELEASE: usize = 11;
const P_OUT: usize = 0;
/// appended after the bands (ids and order of the first 97 never change): per band, in this
/// order, index = 1 + BANDS * PER_BAND + band * PER_BAND_2 + P2_*
const PER_BAND_2: usize = 2;
const P2_KEY: usize = 0;
const P2_PLACE: usize = 1;
/// appended after those (2026-12-16): per band, index = 1 + BANDS * (PER_BAND + PER_BAND_2) + band
const PER_BAND_3: usize = 1;
const P3_HOLD: usize = 0;
/// the longest band hold (ms)
pub const HOLD_MAX_MS: f64 = 2000.0;
/// high-pass of the detector that hears an external key whole (Pro-Q's side chain filter default)
const WIDE_HZ: f64 = 10.0;
const PLACES: [&str; 5] = ["stereo", "left", "right", "mid", "side"];

/// Which part of a stereo signal a band works on (Pro-Q's "Stereo Placement").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Stereo,
    Left,
    Right,
    Mid,
    Side,
}

impl Place {
    fn from_index(i: usize) -> Place {
        [Place::Stereo, Place::Left, Place::Right, Place::Mid, Place::Side][i.min(4)]
    }
}

const DEFAULT_FREQS: [f64; BANDS] = [50.0, 120.0, 300.0, 800.0, 2000.0, 4500.0, 9000.0, 16000.0];
/// Pro-Q's attack / release at 50 % (= its auto timing), ms
pub const ATTACK_DEFAULT_MS: f64 = 3.37;
pub const RELEASE_DEFAULT_MS: f64 = 234.5;
/// glide of frequency / gain / Q after a change
const GLIDE_S: f64 = 0.02;
const UPDATE_EVERY: u64 = 8;
/// dynamic gain at or above this (dB) counts as "the band is working"
const ACTIVE_DB: f64 = 0.1;

const HELP: &str = "\
Equalizer, 8 bands, each static or dynamic: the Pro-Q 4 slot of the vocal chain. Bands are off by
default; turn one on with `bN.on=1` and give it a shape:
  bell       boost / cut around `freq`, width `q` (q 1 = about 1.9 octaves at half gain)
  lowshelf   everything below `freq` by `gain` (half of it at `freq`); `q` = steepness
  highshelf  everything above `freq` by `gain`
  lowcut     high-pass at `freq`, `slope` 6/12/18/24/36/48 dB/oct; `q` > 1 = resonant corner
  highcut    low-pass, the same
  notch      a deep cut at `freq`, width `q` (no gain)
Chain form: `eq b1: on=1 shape=lowcut freq=80 slope=24 b2: on=1 freq=120 dyn=1 range=-4`.

The shapes are Pro-Q 4's 'Zero Latency' shapes, magnitude AND phase, latency 0. A Pro-Q setting
carries over number for number (frequency, gain, Q, slope; Pro-Q's dynamic range = `range`)
where the match holds, measured at 48 kHz (complex error / largest magnitude difference):
  exact (complex error -70 dB or better, <= 0.002 dB): bells up to 19 kHz (-100 dB); shelves
    q 1 up to 4.5 kHz; low cuts 12-48 dB/oct at 30-80 Hz.
  close (<= 0.1 dB, -39 dB or better): shelves q 0.5 / 2 up to 4.5 kHz; low cuts 12-48 at 1 kHz;
    high cuts 12/24/36/48 at 1-5 kHz; notches at 100 Hz - 1 kHz.
  NOT matched: shelves at 10 kHz and above (up to 0.8 dB), low cuts at 5 kHz (up to 0.65 dB),
    high cuts above 10 kHz (0.75 dB at 12 kHz, 2-9 dB at 18 kHz), notches at 10 kHz and above
    (3 dB at 10 kHz, 5.7 dB at 17 kHz, q 1), the 6 dB/oct cuts and the 18 dB/oct high cut (up
    to 1.1 dB), q 4 bells at 19 kHz and above at 44.1 kHz. Extreme corners (gain + range near
    +-60 dB with very wide or narrow q next to Nyquist) fall back to a plain bilinear
    filter: stable, not Pro-Q's shape.

Dynamic bands (bell and shelves; `dyn=1` and a non-zero `range`): the band's gain moves from
`gain` towards `gain + range` while the band's own frequency region is loud. `range` < 0 cuts
when loud (de-boom, de-harsh), > 0 boosts when loud. The band hears the EQ's input through a
band-pass around `freq` (as wide as the band, as selective as Pro-Q's: -5.6 dB one octave
away, -12.5 two, about -25 four), so neither a kick nor the voice's fundamental moves a 3 kHz
band. Shelves hear everything on their shelf side (a low / high-pass at `freq`).
  auto=1 (default): no threshold to set: the band follows its own recent peak level (it rises
    at once and falls about 1.85 dB/s, never below -40 dBFS) and applies the full `range` while
    the band is within a few dB of that peak, less as it gets quieter. This is Pro-Q's
    'Auto' threshold and its default.
  auto=0: `thr` (dBFS, sine peak) is where the band starts to move; it reaches the full range
    about |range| dB above it (soft knee, wider for bigger ranges).
  attack / release: how fast the gain moves (ms). The defaults are Pro-Q's auto timing (its 50 %).
    Pro-Q's attack % -> ms: 0 % 1.0, 25 % 1.15, 50 % 3.37, 75 % 12.9, 100 % 38.4;
    release %: 0 % 111, 25 % 144, 50 % 234.5, 75 % 360, 100 % 598. Narrow bands react faster
    (attack x0.6 at q 4, x2.2 at q 0.25), as in Pro-Q.
  hold (ms, 0..2000, default 0 = moves at once, as Pro-Q, which has no hold): the band waits
    this long after its level rises over the threshold (the moment it would start to move), then
    moves with its attack; the release is unchanged. It counts as back under the threshold once it
    has asked for no change for 50 ms: the next rise waits `hold` again, a shorter dip (beating,
    a gap between two notes of one phrase) does not restart it. For a big low hit whose attack
    should pass and whose boom should not (an 808 over a bass, a gong, a big drum: let ~0.3-0.5 s
    through, then pull the low end): `b1: on=1 freq=55 q=0.8 dyn=1 range=-6 auto=0 thr=-24
    hold=400 attack=10`. Set thr so the hits cross it and the bass alone does not (with auto=1 a
    held note re-arms only after a 50 ms drop of more than |range| + half the knee under its
    recent peak). Too long a hold leaves the low end breathing; shorten it until the tail is
    controlled. Measured (NOTES.md): a kick every 0.5 s, 80 Hz band range -6 thr -30, hold 120:
    each hit's first 80 ms lose 0.3 dB in the low end instead of 3.3, the tail 250-500 ms after it
    still loses 2.4 dB (2.5 without hold). Hits that never fall under the threshold between them
    (a sustained 808 line, hits every 0.4 s over a loud bass) re-arm rarely: there the hold acts
    only where the level dips.

Side chain (`bN.key=ext`): a dynamic band listens to the KEY input instead of the EQ's input
(the plugin's side chain bus, `pult run --key key.wav`, a key send in `pult mix`) and moves when
the key is loud; `thr`, `auto`, `range`, attack and release work on the key's level exactly as on
the band's own input. Ducking a beat under the voice: on the beat, keyed by the vocal bus,
`b1: on=1 freq=2600 q=0.8 dyn=1 range=-3 auto=0 thr=-20 key=ext`. Nothing connected: the band
hears silence (stays at `gain`) and the report says key: missing.
Placement (`bN.place`): stereo (default), left, right, mid (L+R)/2, side (L-R)/2: the part of a
stereo signal the band works on. Its own input is heard in that part (left / right: that channel,
mid / side: (L +- R) / 2, stereo: both, linked). A KEY is heard on both channels, linked,
whatever the placement, and (as Pro-Q does) a band that is not stereo filters only one key
channel (left for left / mid, right for right / side) and hears the other one WHOLE: with a vocal
key (left and right alike) a mid band hears the whole voice, not its 2.6 kHz part, and is moved
most of the time a voice is there.
From Pro-Q 4: External Side Chain On -> key=ext (only in its manual dynamics mode, the one whose
button reads 'Dynamics Auto' in REAPER's parameter list; in the other mode Pro-Q ignores the key and
listens to the input: key=self); Threshold -> thr with auto=0 (Threshold 'Auto' -> auto=1);
Stereo Placement -> place; Side Chain Filtering 'Band' is what this does ('Free' with its own low /
high frequencies is not modelled).

Typical voice settings (AKG P120 takes): lowcut 80 Hz 24 dB/oct; a dynamic bell at 120 Hz, q 1,
range -4, auto, to hold down boom on low notes without thinning the rest; a highshelf of +1..+2 dB
at 4.5 kHz for presence. Stay within +-3 dB per band.

Report: `dynamic` lists every dynamic band: `active_pct` = % of the time it moved by 0.1 dB or
more, `median_db` / `p95_db` / `max_db` = how far while active, `mean_db` = average over the
whole take, `threshold_db` = the threshold in use at the end (auto: where it settled), `key` =
what it listened to (self / ext / missing), `place`, `level_vs_thr_db` {p10, p50, p90, p99,
max, over_pct} = the level it heard against its threshold over the time it heard anything (above
-70 dBFS), `signal_pct` = that time as a share; with a hold, `hold_ms` and `held_pct` = % of the
time the band was over its threshold but still waiting (left untouched by the hold). A band that is active 90-100 % of the time with a
median near |range| works as a static band: use `gain` instead. A band active < 2 % does nothing
useful: lower `thr` (manual) or drop it.";

#[derive(Clone)]
struct Band {
    // parameters (real units, quantized)
    on: bool,
    shape: Shape,
    freq: f64,
    gain: f64,
    q: f64,
    slope: usize,
    dyn_on: bool,
    range: f64,
    thr: f64,
    auto: bool,
    attack: f64,
    release: f64,
    /// the detector listens to the key input (side chain) instead of the EQ's input
    key_ext: bool,
    place: Place,
    /// band hold (ms): a dynamic band's change waits this long after the band rises over its
    /// threshold (0 = moves at once, as Pro-Q)
    hold: f64,
    // audio state
    s_freq: Smoother, // log2 Hz
    s_gain: Smoother, // dB
    s_q: Smoother,    // log2
    cascade: Cascade, // the coefficients in use
    target: Cascade,  // where a ramp is going
    inc: [Coefs; MAX_SECTIONS],
    ramp: u64, // samples left in the ramp
    applied_gain: f64,
    dirty: bool,
    filters: [[Section; MAX_SECTIONS]; 2],
    det_coefs: DetCoefs,
    /// the detector for an external key heard whole (key=ext, placement not stereo)
    wide_coefs: DetCoefs,
    det: [Detector; 2],
    path: GainPath,
    timing: Timing,
    knee: f64,
    // statistics
    hist: DbHistogram,
    /// detector level against the threshold in use, while the band hears something
    level: SignedDbHistogram,
    /// samples with key=ext and nothing connected
    key_missing: u64,
    /// samples the band hold kept the band from moving
    held: u64,
}

impl Band {
    fn new(i: usize) -> Band {
        Band {
            on: false,
            shape: Shape::Bell,
            freq: DEFAULT_FREQS[i],
            gain: 0.0,
            q: 1.0,
            slope: 12,
            dyn_on: false,
            range: 0.0,
            thr: -30.0,
            auto: true,
            attack: ATTACK_DEFAULT_MS,
            release: RELEASE_DEFAULT_MS,
            key_ext: false,
            place: Place::Stereo,
            hold: 0.0,
            s_freq: Smoother::new(DEFAULT_FREQS[i].log2(), GLIDE_S, 48000.0, 1e-6),
            s_gain: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-5),
            s_q: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-6),
            cascade: Cascade::IDENTITY,
            target: Cascade::IDENTITY,
            inc: [Coefs::IDENTITY; MAX_SECTIONS],
            ramp: 0,
            applied_gain: 0.0,
            dirty: true,
            filters: [[Section::default(); MAX_SECTIONS]; 2],
            det_coefs: DetCoefs::new(DetKind::Band, 1000.0, 1.0, 48000.0),
            wide_coefs: DetCoefs::new(DetKind::Wide, WIDE_HZ, 1.0, 48000.0),
            det: [Detector::default(); 2],
            path: GainPath::default(),
            timing: Timing::new(ATTACK_DEFAULT_MS, RELEASE_DEFAULT_MS, 1.0, 48000.0),
            knee: 0.0,
            hist: DbHistogram::gain_reduction(),
            level: SignedDbHistogram::new(-100.0, 60.0, 0.1),
            key_missing: 0,
            held: 0,
        }
    }

    fn dynamic(&self) -> bool {
        self.on && self.dyn_on && self.shape.has_gain() && self.range != 0.0
    }

    fn settled(&self) -> bool {
        self.s_freq.is_settled() && self.s_gain.is_settled() && self.s_q.is_settled()
    }

    /// Recompute the filter (and the detector) for the current smoothed values. With `ramp` the
    /// coefficients move there linearly over the next UPDATE_EVERY samples (the stability region
    /// of (a1, a2) is convex, so every step is stable): a moving gain without zipper steps.
    fn redesign(&mut self, dyn_gain: f64, sr: f64, ramp: bool) {
        let f = self.s_freq.value().exp2();
        let q = self.s_q.value().exp2();
        let g = self.s_gain.value() + dyn_gain;
        let old_n = self.cascade.n;
        let new = design::design(self.shape, f, g, q, self.slope, sr);
        self.target = new;
        if ramp && new.n == old_n {
            let k = 1.0 / UPDATE_EVERY as f64;
            for s in 0..new.n {
                let (a, b) = (&self.cascade.s[s], &new.s[s]);
                self.inc[s] = Coefs {
                    b0: (b.b0 - a.b0) * k,
                    b1: (b.b1 - a.b1) * k,
                    b2: (b.b2 - a.b2) * k,
                    a1: (b.a1 - a.a1) * k,
                    a2: (b.a2 - a.a2) * k,
                };
            }
            self.ramp = UPDATE_EVERY;
        } else {
            self.cascade = new;
            self.ramp = 0;
        }
        if new.n != old_n {
            for ch in self.filters.iter_mut() {
                for b in ch.iter_mut() {
                    b.reset();
                }
            }
        }
        self.applied_gain = g;
        if self.dynamic() {
            let kind = match self.shape {
                Shape::LowShelf => DetKind::Low,
                Shape::HighShelf => DetKind::High,
                _ => DetKind::Band,
            };
            self.det_coefs = DetCoefs::new(kind, f, q, sr);
            self.wide_coefs = DetCoefs::new(DetKind::Wide, WIDE_HZ, 1.0, sr);
            self.timing = Timing::new(self.attack, self.release, q, sr).with_hold(self.hold, sr);
            self.knee = dynamics::knee_width(self.range);
        }
        self.dirty = false;
    }

    fn reset_audio(&mut self, sr: f64) {
        self.s_freq.set_now(self.freq.log2());
        self.s_gain.set_now(self.gain);
        self.s_q.set_now(self.q.log2());
        for ch in self.filters.iter_mut() {
            for b in ch.iter_mut() {
                b.reset();
            }
        }
        for d in self.det.iter_mut() {
            d.reset();
        }
        self.path.reset();
        self.hist.reset();
        self.level.reset();
        self.key_missing = 0;
        self.held = 0;
        if sr > 0.0 {
            self.redesign(0.0, sr, false);
        }
    }
}

pub struct Eq {
    bands: Vec<Band>,
    out_db: f64,
    sr: f64,
    channels: usize,
    out: Smoother,
    pos: u64,
    samples: u64,
}

impl Eq {
    pub fn new() -> Self {
        Eq {
            bands: (0..BANDS).map(Band::new).collect(),
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            out: Smoother::new(1.0, GLIDE_S, 48000.0, 1e-6),
            pos: 0,
            samples: 0,
        }
    }

    /// The static response of the current settings (dynamic gains at rest), dB at `freq`.
    pub fn response_db(&self, freq: f64) -> f64 {
        let sr = if self.sr > 0.0 { self.sr } else { 48000.0 };
        let mut db = self.out_db;
        for b in self.bands.iter().filter(|b| b.on) {
            db += design::design(b.shape, b.freq, b.gain, b.q, b.slope, sr).magnitude_db(freq, sr);
        }
        db
    }
}

impl Default for Eq {
    fn default() -> Self {
        Self::new()
    }
}

fn band_params(i: usize) -> Vec<ParamSpec> {
    let p = |name: &str| format!("b{}.{}", i + 1, name);
    let n = |name: &str| format!("Band {} {}", i + 1, name);
    vec![
        ParamSpec::boolean(&p("on"), &n("On"), false).help("the band is in use"),
        ParamSpec::choice(&p("shape"), &n("Shape"), &Shape::NAMES, 0)
            .help("bell, lowshelf, highshelf, lowcut, highcut or notch"),
        ParamSpec::log(&p("freq"), &n("Frequency"), "Hz", 10.0, 20000.0, DEFAULT_FREQS[i], 0.1)
            .help("centre (bell, notch), corner (shelves, cuts)"),
        ParamSpec::float(&p("gain"), &n("Gain"), "dB", -30.0, 30.0, 0.0, 0.01)
            .help("boost (+) or cut (-) of a bell or shelf; cuts and notch ignore it"),
        ParamSpec::log(&p("q"), &n("Q"), "", 0.025, 40.0, 1.0, 0.001)
            .help("width of a bell / notch (higher = narrower), steepness of a shelf, resonance of a cut"),
        ParamSpec::choice(&p("slope"), &n("Slope"), &SLOPE_NAMES, 1).help("dB/oct of a lowcut / highcut"),
        ParamSpec::boolean(&p("dyn"), &n("Dynamic"), false)
            .help("the gain follows the band's level (bell and shelves only; needs a range)"),
        ParamSpec::float(&p("range"), &n("Dynamic Range"), "dB", -30.0, 30.0, 0.0, 0.01)
            .help("how far a dynamic band moves from its gain when loud: - cuts, + boosts"),
        ParamSpec::float(&p("thr"), &n("Threshold"), "dB", -90.0, 0.0, -30.0, 0.1)
            .help("level (dBFS, sine peak, in the band) where a dynamic band starts to move; only with auto=0"),
        ParamSpec::boolean(&p("auto"), &n("Auto Threshold"), true)
            .help("the threshold follows the band's recent peak level (Pro-Q's Auto)"),
        ParamSpec::log(&p("attack"), &n("Attack"), "ms", 0.5, 50.0, ATTACK_DEFAULT_MS, 0.01)
            .help("how fast a dynamic band reacts (time constant at q 1; Pro-Q 50 % = 3.37 ms)"),
        ParamSpec::log(&p("release"), &n("Release"), "ms", 50.0, 1000.0, RELEASE_DEFAULT_MS, 0.1)
            .help("how fast it lets go (Pro-Q 50 % = 234.5 ms)"),
    ]
}

/// Per-band parameters added later (side chain, stereo placement): after all of `band_params`.
fn band_params_2(i: usize) -> Vec<ParamSpec> {
    let p = |name: &str| format!("b{}.{}", i + 1, name);
    let n = |name: &str| format!("Band {} {}", i + 1, name);
    vec![
        ParamSpec::choice(&p("key"), &n("Key"), &["self", "ext"], 0).help(
            "what a dynamic band listens to: self = the EQ's input; ext = the key input (side chain: the plugin's side chain bus, `pult run --key`): the band moves when the KEY is loud (Pro-Q's External Side Chain; see `place` for what part of the key it hears)",
        ),
        ParamSpec::choice(&p("place"), &n("Placement"), &PLACES, 0)
            .help("which part of a stereo signal the band works on and hears of its input: stereo, left, right, mid (L+R)/2, side (L-R)/2 (Pro-Q's Stereo Placement); a key is heard on both channels, and a band that is not stereo hears one key channel whole, as Pro-Q does"),
    ]
}

/// Per-band parameters added 2026-12-16 (band hold): after all of `band_params_2`.
fn band_params_3(i: usize) -> Vec<ParamSpec> {
    let p = |name: &str| format!("b{}.{}", i + 1, name);
    let n = |name: &str| format!("Band {} {}", i + 1, name);
    vec![ParamSpec::float(&p("hold"), &n("Hold"), "ms", 0.0, HOLD_MAX_MS, 0.0, 1.0).help(
        "a dynamic band waits this long after its level rises over the threshold before it moves (then with its attack; the release is unchanged): lets the attack of a big low hit through and pulls the low end after it. 0 = moves at once (Pro-Q)",
    )]
}

impl Module for Eq {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "eq", name: "EQ", summary: "equalizer, 8 static or dynamic bands (Pro-Q 4 shapes)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        let mut v = vec![ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain")];
        for i in 0..BANDS {
            v.extend(band_params(i));
        }
        for i in 0..BANDS {
            v.extend(band_params_2(i));
        }
        for i in 0..BANDS {
            v.extend(band_params_3(i));
        }
        v
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels.min(2);
        self.out.set_time(GLIDE_S, sample_rate);
        for b in self.bands.iter_mut() {
            b.s_freq.set_time(GLIDE_S, sample_rate);
            b.s_gain.set_time(GLIDE_S, sample_rate);
            b.s_q.set_time(GLIDE_S, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        if index == P_OUT {
            self.out_db = value;
            self.out.set_target(db_to_lin(value));
            if self.sr == 0.0 {
                self.out.set_now(db_to_lin(value));
            }
            return;
        }
        let third = 1 + BANDS * (PER_BAND + PER_BAND_2);
        if index >= third {
            let (i, p) = ((index - third) / PER_BAND_3, (index - third) % PER_BAND_3);
            let Some(b) = self.bands.get_mut(i) else { return };
            if p == P3_HOLD && value != b.hold {
                b.hold = value;
                if self.sr > 0.0 {
                    b.timing = b.timing.with_hold(value, self.sr);
                }
            }
            return;
        }
        let first = 1 + BANDS * PER_BAND;
        if index >= first {
            let (i, p) = ((index - first) / PER_BAND_2, (index - first) % PER_BAND_2);
            let Some(b) = self.bands.get_mut(i) else { return };
            match p {
                P2_KEY => {
                    let ext = value >= 0.5;
                    if ext != b.key_ext {
                        b.key_ext = ext;
                        // the detector hears another signal now (the gain path glides on)
                        for d in b.det.iter_mut() {
                            d.reset();
                        }
                    }
                }
                P2_PLACE => {
                    let place = Place::from_index(value as usize);
                    if place != b.place {
                        b.place = place;
                        // the filters' state belongs to other signals now
                        for ch in b.filters.iter_mut() {
                            for f in ch.iter_mut() {
                                f.reset();
                            }
                        }
                        for d in b.det.iter_mut() {
                            d.reset();
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        let (i, p) = ((index - 1) / PER_BAND, (index - 1) % PER_BAND);
        let Some(b) = self.bands.get_mut(i) else { return };
        let glide = self.sr > 0.0 && b.on;
        match p {
            P_ON => {
                let on = value >= 0.5;
                if on && !b.on {
                    b.on = true;
                    b.reset_audio(self.sr);
                }
                b.on = on;
            }
            P_SHAPE => {
                let s = Shape::from_index(value as usize);
                if s != b.shape {
                    b.shape = s;
                    b.path.reset();
                    b.dirty = true;
                }
            }
            P_FREQ => {
                b.freq = value;
                if glide { b.s_freq.set_target(value.log2()) } else { b.s_freq.set_now(value.log2()) }
                b.dirty = true;
            }
            P_GAIN => {
                b.gain = value;
                if glide { b.s_gain.set_target(value) } else { b.s_gain.set_now(value) }
                b.dirty = true;
            }
            P_Q => {
                b.q = value;
                if glide { b.s_q.set_target(value.log2()) } else { b.s_q.set_now(value.log2()) }
                b.dirty = true;
            }
            P_SLOPE => {
                b.slope = SLOPES[(value as usize).min(SLOPES.len() - 1)];
                b.dirty = true;
            }
            P_DYN => {
                b.dyn_on = value >= 0.5;
                b.dirty = true;
            }
            P_RANGE => {
                b.range = value;
                b.dirty = true;
            }
            P_THR => b.thr = value,
            P_AUTO => b.auto = value >= 0.5,
            P_ATTACK => {
                b.attack = value;
                b.dirty = true;
            }
            P_RELEASE => {
                b.release = value;
                b.dirty = true;
            }
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.out.set_now(db_to_lin(self.out_db));
        let sr = self.sr;
        for b in self.bands.iter_mut() {
            b.reset_audio(sr);
        }
        self.pos = 0;
        self.samples = 0;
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
        let chs = self.channels.min(io.len());
        let sr = self.sr;
        let key = key.filter(|k| !k.is_empty());
        if key.is_none() {
            for b in self.bands.iter_mut().filter(|b| b.on && b.key_ext && b.dynamic()) {
                b.key_missing += n as u64;
            }
        }
        for i in 0..n {
            let grid = self.pos % UPDATE_EVERY == 0;
            let mut x = [0.0f64; 2];
            for c in 0..chs {
                x[c] = io[c][i] as f64;
            }
            let input = x;
            for b in self.bands.iter_mut() {
                if !b.on {
                    continue;
                }
                let moving = !b.settled();
                if moving {
                    b.s_freq.next();
                    b.s_gain.next();
                    b.s_q.next();
                }
                let mut dyn_gain = 0.0;
                if b.dynamic() {
                    if b.dirty {
                        b.redesign(b.path.gain, sr, false);
                    }
                    // what the detector hears: the EQ's input or the key, the band's part of it
                    let mut src = input;
                    if b.key_ext {
                        src = [0.0; 2];
                        if let Some(k) = key {
                            for c in 0..chs {
                                src[c] = k[c.min(k.len() - 1)][i] as f64;
                            }
                        }
                    }
                    // Pro-Q (measured): its own input is heard in the band's part (stereo: both
                    // channels linked; left / right: that channel; mid / side: (L +- R) / 2),
                    // through the band filter. An external key is heard on both channels linked
                    // (the louder one counts) whatever the placement; a stereo band filters both,
                    // any other placement filters ONE key channel (left for left / mid, right for
                    // right / side) and hears the other one whole.
                    let mut env: f64 = 0.0;
                    if b.place == Place::Stereo || (b.key_ext && chs == 1) {
                        for c in 0..chs {
                            env = env.max(b.det[c].process(&b.det_coefs, src[c]));
                        }
                    } else if b.key_ext {
                        let own = if matches!(b.place, Place::Left | Place::Mid) { 0 } else { 1 };
                        env = b.det[own].process(&b.det_coefs, src[own]).max(b.det[1 - own].process(&b.wide_coefs, src[1 - own]));
                    } else if chs == 1 {
                        env = b.det[0].process(&b.det_coefs, if b.place == Place::Side { 0.0 } else { src[0] });
                    } else {
                        env = match b.place {
                            Place::Left | Place::Stereo => b.det[0].process(&b.det_coefs, src[0]),
                            Place::Right => b.det[1].process(&b.det_coefs, src[1]),
                            Place::Mid => b.det[0].process(&b.det_coefs, 0.5 * (src[0] + src[1])),
                            Place::Side => b.det[0].process(&b.det_coefs, 0.5 * (src[0] - src[1])),
                        };
                    }
                    dyn_gain = b.path.process(env, b.auto, b.thr, b.range, b.knee, &b.timing);
                    b.held += b.path.held as u64;
                    b.hist.push(dyn_gain.abs());
                    if b.path.level_db > -70.0 {
                        b.level.push(b.path.level_db - b.path.thr_db);
                    }
                } else if b.path.gain != 0.0 {
                    // dyn just turned off (or range 0) while the band was moved: glide back
                    dyn_gain = b.path.release(&b.timing);
                }
                // a glide that ends between grid points is applied where it ends
                let landed = moving && b.settled();
                if b.dirty {
                    b.redesign(dyn_gain, sr, false);
                } else if landed || (grid && (moving || b.s_gain.value() + dyn_gain != b.applied_gain)) {
                    b.redesign(dyn_gain, sr, true);
                }
                if b.ramp > 0 {
                    b.ramp -= 1;
                    if b.ramp == 0 {
                        b.cascade = b.target;
                    } else {
                        for s in 0..b.cascade.n {
                            let (c, d) = (&mut b.cascade.s[s], &b.inc[s]);
                            c.b0 += d.b0;
                            c.b1 += d.b1;
                            c.b2 += d.b2;
                            c.a1 += d.a1;
                            c.a2 += d.a2;
                        }
                    }
                }
                let k = b.cascade.n;
                let run = |f: &mut [Section; MAX_SECTIONS], mut v: f64| {
                    for s in 0..k {
                        v = f[s].process(&b.cascade.s[s], v);
                    }
                    v
                };
                match (b.place, chs) {
                    (Place::Stereo, _) | (Place::Left | Place::Right | Place::Mid, 1) => {
                        for c in 0..chs {
                            x[c] = run(&mut b.filters[c], x[c]);
                        }
                    }
                    (Place::Side, 1) => {}
                    (Place::Left, _) => x[0] = run(&mut b.filters[0], x[0]),
                    (Place::Right, _) => x[1] = run(&mut b.filters[1], x[1]),
                    (Place::Mid, _) => {
                        let (m, s) = (0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1]));
                        let m = run(&mut b.filters[0], m);
                        x = [m + s, m - s];
                    }
                    (Place::Side, _) => {
                        let (m, s) = (0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1]));
                        let s = run(&mut b.filters[0], s);
                        x = [m + s, m - s];
                    }
                }
            }
            let g = self.out.next();
            for c in 0..chs {
                io[c][i] = (x[c] * g) as f32;
            }
            self.pos += 1;
            if grid {
                for b in self.bands.iter_mut().filter(|b| b.on) {
                    for d in b.det.iter_mut() {
                        d.flush();
                    }
                    for ch in b.filters.iter_mut() {
                        for f in ch.iter_mut() {
                            f.flush();
                        }
                    }
                }
            }
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        for b in self.bands.iter_mut() {
            b.hist.reset();
            b.level.reset();
            b.key_missing = 0;
            b.held = 0;
        }
        self.samples = 0;
    }

    fn report(&self) -> Value {
        let mut dynamic = Vec::new();
        for (i, b) in self.bands.iter().enumerate() {
            if !b.dynamic() || b.hist.total() == 0 {
                continue;
            }
            let r = b.hist.report(ACTIVE_DB);
            let thr = if b.auto { b.path.auto_threshold(b.range) } else { b.thr };
            let mut band = json!({
                "band": i + 1,
                "shape": Shape::NAMES[b.shape as usize],
                "freq": b.freq,
                "direction": if b.range < 0.0 { "cut" } else { "boost" },
                "active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db,
                "max_db": r.max_db, "mean_db": r.mean_db,
                "threshold_db": round_to(thr, 1),
                "key": if !b.key_ext { "self" } else if b.key_missing > 0 { "missing" } else { "ext" },
                "place": PLACES[b.place as usize],
                "level_vs_thr_db": if b.level.total() > 0 {
                    let lv = &b.level;
                    json!({"p10": round_to(lv.percentile(10.0), 1), "p50": round_to(lv.percentile(50.0), 1), "p90": round_to(lv.percentile(90.0), 1),
                           "p99": round_to(lv.percentile(99.0), 1), "max": round_to(lv.max(), 1), "over_pct": round_to(100.0 * lv.share_above(0.0), 2)})
                } else { Value::Null },
                "signal_pct": round_to(100.0 * b.level.total() as f64 / b.hist.total() as f64, 2),
            });
            if b.hold > 0.0 {
                band["hold_ms"] = json!(b.hold);
                band["held_pct"] = json!(round_to(100.0 * b.held as f64 / b.hist.total() as f64, 2));
            }
            dynamic.push(band);
        }
        if dynamic.is_empty() {
            json!({})
        } else {
            json!({ "dynamic": dynamic })
        }
    }
}
