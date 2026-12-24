//! Pult Transient: attack / sustain shaper (the SPL Transient Designer slot). A VCA driven by
//! envelope differences, no threshold: what it reacts to is the SHAPE of the level (how fast and
//! how far it rises or falls), not the level itself.
//!
//! Signal flow per sample:
//!
//! ```text
//! x --+------------------------------------------------------------> * gain -> mix -> * out -> y
//!     |                                                                ^
//!     +--> level: max(|x|, quadrature envelope), per channel, linked   |
//!           +-> E1 (fast attack) / E2 (slow attack), same release:     |
//!           |     d_a = dB(E1) - dB(E2)  (how far a rise outruns E2)    |
//!           |     h_a = clamp((d_a - ATT_J0) / ATT_W, 0, 1)             |
//!           +-> E3 (slow) / E4 (fast):                                 |
//!                 d_s = dB(E3) - dB(E4)  (> 0 on a fall, < 0 on a rise) |
//!                 h_s = clamp(d_s / SUS_DROP, -SUS_DIP, SUS_CAP)        |
//!           gain dB = attack * h_a + sustain * h_s  --------------------+
//! ```
//!
//! Every envelope is a ratio of two followers of the same level, so the gain does not depend on
//! the level (the same hit at -40 and at -6 dBFS gets the same gain, to the last 0.01 dB). The
//! level detector is the envelope of the analytic signal (a 90-degree allpass pair, designed in
//! the warped domain and prewarped per rate) maxed with |x|: no ripple on steady tones down to
//! 15 Hz (a held bass note passes unchanged), no delay on an onset.
//!
//! Constants: `tools/jointfit.py` (attack) and `tools/susfit.py` (sustain) fitted them to SPL
//! Transient Designer Plus (probe curves at -6 dBFS from `tools/tprobe.py`, gain curves on beats);
//! the numbers are in NOTES.md. `tools/quad_design.py` made the allpass corners.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::smooth::Smoother;
use pult_dsp::stats::DbHistogram;
use pult_dsp::util::{db_to_lin, round_to, tau_coef};
use serde_json::{json, Value};

// ---- the law, fitted to SPL Transient Designer Plus (NOTES.md, tools/) ----
/// level smoothing: one-pole on the power, ms (the rise time of a hard onset's gain)
const LVL_MS: f64 = 4.0;
/// attack stage: E1 attack (0 = follows the level at once), E2 attack, common release (ms)
const ATT_FAST_MS: f64 = 0.0;
const ATT_SLOW_MS: f64 = 40.1;
const ATT_REL_MS: f64 = 12.3;
/// a rise of less than ATT_J0 dB over E2 does nothing; ATT_J0 + ATT_W dB or more gets the full
/// `attack`
const ATT_J0: f64 = 3.36;
const ATT_W: f64 = 26.4;
/// sustain stage: E3 (slow) attack / release, E4 (fast) attack / release (ms)
const SUS_SLOW_ATT_MS: f64 = 66.6;
const SUS_SLOW_REL_MS: f64 = 148.4;
const SUS_FAST_ATT_MS: f64 = 0.82;
const SUS_FAST_REL_MS: f64 = 3.89;
/// E3 over E4 by SUS_DROP dB = the full `sustain`: this is where the gain peaks (~40 ms after it)
/// when the level falls by 24 dB
const SUS_DROP: f64 = 21.6;
/// an onset (E4 ahead of E3) moves the gain the other way, at most SUS_DIP x `sustain` (from
/// silence); a fall into silence gets at most SUS_CAP x `sustain`
const SUS_DIP: f64 = 0.618;
const SUS_CAP: f64 = 1.92;

/// lower edge of the quadrature detector's band (Hz); the band spans 8000 x this in the warped
/// domain (20.3 kHz at 44.1 kHz, 22 kHz at 48 kHz)
const QUAD_LO_HZ: f64 = 15.0;
/// corners of the two allpass chains, normalised to the band's lower edge (warped domain);
/// `tools/quad_design.py 7 8000`: phase difference 90 +- 0.92 degrees over the band
const QUAD_A: [f64; 7] = [1.484906378e-01, 1.699317107e+00, 1.040604042e+01, 6.223922422e+01, 3.605912102e+02, 1.948691847e+03, 1.068998721e+04];
const QUAD_B: [f64; 7] = [6.248468906e-01, 4.238967583e+00, 2.547280835e+01, 1.510697389e+02, 8.443897382e+02, 4.412885325e+03, 4.172375185e+04];

/// time constant of the parameter glides (attack, sustain, gain, mix, link)
const PARAM_GLIDE_S: f64 = 0.02;
/// a stage's gain at or above this (magnitude) counts as "working"
const ACTIVE_DB: f64 = 0.1;
/// a hit (for the report): the attack stage reaches HIT_H of its full gain (a rise of ~4.7 dB over
/// E2); counted again after it falls under HIT_REARM_H
const HIT_H: f64 = 0.05;
const HIT_REARM_H: f64 = 0.015;
/// below this a follower is exactly 0 (no denormals; the ratios use TINY)
const FLOOR: f64 = 1e-30;
const TINY: f64 = 1e-12;

const P_ATTACK: usize = 0;
const P_SUSTAIN: usize = 1;
const P_GAIN: usize = 2;
const P_MIX: usize = 3;
const P_LINK: usize = 4;

const HELP: &str = "\
Transient shaper (the SPL Transient Designer slot): turns the start of each hit up or down
(`attack`) and what rings after it (`sustain`). No threshold: it reacts to how the level MOVES,
not to how loud it is, so the same hit gets the same treatment at -50 and at -6 dBFS, on a quiet
stem and on a hot bus. Held notes and steady pads pass unchanged at any setting.

attack (dB): gain on a hit's first milliseconds. A hard onset (a rise of 30 dB or more over the
last ~40 ms, e.g. from silence) gets all of it within ~1 ms; it fades with a ~12 ms time constant
(0.44 left at 10 ms, 0.2 at 20 ms, gone by 50 ms). Smaller rises get a share: 24 dB 0.55,
12 dB 0.2, 6 dB 0.05, under 3.4 dB nothing. + = punchier / closer, - = softer / further away.
sustain (dB): gain on what follows a fall. A 24 dB fall gets all of it, peaking ~40 ms after the
fall and fading over ~0.3 s (2 dB of 12 left after 0.5 s); 12 dB half, 6 dB a quarter; a fall
into silence up to 1.9 x. Onsets move the other way (0.62 x for the first ~15 ms after silence,
a third of that at 50 ms, gone by ~0.2 s):
+ = longer ring, more room, ghost notes come up; - = drier, shorter, tighter.
gain (dB): output. mix (%): parallel blend with the input. link (%): 100 = one gain for both
channels from the louder one (a hit on one side does not pull the other; the image stays put),
0 = each channel on its own.

Typical (Zilkov's uses):
  drum bus / beat, more punch: attack=+3..+6 (on a master ~+3..4); check the peaks (`change`).
  ghost notes, room on drums: sustain=+4..+8.
  reverb return that smears hits: attack=-6..-10 (cuts the reverb's own onsets; a dense,
    onset-free return has nothing to cut: that is SPL's behaviour too).
  strummed guitar / beat with too much ring: sustain=-4..-10.
Pushing attack up on a finished mix raises peaks by about the attack value: a limiter after it
will take them back.

Coming from SPL Transient Designer Plus (its knob -> ours, fitted at -6 dBFS):
  Attack 1.5 -> attack 1.4, 3 -> 2.9, 5 -> 5.1, 7.5 -> 7.8, 10 -> 10.9, 12.5 -> 16.7,
    15 -> 24 (SPL's 15 is 25 here); negative the same with a minus.
  Sustain 6 -> sustain 4.4, 12 -> 7.4, 24 -> 16.2 (on dense beats SPL does 10-40 % more than
    that); negative the same with a minus.
  SPL also moves everything that sounds by +0.13 x Sustain (a held tone at Sustain +12 comes out
    1.5 dB louder) and has a static -0.5 dB: add those to `gain` to match its level. SPL is level
    dependent below about -12 dBFS (a hit at -36 dBFS gets 1/20 of what it gets at -6): with
    quiet material it does much less than this module.
  Not modelled: SPL's Limit (on by default in SPL), its side-chain filter.

Report (`did`): attack {active_pct, boost_pct, cut_pct, median_db, p95_db, max_db}: the attack
stage's gain over the run (median and p95 while active, i.e. 0.1 dB or more; boost/cut = share of
the time it lifts or cuts); sustain {...} the same for the sustain stage; boost / cut: the total
gain before mix and output; mean_db: the mean total gain; hits_per_s: how many rises a second set
the attack stage working (a rise of ~5 dB over the last ~40 ms). With link < 100 the louder-moved
channel is reported. hits_per_s near 0 on drums means nothing to shape (a dense, compressed mix):
attack does little there; sustain still works on the gaps.
";

/// Two chains of first-order allpasses: their outputs are 90 degrees apart
/// over the band, so sqrt(a^2 + b^2) is the envelope of the input without ripple.
#[derive(Clone)]
struct Quadrature {
    ca: [f64; 7],
    cb: [f64; 7],
    // state per section: previous input, previous output
    sa: [(f64, f64); 7],
    sb: [(f64, f64); 7],
}

impl Quadrature {
    fn new(sr: f64) -> Self {
        let w0 = (std::f64::consts::PI * QUAD_LO_HZ / sr).tan();
        let coef = |c: f64| {
            let w = w0 * c;
            (1.0 - w) / (1.0 + w)
        };
        Quadrature { ca: QUAD_A.map(coef), cb: QUAD_B.map(coef), sa: [(0.0, 0.0); 7], sb: [(0.0, 0.0); 7] }
    }

    fn reset(&mut self) {
        self.sa = [(0.0, 0.0); 7];
        self.sb = [(0.0, 0.0); 7];
    }

    #[inline]
    fn chain(c: &[f64; 7], s: &mut [(f64, f64); 7], x: f64) -> f64 {
        let mut v = x;
        for k in 0..7 {
            // H(z) = (a - z^-1) / (1 - a z^-1):  y[n] = a (x[n] + y[n-1]) - x[n-1]
            let y = c[k] * (v + s[k].1) - s[k].0;
            s[k].0 = v;
            s[k].1 = flush(y);
            v = y;
        }
        v
    }

    /// envelope of the analytic signal
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let a = Self::chain(&self.ca, &mut self.sa, x);
        let b = Self::chain(&self.cb, &mut self.sb, x);
        (a * a + b * b).sqrt()
    }
}

#[inline]
fn flush(v: f64) -> f64 {
    if v.abs() < FLOOR {
        0.0
    } else {
        v
    }
}

/// One-pole follower with separate attack and release coefficients.
#[inline]
fn follow(y: &mut f64, x: f64, attack: f64, release: f64) -> f64 {
    let c = if x > *y { attack } else { release };
    *y = flush(*y + (x - *y) * c);
    *y
}

/// Per-sample constants.
#[derive(Clone, Copy, Default)]
struct Coefs {
    lvl: f64,
    att_fast: f64,
    att_slow: f64,
    att_rel: f64,
    sus_slow_att: f64,
    sus_slow_rel: f64,
    sus_fast_att: f64,
    sus_fast_rel: f64,
}

/// The four followers of one level (a channel's own, or the linked one).
#[derive(Clone, Copy, Default)]
struct Envelopes {
    e1: f64,
    e2: f64,
    e3: f64,
    e4: f64,
}

impl Envelopes {
    /// (h_a, h_s) for a level
    #[inline]
    fn process(&mut self, level: f64, k: &Coefs) -> (f64, f64) {
        let e1 = follow(&mut self.e1, level, k.att_fast, k.att_rel);
        let e2 = follow(&mut self.e2, level, k.att_slow, k.att_rel);
        let e3 = follow(&mut self.e3, level, k.sus_slow_att, k.sus_slow_rel);
        let e4 = follow(&mut self.e4, level, k.sus_fast_att, k.sus_fast_rel);
        let ha = if e1 > e2 {
            let d = 20.0 * ((e1 + TINY) / (e2 + TINY)).log10();
            ((d - ATT_J0) / ATT_W).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let hs = if e3 != e4 {
            let d = 20.0 * ((e3 + TINY) / (e4 + TINY)).log10();
            (d / SUS_DROP).clamp(-SUS_DIP, SUS_CAP)
        } else {
            0.0
        };
        (ha, hs)
    }
}

pub struct Transient {
    // parameters, real units
    attack_db: f64,
    sustain_db: f64,
    gain_db: f64,
    mix: f64,
    link: f64,
    // prepared state
    sr: f64,
    channels: usize,
    coefs: Coefs,
    attack: Smoother,
    sustain: Smoother,
    gain: Smoother,
    mix_s: Smoother,
    link_s: Smoother,
    quad: Vec<Quadrature>,
    power: Vec<f64>,
    own: Vec<Envelopes>,
    linked: Envelopes,
    // statistics
    att_hist: DbHistogram,
    sus_hist: DbHistogram,
    boost: DbHistogram,
    cut: DbHistogram,
    att_dir: [u64; 2],
    sus_dir: [u64; 2],
    sum_db: f64,
    onsets: u64,
    onset_armed: bool,
    samples: u64,
}

impl Transient {
    pub fn new() -> Self {
        let sm = |v: f64, snap: f64| Smoother::new(v, PARAM_GLIDE_S, 48000.0, snap);
        Transient {
            attack_db: 0.0,
            sustain_db: 0.0,
            gain_db: 0.0,
            mix: 1.0,
            link: 1.0,
            sr: 0.0,
            channels: 0,
            coefs: Coefs::default(),
            attack: sm(0.0, 1e-4),
            sustain: sm(0.0, 1e-4),
            gain: sm(1.0, 1e-6),
            mix_s: sm(1.0, 1e-6),
            link_s: sm(1.0, 1e-6),
            quad: Vec::new(),
            power: Vec::new(),
            own: Vec::new(),
            linked: Envelopes::default(),
            att_hist: DbHistogram::new(0.05, 48.0),
            sus_hist: DbHistogram::new(0.05, 48.0),
            boost: DbHistogram::new(0.05, 48.0),
            cut: DbHistogram::new(0.05, 48.0),
            att_dir: [0; 2],
            sus_dir: [0; 2],
            sum_db: 0.0,
            onsets: 0,
            onset_armed: true,
            samples: 0,
        }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn smoothers(&mut self) -> [(&mut Smoother, f64); 5] {
        let (a, s, g, m, l) = (self.attack_db, self.sustain_db, db_to_lin(self.gain_db), self.mix, self.link);
        [(&mut self.attack, a), (&mut self.sustain, s), (&mut self.gain, g), (&mut self.mix_s, m), (&mut self.link_s, l)]
    }

    fn clear_statistics(&mut self) {
        self.att_hist.reset();
        self.sus_hist.reset();
        self.boost.reset();
        self.cut.reset();
        self.att_dir = [0; 2];
        self.sus_dir = [0; 2];
        self.sum_db = 0.0;
        self.onsets = 0;
        self.onset_armed = true;
        self.samples = 0;
    }
}

impl Default for Transient {
    fn default() -> Self {
        Self::new()
    }
}

fn stage_report(h: &DbHistogram, dir: &[u64; 2], samples: u64) -> Value {
    let r = h.report(ACTIVE_DB);
    let pct = |k: u64| round_to(100.0 * k as f64 / samples.max(1) as f64, 2);
    json!({"active_pct": r.active_pct, "median_db": r.median_db, "p95_db": r.p95_db, "max_db": r.max_db, "boost_pct": pct(dir[0]), "cut_pct": pct(dir[1])})
}

impl Module for Transient {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "transient", name: "Transient", summary: "attack / sustain shaper: lifts or softens hits and their tails, at any level", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("attack", "Attack", "dB", -24.0, 24.0, 0.0, 0.01).help("gain on a hit's first milliseconds: a hard onset (a rise of 30 dB or more, e.g. from silence) gets all of it, a 24 dB rise 0.55, 12 dB 0.2, under 3.4 dB nothing; fades by ~50 ms. + = punchier, - = softer"),
            ParamSpec::float("sustain", "Sustain", "dB", -24.0, 24.0, 0.0, 0.01).help("gain on what follows a fall: a 24 dB fall gets all of it (peak ~40 ms after, fading over ~0.3 s), 12 dB half; onsets move the other way; held notes are left alone. + = longer ring / room, - = drier, tighter"),
            ParamSpec::float("gain", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 100.0, 0.1).help("share of the shaped signal; the rest is the input (parallel)"),
            ParamSpec::float("link", "Stereo Link", "%", 0.0, 100.0, 100.0, 1.0).help("100 = both channels follow the louder one (the image stays put); 0 = each channel on its own"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let ms = |v: f64| tau_coef(v * 0.001, sample_rate);
        self.coefs = Coefs {
            lvl: ms(LVL_MS),
            att_fast: ms(ATT_FAST_MS),
            att_slow: ms(ATT_SLOW_MS),
            att_rel: ms(ATT_REL_MS),
            sus_slow_att: ms(SUS_SLOW_ATT_MS),
            sus_slow_rel: ms(SUS_SLOW_REL_MS),
            sus_fast_att: ms(SUS_FAST_ATT_MS),
            sus_fast_rel: ms(SUS_FAST_REL_MS),
        };
        self.quad = (0..channels).map(|_| Quadrature::new(sample_rate)).collect();
        self.power = vec![0.0; channels];
        self.own = vec![Envelopes::default(); channels];
        for (s, _) in self.smoothers() {
            s.set_time(PARAM_GLIDE_S, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_ATTACK => self.attack_db = value,
            P_SUSTAIN => self.sustain_db = value,
            P_GAIN => self.gain_db = value,
            P_MIX => self.mix = value / 100.0,
            P_LINK => self.link = value / 100.0,
            _ => return,
        }
        let prepared = self.prepared();
        for (s, v) in self.smoothers() {
            s.set_target(v);
            if !prepared {
                s.set_now(v);
            }
        }
    }

    fn reset(&mut self) {
        for (s, v) in self.smoothers() {
            s.set_now(v);
        }
        for q in &mut self.quad {
            q.reset();
        }
        self.power.fill(0.0);
        self.own.fill(Envelopes::default());
        self.linked = Envelopes::default();
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len()).min(2);
        let k = self.coefs;
        for i in 0..n {
            let attack = self.attack.next();
            let sustain = self.sustain.next();
            let gain = self.gain.next();
            let mix = self.mix_s.next();
            let link = self.link_s.next();
            // level per channel and linked
            let mut lvl = [0.0f64; 2];
            let mut louder = 0.0f64;
            for c in 0..nch {
                let x = io[c][i] as f64;
                let env = self.quad[c].process(x).max(x.abs());
                self.power[c] = flush(self.power[c] + (env * env - self.power[c]) * k.lvl);
                lvl[c] = self.power[c].sqrt();
                louder = louder.max(lvl[c]);
            }
            let (ha, hs) = self.linked.process(louder, &k);
            let g_linked = attack * ha + sustain * hs;
            if ha >= HIT_H {
                if self.onset_armed {
                    self.onsets += 1;
                    self.onset_armed = false;
                }
            } else if ha < HIT_REARM_H {
                self.onset_armed = true;
            }
            let (mut ga_rep, mut gs_rep) = (attack * ha, sustain * hs);
            let mut g_report = g_linked;
            for c in 0..nch {
                let (oa, os) = self.own[c].process(lvl[c], &k);
                let g_db = if link >= 1.0 {
                    g_linked
                } else {
                    let own = attack * oa + sustain * os;
                    let g = link * g_linked + (1.0 - link) * own;
                    if c == 0 || g.abs() > g_report.abs() {
                        g_report = g;
                        ga_rep = link * attack * ha + (1.0 - link) * attack * oa;
                        gs_rep = link * sustain * hs + (1.0 - link) * sustain * os;
                    }
                    g
                };
                let x = io[c][i] as f64;
                let mut y = if g_db == 0.0 { x } else { x * db_to_lin(g_db) };
                if mix < 1.0 {
                    y = x + (y - x) * mix;
                }
                if gain != 1.0 {
                    y *= gain;
                }
                io[c][i] = y as f32;
            }
            // statistics: the shaped gain (before mix and output)
            self.att_hist.push(ga_rep.abs());
            self.sus_hist.push(gs_rep.abs());
            if ga_rep.abs() >= ACTIVE_DB {
                self.att_dir[(ga_rep < 0.0) as usize] += 1;
            }
            if gs_rep.abs() >= ACTIVE_DB {
                self.sus_dir[(gs_rep < 0.0) as usize] += 1;
            }
            if g_report > 0.0 {
                self.boost.push(g_report);
                self.cut.push(0.0);
            } else {
                self.boost.push(0.0);
                self.cut.push(-g_report);
            }
            self.sum_db += g_report;
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let seconds = self.samples as f64 / self.sr.max(1.0);
        let b = self.boost.report(ACTIVE_DB);
        let c = self.cut.report(ACTIVE_DB);
        json!({
            "attack": stage_report(&self.att_hist, &self.att_dir, self.samples),
            "sustain": stage_report(&self.sus_hist, &self.sus_dir, self.samples),
            "boost": {"active_pct": b.active_pct, "median_db": b.median_db, "p95_db": b.p95_db, "max_db": b.max_db},
            "cut": {"active_pct": c.active_pct, "median_db": c.median_db, "p95_db": c.p95_db, "max_db": c.max_db},
            "mean_db": round_to(self.sum_db / self.samples.max(1) as f64, 3),
            "hits_per_s": if seconds > 0.0 { round_to(self.onsets as f64 / seconds, 2) } else { 0.0 },
        })
    }
}
