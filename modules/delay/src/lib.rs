//! Pult Delay: slapback and tempo delay (the ReaDelay slot of the song chains).
//!
//! Signal flow per sample (two lines, L and R; NOTES.md has the ReaDelay measurements):
//!
//! ```text
//! in L,R --width matrix--> + --clamp--> line L/R (own time) --read (crossfade on a time change)-->
//!                          ^                                         filters (HP -> LP, or HP + LP)
//!                          |                                                   |
//!                          +-- feedback * ((1 - cross) * own + cross * other) -+--> balance -> * wet --+
//! in L,R -------------------------------------------------------------------------> * dry ----------+--> * out
//! ```
//!
//! Everything in the loop is linear, as in ReaDelay: with the measured delay rounding and filter
//! design the two null (NOTES.md, A/B table).
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::biquad::{Biquad, Coefs};
use pult_dsp::smooth::Smoother;
use pult_dsp::util::{db_to_lin, pow_to_db, round_to, DB_FLOOR};
use serde_json::{json, Value};

/// longest delay time (ms); the lines are allocated for it in `prepare`
pub const MAX_TIME_MS: f64 = 4000.0;
const MIN_TIME_MS: f64 = 1.0;
/// a time change crossfades from the old read position to the new one over this long
pub const XFADE_S: f64 = 0.03;
/// time constant of the gain / feedback / width / balance / filter glides
const PARAM_GLIDE_S: f64 = 0.02;
/// ReaDelay's filters: RBJ cookbook sections with this Q (measured, NOTES.md)
pub const FILTER_Q: f64 = 1.0;
/// Lowpass at (or above) this is off, as in ReaDelay
pub const LP_OFF_HZ: f64 = 20000.0;
/// Hipass at (or below) this is off, as in ReaDelay (0 and 1 Hz are off, 1.5 Hz is a filter)
pub const HP_OFF_HZ: f64 = 1.0;
/// `wet` at its minimum is off (silence), not -60 dB
pub const WET_OFF_DB: f64 = -60.0;
/// safety net: the line input never leaves +-16 (+24 dBFS); only a runaway loop gets there
const LOOP_LIMIT: f64 = 16.0;
/// -60 dB: the level under which a repeat counts as gone (report)
const GONE_DB: f64 = -60.0;
/// the tail check: what is still in the lines would come out above this (-60 dBFS)
const QUIET: f64 = 1e-3;
/// the loop gain (feedback x the filters' peak) never goes above this: the effective feedback is
/// limited to it, so the loop cannot run away (ReaDelay's would)
pub const MAX_LOOP_GAIN_DB: f64 = -0.2;

const P_LEFT: usize = 0;
const P_RIGHT: usize = 1;
const P_FEEDBACK: usize = 2;
const P_CROSS: usize = 3;
const P_WIDTH: usize = 4;
const P_HP: usize = 5;
const P_LP: usize = 6;
const P_BALANCE: usize = 7;
const P_WET: usize = 8;
const P_DRY: usize = 9;
const P_OUT: usize = 10;

const HELP: &str = "\
Slapback and tempo delay: two lines (left and right), each with its own time, a feedback loop
with high-pass and low-pass filters inside it (every repeat darker and thinner than the one
before), and the delayed signal mixed under the dry one. Replaces REAPER's ReaDelay in the song
chains and nulls against it (-155 dB, float precision, on the chains' settings: NOTES.md).

Parameters:
  left, right   delay time of each line, ms (1..4000, 0.01 steps). Whole samples, nearest.
  feedback      % of each line's filtered output that goes back into the lines (0 = one repeat).
                Limited so that a repeat is never louder than the one before: the loop gain
                (feedback x the filters' peak; RBJ Q 1 filters peak by up to ~+1.3 dB, more
                for close corners) stays at or under -0.2 dB. With the defaults' filters that
                is 84.35 %, with hp=1000 lp=2000 about 75 %; the report says what was used.
                ReaDelay has no such limit (its feedback goes to +6 dB and runs away).
  cross         % of that feedback sent to the OTHER line (0 = each line repeats on itself,
                100 = ping-pong: the repeats alternate sides, 50 = the loop is mono).
  width         % what goes INTO the lines: 100 = left input -> left line, right -> right;
                0 = both lines get the mono sum (L + R) / 2; -100 = swapped.
  hp, lp        Hz, the filters on the delayed signal, inside the loop (RBJ, Q 1, as ReaDelay).
                hp 0 (or 1) = off, lp 20000 = off. lp below hp = the two in parallel (a band
                reject), as ReaDelay does.
  balance       % on the delayed signal: -100 keeps only the left line, +100 only the right;
                in between the far side goes down linearly, the near side stays (ReaDelay Pan).
  wet           dB, level of the delayed signal (-60 = off).
  dry           on / off: the input passes at unity (on for an insert, off on a send).
  out           dB, output gain of everything.

Typical (the chains):
  slaps behind a lead, on an insert:  left=95 right=125 feedback=0 width=0 hp=300 lp=5000
      wet=-18 dry=on   (the defaults). On a send at -18 dB: wet=0 dry=off, and the send level.
  1/4 note at 140 BPM: left=428.57 right=428.57 feedback=30 width=100 hp=300 lp=5000.

Note values (ms = 60000 / BPM x beats): 1/4 = 60000/BPM, 1/8 = 30000/BPM,
  dotted 1/8 = 45000/BPM, 1/2 = 120000/BPM, triplet 1/8 = 20000/BPM.
          BPM    1/4      1/8     dotted 1/8
          90   666.67   333.33   500.00
         100   600.00   300.00   450.00
         115   521.74   260.87   391.30
         120   500.00   250.00   375.00
         140   428.57   214.29   321.43

Mapping from ReaDelay (one tap; its values as displayed):
  Length (time) T ms + Length (musical) M  ->  left = right = T + M x 30000 / BPM (M is in eighths)
  Feedback F dB          ->  feedback = 100 x 10^(F/20) %   (-14 dB = 19.95 %, -inf = 0)
  Lowpass, Hipass        ->  lp, hp as they are (lp 20000 / hp 0 = off in both)
  Stereo width w         ->  width = 100 w, cross = 50 (1 - w)   (ReaDelay's width acts inside its
                             loop; with feedback 0 cross does not matter)
  Pan p                  ->  balance = 100 p
  Wet W dB, Volume V dB  ->  wet = W + V;   Dry -inf -> dry=off, Dry 0 -> dry=on
  Resolution             ->  none (24 bits = ReaDelay's default, no effect)
  The 95/125 slap rig (two instances, width 0, pans -1/+1): left=95 right=125 width=0 cross=0.
  Several taps with different filters or feedback: one Pult Delay per tap.

One channel (a mono file without --stereo): both lines get the input and the output is the
AVERAGE of the two sides, i.e. what the stereo version gives as (L + R) / 2. The slaps on a mono
file are therefore dry + wet x (slap 95 + slap 125) / 2. The report says `channels`.

Time changes do not click: the line crossfades from the old time to the new one over 30 ms (no
pitch bend). Filter and level changes glide over ~20 ms. Nothing is reallocated while running;
the latency is 0.

Report (`did`):
  left, right {ms, samples}: the times in use (samples at this rate).
  wet_vs_input_db: level of the delayed signal (after wet and balance) against the input over the
    run: with wet -18 on the user's takes it reads -17.2..-18.6 (the 300 Hz - 5 kHz band carries
    most of a voice); well above -10 means the delay is louder than intended.
  feedback_used, feedback_limited: the feedback actually applied (%) and whether the limit above
    cut it down from the setting.
  loop_gain_db: the strongest gain per repeat (feedback used x the filters' peak), <= -0.2.
  repeats_above_60db: how many repeats are louder than -60 dB re the input;
  tail_s: how long after the input stops the repeats last above -60 dB: render with --tail at
    least this.
  tail_cut: true when what is still in the lines at the end of the run would come out above
    -60 dBFS: the render cut the tail off (use --tail). Live, it is true while the delay plays.
  loop_clamped_pct: % of samples where the loop's last safety net (+24 dBFS) acted: 0 unless the
    input itself is far over full scale.";

/// Delay in whole samples for a time in ms, as ReaDelay rounds it: the nearest sample of the
/// time AS ITS f32 SLIDER HOLDS IT (0..1 = 0..10 s). This only matters at exact half samples
/// (44.1 kHz: 95 ms -> 4189, 5 ms -> 221; NOTES.md).
pub fn samples_for(ms: f64, sr: f64) -> usize {
    let held = ((ms / 10000.0) as f32) as f64 * 10000.0;
    (held * 0.001 * sr).round().max(1.0) as usize
}

#[inline]
fn blend(a: f64, b: f64, m: f64) -> f64 {
    if m == 0.0 {
        a
    } else if m == 1.0 {
        b
    } else {
        a + m * (b - a)
    }
}

/// One delay line with a crossfading read position.
struct Line {
    buf: Vec<f64>,
    pos: usize,
    /// read distance in use
    cur: usize,
    /// read distance being faded in (== cur when not fading)
    next: usize,
    fade: f64,
    /// where the time parameter wants the line
    target: usize,
}

impl Line {
    fn new(capacity: usize) -> Self {
        Line { buf: vec![0.0; capacity + 1], pos: 0, cur: 1, next: 1, fade: 0.0, target: 1 }
    }

    fn jump(&mut self, d: usize) {
        let d = d.clamp(1, self.buf.len() - 1);
        self.cur = d;
        self.next = d;
        self.target = d;
        self.fade = 0.0;
    }

    fn set_target(&mut self, d: usize) {
        self.target = d.clamp(1, self.buf.len() - 1);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    #[inline]
    fn at(&self, d: usize) -> f64 {
        let n = self.buf.len();
        self.buf[(self.pos + n - d) % n]
    }

    /// The delayed sample for this tick (before `write`).
    #[inline]
    fn read(&mut self, step: f64) -> f64 {
        if self.cur == self.next {
            if self.target == self.cur {
                return self.at(self.cur);
            }
            self.next = self.target;
            self.fade = 0.0;
        }
        self.fade += step;
        if self.fade >= 1.0 {
            self.cur = self.next;
            self.fade = 0.0;
            return self.at(self.cur);
        }
        let (a, b) = (self.at(self.cur), self.at(self.next));
        a + self.fade * (b - a)
    }

    #[inline]
    fn write(&mut self, u: f64) {
        self.buf[self.pos] = u;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
    }
}

/// The filters of one line: HP, LP after it (series), LP on the line itself (parallel).
#[derive(Clone, Copy, Default)]
struct LineFilters {
    hp: Biquad,
    lp_series: Biquad,
    lp_parallel: Biquad,
}

#[derive(Clone, Copy)]
struct FilterCoefs {
    hp: Coefs,
    lp: Coefs,
}

pub struct Delay {
    // parameters, real units
    left_ms: f64,
    right_ms: f64,
    feedback: f64,
    cross: f64,
    width: f64,
    hp_hz: f64,
    lp_hz: f64,
    balance: f64,
    wet_db: f64,
    dry: bool,
    out_db: f64,
    // prepared state
    sr: f64,
    channels: usize,
    lines: Vec<Line>,
    filters: [LineFilters; 2],
    coefs: FilterCoefs,
    xfade_step: f64,
    fb_s: Smoother,
    cross_s: Smoother,
    width_s: Smoother,
    balance_s: Smoother,
    wet_s: Smoother,
    dry_s: Smoother,
    out_s: Smoother,
    /// ln(Hz) of the filters' corners (glide in the log domain)
    hp_log: Smoother,
    lp_log: Smoother,
    /// 0 = that filter is out of the path, 1 = in
    hp_on: Smoother,
    lp_on: Smoother,
    /// 0 = series (HP -> LP), 1 = parallel (HP + LP, when lp < hp)
    parallel: Smoother,
    // statistics
    samples: u64,
    in_energy: f64,
    wet_energy: f64,
    clamped: u64,
    /// the filters' peak magnitude at the target settings, and the feedback actually used (0..1)
    peak: f64,
    fb_used: f64,
}

impl Delay {
    pub fn new() -> Self {
        let s = |v: f64, snap: f64| Smoother::new(v, PARAM_GLIDE_S, 48000.0, snap);
        Delay {
            left_ms: 95.0,
            right_ms: 125.0,
            feedback: 0.0,
            cross: 0.0,
            width: 0.0,
            hp_hz: 300.0,
            lp_hz: 5000.0,
            balance: 0.0,
            wet_db: -18.0,
            dry: true,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            lines: Vec::new(),
            filters: [LineFilters::default(); 2],
            coefs: FilterCoefs { hp: Coefs::IDENTITY, lp: Coefs::IDENTITY },
            xfade_step: 1.0,
            fb_s: s(0.0, 1e-7),
            cross_s: s(0.0, 1e-7),
            width_s: s(0.0, 1e-7),
            balance_s: s(0.0, 1e-7),
            wet_s: s(0.0, 1e-7),
            dry_s: s(1.0, 1e-7),
            out_s: s(1.0, 1e-7),
            hp_log: s(300f64.ln(), 1e-6),
            lp_log: s(5000f64.ln(), 1e-6),
            hp_on: s(1.0, 1e-6),
            lp_on: s(1.0, 1e-6),
            parallel: s(0.0, 1e-6),
            samples: 0,
            in_energy: 0.0,
            wet_energy: 0.0,
            clamped: 0,
            peak: 1.0,
            fb_used: 0.0,
        }
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn hp_active(&self) -> bool {
        self.hp_hz > HP_OFF_HZ
    }

    fn lp_active(&self) -> bool {
        self.lp_hz < LP_OFF_HZ
    }

    fn wet_lin(&self) -> f64 {
        if self.wet_db <= WET_OFF_DB {
            0.0
        } else {
            db_to_lin(self.wet_db)
        }
    }

    fn line_ms(&self, c: usize) -> f64 {
        if c == 0 {
            self.left_ms
        } else {
            self.right_ms
        }
    }

    /// Targets of every smoother from the parameters; `now`: jump there (before audio, reset).
    fn update_targets(&mut self, now: bool) {
        let hp_on = self.hp_active();
        let lp_on = self.lp_active();
        let parallel = hp_on && lp_on && self.lp_hz < self.hp_hz;
        self.fb_used = (self.feedback / 100.0).min(db_to_lin(MAX_LOOP_GAIN_DB) / self.peak);
        let targets = [
            (&mut self.fb_s, self.fb_used),
            (&mut self.cross_s, self.cross / 100.0),
            (&mut self.width_s, self.width / 100.0),
            (&mut self.balance_s, self.balance / 100.0),
            (&mut self.dry_s, if self.dry { 1.0 } else { 0.0 }),
            (&mut self.out_s, db_to_lin(self.out_db)),
            (&mut self.parallel, if parallel { 1.0 } else { 0.0 }),
        ];
        for (s, v) in targets {
            if now {
                s.set_now(v);
            } else {
                s.set_target(v);
            }
        }
        let wet = self.wet_lin();
        if now { self.wet_s.set_now(wet) } else { self.wet_s.set_target(wet) }
        // a filter that is switched on starts at its corner (no glide from wherever it was);
        // one that is switched off keeps its corner, so its fade-out is clean
        for (on, active, log, hz) in [(&mut self.hp_on, hp_on, &mut self.hp_log, self.hp_hz), (&mut self.lp_on, lp_on, &mut self.lp_log, self.lp_hz)] {
            let was_off = on.target() == 0.0 && on.value() == 0.0;
            if active {
                if now || was_off {
                    log.set_now(hz.ln());
                } else {
                    log.set_target(hz.ln());
                }
            }
            let v = if active { 1.0 } else { 0.0 };
            if now { on.set_now(v) } else { on.set_target(v) }
        }
        // always: a filter switched on above jumped to its corner and must be designed there
        // now (process only redesigns while a corner glides)
        self.design_filters();
    }

    fn update_times(&mut self, now: bool) {
        if !self.prepared() {
            return;
        }
        for c in 0..2 {
            let d = samples_for(self.line_ms(c), self.sr);
            if now {
                self.lines[c].jump(d);
            } else {
                self.lines[c].set_target(d);
            }
        }
    }

    fn design_filters(&mut self) {
        if !self.prepared() {
            return;
        }
        self.coefs = FilterCoefs {
            hp: Coefs::highpass(self.hp_log.value().exp(), FILTER_Q, self.sr),
            lp: Coefs::lowpass(self.lp_log.value().exp(), FILTER_Q, self.sr),
        };
    }

    /// The filters' combined magnitude at `f` (current settings, as they will be at rest).
    fn filter_gain(&self, f: f64) -> f64 {
        let h = Coefs::highpass(self.hp_hz, FILTER_Q, self.sr);
        let l = Coefs::lowpass(self.lp_hz, FILTER_Q, self.sr);
        // (magnitude, phase) -> complex
        let resp = |c: &Coefs| {
            let (m, p) = c.response(f, self.sr);
            (m * p.cos(), m * p.sin())
        };
        let one = (1.0, 0.0);
        let hp = if self.hp_active() { resp(&h) } else { one };
        let lp = if self.lp_active() { resp(&l) } else { one };
        let (re, im) = if self.hp_active() && self.lp_active() && self.lp_hz < self.hp_hz {
            (hp.0 + lp.0, hp.1 + lp.1)
        } else {
            (hp.0 * lp.0 - hp.1 * lp.1, hp.0 * lp.1 + hp.1 * lp.0)
        };
        (re * re + im * im).sqrt()
    }

    /// Peak of the filters' magnitude over 0.5 Hz .. Nyquist: a log grid, then a golden-section
    /// refinement around the best point (the lowest high-pass, 1.5 Hz, peaks near 2 Hz).
    fn filter_peak(&self) -> f64 {
        const N: usize = 800;
        let (lo, hi) = (0.5f64.ln(), (self.sr * 0.4999).ln());
        let at = |i: usize| lo + (hi - lo) * i as f64 / N as f64;
        let g = |l: f64| self.filter_gain(l.exp());
        let best = (0..=N).max_by(|a, b| g(at(*a)).total_cmp(&g(at(*b)))).unwrap_or(0);
        let (mut a, mut b) = (at(best.saturating_sub(1)), at((best + 1).min(N)));
        let r = (5f64.sqrt() - 1.0) / 2.0;
        for _ in 0..40 {
            let (c, d) = (b - r * (b - a), a + r * (b - a));
            if g(c) > g(d) {
                b = d;
            } else {
                a = c;
            }
        }
        g(0.5 * (a + b)).max(g(at(best)))
    }

    fn update_peak(&mut self) {
        if self.prepared() {
            self.peak = self.filter_peak();
        }
    }

    /// Largest magnitude still in the lines that has yet to be read (what the delay would still
    /// play if the input stopped now).
    fn pending_peak(&self) -> f64 {
        let mut m = 0.0f64;
        for l in &self.lines {
            let n = l.buf.len();
            let d = l.cur.max(l.next);
            for k in 1..=d {
                m = m.max(l.buf[(l.pos + n - k) % n].abs());
            }
        }
        m
    }

    fn clear_statistics(&mut self) {
        self.samples = 0;
        self.in_energy = 0.0;
        self.wet_energy = 0.0;
        self.clamped = 0;
    }
}

impl Default for Delay {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Delay {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "delay", name: "Delay", summary: "slapback and tempo delay: two lines, feedback with filters in the loop (ReaDelay)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("left", "Left Time", "ms", MIN_TIME_MS, MAX_TIME_MS, 95.0, 0.01).help("delay time of the left line (1/4 note = 60000 / BPM)"),
            ParamSpec::float("right", "Right Time", "ms", MIN_TIME_MS, MAX_TIME_MS, 125.0, 0.01).help("delay time of the right line"),
            ParamSpec::float("feedback", "Feedback", "%", 0.0, 100.0, 0.0, 0.01).help("share of the filtered repeats fed back (0 = a single repeat; ReaDelay dB: 100 x 10^(dB/20)); limited so the loop gain stays <= -0.2 dB"),
            ParamSpec::float("cross", "Cross Feedback", "%", 0.0, 100.0, 0.0, 0.1).help("share of the feedback sent to the other line: 0 = each on itself, 100 = ping-pong"),
            ParamSpec::float("width", "Width", "%", -100.0, 100.0, 0.0, 0.1).help("input into the lines: 100 = L->left, R->right; 0 = mono sum into both; -100 = swapped"),
            ParamSpec::float("hp", "High-pass", "Hz", 0.0, 20000.0, 300.0, 1.0).help("high-pass in the loop (RBJ, Q 1); 0 = off"),
            ParamSpec::float("lp", "Low-pass", "Hz", 20.0, 20000.0, 5000.0, 1.0).help("low-pass in the loop (RBJ, Q 1); 20000 = off"),
            ParamSpec::float("balance", "Balance", "%", -100.0, 100.0, 0.0, 0.1).help("balance of the delayed signal: -100 = left line only, +100 = right only"),
            ParamSpec::float("wet", "Wet Level", "dB", WET_OFF_DB, 12.0, -18.0, 0.01).help("level of the delayed signal; -60 = off"),
            ParamSpec::boolean("dry", "Dry", true).help("pass the input at unity (on for an insert, off on a send)"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let capacity = samples_for(MAX_TIME_MS, sample_rate) + 1;
        self.lines = (0..2).map(|_| Line::new(capacity)).collect();
        self.xfade_step = 1.0 / (XFADE_S * sample_rate);
        for s in [&mut self.fb_s, &mut self.cross_s, &mut self.width_s, &mut self.balance_s, &mut self.wet_s, &mut self.dry_s, &mut self.out_s, &mut self.hp_log, &mut self.lp_log, &mut self.hp_on, &mut self.lp_on, &mut self.parallel] {
            s.set_time(PARAM_GLIDE_S, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_LEFT => self.left_ms = value,
            P_RIGHT => self.right_ms = value,
            P_FEEDBACK => self.feedback = value,
            P_CROSS => self.cross = value,
            P_WIDTH => self.width = value,
            P_HP => self.hp_hz = value,
            P_LP => self.lp_hz = value,
            P_BALANCE => self.balance = value,
            P_WET => self.wet_db = value,
            P_DRY => self.dry = value >= 0.5,
            P_OUT => self.out_db = value,
            _ => return,
        }
        let now = !self.prepared();
        match index {
            P_LEFT | P_RIGHT => self.update_times(now),
            P_HP | P_LP => {
                // the feedback limit depends on the filters (a scan of their response: only here)
                self.update_peak();
                self.update_targets(now);
            }
            _ => self.update_targets(now),
        }
    }

    fn reset(&mut self) {
        self.update_peak();
        self.update_targets(true);
        self.update_times(true);
        for l in self.lines.iter_mut() {
            l.clear();
        }
        self.filters = [LineFilters::default(); 2];
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let mono = self.channels.min(io.len()) == 1;
        let step = self.xfade_step;
        for i in 0..n {
            let fb = self.fb_s.next();
            let cross = self.cross_s.next();
            let width = self.width_s.next();
            let balance = self.balance_s.next();
            let wet = self.wet_s.next();
            let dry = self.dry_s.next();
            let out = self.out_s.next();
            let hp_on = self.hp_on.next();
            let lp_on = self.lp_on.next();
            let parallel = self.parallel.next();
            if !self.hp_log.is_settled() || !self.lp_log.is_settled() {
                self.hp_log.next();
                self.lp_log.next();
                self.design_filters();
            }
            let xl = io[0][i] as f64;
            let xr = if mono { xl } else { io[1][i] as f64 };
            // into the lines
            let (a, b) = ((1.0 + width) * 0.5, (1.0 - width) * 0.5);
            let inp = [a * xl + b * xr, b * xl + a * xr];
            // out of the lines, through the filters
            let mut o = [0.0f64; 2];
            for c in 0..2 {
                let r = self.lines[c].read(step);
                let f = &mut self.filters[c];
                let h = f.hp.process(&self.coefs.hp, r);
                let hp_stage = blend(r, h, hp_on);
                let ls = f.lp_series.process(&self.coefs.lp, hp_stage);
                let series = blend(hp_stage, ls, lp_on);
                let lpar = f.lp_parallel.process(&self.coefs.lp, r);
                o[c] = blend(series, h + lpar, parallel);
            }
            // back into the lines
            for c in 0..2 {
                let back = if cross == 0.0 { o[c] } else { (1.0 - cross) * o[c] + cross * o[1 - c] };
                let mut u = inp[c] + fb * back;
                if u.abs() > LOOP_LIMIT {
                    u = LOOP_LIMIT.copysign(u);
                    self.clamped += 1;
                }
                self.lines[c].write(u);
            }
            // out
            let gl = (1.0 - balance).min(1.0);
            let gr = (1.0 + balance).min(1.0);
            let (wl, wr) = (wet * gl * o[0], wet * gr * o[1]);
            if mono {
                let w = 0.5 * (wl + wr);
                io[0][i] = ((dry * xl + w) * out) as f32;
                self.in_energy += xl * xl;
                self.wet_energy += w * w;
            } else {
                io[0][i] = ((dry * xl + wl) * out) as f32;
                io[1][i] = ((dry * xr + wr) * out) as f32;
                self.in_energy += xl * xl + xr * xr;
                self.wet_energy += wl * wl + wr * wr;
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
        let line = |c: usize| {
            let d = self.lines[c].target;
            json!({ "ms": round_to(d as f64 / self.sr * 1000.0, 3), "samples": d })
        };
        // the loop: feedback used x the filters' peak per pass (the cross matrix keeps the larger
        // eigenvalue at the feedback); the first repeat: wet x the filters' peak
        let peak = self.peak;
        let fb = self.fb_used;
        let loop_gain = fb * peak;
        // balance always leaves one side at unity
        let first = self.wet_lin() * peak;
        let gone = db_to_lin(GONE_DB);
        let longest_s = self.left_ms.max(self.right_ms) / 1000.0;
        let (repeats, tail_s) = if first <= gone {
            (json!(0), json!(0.0))
        } else if fb == 0.0 {
            (json!(1), json!(round_to(longest_s, 3)))
        } else if loop_gain >= 1.0 {
            (Value::Null, Value::Null)
        } else {
            let k = 1 + ((first / gone).ln() / (1.0 / loop_gain).ln()).floor() as u64;
            (json!(k), json!(round_to(k as f64 * longest_s, 3)))
        };
        // what is still in the lines would come out above -60 dBFS: the run ended too early
        let tail_cut = self.samples > 0 && self.wet_lin() * peak * self.pending_peak() > QUIET;
        json!({
            "channels": if self.channels == 1 { "mono: both lines, output = their average" } else { "stereo" },
            "left": line(0),
            "right": line(1),
            "feedback_used": round_to(100.0 * fb, 2),
            "feedback_limited": fb < self.feedback / 100.0,
            "wet_vs_input_db": if self.in_energy > 0.0 && self.wet_energy > 0.0 { round_to(pow_to_db(self.wet_energy / self.in_energy), 2) } else { DB_FLOOR },
            "loop_gain_db": if loop_gain > 0.0 { round_to(20.0 * loop_gain.log10(), 2) } else { DB_FLOOR },
            "repeats_above_60db": repeats,
            "tail_s": tail_s,
            "tail_cut": tail_cut,
            "loop_clamped_pct": if self.samples > 0 { round_to(100.0 * self.clamped as f64 / self.samples as f64, 3) } else { 0.0 },
        })
    }
}
