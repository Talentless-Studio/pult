//! Pult Stereo: mid / side levels, width, a side low cut (bass to mono), listen, balance.
//! A utility: exact matrix math, no latency, no colour. The width law is Ozone 11 Imager's
//! (single band), as measured (`NOTES.md`, `tools/probe_imager.py`).
//!
//! Signal flow per sample (two channels, M = (L + R) / 2, S = (L - R) / 2):
//!
//! ```text
//! L, R --[ gm, gs as a 2x2 matrix on L/R ]--> L1 = M gm + S gs, R1 = M gm - S gs
//!          gm = mid gain x width's mid factor, gs = side gain x width's side factor
//!      --[ side cut: L1 -= gs w (S - hp(S)), R1 += gs w (S - hp(S)) ]
//!          hp = Butterworth high-pass of the slope (minimum phase), w = 0..1 (on / off glide)
//!      --[ listen: stereo / mid / side, crossfaded ]--[ balance (REAPER's stereo balance) ]--> out
//! ```
//!
//! Every gain and weight glides (one pole, 20 ms), so automation (`pult mix`: `auto stereo.mid`,
//! `.side`, `.width`) and switches do not click. At the defaults the matrix is exactly
//! [[1, 0], [0, 1]] and every other stage is skipped: the output is the input, bit for bit.
//! One channel: it is the mid (S = 0): `mid` and the width's mid factor act, side settings,
//! the side cut and balance do nothing, `listen=side` is silence.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::smooth::Smoother;
use pult_dsp::util::{db_to_lin, pow_to_db, round_to, DB_FLOOR};
use serde_json::{json, Value};

mod sidecut;
pub use sidecut::{SideCut, PHASES, SLOPES};

const P_MID: usize = 0;
const P_SIDE: usize = 1;
const P_WIDTH: usize = 2;
const P_SIDE_CUT: usize = 3;
const P_SIDE_SLOPE: usize = 4;
const P_SIDE_PHASE: usize = 5;
const P_LISTEN: usize = 6;
const P_BALANCE: usize = 7;

/// bottom of the `mid` / `side` range: the part is muted
pub const OFF_DB: f64 = -60.0;
/// bottom of the `side_cut` range: no cut
pub const CUT_OFF_HZ: f64 = 20.0;
pub const CUT_MAX_HZ: f64 = 1000.0;
/// time constant of every glide (gains, cut frequency, crossfades)
pub const GLIDE_S: f64 = 0.02;
const SLOPE_DEFAULT: usize = 1;
pub const LISTENS: [&str; 3] = ["stereo", "mid", "side"];

/// The width law: (mid factor, side factor) for `width` in % (100 = unchanged).
/// Ozone 11 Imager, single band, Width w = width - 100 (its -100..+100), as measured
/// (NOTES.md, "Width law").
pub fn width_gains(width: f64) -> (f64, f64) {
    (1.0, width / 100.0)
}

const HELP: &str = "\
Stereo utility: the level of the mid (L+R)/2 and of the side (L-R)/2, the width, a low cut on
the side only (bass to mono), listening to the mid or the side alone, and balance. Exact matrix
arithmetic, no latency, no colour: at the defaults the output is the input bit for bit. Replaces
Ozone 11 Imager's single-band Width (the same law: measured, it keeps the mid and scales the
side; ours nulls against it to float rounding) and an M/S level tool (MSED and the like).

Parameters
  mid, side   dB, -60..+12; -60 = off (muted). side=-60 is mono; mid=-60 leaves only what
              differs between left and right (a hall return without its centre). Both moved by
              the same amount = an output trim.
  width       %, 0..200; 100 = unchanged. The side times width/100, the mid untouched: Ozone 11
              Imager's Width (-100..+100) + 100. 0 = mono, 50 = side -6 dB, 150 = +3.5 dB,
              200 = +6 dB. width and side multiply (width=150 is side=+3.52).
  side_cut    Hz, 20 (= off) .. 1000: high-pass on the side only; below it the signal becomes
              mono (bass to mono; an old recording's smeared low end).
  side_slope  12 / 24 (default) / 48 dB/oct.
  side_phase  minimum (default): Butterworth on the side, -3 dB at side_cut; the mid is not
              touched (bit for bit), but the side alone turns in phase above the cut, so a
              source panned hard left also sounds on the right there: at 2 / 4 / 10 x side_cut
              it reaches the right at -8 / -15 / -23 dB (12 dB/oct), -1.8 / -9 / -18 dB (24),
              +12 / -2.5 / -12 dB (48: steep cuts smear the most). That is what an EQ's side
              low cut does (Pro-Q in M/S, Zilkov's practice).
              matched: Linkwitz-Riley on the side (-6 dB at side_cut) and the same phase turn on
              the mid (its all-pass twin: the mid's level does not move at any frequency), so
              above the cut the image stays where it was: hard left reaches the right at -19 /
              -31 / -54 dB at 2 x side_cut (12 / 24 / 48), the part that is meant to go mono.
              Use matched for bass to mono on a mix, a beat or a minus with panned instruments.
              Its cost: the all-pass turns the bass against its own harmonics, so peaks move:
              on a mastered minus (peaks -1.5 dBFS) matched at 80-150 Hz raised them by up to
              2.7 dB (to +1 dBFS), minimum by at most 0.6 dB. Keep a limiter after it.
  listen      stereo / mid / side: the processed mid, or the processed side, alone on both
              speakers (to hear what a setting does; Zilkov splits an old record into mid and
              side and listens to each).
  balance     %, -100..+100: REAPER's stereo balance after everything else (the far side falls
              linearly, the near side stays at unity; the same law as `pult mix` pan).

Every gain, the cut (on/off, frequency, slope, phase), listen and balance glide (one pole,
20 ms): automate mid, side and width in `pult mix` (`auto stereo.side 61:0 62:2.5`) without
clicks. Settings made before audio starts apply at once.

One channel (a mono file without --stereo): it is the mid. mid and listen=mid act; side,
width, the side cut and balance do nothing; listen=side is silence.

Cases (Zilkov's)
  keys / piano wider only where the mix gets wide: automate side (or width) up 2-3 dB in those
    sections; solo it would sound too wide, in the full mix it opens.
  a hard-panned guitar pair in a solo: automate mid up 2-3 dB there (the phantom centre they
    share grows: the band sounds bigger).
  an old stereo record with smeared lows: side_cut=120..200 side_slope=12, perhaps side -1..-2
    dB; compare listen=side before and after.
  a hall return for a mono instrument (the hall too centred): mid=-6..-12 (or -60) on the
    return, so the hall sits at the sides.
  bass to mono on a beat or a minus: side_cut=100..150 side_slope=24 side_phase=matched.
  doubles that stick out in stereo against the lead (Lil Krain): `pult mix` reports per track
    how its balance against the lead moves in mono and gives the width for the end of its
    chain (`fold.line`, e.g. stereo width=29 on a doubles bus); `pult check` the same for a
    vocal stem against the beat.

Report (`did`)
  in / out: mid_db, side_db (RMS, dBFS), side_vs_mid_db (the width in dB: the side's level
  against the mid's; a stereo minus measured -5..-13), correlation (left against right: 1 =
  mono, 0 = unrelated, below 0 = out of phase). width_change_db = out minus in side_vs_mid_db.
  side_cut: active_pct, side_change_db (what the cut did to the side's level) or null when it
  never ran. listen. One channel: the side values are null.
  Warning signs: out.correlation near 0 or negative (the mix thins out or collapses in mono; a
  width above ~150 on a full mix can do it); side_change_db of several dB on a mix (the cut is
  taking more than the lows: lower side_cut).";

/// Sums behind the report (one channel: only `ll` is used).
#[derive(Clone, Copy, Default)]
struct Sums {
    ll: f64,
    rr: f64,
    lr: f64,
}

impl Sums {
    #[inline]
    fn push(&mut self, l: f64, r: f64) {
        self.ll += l * l;
        self.rr += r * r;
        self.lr += l * r;
    }

    fn json(&self, n: u64, channels: usize) -> Value {
        let n = n.max(1) as f64;
        let db = |p: f64| if p <= 0.0 { Value::Null } else { let d = pow_to_db(p / n); if d <= DB_FLOOR { Value::Null } else { json!(round_to(d, 2)) } };
        if channels < 2 {
            return json!({"mid_db": db(self.ll), "side_db": Value::Null, "side_vs_mid_db": Value::Null, "correlation": Value::Null});
        }
        let mm = 0.25 * (self.ll + 2.0 * self.lr + self.rr);
        let ss = 0.25 * (self.ll - 2.0 * self.lr + self.rr).max(0.0);
        let side_vs_mid = if mm > 0.0 && ss > 0.0 && pow_to_db(ss / n) > DB_FLOOR { json!(round_to(10.0 * (ss / mm).log10(), 2)) } else { Value::Null };
        let corr = if self.ll > 0.0 && self.rr > 0.0 { json!(round_to(self.lr / (self.ll * self.rr).sqrt(), 3)) } else { Value::Null };
        json!({"mid_db": db(mm), "side_db": db(ss), "side_vs_mid_db": side_vs_mid, "correlation": corr})
    }
}

fn sm(v: f64, snap: f64) -> Smoother {
    Smoother::new(v, GLIDE_S, 48000.0, snap)
}

pub struct Stereo {
    // parameters, real units
    mid_db: f64,
    side_db: f64,
    width: f64,
    side_cut: f64,
    slope: usize,
    matched: bool,
    listen: usize,
    balance: f64,
    // prepared state
    sr: f64,
    channels: usize,
    gm: Smoother,
    gs: Smoother,
    /// side cut on (1) / off (0)
    cut_w: Smoother,
    /// side cut frequency, log2(Hz)
    cut_f: Smoother,
    cut_f_now: f64,
    /// crossfade between the slopes (12, 24, 48) and the two forms (0 = minimum, 1 = matched)
    slope_w: [Smoother; 3],
    phase_w: Smoother,
    cut: SideCut,
    /// crossfade between the listen choices (stereo, mid, side)
    listen_w: [Smoother; 3],
    bal_l: Smoother,
    bal_r: Smoother,
    // statistics
    sum_in: Sums,
    sum_out: Sums,
    /// side energy before / after the cut, while it runs
    cut_side_in: f64,
    cut_side_out: f64,
    cut_samples: u64,
    samples: u64,
}

impl Stereo {
    pub fn new() -> Self {
        let mut s = Stereo {
            mid_db: 0.0,
            side_db: 0.0,
            width: 100.0,
            side_cut: CUT_OFF_HZ,
            slope: SLOPE_DEFAULT,
            matched: false,
            listen: 0,
            balance: 0.0,
            sr: 0.0,
            channels: 0,
            gm: sm(1.0, 1e-7),
            gs: sm(1.0, 1e-7),
            cut_w: sm(0.0, 1e-7),
            cut_f: sm(CUT_OFF_HZ.log2(), 1e-4),
            cut_f_now: f64::NAN,
            slope_w: [sm(0.0, 1e-7), sm(1.0, 1e-7), sm(0.0, 1e-7)],
            phase_w: sm(0.0, 1e-7),
            cut: SideCut::new(),
            listen_w: [sm(1.0, 1e-7), sm(0.0, 1e-7), sm(0.0, 1e-7)],
            bal_l: sm(1.0, 1e-7),
            bal_r: sm(1.0, 1e-7),
            sum_in: Sums::default(),
            sum_out: Sums::default(),
            cut_side_in: 0.0,
            cut_side_out: 0.0,
            cut_samples: 0,
            samples: 0,
        };
        s.update_targets(true);
        s
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    /// The glides' targets from the parameters. `now`: jump there (before audio, on reset).
    fn update_targets(&mut self, now: bool) {
        let (wm, ws) = width_gains(self.width);
        let gm = if self.mid_db <= OFF_DB { 0.0 } else { db_to_lin(self.mid_db) * wm };
        let gs = if self.side_db <= OFF_DB { 0.0 } else { db_to_lin(self.side_db) * ws };
        let cut_on = self.side_cut > CUT_OFF_HZ;
        // a cut that is not running starts at its frequency at once (its weight glides in);
        // a running one glides to the new frequency; switching off keeps the frequency
        let cut_idle = self.cut_w.value() == 0.0 && self.cut_w.is_settled();
        let bal = self.balance / 100.0;
        let set = |s: &mut Smoother, v: f64| {
            s.set_target(v);
            if now {
                s.set_now(v);
            }
        };
        set(&mut self.gm, gm);
        set(&mut self.gs, gs);
        set(&mut self.cut_w, if cut_on { 1.0 } else { 0.0 });
        if cut_on {
            self.cut_f.set_target(self.side_cut.log2());
            if now || cut_idle {
                self.cut_f.set_now(self.side_cut.log2());
            }
        }
        let idle_slopes = now || cut_idle;
        for (k, s) in self.slope_w.iter_mut().enumerate() {
            let v = if k == self.slope { 1.0 } else { 0.0 };
            s.set_target(v);
            if idle_slopes {
                s.set_now(v);
            }
        }
        let p = if self.matched { 1.0 } else { 0.0 };
        self.phase_w.set_target(p);
        if idle_slopes {
            self.phase_w.set_now(p);
        }
        for (k, s) in self.listen_w.iter_mut().enumerate() {
            set(s, if k == self.listen { 1.0 } else { 0.0 });
        }
        set(&mut self.bal_l, (1.0 - bal).min(1.0));
        set(&mut self.bal_r, (1.0 + bal).min(1.0));
    }

    fn clear_statistics(&mut self) {
        self.sum_in = Sums::default();
        self.sum_out = Sums::default();
        self.cut_side_in = 0.0;
        self.cut_side_out = 0.0;
        self.cut_samples = 0;
        self.samples = 0;
    }

    #[inline]
    fn listen_idle(&self) -> bool {
        self.listen_w[0].value() == 1.0 && self.listen_w.iter().all(|s| s.is_settled())
    }

    #[inline]
    fn balance_idle(&self) -> bool {
        self.bal_l.value() == 1.0 && self.bal_r.value() == 1.0 && self.bal_l.is_settled() && self.bal_r.is_settled()
    }

    fn process_mono(&mut self, x: &mut [f32]) {
        for v in x.iter_mut() {
            let gm = self.gm.next();
            // the other glides move as they would in stereo (the state does not depend on the
            // channel count apart from what is heard)
            self.gs.next();
            self.bal_l.next();
            self.bal_r.next();
            let xi = *v as f64;
            let mut y = gm * xi;
            if !self.listen_idle() {
                let (st, mi) = (self.listen_w[0].next(), self.listen_w[1].next());
                self.listen_w[2].next();
                y *= st + mi;
            }
            self.sum_in.push(xi, 0.0);
            self.sum_out.push(y, 0.0);
            *v = y as f32;
        }
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        for i in 0..l.len() {
            let gm = self.gm.next();
            let gs = self.gs.next();
            let (xl, xr) = (l[i] as f64, r[i] as f64);
            let (a, b) = (0.5 * (gm + gs), 0.5 * (gm - gs));
            let mut yl = a * xl + b * xr;
            let mut yr = b * xl + a * xr;
            // side cut
            let cut_running = !(self.cut_w.value() == 0.0 && self.cut_w.is_settled());
            if cut_running {
                let w = self.cut_w.next();
                let f = self.cut_f.next();
                if f != self.cut_f_now {
                    self.cut_f_now = f;
                    self.cut.set_freq(f.exp2(), self.sr);
                }
                let (s, m) = (0.5 * (xl - xr), 0.5 * (xl + xr));
                let slope = [self.slope_w[0].next(), self.slope_w[1].next(), self.slope_w[2].next()];
                let p = self.phase_w.next();
                let (removed, dmid) = self.cut.process(s, m, slope, p);
                let (mut removed, mut dmid) = (w * removed, w * dmid);
                // a tail ringing out in silence: no denormals into the output
                if removed.abs() < 1e-30 {
                    removed = 0.0;
                }
                if dmid.abs() < 1e-30 {
                    dmid = 0.0;
                }
                yl += gm * dmid - gs * removed;
                yr += gm * dmid + gs * removed;
                self.cut_side_in += s * s;
                self.cut_side_out += (s - removed) * (s - removed);
                self.cut_samples += 1;
                if w == 0.0 && self.cut_w.is_settled() {
                    // switched off and faded out: the filters start from rest next time
                    self.cut.reset();
                }
            }
            if !self.listen_idle() {
                let (st, mi, si) = (self.listen_w[0].next(), self.listen_w[1].next(), self.listen_w[2].next());
                let (m, s) = (0.5 * (yl + yr), 0.5 * (yl - yr));
                yl = st * yl + mi * m + si * s;
                yr = st * yr + mi * m + si * s;
            }
            if !self.balance_idle() {
                yl *= self.bal_l.next();
                yr *= self.bal_r.next();
            }
            self.sum_in.push(xl, xr);
            self.sum_out.push(yl, yr);
            l[i] = yl as f32;
            r[i] = yr as f32;
        }
    }
}

impl Default for Stereo {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Stereo {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "stereo", name: "Stereo", summary: "mid / side levels and width", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("mid", "Mid", "dB", OFF_DB, 12.0, 0.0, 0.01).help("level of the mid (L+R)/2, the centre; -60 = off (muted)"),
            ParamSpec::float("side", "Side", "dB", OFF_DB, 12.0, 0.0, 0.01).help("level of the side (L-R)/2, what differs between left and right; -60 = off (muted)"),
            ParamSpec::float("width", "Width", "%", 0.0, 200.0, 100.0, 0.1).help("stereo width as Ozone 11 Imager's Width + 100: 100 = unchanged, 0 = mono, 200 = widest"),
            ParamSpec::log("side_cut", "Side Low Cut", "Hz", CUT_OFF_HZ, CUT_MAX_HZ, CUT_OFF_HZ, 0.1).help("high-pass on the side only: below this the signal becomes mono (bass to mono); -3 dB here (minimum) or -6 dB (matched); 20 = off"),
            ParamSpec::choice("side_slope", "Side Cut Slope", &SLOPES, SLOPE_DEFAULT).help("dB/oct of the side low cut"),
            ParamSpec::choice("side_phase", "Side Cut Phase", &PHASES, 0).help("minimum = Butterworth on the side, the mid untouched bit for bit, the image smears an octave or two above the cut; matched = Linkwitz-Riley with the same all-pass on the mid, the image above the cut stays"),
            ParamSpec::choice("listen", "Listen", &LISTENS, 0).help("what comes out: stereo; mid = the processed mid on both sides; side = the processed side on both sides"),
            ParamSpec::float("balance", "Balance", "%", -100.0, 100.0, 0.0, 0.1).help("REAPER's stereo balance: -100 = left only, +100 = right only; the far side falls linearly, the near side stays at unity"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        for s in [&mut self.gm, &mut self.gs, &mut self.cut_w, &mut self.cut_f, &mut self.bal_l, &mut self.bal_r] {
            s.set_time(GLIDE_S, sample_rate);
        }
        for s in self.slope_w.iter_mut().chain(self.listen_w.iter_mut()).chain(std::iter::once(&mut self.phase_w)) {
            s.set_time(GLIDE_S, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_MID => self.mid_db = value,
            P_SIDE => self.side_db = value,
            P_WIDTH => self.width = value,
            P_SIDE_CUT => self.side_cut = value,
            P_SIDE_SLOPE => self.slope = (value.round().max(0.0) as usize).min(SLOPES.len() - 1),
            P_SIDE_PHASE => self.matched = value >= 0.5,
            P_LISTEN => self.listen = (value.round().max(0.0) as usize).min(LISTENS.len() - 1),
            P_BALANCE => self.balance = value,
            _ => return,
        }
        self.update_targets(!self.prepared());
    }

    fn reset(&mut self) {
        self.update_targets(true);
        self.cut_f_now = f64::NAN;
        self.cut.reset();
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        0
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        match (self.channels.min(io.len()), io) {
            (1, [x, ..]) => self.process_mono(x),
            (2, [l, r, ..]) => self.process_stereo(l, r),
            _ => {}
        }
        self.samples += n as u64;
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let inp = self.sum_in.json(self.samples, self.channels);
        let out = self.sum_out.json(self.samples, self.channels);
        let change = match (inp["side_vs_mid_db"].as_f64(), out["side_vs_mid_db"].as_f64()) {
            (Some(a), Some(b)) => json!(round_to(b - a, 2)),
            _ => Value::Null,
        };
        let cut = if self.cut_samples > 0 && self.cut_side_in > 0.0 {
            json!({
                "active_pct": round_to(100.0 * self.cut_samples as f64 / self.samples.max(1) as f64, 2),
                "side_change_db": if self.cut_side_out > 0.0 { json!(round_to(10.0 * (self.cut_side_out / self.cut_side_in).log10(), 2)) } else { Value::Null },
            })
        } else {
            Value::Null
        };
        json!({
            "channels": self.channels,
            "in": inp,
            "out": out,
            "width_change_db": change,
            "side_cut": cut,
            "listen": LISTENS[self.listen],
        })
    }
}
