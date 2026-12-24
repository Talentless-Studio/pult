//! Pult Crush: sample-rate and bit-depth reduction (the dBlue Crusher slot)
//! for sends and layers in stylized vocal chains. A genre effect: never a default.
//!
//! Signal flow per sample (one clock for all channels):
//!
//! ```text
//! x -> history --(windowed-sinc interpolation at the tick instants t_k = k / rate)--> v_k
//!       |           -> quantize(bits) -> staircase: v_k held from the midpoint before t_k to the
//!       |              midpoint after it (a centred hold), every step drawn band-limited (BLEP)
//!       |                                                                      -> held
//!       +--> delay L -> dry -> quantize(bits) -> plain          (the path while rate is off)
//!   crushed = plain + hold * (held - plain)                     (hold glides 0 <-> 1 on rate off/on)
//!   wet     = crushed + filt * (lowpass(crushed) - crushed)     (filt glides 0 <-> 1 on smooth 0/>0)
//!   y       = out * (dry + mix * (wet - dry))
//! ```
//!
//! Why the hold is drawn this way:
//! - The tick instants are continuous time (a fraction of a host sample), the held values come
//!   from band-limited interpolation and every step is a band-limited step, so the staircase is
//!   the same continuous signal at 44.1, 48 and 96 kHz: what a crusher adds below the host's
//!   Nyquist (the images of the voice around multiples of the rate) is kept, what would fold
//!   back from above it is not. A hold snapped to the host's grid (the classic crusher) adds a
//!   jitter hash at every rate that is not a whole fraction of the host's.
//! - Centred: v_k covers t_k - T/2 .. t_k + T/2, not t_k .. t_k + T, so the crushed signal is in
//!   phase with the dry one (no half-hold delay, no comb filter in `mix` or against the dry lead
//!   when it is a send). It costs a fixed latency of half the longest hold (rate = 200 Hz).
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::OnceLock;

use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::fir::{bessel_i0, sinc};
use pult_dsp::smooth::Smoother;
use pult_dsp::svf::{Shape, Svf, SvfCoefs};
use pult_dsp::util::{db_to_lin, pow_to_db, round_to, DB_FLOOR};
use serde_json::{json, Value};

/// Lowest target rate (Hz): sets the latency (half of its hold).
pub const RATE_MIN: f64 = 200.0;
/// Top of the rate range = off: no hold at all.
pub const RATE_OFF: f64 = 48000.0;
/// Top of the bits range = off: no quantization at all.
pub const BITS_OFF: f64 = 24.0;
/// Half-width of the interpolation kernel and of the band-limited step, in host samples. With
/// `KAISER_BETA` both have their -6 dB point at the host's Nyquist; measured in
/// `tests/crush.rs::folding_stays_out`.
const HALF: usize = 16;
const KAISER_BETA: f64 = 8.0;
/// Kernel table points per host sample (linear interpolation between them: error ~1e-6).
const PHASES: usize = 512;
/// Glide (time constant) of every parameter.
const GLIDE_S: f64 = 0.01;
/// smooth = 0..100 % moves the low-pass from 2^SMOOTH_OCTAVES * rate/2 down to rate/2.
pub const SMOOTH_OCTAVES: f64 = 5.0;
/// The smoothing low-pass never goes above this fraction of the host rate.
const SMOOTH_MAX_REL: f64 = 0.45;

const P_RATE: usize = 0;
const P_BITS: usize = 1;
const P_SMOOTH: usize = 2;
const P_MIX: usize = 3;
const P_OUT: usize = 4;

const HELP: &str = "\
Sample-rate and bit-depth crusher: the lo-fi / digital-grit send of stylized vocal chains (the
slot of dBlue Crusher; Bladee and Gothviolence leads use one on a send under the lead). A genre
effect: it breaks the clean-voice rule on purpose, never a default.

What it does: `rate` samples the voice at that many samples per second and holds each sample
until the next one (a staircase). Everything above rate/2 folds back below it and the voice gets
mirrored copies around rate, 2 x rate... (the metallic, inharmonic grit); what stays of the
voice under rate/2 rounds off (-0.9 dB at rate/4, -3.9 dB just under rate/2), and a little of
the folded energy lands in 50-80 Hz (on the user's takes at 4364 Hz: +19 dB there, still 25 dB
under the voice's body: a low cut on the send keeps it out of the bus). `bits` rounds every
held sample to a grid of 2^(bits-1) steps per full scale (mid-tread: silence stays silence):
noise at about -6 x bits - 5 dBFS RMS on a moving signal, relative to 0 dBFS, not to the voice.
On a vocal at -23 LUFS (peaks near -5 dBFS): 16 bits = nothing audible, 12 = a faint hiss,
8 = grainy, 4-6 = sizzle, 1-3 = the quiet tails gated to silence.
`smooth` puts a 12 dB/octave low-pass on the held steps, tied to the rate: 0 = off (raw steps),
100 = corner at rate/2 (the mirrored copies mostly gone: a dull lo-fi band); the corner is
rate/2 x 2^(5 x (1 - smooth/100)): 80 % = rate, 60 % = 2 x rate, 20 % = 16 x rate/2, never
above 0.45 x the host rate. `mix` blends from the dry voice (0) to the crushed one (100, linear
in amplitude; the crushed one is in phase with the dry, so a blend does not comb). `out` trims
the result.

rate (Hz, 200..48000): 48000 = the top of the range = OFF, whatever the host rate (no hold, the
signal passes untouched apart from `bits`). Any other value holds, also above the host rate
(at 44.1 kHz, 46000 only rounds the top octave: about -3 dB at 20 kHz). The hold is drawn in
continuous time with band-limited steps, so a setting sounds the same at 44.1, 48 and 96 kHz
and adds no hash from above the host's Nyquist (a classic crusher at a rate that is not a whole
fraction of the host's adds one, about 23 dB under the voice). bits (1..24): 24 = OFF;
fractional values glide smoothly.

Coming from dBlue Crusher (Downsample N samples, BitDepth, Smoothing, Mix):
  rate = project rate / N: Downsample 11 = 4009 Hz at 44.1 kHz, 4364 Hz at 48 kHz (Downsample 1
  = off = 48000); BitDepth = bits (16 is far below the voice: the grit is all from the rate);
  Smoothing 0 = smooth 0 (its other values have no known law); Mix = mix.
  Measured against a model of it (a whole-sample hold, Downsample 11 at 48 kHz) on the user's
  two test takes: the same within 0.2 dB per third octave from 160 Hz to 6.3 kHz and within
  0.1 LU (the folded lows under 125 Hz, 25 dB under the voice's body, differ by up to 1.5 dB);
  ours is darker in the top octave (about -1 dB at 12.5 kHz, -1.5 at 16k, -2.8 at 20k: the
  copies folded back from above the Nyquist, which ours does not make). dBlue delays the
  crushed copy by half a hold (0.1 ms at 4364 Hz); ours is centred, so as a send at -12 dB
  ours is +0.4..+1 dB at 1.6-3.2 kHz and -0.6..-0.9 dB at 5-6.3 kHz against it.
A crusher that shows its rate in Hz: rate = that number.

Typical: a send under the lead, Bladee / Gothviolence style: `crush rate=4364 bits=16 mix=100`
on the send, the send fader about -12 dB under the lead (on one track instead: mix=20 out=1.94
is the dry plus the crushed copy at -12 dB). Telephone-ish grit: rate=8000 bits=10 smooth=40.
Hard 8-bit: rate=11025 bits=6. Smoothing takes the fizz off when the grit is too bright.
The latency is fixed (2.9-3.3 ms: half of the 200 Hz hold plus the kernels) and reported to the
host, so a send stays aligned with the dry lead.

Report: rate_hz / hold_samples (host samples per held sample, the dBlue Downsample number at
this host rate) / bits / smooth_hz (the low-pass corner, or 'off'): the settings in force.
added_db = RMS of what the crusher changed (crushed minus dry, before mix and out) over the
run, dBFS: the grit AND the top of the voice it took away; added_rel_db = the same against the
input's RMS; added_out_db = the same as it leaves the module (after mix and out). On a vocal at
-23 LUFS, added_rel_db: bits 12 / 8 / 6 / 4 = -54 / -30 / -19 / -7; rate 16000 / 11025 / 8000 /
4364 / 2000 / 1000 = -15 / -12 / -10 / -9 / -5 / -2 (rate 4364 bits 16 = -8.9 and -6.9 dB on
the two test takes). The session's tone change shows where it went.";

/// The windowed sinc h(u) (cut-off at the host's Nyquist, zero at every non-zero integer: the
/// interpolation is exact on sample instants) and its running integral (the band-limited step),
/// tabulated over u = -HALF..HALF.
struct Kernel {
    h: Vec<f64>,
    step: Vec<f64>,
}

impl Kernel {
    fn build() -> Kernel {
        let n = 2 * HALF * PHASES + 1;
        let norm = bessel_i0(KAISER_BETA);
        let h: Vec<f64> = (0..n)
            .map(|i| {
                let u = i as f64 / PHASES as f64 - HALF as f64;
                let t = u / HALF as f64;
                sinc(u) * bessel_i0(KAISER_BETA * (1.0 - t * t).max(0.0).sqrt()) / norm
            })
            .collect();
        // trapezoid running integral, normalized so the step ends exactly at 1
        let mut step = vec![0.0; n];
        for i in 1..n {
            step[i] = step[i - 1] + 0.5 * (h[i - 1] + h[i]) / PHASES as f64;
        }
        let total = step[n - 1];
        step.iter_mut().for_each(|v| *v /= total);
        Kernel { h, step }
    }

    #[inline]
    fn at(table: &[f64], u: f64) -> f64 {
        let f = (u + HALF as f64) * PHASES as f64;
        if f <= 0.0 {
            return table[0];
        }
        let i = f as usize;
        if i + 1 >= table.len() {
            return table[table.len() - 1];
        }
        let t = f - i as f64;
        table[i] + (table[i + 1] - table[i]) * t
    }
}

fn kernel() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(Kernel::build)
}

/// Round to a grid of `step` (0 = no quantization). Mid-tread, symmetric.
#[inline]
fn quantize(v: f64, step: f64) -> f64 {
    if step == 0.0 {
        v
    } else {
        (v / step).round() * step
    }
}

/// Grid step of `bits` (2^(bits-1) steps per full scale); 0 = off.
#[inline]
fn bits_step(bits: f64) -> f64 {
    if bits >= BITS_OFF {
        0.0
    } else {
        (1.0 - bits).exp2()
    }
}

/// Corner of the smoothing low-pass for a rate (Hz) and smooth (%), before the host-rate cap.
pub fn smooth_corner(rate: f64, smooth: f64) -> f64 {
    0.5 * rate * (SMOOTH_OCTAVES * (1.0 - smooth / 100.0)).exp2()
}

struct Channel {
    /// input history (ring, `hmask`)
    hist: Vec<f64>,
    /// staircase value that starts at an output sample (ring, `omask`)
    starts: Vec<Option<f64>>,
    /// band-limiting correction to add at an output sample (ring, `omask`)
    res: Vec<f64>,
    stair: f64,
    last: f64,
    svf: Svf,
}

pub struct Crush {
    // parameters, real units
    rate: f64,
    bits: f64,
    smooth: f64,
    mix: f64,
    out_db: f64,
    // prepared state
    sr: f64,
    latency: usize,
    hmask: usize,
    omask: usize,
    pos: usize,
    channels: Vec<Channel>,
    /// the next tick and the one before it, in input samples relative to the current one
    tick: f64,
    prev: f64,
    log_rate: Smoother,
    bits_s: Smoother,
    smooth_s: Smoother,
    mix_s: Smoother,
    out_s: Smoother,
    hold_s: Smoother,
    filt_s: Smoother,
    q_bits: f64,
    q_step: f64,
    fc: f64,
    coefs: SvfCoefs,
    // statistics
    samples: u64,
    in_pow: f64,
    added_pow: f64,
    added_out_pow: f64,
}

impl Crush {
    pub fn new() -> Self {
        let mut c = Crush {
            rate: RATE_OFF,
            bits: BITS_OFF,
            smooth: 0.0,
            mix: 100.0,
            out_db: 0.0,
            sr: 0.0,
            latency: 0,
            hmask: 0,
            omask: 0,
            pos: 0,
            channels: Vec::new(),
            tick: 0.0,
            prev: 0.0,
            log_rate: Smoother::new(RATE_OFF.log2(), GLIDE_S, 48000.0, 1e-6),
            bits_s: Smoother::new(BITS_OFF, GLIDE_S, 48000.0, 1e-5),
            smooth_s: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-4),
            mix_s: Smoother::new(1.0, GLIDE_S, 48000.0, 1e-6),
            out_s: Smoother::new(1.0, GLIDE_S, 48000.0, 1e-6),
            hold_s: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-6),
            filt_s: Smoother::new(0.0, GLIDE_S, 48000.0, 1e-6),
            q_bits: f64::NAN,
            q_step: 0.0,
            fc: 0.0,
            coefs: SvfCoefs::IDENTITY,
            samples: 0,
            in_pow: 0.0,
            added_pow: 0.0,
            added_out_pow: 0.0,
        };
        c.retarget();
        c.jump();
        c
    }

    fn prepared(&self) -> bool {
        self.sr > 0.0
    }

    fn retarget(&mut self) {
        self.log_rate.set_target(self.rate.log2());
        self.bits_s.set_target(self.bits);
        self.smooth_s.set_target(self.smooth);
        self.mix_s.set_target(self.mix / 100.0);
        self.out_s.set_target(db_to_lin(self.out_db));
        self.hold_s.set_target((self.rate < RATE_OFF) as u8 as f64);
        self.filt_s.set_target((self.smooth > 0.0) as u8 as f64);
    }

    /// Every glide onto its target at once (reset, settings before any audio).
    fn jump(&mut self) {
        for s in [&mut self.log_rate, &mut self.bits_s, &mut self.smooth_s, &mut self.mix_s, &mut self.out_s, &mut self.hold_s, &mut self.filt_s] {
            s.set_now(s.target());
        }
    }

    fn clear_statistics(&mut self) {
        self.samples = 0;
        self.in_pow = 0.0;
        self.added_pow = 0.0;
        self.added_out_pow = 0.0;
    }
}

impl Default for Crush {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Crush {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "crush", name: "Crush", summary: "sample-rate and bit-depth crusher (lo-fi grit for sends and layers)", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::log("rate", "Rate", "Hz", RATE_MIN, RATE_OFF, RATE_OFF, 1.0).help("samples per second of the crushed voice; lower = more mirrored grit; 48000 (the top) = off. dBlue Downsample N = project rate / N"),
            ParamSpec::float("bits", "Bits", "bits", 1.0, BITS_OFF, BITS_OFF, 0.01).help("bit depth of every held sample, relative to 0 dBFS; 24 (the top) = off, 8 = grainy on a voice at -23 LUFS, 16 = inaudible"),
            ParamSpec::float("smooth", "Smoothing", "%", 0.0, 100.0, 0.0, 0.1).help("low-pass on the held steps, tied to the rate: 0 = raw steps, 100 = corner at rate/2 (the mirrored grit mostly gone)"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 100.0, 0.1).help("0 = dry, 100 = crushed only (a send); the two are in phase"),
            ParamSpec::float("out", "Output", "dB", -36.0, 12.0, 0.0, 0.01).help("trim after the mix"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        let _ = kernel();
        // the newest tick that can be evaluated lies HALF + 1 samples back; its step lies up to
        // half of the longest hold before that, and its band-limited start HALF samples earlier
        // still must not be in the past of the output
        let half_hold = (sample_rate / RATE_MIN / 2.0).ceil() as usize;
        self.latency = 2 * HALF + 2 + half_hold;
        self.hmask = (self.latency + 2 * HALF + 4).next_power_of_two() - 1;
        self.omask = (self.latency + 2).next_power_of_two() - 1;
        self.channels = (0..channels)
            .map(|_| Channel { hist: vec![0.0; self.hmask + 1], starts: vec![None; self.omask + 1], res: vec![0.0; self.omask + 1], stair: 0.0, last: 0.0, svf: Svf::default() })
            .collect();
        for s in [&mut self.log_rate, &mut self.bits_s, &mut self.smooth_s, &mut self.mix_s, &mut self.out_s, &mut self.hold_s, &mut self.filt_s] {
            s.set_time(GLIDE_S, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_RATE => self.rate = value,
            P_BITS => self.bits = value,
            P_SMOOTH => self.smooth = value,
            P_MIX => self.mix = value,
            P_OUT => self.out_db = value,
            _ => return,
        }
        self.retarget();
        if !self.prepared() {
            self.jump();
        }
    }

    fn reset(&mut self) {
        self.jump();
        for ch in &mut self.channels {
            ch.hist.fill(0.0);
            ch.starts.fill(None);
            ch.res.fill(0.0);
            ch.stair = 0.0;
            ch.last = 0.0;
            ch.svf.reset();
        }
        self.pos = 0;
        self.tick = 0.0;
        self.prev = if self.prepared() { -self.sr / self.log_rate.value().exp2() } else { -1.0 };
        self.q_bits = f64::NAN;
        self.fc = 0.0;
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        self.latency
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let k = kernel();
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.len().min(io.len());
        let half = HALF as f64;
        let lat = self.latency as f64;
        for i in 0..n {
            let log_rate = self.log_rate.next();
            let rate = log_rate.exp2();
            let r = (self.sr / rate).max(0.25);
            let bits = self.bits_s.next();
            if bits != self.q_bits {
                self.q_bits = bits;
                self.q_step = bits_step(bits);
            }
            let step = self.q_step;
            let smooth = self.smooth_s.next();
            let (mix, out, hold, filt) = (self.mix_s.next(), self.out_s.next(), self.hold_s.next(), self.filt_s.next());
            let fc = smooth_corner(rate, smooth).min(SMOOTH_MAX_REL * self.sr);
            if fc != self.fc {
                self.fc = fc;
                self.coefs = SvfCoefs::new(Shape::Lowpass, fc, FRAC_1_SQRT_2, 0.0, self.sr);
            }
            let p = self.pos;
            for c in 0..nch {
                self.channels[c].hist[p & self.hmask] = io[c][i] as f64;
            }

            // every tick whose interpolation kernel is complete
            while self.tick <= -half - 1.0 {
                let j0 = self.tick.floor();
                let frac = self.tick - j0;
                let mut w = [0.0f64; 2 * HALF];
                let mut sum = 0.0;
                for (m, wm) in w.iter_mut().enumerate() {
                    // x[j0 + o] for o = 1 - HALF ..= HALF
                    let o = m as f64 + 1.0 - half;
                    *wm = Kernel::at(&k.h, frac - o);
                    sum += *wm;
                }
                let inv = 1.0 / sum;
                let base = p.wrapping_add_signed(j0 as isize + 1 - HALF as isize);
                // the step between the previous held value and this one: midway between the ticks,
                // in output samples from now
                let at = 0.5 * (self.prev + self.tick) + lat;
                let first = (at - half).ceil();
                let starts = at.ceil() as usize;
                let mut corr = [0.0f64; 2 * HALF + 1];
                let count = ((at + half).floor() - first) as usize + 1;
                for (m, cm) in corr.iter_mut().enumerate().take(count) {
                    let u = first + m as f64 - at;
                    *cm = Kernel::at(&k.step, u) - if u >= 0.0 { 1.0 } else { 0.0 };
                }
                let first = first as usize;
                for ch in self.channels.iter_mut().take(nch) {
                    let mut v = 0.0;
                    for (m, wm) in w.iter().enumerate() {
                        v += ch.hist[base.wrapping_add(m) & self.hmask] * wm;
                    }
                    let v = quantize(v * inv, step);
                    let jump = v - ch.last;
                    ch.last = v;
                    ch.starts[p.wrapping_add(starts) & self.omask] = Some(v);
                    if jump != 0.0 {
                        for (m, cm) in corr.iter().enumerate().take(count) {
                            ch.res[p.wrapping_add(first + m) & self.omask] += jump * cm;
                        }
                    }
                }
                self.prev = self.tick;
                self.tick += r;
            }

            for c in 0..nch {
                let ch = &mut self.channels[c];
                let o = p & self.omask;
                if let Some(v) = ch.starts[o].take() {
                    ch.stair = v;
                }
                let held = ch.stair + ch.res[o];
                ch.res[o] = 0.0;
                let dry = ch.hist[p.wrapping_sub(self.latency) & self.hmask];
                let plain = quantize(dry, step);
                let crushed = if hold == 0.0 { plain } else { plain + hold * (held - plain) };
                let low = ch.svf.process(&self.coefs, crushed);
                let wet = if filt == 0.0 { crushed } else { crushed + filt * (low - crushed) };
                let y = (dry + mix * (wet - dry)) * out;
                self.in_pow += dry * dry;
                self.added_pow += (wet - dry) * (wet - dry);
                let added_out = y - out * dry;
                self.added_out_pow += added_out * added_out;
                io[c][i] = if y.abs() < 1e-30 { 0.0 } else { y as f32 };
            }
            self.samples += nch as u64;
            self.tick -= 1.0;
            self.prev -= 1.0;
            self.pos = p.wrapping_add(1);
        }
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let n = self.samples.max(1) as f64;
        let on = self.rate < RATE_OFF;
        let rate = if on { json!(self.rate) } else { json!("off") };
        let hold = if on && self.prepared() { json!(round_to(self.sr / self.rate, 3)) } else { json!(1.0) };
        let bits = if self.bits < BITS_OFF { json!(self.bits) } else { json!("off") };
        let smooth = if self.smooth > 0.0 {
            let cap = if self.prepared() { SMOOTH_MAX_REL * self.sr } else { f64::INFINITY };
            json!(round_to(smooth_corner(self.rate, self.smooth).min(cap), 1))
        } else {
            json!("off")
        };
        let rel = if self.in_pow > 0.0 { pow_to_db(self.added_pow / self.in_pow) } else { DB_FLOOR };
        json!({
            "rate_hz": rate,
            "hold_samples": hold,
            "bits": bits,
            "smooth_hz": smooth,
            "added_db": round_to(pow_to_db(self.added_pow / n), 2),
            "added_rel_db": round_to(rel, 2),
            "added_out_db": round_to(pow_to_db(self.added_out_pow / n), 2),
        })
    }
}
