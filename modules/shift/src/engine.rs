//! The shifter: pitch marks on the input, TD-PSOLA grains on the output, streaming.
//!
//! Analysis marks (input positions):
//! - in a voiced run, one mark per period: the first at the energy peak of the run's first period
//!   (the decimated, low-passed signal), each next one where the waveform of the last period
//!   repeats best (normalised cross-correlation, coarse on the decimated signal, then at full rate)
//!   within 0.8..1.2 of the tracker's period; a run ends where the tracker says unvoiced, the
//!   period jumps by more than 30 %, or the periods stop resembling each other (CORR_MIN);
//! - elsewhere filler marks every U_SECONDS.
//! Synthesis grains (output positions, same time line: the duration is kept):
//! - voiced: from the run's first mark, a grain every (local period / pitch ratio); each takes the
//!   analysis mark nearest to it; its window halves are the distances to that mark's neighbours
//!   divided by the formant ratio, and it reads the input at mark + formant ratio * offset (a
//!   pulse response squeezed or stretched: the formant moves, the pitch is the grain rate);
//! - unvoiced: one grain per filler mark, in place (no pitch to move; the formant ratio resamples
//!   it), raised-cosine halves to the neighbours, which overlap-add to 1 at formant 0, and their
//!   square root (constant power) once the formant moves.
//! With pitch 0 and formant 0 every grain lands on its own mark with complementary windows: the
//! output is the input (exactly the delayed input, see `ident_until`).
use crate::track::{Frame, Ring, Tracker};
use std::f64::consts::PI;

/// spacing of the filler marks where nothing is voiced
pub const U_SECONDS: f64 = 0.005;
/// consecutive periods must correlate at least this well to continue a voiced run
const CORR_MIN: f64 = 0.5;
/// the period may move by this factor between two marks before the run is cut
const PERIOD_JUMP: f64 = 1.3;
/// lowest formant ratio the latency is sized for (formant -12 st)
pub const PHI_MIN: f64 = 0.5;
const MARK_RING: usize = 1024;
/// the first mark of a voiced run at the excitation (energy of the first difference) rather than
/// at the largest swing of the low-passed signal
const FIRST_MARK_ENERGY: bool = true;
const E_HALF_SECONDS: f64 = 0.00025;

// windowed-sinc interpolation: KHALF zero crossings each side at full bandwidth, Kaiser beta 8
const KHALF: usize = 8;
const KRES: usize = 256;
const KMAX_TAPS: usize = 2 * KHALF * 2 + 2; // at a cutoff of 1/2 (formant +12)

#[derive(Clone, Copy, Default)]
struct Mark {
    pos: i64,
    voiced: bool,
    run: u32,
    /// voiced: the distance to the previous mark of the run (the tracker's period for a run's
    /// first mark); filler: U
    period: f64,
}

#[derive(Clone, Copy)]
enum Mode {
    Voiced { run: u32, k: u64 },
    Unvoiced,
}

struct Kernel {
    table: Vec<f64>,
}

impl Kernel {
    fn new() -> Kernel {
        let i0 = |x: f64| {
            let (mut s, mut term, mut k) = (1.0, 1.0, 1.0);
            while term > 1e-14 * s {
                term *= (x / (2.0 * k)) * (x / (2.0 * k));
                s += term;
                k += 1.0;
            }
            s
        };
        let beta = 8.0;
        let n = KHALF * KRES;
        let table = (0..=n + 1)
            .map(|i| {
                let x = i as f64 / KRES as f64;
                if x >= KHALF as f64 {
                    return 0.0;
                }
                let s = if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let r = x / KHALF as f64;
                s * i0(beta * (1.0 - r * r).sqrt()) / i0(beta)
            })
            .collect();
        Kernel { table }
    }

    #[inline]
    fn eval(&self, x: f64) -> f64 {
        let a = x.abs() * KRES as f64;
        let i = a as usize;
        if i >= KHALF * KRES {
            return 0.0;
        }
        let f = a - i as f64;
        self.table[i] + (self.table[i + 1] - self.table[i]) * f
    }

    /// Taps to read at `floor + frac` with a cutoff of `c` (<= 1) times the Nyquist rate: weights
    /// for offsets first..first + count from `floor`, normalised to a sum of 1.
    #[inline]
    fn taps(&self, frac: f64, c: f64, w: &mut [f64]) -> (i64, usize) {
        let half = (KHALF as f64 / c).ceil() as i64;
        let first = -(half - 1);
        let count = (2 * half) as usize;
        let mut sum = 0.0;
        for (idx, wi) in w.iter_mut().take(count).enumerate() {
            let j = first + idx as i64;
            let v = self.eval((j as f64 - frac) * c);
            *wi = v;
            sum += v;
        }
        let inv = 1.0 / sum;
        w.iter_mut().take(count).for_each(|v| *v *= inv);
        (first, count)
    }
}

#[derive(Default, Clone)]
pub struct Stats {
    pub frames: u64,
    pub active: u64,
    pub voiced: u64,
    /// voiced frames per 10-cent bin of input f0 from HIST_LO Hz
    pub hist: Vec<u64>,
    pub jumps: u64,
    pub voiced_grains: u64,
    pub unvoiced_grains: u64,
    pub late: u64,
    pub runs: u64,
}

pub const HIST_LO: f64 = 50.0;
pub const HIST_BINS: usize = 600; // 5 octaves of 10 cents

pub struct Engine {
    sr: f64,
    channels: usize,
    x: Vec<Ring>,
    mono: Ring,
    acc: Vec<Ring>,
    pub tracker: Tracker,
    /// position of the next input sample
    n: i64,
    latency: usize,
    u: f64,
    u_exact: f64,
    e_half: i64,
    marks: Vec<Mark>,
    mark_count: u64,
    runs: u32,
    mode: Mode,
    s: f64,
    next_uv: u64,
    prev_pos: f64,
    /// the last output position a grain that is not an exact copy reaches
    ident_until: i64,
    kernel: Kernel,
    taps: Vec<f64>,
    next_stat_frame: i64,
    prev_period: f64,
    // set by the module before each sample: pitch ratio, formant ratio, grain gains
    pub rho: f64,
    pub phi: f64,
    pub v_gain: f64,
    pub uv_gain: f64,
    pub stats: Stats,
}

impl Engine {
    pub fn new(sr: f64, channels: usize) -> Engine {
        let tracker = Tracker::new(sr);
        let u = (U_SECONDS * sr).round();
        let p_max = 1.25 * tracker.max_period();
        let d = tracker.d as f64;
        // see `latency_budget` in NOTES.md: marks are placed up to the tracker's look-ahead plus
        // one period behind the newest sample, a grain is made once the mark after its nearest one
        // exists (1.5 periods), and its left half reaches back a period / formant ratio
        let lat = tracker.look_ahead() as f64 + tracker.hop() as f64 + 2.0 * p_max + 1.5 * u + p_max / PHI_MIN + 2.0 * d + 16.0;
        let latency = lat.ceil() as usize;
        let span = (2 * latency + 4 * p_max as usize + 4096).next_power_of_two();
        let mut e = Engine {
            sr,
            channels,
            x: (0..channels).map(|_| Ring::new(span)).collect(),
            mono: Ring::new(span),
            acc: (0..channels).map(|_| Ring::new(span)).collect(),
            tracker,
            n: 0,
            latency,
            u,
            u_exact: U_SECONDS * sr,
            e_half: ((E_HALF_SECONDS * sr).round() as i64).max(1),
            marks: vec![Mark::default(); MARK_RING],
            mark_count: 0,
            runs: 0,
            mode: Mode::Unvoiced,
            s: 0.0,
            next_uv: 0,
            prev_pos: 0.0,
            ident_until: i64::MIN / 2,
            kernel: Kernel::new(),
            taps: vec![0.0; KMAX_TAPS],
            next_stat_frame: 0,
            prev_period: 0.0,
            rho: 1.0,
            phi: 1.0,
            v_gain: 1.0,
            uv_gain: 1.0,
            stats: Stats { hist: vec![0; HIST_BINS], ..Stats::default() },
        };
        e.reset();
        e
    }

    pub fn latency(&self) -> usize {
        self.latency
    }

    pub fn reset(&mut self) {
        self.x.iter_mut().for_each(Ring::clear);
        self.acc.iter_mut().for_each(Ring::clear);
        self.mono.clear();
        self.tracker.reset();
        self.n = 0;
        // two fillers before the start so the first grains have neighbours
        self.marks.fill(Mark::default());
        let u = self.u as i64;
        self.marks[0] = Mark { pos: -u, voiced: false, run: 0, period: self.u };
        self.marks[1] = Mark { pos: 0, voiced: false, run: 0, period: self.u };
        self.mark_count = 2;
        self.runs = 0;
        self.mode = Mode::Unvoiced;
        self.s = 0.0;
        self.next_uv = 1;
        self.prev_pos = -self.u;
        self.ident_until = i64::MIN / 2;
        self.next_stat_frame = 0;
        self.prev_period = 0.0;
        self.clear_stats();
    }

    pub fn clear_stats(&mut self) {
        let hist = std::mem::take(&mut self.stats.hist);
        self.stats = Stats { hist, ..Stats::default() };
        self.stats.hist.fill(0);
    }

    /// Debugging (tests/trace.rs): the marks placed so far that are still in the ring, as
    /// (position, voiced, run, period). Allocates.
    pub fn trace_marks(&self) -> Vec<(i64, bool, u32, f64)> {
        let first = self.mark_count.saturating_sub(MARK_RING as u64);
        (first..self.mark_count).map(|i| self.mark(i)).map(|m| (m.pos, m.voiced, m.run, m.period)).collect()
    }

    #[inline]
    fn mark(&self, i: u64) -> Mark {
        self.marks[(i as usize) % MARK_RING]
    }

    fn push_mark(&mut self, m: Mark) {
        self.marks[(self.mark_count as usize) % MARK_RING] = m;
        self.mark_count += 1;
    }

    /// One input frame (one sample per channel) in, the shifted and the delayed dry signal out.
    #[inline]
    pub fn step(&mut self, input: &[f64], wet: &mut [f64], dry: &mut [f64]) {
        let n = self.n;
        let mut m = 0.0;
        for c in 0..self.channels {
            self.x[c].set(n, input[c]);
            m += input[c];
        }
        self.mono.set(n, m / self.channels as f64);
        if self.tracker.push(&self.mono, n) {
            self.collect_stats();
        }
        while self.place_mark() {}
        while self.make_grain() {}
        let t = n - self.latency as i64;
        for c in 0..self.channels {
            let d = if t >= 0 { self.x[c].get(t) } else { 0.0 };
            let w = self.acc[c].get(t);
            self.acc[c].set(t, 0.0);
            dry[c] = d;
            wet[c] = if t > self.ident_until { d } else { w };
        }
        self.n += 1;
    }

    fn collect_stats(&mut self) {
        while self.next_stat_frame <= self.tracker.decided() {
            let f: Frame = self.tracker.frame(self.next_stat_frame);
            self.next_stat_frame += 1;
            self.stats.frames += 1;
            if f.active {
                self.stats.active += 1;
            }
            if f.voiced && f.active {
                self.stats.voiced += 1;
                let cents = 1200.0 * (self.sr / f.period / HIST_LO).log2();
                let b = ((cents / 10.0).floor().max(0.0) as usize).min(HIST_BINS - 1);
                self.stats.hist[b] += 1;
                if self.prev_period > 0.0 && (12.0 * (f.period / self.prev_period).log2()).abs() > 6.0 {
                    self.stats.jumps += 1;
                }
                self.prev_period = f.period;
            } else {
                self.prev_period = 0.0;
            }
        }
    }


    /// Place the next analysis mark if the tracker and the input are far enough ahead.
    fn place_mark(&mut self) -> bool {
        let last = self.mark(self.mark_count - 1);
        let tr = &self.tracker;
        let known_f = tr.decided();
        let known_md = tr.md_count() - 1;
        let known_x = self.n;
        let d = tr.d as i64;
        let df = d as f64;
        if last.voiced {
            let p_prev = last.period;
            let t_est = last.pos as f64 + p_prev;
            if tr.frame_of(t_est + 0.3 * p_prev) + 1 > known_f {
                return false;
            }
            let fr = tr.at(t_est);
            let mut end = !fr.voiced || fr.period > p_prev * PERIOD_JUMP || fr.period < p_prev / PERIOD_JUMP;
            if !end {
                let p = fr.period;
                let reach = last.pos as f64 + 1.7 * p + 2.0;
                if reach as i64 + d + 1 > known_x || (reach / df) as i64 + 2 > known_md {
                    return false;
                }
                match self.search(last.pos, p) {
                    Some(b) => {
                        self.push_mark(Mark { pos: b, voiced: true, run: last.run, period: (b - last.pos) as f64 });
                        return true;
                    }
                    None => end = true,
                }
            }
            debug_assert!(end);
            let pos = self.next_filler(last.pos);
            self.push_mark(Mark { pos, voiced: false, run: 0, period: self.u });
            true
        } else {
            let lo = last.pos as f64 + 0.5 * self.u;
            let hi = last.pos as f64 + 1.5 * self.u;
            let (f_lo, f_hi) = (tr.frame_of(lo), tr.frame_of(hi));
            if f_hi + 1 > known_f {
                return false;
            }
            for f in f_lo..=f_hi {
                let fr = tr.frame(f);
                if !fr.voiced {
                    continue;
                }
                let p = fr.period;
                let v0 = (tr.frame_pos(f) as f64 - 0.5 * tr.hop() as f64).max(lo);
                let v1 = v0 + p;
                let j0 = (v0 / df).ceil() as i64;
                let j1 = ((v1 / df).floor() as i64).max(j0);
                if j1 + 1 > known_md {
                    return false;
                }
                let pos = if FIRST_MARK_ENERGY {
                    if v1 as i64 + self.e_half + 2 > known_x {
                        return false;
                    }
                    self.energy_peak(v0.ceil() as i64, v1.floor() as i64)
                } else {
                    let mut best = (f64::MIN, j0);
                    for j in j0..=j1 {
                        let v = tr.md(j).abs();
                        if v > best.0 {
                            best = (v, j);
                        }
                    }
                    best.1 * d
                };
                let pos = pos.max(last.pos + 1);
                self.runs += 1;
                self.stats.runs += 1;
                self.push_mark(Mark { pos, voiced: true, run: self.runs, period: p });
                return true;
            }
            let pos = self.next_filler(last.pos);
            self.push_mark(Mark { pos, voiced: false, run: 0, period: self.u });
            true
        }
    }

    /// Fillers sit on a fixed grid of U_SECONDS in continuous time (not U after the last mark):
    /// the formant-shifted unvoiced grains then read the same instants at every sample rate.
    fn next_filler(&self, last: i64) -> i64 {
        let k = ((last as f64 + 0.5 * self.u) / self.u_exact).floor() + 1.0;
        ((k * self.u_exact).round() as i64).max(last + 1)
    }

    /// Where the period's excitation is: the peak of the short-time energy (+-E_HALF_SECONDS) of
    /// the first difference of the analysis signal in [lo, hi].
    fn energy_peak(&self, lo: i64, hi: i64) -> i64 {
        let h = self.e_half;
        let de = |n: i64| {
            let v = self.mono.get(n) - self.mono.get(n - 1);
            v * v
        };
        let mut e = 0.0;
        for m in lo - h..=lo + h {
            e += de(m);
        }
        let mut best = (e, lo);
        for n in lo + 1..=hi {
            e += de(n + h) - de(n - h - 1);
            if e > best.0 {
                best = (e, n);
            }
        }
        best.1
    }

    /// The next voiced mark after `a` for a period of about `p` input samples, or None when the
    /// waveform no longer repeats.
    fn search(&self, a: i64, p: f64) -> Option<i64> {
        let tr = &self.tracker;
        let d = tr.d as i64;
        let df = d as f64;
        let pd = p / df;
        let half = ((0.5 * pd).round() as i64).max(4);
        let ad = (a as f64 / df).round() as i64;
        let (l0, l1) = ((0.8 * pd).floor() as i64, (1.2 * pd).ceil() as i64);
        let mut er = 0.0;
        for i in -half..half {
            let v = tr.md(ad + i);
            er += v * v;
        }
        let mut best = (f64::MIN, l0);
        for l in l0..=l1 {
            let (mut num, mut ec) = (0.0, 0.0);
            for i in -half..half {
                let v = tr.md(ad + l + i);
                num += tr.md(ad + i) * v;
                ec += v * v;
            }
            let c = num / (er * ec).sqrt().max(1e-30);
            if c > best.0 {
                best = (c, l);
            }
        }
        if best.0 < CORR_MIN {
            return None;
        }
        let hf = ((0.5 * p).round() as i64).max(4);
        let centre = a + best.1 * d;
        let (lo, hi) = ((a as f64 + 0.75 * p).ceil() as i64, (a as f64 + 1.25 * p).floor() as i64);
        let mut er = 0.0;
        for i in -hf..hf {
            let v = self.mono.get(a + i);
            er += v * v;
        }
        let mut fine = (f64::MIN, centre.clamp(lo, hi));
        for b in (centre - d).max(lo)..=(centre + d).min(hi) {
            let (mut num, mut ec) = (0.0, 0.0);
            for i in -hf..hf {
                let v = self.mono.get(b + i);
                num += self.mono.get(a + i) * v;
                ec += v * v;
            }
            let c = num / (er * ec).sqrt().max(1e-30);
            if c > fine.0 {
                fine = (c, b);
            }
        }
        Some(fine.1)
    }

    /// Make the next synthesis grain if the marks it needs exist.
    fn make_grain(&mut self) -> bool {
        match self.mode {
            Mode::Voiced { run, mut k } => {
                loop {
                    if k + 1 >= self.mark_count {
                        self.mode = Mode::Voiced { run, k };
                        return false;
                    }
                    let (a, b) = (self.mark(k), self.mark(k + 1));
                    if b.voiced && b.run == run && (b.pos as f64 - self.s).abs() <= (a.pos as f64 - self.s).abs() {
                        k += 1;
                    } else {
                        break;
                    }
                }
                self.mode = Mode::Voiced { run, k };
                let (a, nx) = (self.mark(k), self.mark(k + 1));
                let in_run = nx.voiced && nx.run == run;
                let pk = if in_run { (nx.pos - a.pos) as f64 } else { a.period };
                if !in_run && self.s > a.pos as f64 + 0.5 * pk {
                    self.mode = Mode::Unvoiced;
                    self.next_uv = k + 1;
                    return true;
                }
                let left = (a.pos - self.mark(k - 1).pos) as f64;
                let right = (nx.pos - a.pos) as f64;
                let s = self.s;
                self.grain(s, a.pos, true, left, right);
                self.prev_pos = s;
                self.s = s + pk / self.rho;
                true
            }
            Mode::Unvoiced => {
                loop {
                    if self.next_uv >= self.mark_count {
                        return false;
                    }
                    if self.mark(self.next_uv).pos as f64 > self.prev_pos + 0.5 * self.u {
                        break;
                    }
                    self.next_uv += 1;
                }
                let i = self.next_uv;
                let m = self.mark(i);
                if m.voiced {
                    self.mode = Mode::Voiced { run: m.run, k: i };
                    self.s = m.pos as f64;
                    return true;
                }
                if i + 1 >= self.mark_count {
                    return false;
                }
                let left = (m.pos - self.mark(i - 1).pos) as f64;
                let right = (self.mark(i + 1).pos - m.pos) as f64;
                self.grain(m.pos as f64, m.pos, false, left, right);
                self.prev_pos = m.pos as f64;
                self.next_uv += 1;
                true
            }
        }
    }

    /// Overlap-add one grain: centred at output position `s`, read around input position `a`.
    fn grain(&mut self, s: f64, a: i64, voiced: bool, left: f64, right: f64) {
        let phi = self.phi;
        let (lh, rh, gain, expo) = if voiced {
            self.stats.voiced_grains += 1;
            (left / phi, right / phi, self.v_gain, 1.0)
        } else {
            self.stats.unvoiced_grains += 1;
            // amplitude-complementary halves at formant 0 (the input comes back exactly),
            // constant power once the formant moves (neighbouring grains then read different
            // input and no longer add up coherently)
            let moved = (phi.log2().abs() * 4.0).min(1.0);
            (left, right, self.uv_gain, 1.0 - 0.5 * moved)
        };
        let exact = phi == 1.0 && s == a as f64 && gain == 1.0 && expo == 1.0;
        let t0 = (s - lh).floor() as i64 + 1;
        let t1 = (s + rh).ceil() as i64 - 1;
        if !exact && t1 > self.ident_until {
            self.ident_until = t1;
        }
        let next_out = self.n - self.latency as i64;
        let t0 = if t0 < next_out {
            self.stats.late += (next_out - t0) as u64;
            next_out
        } else {
            t0
        };
        if gain == 0.0 || t1 < t0 {
            return;
        }
        let win = |t: i64| -> f64 {
            let dt = t as f64 - s;
            let w = if dt < 0.0 { 0.5 * (1.0 + (PI * dt / lh).cos()) } else { 0.5 * (1.0 + (PI * dt / rh).cos()) };
            if expo == 1.0 {
                w
            } else {
                w.max(0.0).powf(expo)
            }
        };
        if phi == 1.0 && s.fract() == 0.0 {
            let off = a - s as i64;
            for t in t0..=t1 {
                let w = win(t) * gain;
                for c in 0..self.channels {
                    let v = self.x[c].get(t + off);
                    self.acc[c].add(t, w * v);
                }
            }
        } else if phi == 1.0 {
            // a constant fractional offset: one set of taps for the whole grain
            let off = a as f64 - s;
            let base = off.floor();
            let (first, count) = self.kernel.taps(off - base, 1.0, &mut self.taps);
            let ob = base as i64 + first;
            for t in t0..=t1 {
                let w = win(t) * gain;
                for c in 0..self.channels {
                    let mut v = 0.0;
                    for (j, h) in self.taps[..count].iter().enumerate() {
                        v += h * self.x[c].get(t + ob + j as i64);
                    }
                    self.acc[c].add(t, w * v);
                }
            }
        } else {
            let cut = (1.0 / phi).min(1.0);
            for t in t0..=t1 {
                let w = win(t) * gain;
                let src = a as f64 + phi * (t as f64 - s);
                let base = src.floor();
                let (first, count) = self.kernel.taps(src - base, cut, &mut self.taps);
                let ob = base as i64 + first;
                for c in 0..self.channels {
                    let mut v = 0.0;
                    for (j, h) in self.taps[..count].iter().enumerate() {
                        v += h * self.x[c].get(ob + j as i64);
                    }
                    self.acc[c].add(t, w * v);
                }
            }
        }
    }
}
