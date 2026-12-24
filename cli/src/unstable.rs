//! `pult unstable`: the bands of a track whose level jumps against the rest of the signal,
//! proposed as dynamic EQ bands for in front of the compressor (Zilkov's main move,
//! docs/research/zilkov.md, "Чего не хватает" item 5). The method and the measurements behind every constant:
//! cli/UNSTABLE.md. The proposal is rendered with the engine of `pult run` (a `Session`) and
//! measured again: the thresholds are chosen that way, and every number under `effect` is a
//! measurement of the processed track, not a prediction.
use crate::check::{quantile, sorted};
use crate::wav::{self, Audio};
use pult_core::Session;
use pult_dsp::biquad::{Biquad, Coefs};
use pult_dsp::lufs::integrated;
use pult_dsp::spectrum::{band_names, Ltas};
use pult_dsp::stft::Stft;
use pult_dsp::svf::{Shape, Svf, SvfCoefs};
use pult_dsp::util::{pow_to_db, round_to, DB_FLOOR};
use pult_registry::FACTORY;
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path};

pub const HELP: &str = r#"pult unstable <track.wav> [--max N] [--range dB] [--json new.json] [--chain new.txt]

Finds the bands of one track whose level jumps UP against the rest of the signal (a boom on
some notes, a formant that sticks out on loud phrases) and proposes them as dynamic EQ bands to
put BEFORE the compressor, so the compressor stops reacting to them (Zilkov: dynamic
instability is often frequency instability). Prints JSON; writes only the files named.
Mono or stereo (measured on the mean of the channels), 16-384 kHz. About 10 s for a 35 s take.

Measure. A grid of points 1/6 octave apart, 60 Hz - 12 kHz. At each point a half-octave window
(4th-order Butterworth band-pass) and its level against the rest of the signal (60 Hz - 12 kHz
minus the window), per 50 ms frame (25 ms hop). Frames count where the track plays (within 20 dB
of its loud frames, above -70 dBFS) and that are not sibilants (4-12 kHz less than 6 dB under
300 Hz - 4 kHz: those are the de-esser's). Per point:
  share_db    the window's usual level against the rest (median)
  jump_db     how far it stands above share_db in the frames where the window is loudest (its
              top 10 %, median)
  excess_db   jump_db - baseline_db, the median jump of all points (a voice moves everywhere:
              notes, vowels; only what jumps MORE than that is unstable)
Unstable = excess >= 2 dB and jump >= 4 dB. Only jumps up count: a dip never raises the jump,
nothing is ever boosted. Half-octave windows, not 1/6: a 1/6-octave window jumps whenever the
melody moves a harmonic in or out of it.

Proposal (`chain`: one eq line, to paste or to give to `pult run`). Neighbouring unstable points
form one band (split where the excess dips 1.5 dB between two peaks); the strongest --max
(default 4, 1..8) become bells with dyn=1 auto=0:
  freq      the peak of the excess, interpolated between grid points
  q         from the width of the unstable region, as the EQ's q (half-gain width), 0.7..3
  range     -excess, rounded to 0.5 dB, 2 dB at least and at most --range (default 4, 1..6)
  attack    20 ms when the jumps last (100 ms or more: notes, phrases; Zilkov's 20-40 ms),
            2 ms for short spikes but never under two periods of the band (no distortion)
  thr       the EQ detector's envelope peak in the band's loudest frames minus the range, then
            five candidates (-4 .. +4 dB) rendered: the one that lowers the jump most while the
            band's median level falls 1 dB at most (more: it would work as a static cut)
  release   80, 160 or 250 ms: the slowest within 0.1 dB of the best (Zilkov: slow release)
  out       the loudness the cuts took, given back (rounded to 0.1 dB, at most 3): the
            compressor behind sees the level it was set for, and before / after compare at
            equal loudness (Zilkov's rule 1)
A band is dropped (`dropped`, with the reason) when every threshold that catches its jumps also
lowers its median level by more than 1 dB (it is loud all the time: a static cut by ear fits
better) or when the best one lowers its jump by less than 1 dB (automate it, or clip gain).
Then the whole line is rendered and measured; while a third-octave band moves more than 3 dB
from the raw track or the loudness more than 0.5 LU, every range is scaled by 0.75 (its
threshold raised by what the range lost) and it is measured again, down to 0.3 of the ranges
(`effect.ranges_scaled`). A band that moves more than 80 % of the time gets a note: close to a
static cut, judge it by ear first.

Output (JSON):
  chain       the eq line; null when nothing is unstable
  proposal    per band: the settings; `why` = jump, baseline, excess, share, the region (Hz),
              whether the jumps last or are spikes, their median length, the five biggest
              (start / end seconds: where to listen); `effect` = jump and excess measured again
              on the processed track and the EQ's own report (% of time active, median / max cut)
  dropped     unstable regions not proposed, with the reason
  effect      loudness change (LU, with `out`), cuts_loudness_lu (without), makeup_db, per
              third-octave band the change against the raw track (dB), the largest, the worst
              excess before / after, ranges_scaled
  bands       every grid point: hz, share_db, jump_db, excess_db, unstable (the curve)
  spectrum    Zilkov's analyzer: 1/6-octave levels with a 4.5 dB/oct tilt (pivot 1 kHz), max
              hold and average (85 ms frames); `sticks_out` = max-hold peaks 6 dB or more over
              the octave around them: static resonances, for narrow cuts by ear, not dynamic
  frames      50 ms frames: total, active, sibilant (left out), used; notes
--json also writes the JSON to a new file; --chain writes the eq line to a new file (not when
nothing is unstable).

  pult unstable lead.wav --chain dyn.txt
  pult run dyn.txt lead.wav dyn.wav && pult unstable dyn.wav     # what is left
  pult run "$(cat dyn.txt) / comp thr=-24 ratio=2" lead.wav out.wav"#;

const FRAME_S: f64 = 0.05;
const LOW_HZ: f64 = 60.0;
const HIGH_HZ: f64 = 12000.0;
const STEPS_PER_OCT: f64 = 6.0;
/// width of the measuring window around each grid point (octaves)
const WINDOW_OCT: f64 = 0.5;
/// active frames: within this of the loud frames (95th percentile) and above the floor
const ACTIVE_DB: f64 = 20.0;
const FLOOR_DBFS: f64 = -70.0;
/// 4-12 kHz minus 300 Hz - 4 kHz above this: a sibilant frame, left out
const S_GATE_DB: f64 = -6.0;
/// share of a window's frames that count as its loudest
const TOP: f64 = 0.10;
const MARGIN_DB: f64 = 2.0;
const MIN_JUMP_DB: f64 = 4.0;
const MIN_FRAMES: usize = 40;
/// two peaks inside one unstable region are separate bands when the excess dips this far between
const SPLIT_DB: f64 = 1.5;
const Q_MIN: f64 = 0.7;
const Q_MAX: f64 = 3.0;
/// the EQ's q: 1 = about 1.9 octaves at half gain (modules/eq HELP)
const Q1_OCT: f64 = 1.9;
/// the EQ band's detector: a band-pass at the band's q x 1.09, within 0.27..7.3 (modules/eq dynamics.rs)
const DETECTOR_Q: f64 = 1.09;
const RANGE_DEFAULT: f64 = 4.0;
const RANGE_MAX: f64 = 6.0;
const MAX_DEFAULT: usize = 4;
/// threshold candidates around the estimate (dB)
const THR_STEPS: [f64; 5] = [-4.0, -2.0, 0.0, 2.0, 4.0];
/// a band's median level (dB over the used frames) may fall this much under a candidate threshold:
/// more, and the band works as a static cut
const MEDIAN_DROP_MAX: f64 = 1.0;
const REST_FLOOR_DB: f64 = 20.0;
/// a band must lower its jump at least this much (dB) to be proposed
const MIN_GAIN_DB: f64 = 1.0;
/// jumps lasting this long (s) or more get the slower attack
const SUSTAINED_S: f64 = 0.1;
const ATTACK_SUSTAINED_MS: f64 = 20.0;
const ATTACK_SPIKE_MS: f64 = 2.0;
/// release candidates (ms): the slowest one that lowers the jump within 0.1 dB of the best wins
const RELEASES_MS: [f64; 3] = [80.0, 160.0, 250.0];
const TONE_LIMIT_DB: f64 = 3.0;
const LOUDNESS_LIMIT_LU: f64 = 0.5;
/// over a limit, every range is scaled by this, but not under SCALE_MIN of the measured one
const SCALE_STEP: f64 = 0.75;
const SCALE_MIN: f64 = 0.3;
const MAKEUP_MAX_DB: f64 = 3.0;
const TILT_DB_OCT: f64 = 4.5;
/// a band moving more of the time than this (% of the take) gets a note
const BUSY_PCT: f64 = 80.0;
const STICKS_OUT_DB: f64 = 6.0;

struct Options {
    path: String,
    max: usize,
    range: f64,
    json: Option<String>,
    chain: Option<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        path: String::new(),
        max: MAX_DEFAULT,
        range: RANGE_DEFAULT,
        json: None,
        chain: None,
    };
    let mut it = args.iter();
    let mut path = None;
    while let Some(a) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .filter(|v| !v.starts_with("--"))
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "--max" => {
                o.max = value("--max")?
                    .parse()
                    .ok()
                    .filter(|n| (1..=8).contains(n))
                    .ok_or("--max takes 1..8 (the EQ has 8 bands)")?
            }
            "--range" => {
                o.range = value("--range")?
                    .parse::<f64>()
                    .ok()
                    .map(f64::abs)
                    .filter(|r| (1.0..=RANGE_MAX).contains(r))
                    .ok_or("--range takes 1..6 dB (a cut; -4 and 4 mean the same)")?
            }
            "--json" => o.json = Some(value("--json")?),
            "--chain" => o.chain = Some(value("--chain")?),
            flag if flag.starts_with("--") => {
                return Err(format!("unknown unstable option {flag}"))
            }
            p if path.is_none() => path = Some(p.to_string()),
            _ => return Err(HELP.into()),
        }
    }
    o.path = path.ok_or_else(|| HELP.to_string())?;
    Ok(o)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let o = parse(args)?;
    let a = wav::read(Path::new(&o.path))?;
    if a.len() == 0
        || !(16000..=384000).contains(&a.sr)
        || a.ch.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(format!(
            "{}: need finite nonempty audio at 16..384 kHz",
            o.path
        ));
    }
    let mut report = examine(&a, o.max, o.range)?;
    report["file"] = json!(o.path);
    let out = serde_json::to_string_pretty(&report).unwrap() + "\n";
    if let Some(path) = &o.chain {
        match report["chain"].as_str() {
            Some(line) => fs::File::create_new(path)
                .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()))
                .map_err(|e| format!("{path}: {e}"))?,
            None => eprintln!("pult unstable: nothing unstable, {path} not written"),
        }
    }
    if let Some(path) = &o.json {
        fs::File::create_new(path)
            .and_then(|mut f| f.write_all(out.as_bytes()))
            .map_err(|e| format!("{path}: {e}"))?;
    }
    print!("{out}");
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// measuring
// ---------------------------------------------------------------------------------------------

fn frame_len(sr: f64) -> (usize, usize) {
    let n = (FRAME_S * sr).round() as usize;
    (n, n / 2)
}

/// Level (dB, mean square) of every frame of a filtered signal.
fn frames_db(x: &[f64], sr: f64, mut filter: impl FnMut(f64) -> f64) -> Vec<f64> {
    let (n, hop) = frame_len(sr);
    if x.len() < n {
        return vec![];
    }
    let mut cum = Vec::with_capacity(x.len() + 1);
    cum.push(0.0);
    let mut acc = 0.0;
    for &v in x {
        let y = filter(v);
        acc += y * y;
        cum.push(acc);
    }
    (0..(x.len() - n) / hop + 1)
        .map(|t| pow_to_db((cum[t * hop + n] - cum[t * hop]) / n as f64))
        .collect()
}

/// A 4th-order Butterworth band-pass from `lo` to `hi` (-3 dB there, 0 dB at their geometric
/// mean): the 2nd-order low-pass prototype moved to a band and through the bilinear transform,
/// as two biquads.
fn bandpass(lo: f64, hi: f64, sr: f64) -> [Coefs; 2] {
    use realfft::num_complex::Complex;
    let k = 2.0 * sr;
    let warp = |f: f64| k * (std::f64::consts::PI * f.min(0.49 * sr) / sr).tan();
    let (wl, wh) = (warp(lo), warp(hi));
    let (w0, bw) = ((wl * wh).sqrt(), wh - wl);
    // one pole of the prototype; its conjugate gives the conjugates of the same two poles
    let p = Complex::new(
        -std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
    );
    let root = (p * p * bw * bw - 4.0 * w0 * w0).sqrt();
    let mut out = [Coefs::IDENTITY; 2];
    for (c, s) in out
        .iter_mut()
        .zip([(p * bw + root) * 0.5, (p * bw - root) * 0.5])
    {
        // H(s) = s / (s^2 + a1 s + a0) through s = k (1 - 1/z) / (1 + 1/z)
        let (a1, a0) = (-2.0 * s.re, s.norm_sqr());
        let d = k * k + a1 * k + a0;
        *c = Coefs {
            b0: k / d,
            b1: 0.0,
            b2: -k / d,
            a1: (2.0 * a0 - 2.0 * k * k) / d,
            a2: (k * k - a1 * k + a0) / d,
        };
    }
    // 0 dB at the centre
    let fc = (lo * hi).sqrt();
    let g = 10f64.powf(-(out[0].magnitude_db(fc, sr) + out[1].magnitude_db(fc, sr)) / 20.0);
    out[0].b0 *= g;
    out[0].b2 *= g;
    out
}

/// Frames of `x` through the band-pass from `lo` to `hi`.
fn window_db(x: &[f64], sr: f64, lo: f64, hi: f64) -> Vec<f64> {
    let [c1, c2] = bandpass(lo, hi, sr);
    let (mut a, mut b) = (Biquad::default(), Biquad::default());
    frames_db(x, sr, |v| b.process(&c2, a.process(&c1, v)))
}

fn grid(sr: f64) -> Vec<f64> {
    (-60..=60)
        .map(|k| 1000.0 * 2f64.powf(k as f64 / STEPS_PER_OCT))
        .filter(|&f| {
            f >= LOW_HZ * 0.999 && f <= HIGH_HZ && f * 2f64.powf(WINDOW_OCT / 2.0) < 0.45 * sr
        })
        .collect()
}

fn edges(fc: f64) -> (f64, f64) {
    (
        fc * 2f64.powf(-WINDOW_OCT / 2.0),
        fc * 2f64.powf(WINDOW_OCT / 2.0),
    )
}

#[derive(Clone)]
struct Stat {
    /// median of r over the used frames (dB against broadband)
    share: f64,
    jump: f64,
}

/// The band against the rest of the signal (dB): broadband minus the band, as powers (at least
/// REST_FLOOR_DB under the broadband). Against the broadband itself a band that carries much of
/// the power (a low voice's fundamental) would drag its own reference along.
fn against_rest(band: f64, broad: f64) -> f64 {
    let rest = (10f64.powf(broad / 10.0) - 10f64.powf(band / 10.0))
        .max(10f64.powf((broad - REST_FLOOR_DB) / 10.0));
    band - pow_to_db(rest)
}

/// r = band against the rest over the used frames; the jump is the median of r - median(r) over
/// the band's loudest frames.
fn stat(band: &[f64], broad: &[f64], used: &[bool]) -> Option<Stat> {
    let idx: Vec<usize> = (0..band.len()).filter(|&t| used[t]).collect();
    if idx.len() < MIN_FRAMES {
        return None;
    }
    let share = quantile(
        &sorted(idx.iter().map(|&t| against_rest(band[t], broad[t]))),
        0.5,
    )?;
    let loud = quantile(&sorted(idx.iter().map(|&t| band[t])), 1.0 - TOP)?;
    let jump = quantile(
        &sorted(
            idx.into_iter()
                .filter(|&t| band[t] >= loud)
                .map(|t| against_rest(band[t], broad[t]) - share),
        ),
        0.5,
    )?;
    Some(Stat { share, jump })
}

struct Analysis {
    sr: f64,
    grid: Vec<f64>,
    broad: Vec<f64>,
    /// level of each grid point's window per frame (dB)
    levels: Vec<Vec<f64>>,
    used: Vec<bool>,
    frames: usize,
    active: usize,
    sibilant: usize,
    stats: Vec<Option<Stat>>,
    baseline: f64,
}

impl Analysis {
    fn excess(&self, i: usize) -> Option<f64> {
        self.stats[i].as_ref().map(|s| s.jump - self.baseline)
    }

    fn unstable(&self, i: usize) -> bool {
        self.stats[i]
            .as_ref()
            .is_some_and(|s| s.jump >= MIN_JUMP_DB && s.jump - self.baseline >= MARGIN_DB)
    }

    /// The frames where grid point `i` stands at least half its jump above its median share:
    /// the jumps as they happen (for their length and the times to listen to).
    fn jumping(&self, i: usize) -> Vec<usize> {
        let Some(s) = &self.stats[i] else {
            return vec![];
        };
        (0..self.broad.len())
            .filter(|&t| {
                self.used[t]
                    && against_rest(self.levels[i][t], self.broad[t]) - s.share >= 0.5 * s.jump
            })
            .collect()
    }

    /// Times (s) of a frame's start and end.
    fn span(&self, first: usize, last: usize) -> (f64, f64) {
        let (n, hop) = frame_len(self.sr);
        (
            (first * hop) as f64 / self.sr,
            (last * hop + n) as f64 / self.sr,
        )
    }
}

fn analyze(x: &[f64], sr: f64) -> Result<Analysis, String> {
    let broad = window_db(x, sr, LOW_HZ, HIGH_HZ.min(0.45 * sr));
    if broad.len() < MIN_FRAMES {
        return Err(format!(
            "too short: {} frames of 50 ms, need {MIN_FRAMES}",
            broad.len()
        ));
    }
    let loud = quantile(&sorted(broad.iter().copied()), 0.95).unwrap();
    let gate = (loud - ACTIVE_DB).max(FLOOR_DBFS);
    let active: Vec<bool> = broad.iter().map(|&b| b >= gate).collect();
    let high = window_db(x, sr, 4000.0, HIGH_HZ.min(0.45 * sr));
    let mid = window_db(x, sr, 300.0, 4000.0);
    let sib: Vec<bool> = (0..broad.len())
        .map(|t| high[t] - mid[t] > S_GATE_DB)
        .collect();
    let used: Vec<bool> = (0..broad.len()).map(|t| active[t] && !sib[t]).collect();
    let count = used.iter().filter(|&&u| u).count();
    if count < MIN_FRAMES {
        return Err(format!(
            "too little to measure: {count} active non-sibilant frames of 50 ms, need {MIN_FRAMES}"
        ));
    }
    let grid = grid(sr);
    let levels: Vec<Vec<f64>> = grid
        .iter()
        .map(|&fc| {
            let (lo, hi) = edges(fc);
            window_db(x, sr, lo, hi)
        })
        .collect();
    let stats: Vec<Option<Stat>> = levels.iter().map(|l| stat(l, &broad, &used)).collect();
    let baseline = quantile(&sorted(stats.iter().flatten().map(|s| s.jump)), 0.5).unwrap_or(0.0);
    Ok(Analysis {
        sr,
        frames: broad.len(),
        active: active.iter().filter(|&&a| a).count(),
        sibilant: (0..broad.len()).filter(|&t| active[t] && sib[t]).count(),
        grid,
        broad,
        levels,
        used,
        stats,
        baseline,
    })
}

// ---------------------------------------------------------------------------------------------
// proposing
// ---------------------------------------------------------------------------------------------

/// Unstable regions: runs of neighbouring unstable grid points, split where the excess dips
/// SPLIT_DB below the smaller of two peaks.
fn regions(an: &Analysis) -> Vec<(usize, usize)> {
    let mut runs = vec![];
    let mut i = 0;
    while i < an.grid.len() {
        if !an.unstable(i) {
            i += 1;
            continue;
        }
        let start = i;
        while i < an.grid.len() && an.unstable(i) {
            i += 1;
        }
        split(an, start, i - 1, &mut runs);
    }
    runs
}

fn split(an: &Analysis, a: usize, b: usize, out: &mut Vec<(usize, usize)>) {
    let e = |i: usize| an.excess(i).unwrap_or(0.0);
    let peaks: Vec<usize> = (a..=b)
        .filter(|&i| (i == a || e(i) >= e(i - 1)) && (i == b || e(i) > e(i + 1)))
        .collect();
    if peaks.len() >= 2 {
        // the two highest peaks and the lowest point between them
        let mut by_height = peaks.clone();
        by_height.sort_by(|&p, &q| e(q).total_cmp(&e(p)));
        let (p, q) = (
            by_height[0].min(by_height[1]),
            by_height[0].max(by_height[1]),
        );
        let low = (p..=q).min_by(|&x, &y| e(x).total_cmp(&e(y))).unwrap();
        if e(low) < e(p).min(e(q)) - SPLIT_DB && low > a && low < b {
            split(an, a, low - 1, out);
            split(an, low + 1, b, out);
            return;
        }
    }
    out.push((a, b));
}

/// The EQ's q for a bell whose half-gain width is `oct` octaves.
fn q_for_width(oct: f64) -> f64 {
    let shape = |w: f64| 2f64.powf(w / 2.0) / (2f64.powf(w) - 1.0);
    (shape(oct) / shape(Q1_OCT)).clamp(Q_MIN, Q_MAX)
}

struct Band {
    /// grid point of the peak
    peak: usize,
    region: (usize, usize),
    hz: f64,
    q: f64,
    range: f64,
    thr: f64,
    attack: f64,
    release: f64,
    sustained: bool,
    median_run_s: f64,
}

impl Band {
    /// The band with its range scaled; the threshold rises by what the range lost, so the full
    /// (smaller) cut still comes at the same level and the band keeps to the jumps.
    fn text(&self, slot: usize, scale: f64) -> String {
        format!(
            "b{slot}: on=1 freq={} q={:.2} dyn=1 range={:.2} auto=0 thr={:.1} attack={} release={}",
            round_hz(self.hz),
            self.q,
            -(self.range * scale),
            (self.thr + self.range * (1.0 - scale)).min(0.0),
            self.attack,
            self.release
        )
    }
}

fn round_hz(hz: f64) -> f64 {
    if hz < 1000.0 {
        hz.round()
    } else {
        (hz / 10.0).round() * 10.0
    }
}

/// The eq line; `makeup` (dB) = the EQ's output gain, left out at 0.
fn chain_line(bands: &[Band], scale: f64, makeup: f64) -> String {
    let parts: Vec<String> = bands
        .iter()
        .enumerate()
        .map(|(i, b)| b.text(i + 1, scale))
        .collect();
    let out = if makeup != 0.0 {
        format!("out={makeup:.1} ")
    } else {
        String::new()
    };
    format!("eq {out}{}", parts.join(" "))
}

/// Runs of consecutive frames in `top` as (first, last) frame.
fn runs(top: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = vec![];
    for &t in top {
        match out.last_mut() {
            Some(r) if r.1 + 1 == t => r.1 = t,
            _ => out.push((t, t)),
        }
    }
    out
}

/// What the EQ band's detector hears, per frame: the peak (dB) of its envelope, k sqrt(v1^2 +
/// min(v2^2, hp^2)) of a state-variable band-pass at the band's q x 1.09 (modules/eq dynamics.rs).
/// The peak, not the mean: with a fast attack and a slower release the gain follows the envelope's
/// crests (several harmonics in one band beat, and their crests stand 3-7 dB over the RMS).
fn detector_db(x: &[f64], sr: f64, hz: f64, q: f64) -> Vec<f64> {
    let qd = (DETECTOR_Q * q).clamp(0.27, 7.3);
    let (bp, lp) = (
        SvfCoefs::new(Shape::Bandpass, hz, qd, 0.0, sr),
        SvfCoefs::new(Shape::Lowpass, hz, qd, 0.0, sr),
    );
    let (mut fb, mut fl) = (Svf::default(), Svf::default());
    let env: Vec<f64> = x
        .iter()
        .map(|&v| {
            // bp = k v1, lp = v2: the same filter state run twice
            let (b, l) = (fb.process(&bp, v), fl.process(&lp, v));
            let h = v - b - l;
            (b * b + (l * l).min(h * h) / (qd * qd)).sqrt()
        })
        .collect();
    let (n, hop) = frame_len(sr);
    if env.len() < n {
        return vec![];
    }
    (0..(env.len() - n) / hop + 1)
        .map(|t| {
            pult_dsp::util::lin_to_db(
                env[t * hop..t * hop + n]
                    .iter()
                    .fold(0.0, |m: f64, &e| m.max(e)),
            )
        })
        .collect()
}

fn mono(a: &Audio) -> Vec<f64> {
    a.mono().into_iter().map(|v| v as f64).collect()
}

/// Render `chain` over `a` with the engine of `pult run` (latency removed); the report too.
fn render(chain: &str, a: &Audio) -> Result<(Audio, Value), String> {
    let mut s = Session::from_chain_text(FACTORY, chain)?;
    s.prepare(a.sr as f64, a.ch.len());
    let pad = s.latency();
    let mut ch: Vec<Vec<f32>> =
        a.ch.iter()
            .map(|c| {
                c.iter()
                    .copied()
                    .chain(std::iter::repeat(0.0).take(pad))
                    .collect()
            })
            .collect();
    let n = ch[0].len();
    for start in (0..n).step_by(4096) {
        let end = (start + 4096).min(n);
        let mut slices: Vec<&mut [f32]> = ch.iter_mut().map(|c| &mut c[start..end]).collect();
        s.process(&mut slices);
    }
    ch.iter_mut().for_each(|c| {
        c.drain(..pad);
    });
    Ok((Audio { sr: a.sr, ch }, s.report()))
}

/// The jump of grid point `i` on the processed signal, measured on the raw frames, and the
/// change of its average level (dB) over those frames.
fn jump_after(an: &Analysis, y: &[f64], i: usize) -> Option<(f64, f64)> {
    let (lo, hi) = edges(an.grid[i]);
    let band = window_db(y, an.sr, lo, hi);
    let broad = window_db(y, an.sr, LOW_HZ, HIGH_HZ.min(0.45 * an.sr));
    let s = stat(&band, &broad, &an.used)?;
    Some((s.jump, median_db(&band, &an.used)))
}

fn median_db(levels: &[f64], used: &[bool]) -> f64 {
    quantile(
        &sorted(levels.iter().zip(used).filter(|(_, &u)| u).map(|(l, _)| *l)),
        0.5,
    )
    .unwrap_or(DB_FLOOR)
}

/// Settings for one unstable region; the threshold is chosen by rendering. Err = dropped (why).
fn fit_band(
    an: &Analysis,
    a: &Audio,
    x: &[f64],
    region: (usize, usize),
    cap: f64,
) -> Result<Band, String> {
    let (lo, hi) = region;
    let peak = (lo..=hi)
        .max_by(|&p, &q| {
            an.excess(p)
                .unwrap_or(0.0)
                .total_cmp(&an.excess(q).unwrap_or(0.0))
        })
        .unwrap();
    let e = |i: usize| an.excess(i).unwrap_or(0.0);
    // the peak between grid points: a parabola through the peak and its neighbours
    let mut offset = 0.0;
    if peak > 0
        && peak + 1 < an.grid.len()
        && an.stats[peak - 1].is_some()
        && an.stats[peak + 1].is_some()
    {
        let (l, c, r) = (e(peak - 1), e(peak), e(peak + 1));
        let d = l - 2.0 * c + r;
        if d < -1e-9 {
            offset = (0.5 * (l - r) / d).clamp(-0.5, 0.5);
        }
    }
    let hz = an.grid[peak] * 2f64.powf(offset / STEPS_PER_OCT);
    let width = (hi - lo) as f64 / STEPS_PER_OCT + WINDOW_OCT;
    let q = q_for_width(width);
    let excess = e(peak);
    let range = ((excess * 2.0).round() / 2.0).clamp(MARGIN_DB, cap);
    let stat = an.stats[peak].as_ref().unwrap();
    let spans: Vec<f64> = runs(&an.jumping(peak))
        .iter()
        .map(|&(f, l)| an.span(f, l))
        .map(|(s, e)| e - s)
        .collect();
    let median_run_s = quantile(&sorted(spans.into_iter()), 0.5).unwrap_or(0.0);
    let sustained = median_run_s >= SUSTAINED_S - 1e-6;
    // short spikes get a fast attack, but never under two periods of the band (a gain that moves
    // within a cycle of a low band distorts it)
    let attack = if sustained {
        ATTACK_SUSTAINED_MS
    } else {
        ATTACK_SPIKE_MS.max(2000.0 / hz).round()
    };
    // the detector's level in its own loudest frames, then the gain reaches the full range there
    let det = detector_db(x, an.sr, hz, q);
    let det_used: Vec<f64> = (0..det.len())
        .filter(|&t| an.used[t])
        .map(|t| det[t])
        .collect();
    let loud = quantile(&sorted(det_used.iter().copied()), 1.0 - TOP).unwrap();
    let top_level = quantile(
        &sorted(det_used.iter().copied().filter(|&d| d >= loud)),
        0.5,
    )
    .unwrap();
    let estimate = top_level - range;
    let mut band = Band {
        peak,
        region,
        hz,
        q,
        range,
        thr: 0.0,
        attack,
        release: RELEASES_MS[1],
        sustained,
        median_run_s,
    };
    let before = stat.jump;
    let median_before = median_db(&an.levels[peak], &an.used);
    let debug = std::env::var_os("PULT_UNSTABLE_DEBUG").is_some();
    // how much a setting lowers the jump; None when it lowers the band's median level too much
    let lowers = |band: &Band| -> Result<Option<f64>, String> {
        let (y, _) = render(&chain_line(std::slice::from_ref(band), 1.0, 0.0), a)?;
        let Some((after, median_after)) = jump_after(an, &mono(&y), peak) else {
            return Ok(None);
        };
        if debug {
            eprintln!("{:.0} Hz thr {} release {}: jump {before:.2} -> {after:.2}, median level {median_before:.2} -> {median_after:.2}", band.hz, band.thr, band.release);
        }
        Ok((median_before - median_after <= MEDIAN_DROP_MAX).then_some(before - after))
    };
    // the threshold at the middle release, then the slowest release that does as well
    let mut best: Option<(f64, f64)> = None; // (thr, lowered by)
    for step in THR_STEPS {
        band.thr = round_to((estimate + step).clamp(-90.0, 0.0), 1);
        if let Some(lowered) = lowers(&band)? {
            if best.is_none_or(|(_, l)| lowered > l + 0.05) {
                best = Some((band.thr, lowered));
            }
        }
    }
    let Some((thr, mut lowered)) = best else {
        return Err(format!("every threshold that catches the jumps also lowers the band's median level by more than {MEDIAN_DROP_MAX} dB: it is loud all the time, a static cut (by ear) fits better"));
    };
    band.thr = thr;
    let mut results = vec![(RELEASES_MS[1], lowered)];
    for release in [RELEASES_MS[0], RELEASES_MS[2]] {
        band.release = release;
        if let Some(l) = lowers(&band)? {
            results.push((release, l));
        }
    }
    let top = results.iter().map(|r| r.1).fold(f64::MIN, f64::max);
    (band.release, lowered) = results
        .into_iter()
        .filter(|r| r.1 >= top - 0.1)
        .max_by(|p, q| p.0.total_cmp(&q.0))
        .unwrap();
    if lowered < MIN_GAIN_DB {
        return Err(format!("a dynamic band lowers its jump by {lowered:.2} dB only (under {MIN_GAIN_DB}): the jumps are not louder than the rest of the band; automate it or use clip gain"));
    }
    Ok(band)
}

// ---------------------------------------------------------------------------------------------
// the analyzer view
// ---------------------------------------------------------------------------------------------

/// 1/6-octave levels (dB, mean square) per 85 ms frame, then max hold and the average over the
/// loud frames, both tilted by TILT_DB_OCT around 1 kHz.
fn spectrum(x: &[f64], sr: f64, grid: &[f64]) -> Value {
    let len = ((0.085 * sr / 4.0).round() as usize * 4).max(16);
    let size = len.next_power_of_two();
    let mut stft = Stft::with_window(size, len);
    let hz_per_bin = sr / size as f64;
    // bins of each band with the share of their width inside it
    let parts: Vec<Vec<(usize, f64)>> = grid
        .iter()
        .map(|&fc| {
            let (lo, hi) = (fc * 2f64.powf(-1.0 / 12.0), fc * 2f64.powf(1.0 / 12.0));
            let first = ((lo / hz_per_bin - 0.5).floor().max(1.0)) as usize;
            let last = ((hi / hz_per_bin + 0.5).ceil() as usize).min(size / 2);
            (first..=last)
                .filter_map(|k| {
                    let (b_lo, b_hi) =
                        ((k as f64 - 0.5) * hz_per_bin, (k as f64 + 0.5) * hz_per_bin);
                    let share = (hi.min(b_hi) - lo.max(b_lo)).max(0.0) / hz_per_bin;
                    (share > 0.0).then_some((k, share))
                })
                .collect()
        })
        .collect();
    // sqrt-Hann window: sum of w^2 = len / 2; one-sided bins count twice
    let norm = 4.0 / (size as f64 * len as f64);
    let mut frames: Vec<Vec<f64>> = vec![];
    for &v in x {
        if stft.push(v) {
            let s = stft.spectrum();
            frames.push(
                parts
                    .iter()
                    .map(|p| p.iter().map(|&(k, w)| s[k].norm_sqr() * w).sum::<f64>() * norm)
                    .collect(),
            );
        }
    }
    let totals: Vec<f64> = frames.iter().map(|f| pow_to_db(f.iter().sum())).collect();
    let loud = quantile(&sorted(totals.iter().copied()), 0.95).unwrap_or(DB_FLOOR);
    let tilt = |fc: f64| TILT_DB_OCT * (fc / 1000.0).log2();
    let mut max = vec![DB_FLOOR; grid.len()];
    let mut avg = vec![0.0; grid.len()];
    let mut count = 0usize;
    for (f, &total) in frames.iter().zip(&totals) {
        for (i, &p) in f.iter().enumerate() {
            max[i] = max[i].max(pow_to_db(p));
        }
        if total >= (loud - ACTIVE_DB).max(FLOOR_DBFS) {
            count += 1;
            avg.iter_mut().zip(f).for_each(|(a, p)| *a += p);
        }
    }
    let max_t: Vec<f64> = grid
        .iter()
        .zip(&max)
        .map(|(&fc, &m)| m + tilt(fc))
        .collect();
    let bands: Vec<Value> = grid
        .iter()
        .enumerate()
        .map(|(i, &fc)| json!({"hz": round_hz(fc), "max_db": round_to(max_t[i], 1), "avg_db": round_to(pow_to_db(avg[i] / count.max(1) as f64) + tilt(fc), 1)}))
        .collect();
    // max-hold peaks over their octave around (+-1/2 octave each side, the median)
    let half = (STEPS_PER_OCT / 2.0) as usize;
    let sticks: Vec<Value> = (0..grid.len())
        .filter_map(|i| {
            let (a, b) = (i.saturating_sub(half), (i + half).min(grid.len() - 1));
            let around = quantile(&sorted((a..=b).filter(|&j| j != i).map(|j| max_t[j])), 0.5)?;
            let local_max = (a..=b).all(|j| max_t[j] <= max_t[i]);
            (local_max && max_t[i] - around >= STICKS_OUT_DB).then(
                || json!({"hz": round_hz(grid[i]), "above_db": round_to(max_t[i] - around, 1)}),
            )
        })
        .collect();
    json!({"tilt_db_per_oct": TILT_DB_OCT, "pivot_hz": 1000, "bandwidth_oct": 1.0 / STEPS_PER_OCT, "frame_ms": round_to(len as f64 / sr * 1000.0, 1),
           "note": "levels are mean square per 1/6 octave plus the tilt; below about 150 Hz the 85 ms frames are coarser than the band",
           "bands": bands, "sticks_out": sticks})
}

// ---------------------------------------------------------------------------------------------
// the report
// ---------------------------------------------------------------------------------------------

fn ltas(a: &Audio) -> Vec<Option<f64>> {
    let mut l = Ltas::new(a.sr as f64, a.ch.len());
    let mut ch = a.ch.clone();
    for start in (0..a.len()).step_by(8192) {
        let end = (start + 8192).min(a.len());
        let slices: Vec<&mut [f32]> = ch.iter_mut().map(|c| &mut c[start..end]).collect();
        l.push_block(&slices);
    }
    l.bands_db()
}

/// Per third-octave band (within 50 dB of the strongest), processed minus raw (dB).
fn tone_change(raw: &[Option<f64>], out: &[Option<f64>]) -> Vec<(&'static str, f64)> {
    let top = raw.iter().flatten().cloned().fold(DB_FLOOR, f64::max);
    band_names()
        .into_iter()
        .zip(raw.iter().zip(out))
        .filter_map(|(name, (r, o))| match (r, o) {
            (Some(r), Some(o)) if *r > top - 50.0 && *r > -120.0 => Some((name, o - r)),
            _ => None,
        })
        .collect()
}

fn examine(a: &Audio, max: usize, cap: f64) -> Result<Value, String> {
    let sr = a.sr as f64;
    let x = mono(a);
    let an = analyze(&x, sr)?;
    let mut notes: Vec<String> = vec![];
    let mut regs = regions(&an);
    regs.sort_by(|p, q| {
        let top = |r: &(usize, usize)| {
            (r.0..=r.1)
                .map(|i| an.excess(i).unwrap_or(0.0))
                .fold(f64::MIN, f64::max)
        };
        top(q).total_cmp(&top(p))
    });
    let mut bands: Vec<Band> = vec![];
    let mut dropped: Vec<Value> = vec![];
    for reg in regs {
        if bands.len() >= max {
            let i = (reg.0..=reg.1)
                .max_by(|&p, &q| {
                    an.excess(p)
                        .unwrap_or(0.0)
                        .total_cmp(&an.excess(q).unwrap_or(0.0))
                })
                .unwrap();
            dropped.push(json!({"hz": round_hz(an.grid[i]), "excess_db": round_to(an.excess(i).unwrap_or(0.0), 1), "reason": format!("beyond --max {max}")}));
            continue;
        }
        match fit_band(&an, a, &x, reg, cap) {
            Ok(b) => bands.push(b),
            Err(why) => {
                let i = (reg.0..=reg.1)
                    .max_by(|&p, &q| {
                        an.excess(p)
                            .unwrap_or(0.0)
                            .total_cmp(&an.excess(q).unwrap_or(0.0))
                    })
                    .unwrap();
                dropped.push(json!({"hz": round_hz(an.grid[i]), "excess_db": round_to(an.excess(i).unwrap_or(0.0), 1), "reason": why}));
            }
        }
    }
    bands.sort_by(|p, q| p.hz.total_cmp(&q.hz));
    let worst = |an: &Analysis| {
        (0..an.grid.len())
            .filter_map(|i| an.excess(i))
            .fold(DB_FLOOR, f64::max)
    };
    let raw_tone = ltas(a);
    let raw_lufs = integrated(&a.ch, sr);
    // render the whole proposal: the cuts, then the EQ's output gain that gives the loudness back
    // (the compressor behind it sees the level it was set for; equal-loudness comparison, Zilkov's
    // rule 1); scale the ranges down while a band moves more than 3 dB from the raw track
    let mut effect = Value::Null;
    let mut per_band: Vec<Value> = vec![];
    let mut chain = Value::Null;
    if !bands.is_empty() {
        let mut scale = 1.0;
        loop {
            let (cut, _) = render(&chain_line(&bands, scale, 0.0), a)?;
            let cuts_lu = integrated(&cut.ch, sr) - raw_lufs;
            let makeup = round_to((-cuts_lu).clamp(0.0, MAKEUP_MAX_DB), 1);
            let line = chain_line(&bands, scale, makeup);
            let (y, report) = render(&line, a)?;
            let tone = tone_change(&raw_tone, &ltas(&y));
            let largest =
                tone.iter()
                    .map(|t| t.1)
                    .fold(0.0f64, |m, d| if d.abs() > m.abs() { d } else { m });
            let loudness = integrated(&y.ch, sr) - raw_lufs;
            let over = largest.abs() > TONE_LIMIT_DB || loudness.abs() > LOUDNESS_LIMIT_LU;
            if over && scale * SCALE_STEP >= SCALE_MIN {
                scale *= SCALE_STEP;
                continue;
            }
            let after = analyze(&mono(&y), sr)?;
            let dyn_report: Vec<Value> = report["slots"][0]["did"]["dynamic"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            per_band = bands
                .iter()
                .enumerate()
                .map(|(k, b)| {
                    let eq = dyn_report.iter().find(|d| d["band"] == json!(k + 1)).cloned().unwrap_or(Value::Null);
                    json!({"jump_db": after.stats[b.peak].as_ref().map(|s| round_to(s.jump, 1)), "excess_db": after.excess(b.peak).map(|e| round_to(e, 1)),
                           "active_pct": eq["active_pct"], "median_cut_db": eq["median_db"], "max_cut_db": eq["max_db"]})
                })
                .collect();
            for (k, (b, eq)) in bands.iter().zip(&per_band).enumerate() {
                if eq["active_pct"].as_f64().is_some_and(|p| p > BUSY_PCT) {
                    notes.push(format!("b{} ({} Hz) moves {}% of the time: it is close to a static cut; listen, or try `gain` near its median cut instead (pult help eq)", k + 1, round_hz(b.hz), eq["active_pct"]));
                }
            }
            effect = json!({
                "loudness_change_lu": round_to(loudness, 2),
                "cuts_loudness_lu": round_to(cuts_lu, 2),
                "makeup_db": makeup,
                "tone_change_db": tone.iter().map(|(n, d)| (n.to_string(), json!(round_to(*d, 2)))).collect::<serde_json::Map<_, _>>(),
                "largest_tone_change_db": round_to(largest, 2),
                "worst_excess_before_db": round_to(worst(&an), 1),
                "worst_excess_after_db": round_to(worst(&after), 1),
                "ranges_scaled": round_to(scale, 3),
            });
            if over {
                notes.push(format!("even with the ranges scaled to {scale:.2} the proposal moves a band {largest:+.1} dB and the loudness {loudness:+.2} LU (limits {TONE_LIMIT_DB} dB, {LOUDNESS_LIMIT_LU} LU): fewer bands (--max) or a smaller --range"));
            }
            chain = json!(line);
            for b in bands.iter_mut() {
                b.thr = round_to((b.thr + b.range * (1.0 - scale)).min(0.0), 1);
                b.range *= scale;
            }
            break;
        }
    }
    let proposal: Vec<Value> = bands
        .iter()
        .zip(per_band)
        .enumerate()
        .map(|(k, (b, effect))| {
            let s = an.stats[b.peak].as_ref().unwrap();
            let mut loudest: Vec<(f64, f64, f64)> = runs(&an.jumping(b.peak))
                .into_iter()
                .map(|(f, l)| {
                    let (t0, t1) = an.span(f, l);
                    let jump = (f..=l).map(|t| against_rest(an.levels[b.peak][t], an.broad[t]) - s.share).fold(f64::MIN, f64::max);
                    (t0, t1, jump)
                })
                .collect();
            loudest.sort_by(|p, q| q.2.total_cmp(&p.2));
            loudest.truncate(5);
            json!({
                "band": k + 1, "hz": round_hz(b.hz), "q": round_to(b.q, 2), "range_db": round_to(-b.range, 2), "thr_db": b.thr,
                "attack_ms": b.attack, "release_ms": b.release,
                "why": {
                    "jump_db": round_to(s.jump, 1), "baseline_db": round_to(an.baseline, 1), "excess_db": round_to(s.jump - an.baseline, 1),
                    "share_db": round_to(s.share, 1),
                    "region_hz": [round_hz(an.grid[b.region.0]), round_hz(an.grid[b.region.1])],
                    "jumps": if b.sustained { "sustained (notes, phrases)" } else { "short spikes" },
                    "median_run_ms": round_to(b.median_run_s * 1000.0, 0),
                    "loudest_runs": loudest.iter().map(|(t0, t1, j)| json!({"start_s": round_to(*t0, 2), "end_s": round_to(*t1, 2), "jump_db": round_to(*j, 1)})).collect::<Vec<_>>(),
                },
                "effect": effect,
            })
        })
        .collect();
    if bands.is_empty() {
        notes.push("nothing unstable: no band jumps 2 dB more than the median band".into());
    } else {
        notes.push("put the eq in front of the compressor (dynamic EQ -> comp); cuts only, within the measured jump".into());
    }
    let grid_json: Vec<Value> = (0..an.grid.len())
        .map(|i| match &an.stats[i] {
            Some(s) => json!({"hz": round_hz(an.grid[i]), "share_db": round_to(s.share, 1), "jump_db": round_to(s.jump, 1), "excess_db": round_to(s.jump - an.baseline, 1), "unstable": an.unstable(i)}),
            None => json!({"hz": round_hz(an.grid[i]), "share_db": null, "jump_db": null, "excess_db": null, "unstable": false}),
        })
        .collect();
    let used = an.used.iter().filter(|&&u| u).count();
    Ok(json!({
        "sample_rate_hz": a.sr, "channels": a.ch.len(), "duration_s": round_to(a.seconds(), 3),
        "chain": chain,
        "proposal": proposal,
        "dropped": dropped,
        "effect": effect,
        "baseline_db": round_to(an.baseline, 1),
        "frames": {"frame_ms": FRAME_S * 1000.0, "hop_ms": FRAME_S * 500.0, "total": an.frames, "active": an.active, "sibilant": an.sibilant, "used": used},
        "bands": grid_json,
        "spectrum": spectrum(&x, sr, &an.grid),
        "notes": notes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bandpass_is_the_butterworth_band_pass() {
        // scipy.signal.butter(2, [lo, hi], btype='band', fs=48000) at 1 kHz +- 1/4 octave, read at
        // -2, -1, -1/2, -1/4, 0, +1/4, +1/2, +1, +2 octaves
        let sr = 48000.0;
        let (lo, hi) = (1000.0 * 2f64.powf(-0.25), 1000.0 * 2f64.powf(0.25));
        let c = bandpass(lo, hi, sr);
        let want = [-41.3, -25.4, -12.5, -3.0, 0.0, -3.0, -12.6, -25.4, -41.7];
        for (oct, w) in [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]
            .iter()
            .zip(want)
        {
            let f = 1000.0 * 2f64.powf(*oct);
            let db = c[0].magnitude_db(f, sr) + c[1].magnitude_db(f, sr);
            assert!((db - w).abs() < 0.1, "{f} Hz: {db} dB, scipy {w}");
        }
    }

    #[test]
    fn q_follows_the_width() {
        assert!((q_for_width(Q1_OCT) - 1.0).abs() < 1e-9);
        assert!(q_for_width(0.5) > q_for_width(1.0) && q_for_width(1.0) > q_for_width(1.5));
        assert_eq!(q_for_width(0.1), Q_MAX);
        assert_eq!(q_for_width(4.0), Q_MIN);
    }

    #[test]
    fn the_detector_reads_a_sine_at_its_peak() {
        // a sine at the band's frequency reads its peak amplitude (the EQ's sine-peak scale);
        // an octave off it reads well under
        let sr = 48000.0;
        let sine = |hz: f64| {
            (0..48000)
                .map(|i| 0.09 * (std::f64::consts::TAU * hz * i as f64 / sr).sin())
                .collect::<Vec<f64>>()
        };
        let level = |x: &[f64]| {
            detector_db(x, sr, 2500.0, 1.7)[10..]
                .iter()
                .fold(f64::MIN, |m: f64, &d| m.max(d))
        };
        assert!(
            (level(&sine(2500.0)) - 0.09f64.log10() * 20.0).abs() < 0.2,
            "{}",
            level(&sine(2500.0))
        );
        assert!(
            level(&sine(5000.0)) < 0.09f64.log10() * 20.0 - 6.0,
            "{}",
            level(&sine(5000.0))
        );
    }
}
