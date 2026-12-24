//! Sibilants on one fader: find every S / Sh of a vocal take, level them by clip gain to one
//! level relative to their phrase, flag smeared (lisped) ones. Notes: `cli/SIBILANTS.md`.
use crate::{
    check::{quantile, sorted},
    wav::{self, Audio},
};
use pult_dsp::{
    lufs,
    spectrum::{band_names, Ltas},
    stft::Stft,
    util::{db_to_lin, pow_to_db, round_to},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, f64::consts::PI, fs, io::Write, path::Path};

pub const HELP: &str = r#"pult sibilants <vox.wav> [--depth dB] [--max-cut dB] [--out new.wav]
               [--against processed.wav] [--json new.json]

Finds every sibilant (s, sh, ch, the hiss of a t) in a vocal take and lowers
each one by clip gain so that all of them sit at ONE level relative to their
phrase: the per-sibilant clip-gain pass of a mixing engineer, with --depth as
the one fader for all of them. Never raises anything. Works on any mono or
stereo vocal file at 32..192 kHz (a dry take, a bounced lead, a double); the
same gain goes to both channels. No file is written without --out / --json.

  --depth    the line, in dB relative to the phrase (K-weighted, as LUFS;
             -40..0): every sibilant louder than that comes down to it,
             quieter ones stay. Default: this take's median sibilant + 3 dB
             (at most 0): only the ones that stick out move. The raw P120
             takes: median -2.9 / -6.8 dB, so the default line is 0 / -3.8
             and 7 sibilants of 32 / 24 move (cli/SIBILANTS.md). Lower =
             more: at the median line about half of them move.
  --max-cut  the most one sibilant is lowered (dB, 0..24, default 12).
  --out      the leveled take: same rate, channels and timing, 32-bit float.
  --against  an aligned processed version of the same take (a de-esser's
             output, `pult run deess ...`): the sibilants and vowels found in
             <vox.wav> are measured in it too (`against` in the report).
  --json     also save the report. New paths only, nothing is overwritten.

What counts (10.7 ms frames every 2.7 ms): a run of frames where 4-16 kHz
is at least as strong as the body (80-1500 Hz), at least 30 ms long (runs
under 10 ms apart merge), louder than the take's loud level (p95) - 40 dB.
Its level: its K-weighted loudness minus that of the voiced frames (vowels)
within 1.5 s on both sides, its phrase. Kinds, from the run's spectrum:
  s         a sharp tooth: the top (5-12.5 kHz) 10 dB or more over the
            2-3.2 kHz third octaves (power mean);
  smeared   no tooth and 2.5-6.3 kHz flat within 6 dB. Leveled like the
            rest AND listed under `smeared`: a lisped / blurred S is not a
            loudness problem (Zilkov cleans the lows under it and draws a
            narrow lift on top). Report only: nothing else is done to it.
  sh        the rest, when the spectrum peaks under 4.5 kHz (else s).
Not counted, listed under `skipped`: `other` (the spectrum peaks under
2.25 kHz: a breath, a kh), `quiet` (more than 15 dB under the phrase: a
tail, a soft t), `no_phrase` (no 100 ms of vowels within 1.5 s).

The clip gain: constant over the sibilant, raised-cosine fades of 10 ms
centred on its edges (5 ms of each fade lies in the neighbouring vowel), so
nothing clicks; every other sample is untouched, bit for bit.

Report: `median_db`, `depth_db`; `before` / `after`: the counted sibilants'
level relative to their phrase (p10, p50, p90, max, spread_db = p90 - p10);
`cut`: how many were lowered, median and max dB; `outside`: what everything
else lost: `voiced` (vowel frames) and `all` (every sample outside the
counted sibilants), over the take and in the worst 400 ms; `loudness`;
`tone_change_db`: third octaves 1-20 kHz of the whole take, after minus
before (a de-esser's band loss, for comparison); `events`: every counted
sibilant (start, end, kind, peak and centroid Hz, level, cut); `smeared`:
the flagged ones with their third-octave profile 2-12.5 kHz (dB under its
loudest band), `skipped`.

  pult sibilants lead.wav
  pult sibilants lead.wav --depth -6 --out lead_s.wav --json lead_s.json
  pult run deess lead.wav lead_ds.wav && pult sibilants lead.wav --against lead_ds.wav"#;

// ---- detection ------------------------------------------------------------------------------
/// analysis window (ms); the hop is a quarter of it
const WINDOW_MS: f64 = 10.7;
/// the voice's body and the sibilance band (Hz)
const BODY: (f64, f64) = (80., 1500.);
const HIGH: (f64, f64) = (4000., 16000.);
/// a frame is fricative when HIGH reaches BODY + this (dB)
const FRICATIVE_DB: f64 = 0.;
/// a frame is voiced (a vowel, part of the phrase) when HIGH stays under BODY + this (dB)
const VOICED_DB: f64 = -6.;
/// frames this far under the take's loud level (p95 of the frames) are silence
const FLOOR_DB: f64 = 40.;
/// voiced frames this far under the loud level do not count for a phrase
const PHRASE_GATE_DB: f64 = 25.;
/// fricative runs closer than this merge; shorter runs are not sibilants
const GAP_MS: f64 = 10.;
const MIN_MS: f64 = 30.;
/// the phrase: voiced frames within this of the sibilant, at least MIN_PHRASE_MS of them
const CONTEXT_S: f64 = 1.5;
const MIN_PHRASE_MS: f64 = 100.;
/// voiced frames this close to a sibilant are left out of its phrase (and of `outside`)
const MARGIN_MS: f64 = 10.;
/// sibilants more than this under their phrase are not counted (breaths, tails)
const QUIET_DB: f64 = -15.;
// ---- kinds (third-octave bands of the run's spectrum, 1 kHz .. 16 kHz) -----------------------
/// top tooth (5-12.5 kHz) over the 2-3.2 kHz power mean: a sharp S
const SHARP_DB: f64 = 10.;
/// a run whose spectrum (2-16 kHz, smoothed over 3 bins) peaks under OTHER_HZ is a breath or a
/// kh, not a sibilant; one that is neither sharp nor smeared is an s from S_HZ up, else sh
const OTHER_HZ: f64 = 2250.;
const S_HZ: f64 = 4500.;
/// no tooth and 2.5-6.3 kHz within this range (dB): smeared; otherwise the peak decides
const FLAT_DB: f64 = 6.;
/// third-octave centres 1000 * 2^(k/3), k = 0..12: 1k .. 16k
const BANDS: usize = 13;
const B2K: usize = 3;
const B2_5K: usize = 4;
const B3_2K: usize = 5;
const B6_3K: usize = 8;
const B5K: usize = 7;
const B12_5K: usize = 11;
/// default depth: this far above the take's median sibilant (only the ones that stick out move)
const ABOVE_MEDIAN_DB: f64 = 3.;
// ---- the clip gain ----------------------------------------------------------------------------
const FADE_MS: f64 = 10.;
/// a block of `outside` counts with at least this much voiced time (ms)
const BLOCK_S: f64 = 0.4;
const BLOCK_MIN_MS: f64 = 50.;

struct Options<'a> {
    input: &'a str,
    paths: BTreeMap<&'a str, &'a str>,
    depth: Option<f64>,
    max_cut: f64,
}

fn parse(args: &[String]) -> Result<Options<'_>, String> {
    let mut args = args.iter().map(String::as_str);
    let input = args
        .next()
        .filter(|a| !a.is_empty() && !a.starts_with('-'))
        .ok_or("sibilants needs a vocal WAV. See pult help sibilants")?;
    let mut paths = BTreeMap::new();
    while let Some(k) = args.next() {
        if !matches!(k, "--depth" | "--max-cut" | "--out" | "--against" | "--json") {
            return Err(format!("unknown sibilants option {k}"));
        }
        // a negative number is a value, not an option
        let v = args
            .next()
            .filter(|s| !s.is_empty() && !s.starts_with("--"))
            .ok_or_else(|| format!("{k} needs a value"))?;
        if paths.insert(k, v).is_some() {
            return Err(format!("duplicate {k}"));
        }
    }
    let number = |k: &str, lo: f64, hi: f64| -> Result<Option<f64>, String> {
        paths
            .get(k)
            .map(|s| {
                s.parse::<f64>()
                    .ok()
                    .filter(|x| (lo..=hi).contains(x))
                    .ok_or_else(|| format!("{k} must be in {lo}..{hi}"))
            })
            .transpose()
    };
    Ok(Options {
        depth: number("--depth", -40., 0.)?,
        max_cut: number("--max-cut", 0., 24.)?.unwrap_or(12.),
        input,
        paths,
    })
}

/// |K(f)|^2 of BS.1770's K-weighting from its analog prototype (shelf + high-pass), so levels
/// here read as LUFS do.
pub(crate) fn k_weight(f: f64) -> f64 {
    let w = 2. * PI * f;
    let (w0, q) = (2. * PI * 1681.974450955533, 0.7071752369554196);
    let vh = 10f64.powf(3.999843853973347 / 20.);
    let vb = vh.powf(0.4996667741545416);
    let num = (w0 * w0 - vh * w * w).powi(2) + (vb * w0 / q * w).powi(2);
    let den = (w0 * w0 - w * w).powi(2) + (w0 / q * w).powi(2);
    let (w1, q1) = (2. * PI * 38.13547087602444, 0.5003270373238773);
    let hp = (w * w).powi(2) / ((w1 * w1 - w * w).powi(2) + (w1 / q1 * w).powi(2));
    num / den * hp
}

/// Per-frame powers of one signal (the mean of its channels).
struct Frames {
    /// frame i covers samples [ends[i] - len, ends[i])
    ends: Vec<usize>,
    len: usize,
    hop: usize,
    body: Vec<f64>,
    high: Vec<f64>,
    /// K-weighted power
    k: Vec<f64>,
}

/// An analysis STFT with a window of `ms` (a multiple of 4 samples) in a power-of-two frame.
pub(crate) fn setup(sr: f64, ms: f64) -> Stft {
    let len = ((ms * 0.001 * sr / 4.).round() as usize * 4).max(16);
    Stft::with_window(len.next_power_of_two(), len)
}

/// Run an analysis STFT (`setup(sr, ms)`) over `x`; `visit(frame index, end sample, bin
/// powers)` for every frame with a full window. Returns (window, hop) in samples.
pub(crate) fn scan(x: &[f64], sr: f64, ms: f64, mut visit: impl FnMut(usize, usize, &[f64])) -> (usize, usize) {
    let mut st = setup(sr, ms);
    let mut power = vec![0.; st.bins()];
    let mut n = 0;
    for (i, &v) in x.iter().enumerate() {
        // analysis only: nothing is resynthesized, the next hop overwrites the spectrum
        if st.push(v) && i + 1 >= st.window_len() {
            for (p, b) in power.iter_mut().zip(st.spectrum()) {
                *p = b.norm_sqr();
            }
            visit(n, i + 1, &power);
            n += 1;
        }
    }
    (st.window_len(), st.hop())
}

pub(crate) fn mono(a: &Audio) -> Vec<f64> {
    let k = 1. / a.ch.len() as f64;
    (0..a.len()).map(|i| a.ch.iter().map(|c| c[i] as f64).sum::<f64>() * k).collect()
}

impl Frames {
    fn of(a: &Audio) -> Frames {
        let sr = a.sr as f64;
        let st = setup(sr, WINDOW_MS);
        let hz = sr / st.frame() as f64;
        let bin = |f: f64| ((f / hz).round() as usize).min(st.bins() - 1);
        let (body, high) = ((bin(BODY.0), bin(BODY.1)), (bin(HIGH.0), bin(HIGH.1.min(0.45 * sr))));
        let kw: Vec<f64> = (0..st.bins()).map(|b| k_weight(b as f64 * hz)).collect();
        let mut f = Frames { ends: vec![], len: 0, hop: 0, body: vec![], high: vec![], k: vec![] };
        let (len, hop) = scan(&mono(a), sr, WINDOW_MS, |_, end, p| {
            f.ends.push(end);
            f.body.push(p[body.0..body.1].iter().sum());
            f.high.push(p[high.0..high.1].iter().sum());
            f.k.push(p.iter().zip(&kw).map(|(a, b)| a * b).sum());
        });
        (f.len, f.hop) = (len, hop);
        f
    }
    fn centre(&self, i: usize) -> usize {
        self.ends[i] - self.len / 2
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    S,
    Sh,
    Smeared,
    Quiet,
    Other,
    NoPhrase,
}
impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::S => "s",
            Kind::Sh => "sh",
            Kind::Smeared => "smeared",
            Kind::Quiet => "quiet",
            Kind::Other => "other",
            Kind::NoPhrase => "no_phrase",
        }
    }
    fn counted(self) -> bool {
        matches!(self, Kind::S | Kind::Sh | Kind::Smeared)
    }
}

struct Event {
    /// frames [first, last]
    first: usize,
    last: usize,
    /// samples [start, end)
    start: usize,
    end: usize,
    /// voiced frames of its phrase
    phrase: Vec<usize>,
    kind: Kind,
    rel_db: f64,
    peak_hz: f64,
    centroid_hz: f64,
    /// third-octave levels 1k..16k, dB relative to the loudest of them
    bands: [f64; BANDS],
    cut_db: f64,
}

/// Fricative runs, their phrases and kinds. `voiced`: the frames phrases are measured on.
fn find(a: &Audio, f: &Frames) -> (Vec<Event>, Vec<bool>) {
    let sr = a.sr as f64;
    let n = f.k.len();
    let frames_of = |ms: f64| (ms * 0.001 * sr / f.hop as f64).round() as usize;
    let levels = sorted(f.k.iter().map(|&p| pow_to_db(p)));
    let loud = quantile(&levels, 0.95).unwrap_or(-200.);
    let fricative: Vec<bool> = (0..n)
        .map(|i| pow_to_db(f.k[i]) > loud - FLOOR_DB && pow_to_db(f.high[i]) >= pow_to_db(f.body[i]) + FRICATIVE_DB)
        .collect();
    let mut runs: Vec<(usize, usize)> = vec![];
    let gap = frames_of(GAP_MS);
    for i in (0..n).filter(|&i| fricative[i]) {
        match runs.last_mut() {
            Some(r) if i - r.1 <= gap + 1 => r.1 = i,
            _ => runs.push((i, i)),
        }
    }
    let min = frames_of(MIN_MS);
    runs.retain(|r| r.1 + 1 - r.0 >= min);
    // voiced frames: under the gate, away from every run
    let margin = frames_of(MARGIN_MS);
    let mut voiced: Vec<bool> = (0..n)
        .map(|i| pow_to_db(f.k[i]) > loud - PHRASE_GATE_DB && pow_to_db(f.high[i]) < pow_to_db(f.body[i]) + VOICED_DB)
        .collect();
    for r in &runs {
        voiced[r.0.saturating_sub(margin)..(r.1 + margin + 1).min(n)].fill(false);
    }
    let context = frames_of(CONTEXT_S * 1000.);
    let min_phrase = frames_of(MIN_PHRASE_MS);
    let mut events: Vec<Event> = runs
        .iter()
        .map(|&(first, last)| {
            let phrase: Vec<usize> = (first.saturating_sub(context)..(last + context + 1).min(n)).filter(|&i| voiced[i]).collect();
            let level = pow_to_db(mean(first..=last, &f.k));
            let rel_db = if phrase.len() >= min_phrase { level - pow_to_db(mean(phrase.iter().copied(), &f.k)) } else { f64::NAN };
            Event {
                first,
                last,
                start: f.centre(first) - f.hop / 2,
                end: (f.centre(last) + f.hop / 2).min(a.len()),
                phrase,
                kind: Kind::NoPhrase,
                rel_db,
                peak_hz: 0.,
                centroid_hz: 0.,
                bands: [0.; BANDS],
                cut_db: 0.,
            }
        })
        .collect();
    spectra(a, &mut events);
    (events, voiced)
}

fn mean(frames: impl Iterator<Item = usize>, p: &[f64]) -> f64 {
    let (mut s, mut c) = (0., 0usize);
    for i in frames {
        s += p[i];
        c += 1;
    }
    s / c.max(1) as f64
}

/// Second pass: each run's summed spectrum -> third-octave bands, peak, centroid, kind.
fn spectra(a: &Audio, events: &mut [Event]) {
    let sr = a.sr as f64;
    let st = setup(sr, WINDOW_MS);
    let hz = sr / st.frame() as f64;
    let bins = st.bins();
    let mut sums = vec![vec![0.; bins]; events.len()];
    let mut e = 0;
    scan(&mono(a), sr, WINDOW_MS, |i, _, p| {
        while e < events.len() && events[e].last < i {
            e += 1;
        }
        if e < events.len() && events[e].first <= i {
            sums[e].iter_mut().zip(p).for_each(|(s, v)| *s += v);
        }
    });
    for (ev, s) in events.iter_mut().zip(&sums) {
        let band = |fc: f64| {
            let (lo, hi) = (fc * 2f64.powf(-1. / 6.), fc * 2f64.powf(1. / 6.));
            (1..bins).filter(|&b| (lo..hi).contains(&(b as f64 * hz))).map(|b| s[b]).sum::<f64>()
        };
        let raw: Vec<f64> = (0..BANDS).map(|k| pow_to_db(band(1000. * 2f64.powf(k as f64 / 3.)))).collect();
        let top_all = raw.iter().copied().fold(f64::MIN, f64::max);
        for k in 0..BANDS {
            ev.bands[k] = raw[k] - top_all;
        }
        let b = &ev.bands;
        // peak band (1.6k .. 12.5k), then the peak bin inside 2..16 kHz smoothed over 3 bins
        let (lo, hi) = ((2000. / hz) as usize, ((16000f64.min(0.45 * sr)) / hz) as usize);
        let smooth = |k: usize| s[k - 1] + s[k] + s[k + 1];
        let peak = (lo.max(1)..hi.min(bins - 1)).max_by(|&x, &y| smooth(x).total_cmp(&smooth(y))).unwrap_or(lo);
        ev.peak_hz = peak as f64 * hz;
        let (mut num, mut den) = (0., 0.);
        for k in (1500. / hz) as usize..hi.min(bins) {
            num += s[k] * k as f64 * hz;
            den += s[k];
        }
        ev.centroid_hz = if den > 0. { num / den } else { 0. };
        let (sharp, flat) = shape(b);
        ev.kind = if ev.rel_db.is_nan() {
            Kind::NoPhrase
        } else if ev.peak_hz < OTHER_HZ {
            Kind::Other
        } else if ev.rel_db < QUIET_DB {
            Kind::Quiet
        } else if sharp >= SHARP_DB {
            Kind::S
        } else if flat <= FLAT_DB {
            Kind::Smeared
        } else if ev.peak_hz >= S_HZ {
            Kind::S
        } else {
            Kind::Sh
        };
    }
}

/// (sharpness, flatness) of a run's third-octave levels: the top tooth (5-12.5 kHz) over the
/// 2-3.2 kHz power mean, and the range of 2.5-6.3 kHz (dB).
fn shape(b: &[f64; BANDS]) -> (f64, f64) {
    let tooth = b[B5K..=B12_5K].iter().copied().fold(f64::MIN, f64::max);
    let low = pow_to_db((B2K..=B3_2K).map(|k| db_to_lin(b[k]).powi(2)).sum::<f64>() / 3.);
    let mid = &b[B2_5K..=B6_3K];
    let range = mid.iter().copied().fold(f64::MIN, f64::max) - mid.iter().copied().fold(f64::MAX, f64::min);
    (tooth - low, range)
}

/// Raised-cosine clip gain (dB) of one event at sample `n`.
fn envelope(e: &Event, fade: usize, n: usize) -> f64 {
    let half = fade / 2;
    let ramp = |t: f64| 0.5 - 0.5 * (PI * t.clamp(0., 1.)).cos();
    let rise = ramp((n as f64 + half as f64 - e.start as f64) / fade as f64);
    let fall = ramp((e.end as f64 + half as f64 - n as f64) / fade as f64);
    e.cut_db * rise.min(fall)
}

/// Apply every event's clip gain (the same to every channel). Fades of neighbours may overlap:
/// the deeper cut wins.
fn apply(a: &mut Audio, events: &[Event]) {
    let fade = (FADE_MS * 0.001 * a.sr as f64).round() as usize;
    let half = fade / 2;
    let cut: Vec<&Event> = events.iter().filter(|e| e.cut_db < 0.).collect();
    let mut cursor = 0;
    for (i, e) in cut.iter().enumerate() {
        let from = e.start.saturating_sub(half).max(cursor);
        let to = (e.end + half).min(a.len());
        for n in from..to {
            let mut g = envelope(e, fade, n);
            if let Some(next) = cut.get(i + 1) {
                g = g.min(envelope(next, fade, n));
            }
            let k = db_to_lin(g) as f32;
            for c in a.ch.iter_mut() {
                c[n] *= k;
            }
        }
        cursor = to;
    }
}

fn dist(v: &[f64]) -> Value {
    let s = sorted(v.iter().copied());
    let q = |p| quantile(&s, p).map(|x| round_to(x, 2));
    let spread = match (quantile(&s, 0.9), quantile(&s, 0.1)) {
        (Some(a), Some(b)) => Some(round_to(a - b, 2)),
        _ => None,
    };
    json!({"p10":q(0.1),"p50":q(0.5),"p90":q(0.9),"max":q(1.0),"spread_db":spread})
}

/// Energy change of what `items` (time in s, power before, power after) cover, over all of them
/// and per 400 ms block (blocks with at least `min` items, louder than the loudest block minus
/// FLOOR_DB): the worst block.
fn change(items: impl Iterator<Item = (f64, f64, f64)>, min: usize) -> Value {
    let mut blocks: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
    let (mut b0, mut a0) = (0., 0.);
    for (t, b, a) in items {
        b0 += b;
        a0 += a;
        let e = blocks.entry((t / BLOCK_S) as usize).or_default();
        e.0 += b;
        e.1 += a;
        e.2 += 1;
    }
    let loud = blocks.values().map(|v| pow_to_db(v.0 / v.2 as f64)).fold(-200., f64::max);
    let worst = blocks
        .iter()
        .filter(|(_, v)| v.2 >= min && pow_to_db(v.0 / v.2 as f64) > loud - FLOOR_DB)
        .map(|(&k, v)| (k, pow_to_db(v.1) - pow_to_db(v.0)))
        .max_by(|x, y| x.1.abs().total_cmp(&y.1.abs()));
    json!({
        "change_db": round_to(pow_to_db(a0) - pow_to_db(b0), 3),
        "worst_400ms_db": worst.map(|w| round_to(w.1, 3)),
        "worst_at_s": worst.map(|w| round_to(w.0 as f64 * BLOCK_S, 1)),
    })
}

/// What another version of the take (same timing) did to the sibilants found in the original
/// (their level relative to the phrase) and to everything else: the voiced frames (vowels, K-
/// weighted) and every sample outside the counted sibilants (vowels, their edges, breaths).
fn measure(x: (&Audio, &Frames), y: (&Audio, &Frames), events: &[Event], voiced: &[bool]) -> Value {
    let ((a0, before), (a1, after)) = (x, y);
    let sr = a0.sr as f64;
    let counted: Vec<&Event> = events.iter().filter(|e| e.kind.counted()).collect();
    let rel = |f: &Frames, e: &Event| pow_to_db(mean(e.first..=e.last, &f.k)) - pow_to_db(mean(e.phrase.iter().copied(), &f.k));
    let levels: Vec<f64> = counted.iter().map(|e| rel(after, e)).collect();
    let moved: Vec<f64> = counted.iter().map(|e| rel(after, e) - rel(before, e)).collect();
    let frames = (0..voiced.len()).filter(|&i| voiced[i]).map(|i| (before.centre(i) as f64 / sr, before.k[i], after.k[i]));
    let mut vowels = change(frames, (BLOCK_MIN_MS * 0.001 * sr / before.hop as f64) as usize);
    vowels["seconds"] = json!(round_to(voiced.iter().filter(|v| **v).count() as f64 * before.hop as f64 / sr, 2));
    let mut inside = vec![false; a0.len()];
    for e in &counted {
        inside[e.start..e.end].fill(true);
    }
    let (m0, m1) = (mono(a0), mono(a1));
    let samples = (0..a0.len()).filter(|&n| !inside[n]).map(|n| (n as f64 / sr, m0[n] * m0[n], m1[n] * m1[n]));
    json!({
        "sibilants_rel_db": dist(&levels),
        "sibilants_moved_db": dist(&moved),
        "outside": {"voiced": vowels, "all": change(samples, (BLOCK_MIN_MS * 0.001 * sr) as usize)},
    })
}

fn tone(a: &Audio) -> Vec<Option<f64>> {
    let mut l = Ltas::new(a.sr as f64, a.ch.len());
    let mut copy = a.ch.clone();
    let io: Vec<&mut [f32]> = copy.iter_mut().map(|c| &mut c[..]).collect();
    l.push_block(&io);
    l.bands_db()
}

fn tone_change(before: &[Option<f64>], after: &Audio) -> Value {
    let after = tone(after);
    let names = band_names();
    let mut o = serde_json::Map::new();
    for (k, name) in names.iter().enumerate() {
        // 1 kHz and up: what sibilant work can move
        if k < 17 {
            continue;
        }
        if let (Some(b), Some(a)) = (before[k], after[k]) {
            o.insert(name.to_string(), json!(round_to(a - b, 2)));
        }
    }
    Value::Object(o)
}

fn load(path: &str) -> Result<Audio, String> {
    let a = wav::read(Path::new(path))?;
    if !(32000..=192000).contains(&a.sr) || a.len() == 0 {
        return Err(format!("{path}: need nonempty audio at 32000..192000 Hz"));
    }
    if a.ch.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("{path}: non-finite audio"));
    }
    Ok(a)
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [a] if a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let opts = parse(args)?;
    let input = load(opts.input)?;
    let against = opts.paths.get("--against").map(|p| load(p)).transpose()?;
    if let Some(b) = &against {
        if b.sr != input.sr || b.len() != input.len() {
            return Err(format!("--against must have the take's rate and length ({} frames at {} Hz)", input.len(), input.sr));
        }
    }
    let (output, report) = process(&input, against.as_ref(), &opts)?;
    let text = serde_json::to_string_pretty(&report).unwrap();
    save(&opts, &output, &text)?;
    println!("{text}");
    Ok(())
}

// Exclusive creation for every file; on failure remove what this call created.
fn save(opts: &Options, audio: &Audio, report: &str) -> Result<(), String> {
    let mut created = vec![];
    let result = (|| {
        if let Some(out) = opts.paths.get("--out") {
            wav::write_new_float(Path::new(out), audio)?;
            created.push(*out);
        }
        if let Some(path) = opts.paths.get("--json") {
            let mut file = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
            created.push(*path);
            writeln!(file, "{report}").map_err(|e| format!("{path}: {e}"))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for path in created {
            let _ = fs::remove_file(path);
        }
    }
    result
}

fn process(input: &Audio, against: Option<&Audio>, opts: &Options) -> Result<(Audio, Value), String> {
    let sr = input.sr as f64;
    let frames = Frames::of(input);
    let (mut events, voiced) = find(input, &frames);
    let counted: Vec<f64> = events.iter().filter(|e| e.kind.counted()).map(|e| e.rel_db).collect();
    let median = quantile(&sorted(counted.iter().copied()), 0.5);
    let depth = opts.depth.or(median.map(|m| (m + ABOVE_MEDIAN_DB).min(0.)));
    let mut notes: Vec<String> = vec![];
    if counted.is_empty() {
        notes.push("no sibilant found: nothing to level".into());
    }
    if let Some(d) = depth {
        for e in events.iter_mut().filter(|e| e.kind.counted()) {
            e.cut_db = round_to((d - e.rel_db).clamp(-opts.max_cut, 0.), 2);
        }
    }
    let mut output = Audio { sr: input.sr, ch: input.ch.clone() };
    apply(&mut output, &events);
    let after = Frames::of(&output);
    let tone_before = tone(input);
    let cuts = sorted(events.iter().filter(|e| e.cut_db < 0.).map(|e| -e.cut_db));
    let rows: Vec<Value> = events
        .iter()
        .filter(|e| e.kind.counted())
        .map(|e| {
            json!({"start_s":round_to(e.start as f64/sr,3),"end_s":round_to(e.end as f64/sr,3),
            "kind":e.kind.name(),"peak_hz":e.peak_hz.round(),"centroid_hz":e.centroid_hz.round(),
            "level_rel_db":round_to(e.rel_db,2),"cut_db":e.cut_db})
        })
        .collect();
    let smeared: Vec<Value> = events
        .iter()
        .filter(|e| e.kind == Kind::Smeared)
        .map(|e| {
            let b = &e.bands;
            let (sharp, flat) = shape(b);
            let profile: serde_json::Map<String, Value> =
                (B2K..=B12_5K).map(|k| (["2k", "2.5k", "3.2k", "4k", "5k", "6.3k", "8k", "10k", "12.5k"][k - B2K].to_string(), json!(round_to(b[k], 1)))).collect();
            json!({"start_s":round_to(e.start as f64/sr,3),"end_s":round_to(e.end as f64/sr,3),
            "peak_hz":e.peak_hz.round(),"centroid_hz":e.centroid_hz.round(),
            "tooth_over_2_3k_db":round_to(sharp, 1),"range_2_5_6_3k_db":round_to(flat, 1),"bands_db":profile,
            "level_rel_db":round_to(e.rel_db,2)})
        })
        .collect();
    let skipped: Vec<Value> = events
        .iter()
        .filter(|e| !e.kind.counted())
        .map(|e| json!({"start_s":round_to(e.start as f64/sr,3),"end_s":round_to(e.end as f64/sr,3),"kind":e.kind.name(),
            "peak_hz":e.peak_hz.round(),"level_rel_db":if e.rel_db.is_nan() {Value::Null} else {json!(round_to(e.rel_db,2))}}))
        .collect();
    let count = |k: Kind| events.iter().filter(|e| e.kind == k).count();
    let mut measured = measure((input, &frames), (&output, &after), &events, &voiced);
    let mut report = json!({
        "input": opts.input, "out": opts.paths.get("--out"),
        "sample_rate_hz": input.sr, "channels": input.ch.len(), "duration_s": round_to(input.seconds(), 3),
        "depth_db": depth.map(|d| round_to(d, 2)), "depth": if opts.depth.is_some() {"given"} else {"this take's median + 3 dB"},
        "median_db": median.map(|m| round_to(m, 2)),
        "max_cut_db": opts.max_cut, "fade_ms": FADE_MS,
        "found": {"counted": counted.len(), "s": count(Kind::S), "sh": count(Kind::Sh), "smeared": count(Kind::Smeared),
                  "quiet": count(Kind::Quiet), "other": count(Kind::Other), "no_phrase": count(Kind::NoPhrase)},
        "before": dist(&counted),
        "after": measured["sibilants_rel_db"].take(),
        "cut": {"events": cuts.len(), "median_db": quantile(&cuts, 0.5).map(|x| round_to(x, 2)), "max_db": cuts.last().map(|x| round_to(*x, 2))},
        "outside": measured["outside"].take(),
        "loudness": {"before_lufs": round_to(lufs::integrated(&input.ch, sr), 2), "after_lufs": round_to(lufs::integrated(&output.ch, sr), 2)},
        "tone_change_db": tone_change(&tone_before, &output),
        "events": rows,
        "smeared": smeared,
        "skipped": skipped,
        "notes": notes,
    });
    if let Some(b) = against {
        let other = Frames::of(b);
        let mut m = measure((input, &frames), (b, &other), &events, &voiced);
        report["against"] = json!({
            "file": opts.paths.get("--against"),
            "sibilants_rel_db": m["sibilants_rel_db"].take(),
            "sibilants_moved_db": m["sibilants_moved_db"].take(),
            "outside": m["outside"].take(),
            "loudness_lufs": round_to(lufs::integrated(&b.ch, sr), 2),
            "tone_change_db": tone_change(&tone_before, b),
        });
    }
    Ok((output, report))
}
