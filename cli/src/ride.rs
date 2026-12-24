//! Offline, stereo-linked gain automation against the rest of a mix.
use crate::{
    check::{quantile, read_sections, sorted, true_peak, Section},
    wav::{self, Audio},
};
use pult_dsp::{
    lufs::LufsMeter,
    util::{db_to_lin, round_to},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

pub const HELP: &str = r#"pult ride --focus part.wav --bed rest.wav [--out new.wav]
          [--target LU | --ref-focus part.wav --ref-bed rest.wav]
          [--sections file] [--amount percent] [--max-db dB] [--window seconds] [--curve]

Focus is the part to move (voice, guitar, bass, a bus). Bed is everything
else. Supply time-aligned WAVs at their mix levels, before the master chain.
Both files in a pair must have the same rate, start and length. Each may be
mono or stereo. Use the same channel layout as in your mix.

No --out: preview the ride and remeasure in memory. --out creates a new
float WAV containing only the adjusted focus. Sum with the unchanged bed
before mastering. Output can exceed 0 dBTP. Check headroom in the report.
--curve includes the gain in dB at 100 ms intervals, starting at zero seconds.
--sections uses 'start_s end_s name', one per line in time order, no overlap.
Only marked intervals move. By default each keeps its own median balance.
--target sets the desired focus minus bed in LU (-40..40).
--ref-focus and --ref-bed take that median from another pair. Without
sections the songs can differ. With sections their timelines must match.
--amount blends toward the target (0..100, default 60 percent).
--max-db limits both boost and cut (0..12, default 3 dB).
--window sets the phrase median span (0.4..10, default 1.6 seconds).
Short transients and pauses are deliberately not chased. The target is
a guide, not a promise. Before and after use the same active 400 ms blocks.

pult ride --focus part.wav --bed rest.wav --tone [--lines new.txt] [--fader dB]
          [--out new.wav] [--sections file] [--amount percent] [--max-db dB]

--tone: a phrase that sinks in the mix is fixed by tone first, level last
(Zilkov: presence on a drowned note, a low shelf on a thin phrase, the fader
only for what is left). Phrases: runs of the focus split at pauses of 0.25 s
or more, 0.5 s or longer. Each is measured where the bed plays (10.7 ms hops):
  level     focus minus bed, K-weighted (LU)
  presence  focus minus bed at 1-3 kHz (dB): what the bed leaves audible
  body      the focus' own 150-400 Hz against its K-weighted level (dB)
and compared with the median of up to two phrases on each side (with
--sections: the same section; phrases outside sections stay). A phrase 2 dB
or more under that median, in this order:
  presence  a bell at 1.2 kHz, q 1, lifted by amount x the deficit
  body      a low shelf at 250 Hz, q 1, the same way
  level     rendered through pult mix with those and measured again: a level
            still 2 dB or more under the neighbours gets the fader
Each move is at most --max-db (each lane: tone stays within it of the take),
holds over the phrase and ramps over 0.15 s in the pauses. Only lifts.
The answer (JSON) has every phrase before / after / its neighbours, and
`mix_lines` for the focus track (--lines writes them to a new file):
  eq as=ride b1: on=on shape=bell freq=1200 q=1
  auto ride.b1.gain 0:0 27.866:0 28.016:3 32.272:3 32.422:0 104:0
  auto fader ...
Paste them at the END of the focus track's chain (the focus WAV is what the
track puts out). auto fader replaces the track's fader for the whole song:
give its fader with --fader (-60..12 dB, default 0) so the lane is that
value plus the moves. --amount (default 60) and --max-db (default 3) as above.
--out: the focus as pult mix renders it with the lines (float, new file).
Nothing sinks: no lines, --out is the focus unchanged. cli/NOTES.md has the
numbers.

  pult ride --focus vox.wav --bed beat.wav --sections parts.txt
  pult ride --focus solo.wav --bed band.wav --amount 35 --out solo_ride.wav
  pult ride --focus vox.wav --bed beat.wav --tone --fader -1 --lines ride.txt"#;

struct Options<'a> {
    paths: BTreeMap<&'a str, &'a str>,
    target: Option<f64>,
    amount: f64,
    limit: f64,
    window: f64,
    curve: bool,
    tone: bool,
    fader: f64,
}
impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut args = args.iter().map(String::as_str);
        let mut paths = BTreeMap::new();
        let (mut curve, mut tone) = (false, false);
        while let Some(k) = args.next() {
            if k == "--curve" && !curve {
                curve = true;
                continue;
            }
            if k == "--tone" && !tone {
                tone = true;
                continue;
            }
            if !matches!(
                k,
                "--focus"
                    | "--bed"
                    | "--out"
                    | "--target"
                    | "--ref-focus"
                    | "--ref-bed"
                    | "--sections"
                    | "--amount"
                    | "--max-db"
                    | "--window"
                    | "--lines"
                    | "--fader"
            ) {
                return Err(format!("unknown or repeated ride option {k}"));
            }
            // a negative number is a value (--fader -3), not an option
            let v = args
                .next()
                .filter(|s| !s.is_empty() && !s.starts_with("--"))
                .ok_or_else(|| format!("{k} needs a value"))?;
            if paths.insert(k, v).is_some() {
                return Err(format!("duplicate {k}"));
            }
        }
        for k in ["--focus", "--bed"] {
            if !paths.contains_key(k) {
                return Err(format!("ride requires {k}"));
            }
        }
        if paths.contains_key("--ref-focus") != paths.contains_key("--ref-bed") {
            return Err("supply both --ref-focus and --ref-bed".into());
        }
        if paths.contains_key("--ref-focus") && paths.contains_key("--target") {
            return Err("choose --target or a reference pair".into());
        }
        if tone && ["--target", "--ref-focus", "--window"].iter().any(|k| paths.contains_key(k)) || tone && curve {
            return Err("--tone measures against the neighbouring phrases: no --target, reference pair, --window or --curve".into());
        }
        if !tone && (paths.contains_key("--lines") || paths.contains_key("--fader")) {
            return Err("--lines and --fader belong to --tone".into());
        }
        let number = |key: &str, lo: f64, hi: f64| -> Result<Option<f64>, String> {
            paths
                .get(key)
                .map(|s| {
                    s.parse::<f64>()
                        .ok()
                        .filter(|x| (lo..=hi).contains(x))
                        .ok_or_else(|| format!("{key} must be in {lo}..{hi}"))
                })
                .transpose()
        };
        Ok(Self {
            target: number("--target", -40., 40.)?,
            amount: number("--amount", 0., 100.)?.unwrap_or(60.),
            limit: number("--max-db", 0., 12.)?.unwrap_or(3.),
            window: number("--window", 0.4, 10.)?.unwrap_or(1.6),
            fader: number("--fader", -60., 12.)?.unwrap_or(0.),
            paths,
            curve,
            tone,
        })
    }
}

fn load(path: &str) -> Result<Audio, String> {
    let a = wav::read(Path::new(path))?;
    if !(8000..=384000).contains(&a.sr) || a.sr % 10 != 0 {
        return Err(format!("{path}: need a sample rate divisible by 10 in 8000..384000 Hz"));
    }
    if a.ch.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("{path}: non-finite audio"));
    }
    Ok(a)
}

struct Pair {
    focus: Audio,
    levels: Vec<f64>,
    bed: Vec<f64>,
    focus_gate: f64,
    bed_gate: f64,
}
impl Pair {
    fn load(focus: &str, bed: &str) -> Result<Self, String> {
        let focus = load(focus)?;
        Self::from_audio(focus, &load(bed)?)
    }
    fn from_audio(focus: Audio, rest: &Audio) -> Result<Self, String> {
        if focus.sr != rest.sr || focus.len() != rest.len() {
            return Err(format!(
                "unaligned pair: focus {} frames at {} Hz, bed {} frames at {} Hz",
                focus.len(),
                focus.sr,
                rest.len(),
                rest.sr
            ));
        }
        let (f, levels) = LufsMeter::momentary_timeline(&focus.ch, focus.sr as f64);
        let (b, bed) = LufsMeter::momentary_timeline(&rest.ch, rest.sr as f64);
        Ok(Self {
            focus,
            levels,
            bed,
            focus_gate: (f - 16.).max(-70.),
            bed_gate: (b - 20.).max(-70.),
        })
    }
    // Index i represents [i/10, i/10 + 0.4). Keep the original activity mask for remeasurement.
    fn active(&self, s: &Section) -> Vec<usize> {
        let start = (s.start * 10.).ceil() as usize;
        let end = ((s.end * 10.).floor() as usize)
            .saturating_sub(3)
            .min(self.levels.len());
        (start..end)
            .filter(|&i| self.levels[i] > self.focus_gate && self.bed[i] > self.bed_gate)
            .collect()
    }
    fn distribution(&self, ids: &[usize], focus: &[f64]) -> Vec<f64> {
        sorted(ids.iter().map(|&i| focus[i] - self.bed[i]))
    }
}
pub(crate) fn stats(v: &[f64]) -> Value {
    let q = |p| quantile(v, p).map(|x| round_to(x, 3));
    json!({"p10":q(0.1),"p50":q(0.5),"p90":q(0.9)})
}

struct Plan {
    section: Section,
    ids: Vec<usize>,
    target: Option<f64>,
    before: Vec<f64>,
}
impl Plan {
    fn new(
        section: Section,
        pair: &Pair,
        reference: Option<&Pair>,
        target: Option<f64>,
        whole: bool,
    ) -> Self {
        let ids = pair.active(&section);
        let before = pair.distribution(&ids, &pair.levels);
        let target = if let Some(r) = reference {
            let span = Section {
                start: section.start,
                end: if whole {
                    r.focus.seconds()
                } else {
                    section.end
                },
                name: String::new(),
            };
            let rows = r.active(&span);
            quantile(&r.distribution(&rows, &r.levels), 0.5)
        } else {
            target.or_else(|| quantile(&before, 0.5))
        };
        Self {
            section,
            ids,
            target,
            before,
        }
    }

    fn draw(&self, pair: &Pair, opts: &Options, curve: &mut [f64]) {
        let Some(target) = self.target else { return };
        let radius = ((opts.window - 0.4) * 5.).round() as usize;
        let mut raw = Vec::with_capacity(self.ids.len());
        for (j, &i) in self.ids.iter().enumerate() {
            // Stop the median at a gap in the activity mask. A later phrase cannot
            // pull on the end of this one, even with a long median window.
            let mut lo = j;
            let mut hi = j;
            while lo > 0 && i - self.ids[lo - 1] <= radius && self.ids[lo - 1] + 1 == self.ids[lo] {
                lo -= 1
            }
            while hi + 1 < self.ids.len()
                && self.ids[hi + 1] - i <= radius
                && self.ids[hi] + 1 == self.ids[hi + 1]
            {
                hi += 1
            }
            let values = pair.distribution(&self.ids[lo..=hi], &pair.levels);
            let error = target - quantile(&values, 0.5).unwrap();
            let gain = (error * opts.amount / 100.).clamp(-opts.limit, opts.limit);
            raw.push((i + 2, gain));
        }
        // A symmetric triangular kernel has no group delay. Missing observations
        // contribute zero gain. Taper to unity inside each boundary, even if the
        // next section has a different target. No gain leaks outside marked spans.
        const R: usize = 6;
        let first = (self.section.start * 10.).ceil() as usize;
        let last = ((self.section.end * 10.).floor() as usize).min(curve.len() - 1);
        for (center, g) in raw {
            let start = center.saturating_sub(R - 1).max(first + 1);
            let end = (center + R).min(last);
            for k in start..end {
                let weight = (R - center.abs_diff(k)) as f64 / (R * R) as f64;
                let fade = (k - first).min(last - k).min(R) as f64 / R as f64;
                curve[k] += g * weight * fade;
            }
        }
    }
}

// The same multiplier for every channel. Interpolate dB rather than samples.
fn apply(a: &mut Audio, curve: &[f64]) -> Result<(), String> {
    let hop = a.sr as usize / 10;
    for ch in &mut a.ch {
        for (i, block) in ch.chunks_mut(hop).enumerate() {
            let (start, end) = (curve[i], curve[i + 1]);
            if start == 0. && end == 0. {
                continue;
            }
            let ratio = db_to_lin((end - start) / hop as f64);
            let mut scale = db_to_lin(start);
            for v in block {
                *v = (*v as f64 * scale) as f32;
                if !v.is_finite() {
                    return Err("gain would overflow the output".into());
                }
                scale *= ratio;
            }
        }
    }
    Ok(())
}
pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args,[v] if v=="--help"||v=="-h") {
        println!("{HELP}");
        return Ok(());
    }
    let opts = Options::parse(args)?;
    if opts.tone {
        return tone::run(&opts);
    }
    let pair = Pair::load(opts.paths["--focus"], opts.paths["--bed"])?;
    let (audio, report) = process(pair, &opts)?;
    if let Some(out) = opts.paths.get("--out") {
        wav::write_new_float(Path::new(out), &audio)?
    }
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

/// Also return the original active window indices for remeasurement after unmasking.
pub(crate) fn in_memory(
    focus: Audio,
    bed: &Audio,
    args: &[String],
) -> Result<(Audio, Value, Vec<usize>), String> {
    let pair = Pair::from_audio(focus, bed)?;
    let ids = pair.active(&Section {
        start: 0.,
        end: pair.focus.seconds(),
        name: String::new(),
    });
    let opts = Options::parse(args)?;
    if opts.tone {
        return Err("--tone writes mix lines; it has no in-memory form".into());
    }
    let (audio, report) = process(pair, &opts)?;
    Ok((audio, report, ids))
}

fn process(mut pair: Pair, opts: &Options) -> Result<(Audio, Value), String> {
    let p = &opts.paths;
    let whole = !p.contains_key("--sections");
    let mut sections = read_sections(p.get("--sections").copied())?;
    if !whole && (sections.is_empty() || sections.windows(2).any(|s| s[1].start < s[0].end)) {
        return Err("sections must be nonempty, ordered and non-overlapping".into());
    }
    if whole {
        sections.push(Section {
            start: 0.,
            end: pair.focus.seconds(),
            name: "whole".into(),
        })
    }
    let reference = p
        .get("--ref-focus")
        .map(|f| Pair::load(f, p["--ref-bed"]))
        .transpose()?;
    let plans: Vec<_> = sections
        .into_iter()
        .map(|s| Plan::new(s, &pair, reference.as_ref(), opts.target, whole))
        .collect();
    drop(reference);
    let mut curve = vec![0.; pair.focus.len().div_ceil(pair.focus.sr as usize / 10) + 1];
    let mut notes = vec![];
    for plan in &plans {
        if plan.ids.is_empty() {
            notes.push(format!(
                "{}: no active pair, left unchanged.",
                plan.section.name
            ))
        } else if plan.target.is_none() {
            notes.push(format!(
                "{}: no active reference, left unchanged.",
                plan.section.name
            ))
        }
        plan.draw(&pair, opts, &mut curve);
    }
    for g in &mut curve {
        *g = round_to(g.clamp(-opts.limit, opts.limit), 6).clamp(-opts.limit, opts.limit)
    }
    apply(&mut pair.focus, &curve)?;
    let (level, after) = LufsMeter::momentary_timeline(&pair.focus.ch, pair.focus.sr as f64);
    let peak = true_peak(&pair.focus);
    if peak > 0. {
        notes.push("Focus exceeds 0 dBTP. Leave headroom before integer export.".to_string())
    }
    let mut rows = vec![];
    for plan in &plans {
        let s = &plan.section;
        let post = pair.distribution(&plan.ids, &after);
        rows.push(json!({
        "name":s.name,"start_s":s.start,"end_s":s.end,
        "active_windows":plan.ids.len(),"target_lu":plan.target.map(|t|round_to(t,3)),
        "before_lu":stats(&plan.before),"after_lu":stats(&post)
        }));
    }
    let extreme = |sign: f64| {
        curve
            .iter()
            .enumerate()
            .filter(|(_, g)| **g * sign > 0.)
            .max_by(|a, b| (a.1 * sign).total_cmp(&(b.1 * sign)))
            .map(|(i, g)| json!({"time_s":i as f64/10.,"gain_db":g}))
    };
    let mut report = json!({
    "mode":if p.contains_key("--ref-focus"){"reference"}else if opts.target.is_some(){"target"}else{"self"},
    "out":p.get("--out"),"amount_pct":opts.amount,"max_db":opts.limit,"window_s":opts.window,
    "focus_gate_lufs":pair.focus_gate,"bed_gate_lufs":pair.bed_gate,
    "focus_lufs":level,"focus_true_peak_dbtp":peak,
    "max_boost":extreme(1.),"max_cut":extreme(-1.),"sections":rows,"notes":notes
    });
    if opts.curve {
        report["curve"] = json!({"step_s":0.1,"gain_db":curve})
    }
    Ok((pair.focus, report))
}

/// `--tone`: Zilkov's order for a phrase that sinks in the mix (Курс2 82:19, 85:23): presence
/// first (a bell around 1.2 kHz), a low shelf for a thin phrase, the fader only for what is left.
/// Written as `pult mix` lines (an EQ slot and automation lanes), rendered through `pult-mix`
/// itself to measure what they do.
mod tone {
    use super::{load, Options};
    use crate::{
        check::{quantile, read_sections, sorted},
        sibilants::{k_weight, mono, scan},
        wav::{self, Audio},
    };
    use pult_dsp::util::{pow_to_db, round_to};
    use pult_registry::FACTORY;
    use serde_json::{json, Value};
    use std::{fs, io::Write, path::Path};

    /// analysis window (ms; 2048 samples at 48 kHz), hop a quarter of it
    const WINDOW_MS: f64 = 42.7;
    /// presence (against the bed) and body (against the focus itself), Hz
    const PRESENCE: (f64, f64) = (1000., 3000.);
    const BODY: (f64, f64) = (150., 400.);
    /// the focus' centroid is reported over this range (Hz)
    const CENTROID: (f64, f64) = (300., 8000.);
    /// focus frames this far under its loud level (p95) are pauses; bed frames this far under
    /// its own are "no bed" and are not measured
    const FOCUS_GATE_DB: f64 = 20.;
    const BED_GATE_DB: f64 = 30.;
    /// a pause this long ends a phrase; shorter phrases are not judged; a phrase needs this much
    /// measured time (focus and bed present)
    const SPLIT_S: f64 = 0.25;
    const MIN_PHRASE_S: f64 = 0.5;
    const MIN_MEASURED_S: f64 = 0.3;
    /// neighbours compared on each side (phrases of the same section), at least 2 in all
    const NEIGHBOURS: usize = 2;
    /// a deficit against the neighbours' median counts from here (dB): phrase-to-phrase
    /// differences of a steady voice on other notes stay under it (1.1 dB in the tests)
    const SINK_DB: f64 = 2.;
    const THIN_DB: f64 = 2.;
    /// moves ramp in before a phrase and out after it (s)
    const RAMP_S: f64 = 0.15;
    /// the EQ: bell for presence, low shelf for body (Hz, q)
    const PRESENCE_EQ: (f64, f64) = (1200., 1.);
    const BODY_EQ: (f64, f64) = (250., 1.);
    const SLOT: &str = "ride";

    /// Per-frame powers of the focus and the bed (means of their channels).
    struct Frames {
        time: Vec<f64>,
        fk: Vec<f64>,
        fp: Vec<f64>,
        fb: Vec<f64>,
        fc: Vec<(f64, f64)>,
        bk: Vec<f64>,
        bp: Vec<f64>,
    }

    fn frames(focus: &Audio, bed: &Audio) -> Frames {
        let sr = focus.sr as f64;
        let mut f = Frames { time: vec![], fk: vec![], fp: vec![], fb: vec![], fc: vec![], bk: vec![], bp: vec![] };
        let st = crate::sibilants::setup(sr, WINDOW_MS);
        let (hz, bins) = (sr / st.frame() as f64, st.bins());
        let kw: Vec<f64> = (0..bins).map(|b| k_weight(b as f64 * hz)).collect();
        let range = |r: (f64, f64)| ((r.0 / hz).round() as usize).min(bins)..((r.1.min(0.45 * sr) / hz).round() as usize).min(bins);
        let (pr, br, cr) = (range(PRESENCE), range(BODY), range(CENTROID));
        let k = |p: &[f64]| p.iter().zip(&kw).map(|(a, b)| a * b).sum::<f64>();
        let len = st.window_len();
        scan(&mono(focus), sr, WINDOW_MS, |_, end, p| {
            f.time.push((end - len / 2) as f64 / sr);
            f.fk.push(k(p));
            f.fp.push(p[pr.clone()].iter().sum());
            f.fb.push(p[br.clone()].iter().sum());
            f.fc.push((cr.clone().map(|b| p[b] * b as f64 * hz).sum(), p[cr.clone()].iter().sum()));
        });
        scan(&mono(bed), sr, WINDOW_MS, |_, _, p| {
            f.bk.push(k(p));
            f.bp.push(p[pr.clone()].iter().sum());
        });
        f
    }

    #[derive(Clone, Copy, Default)]
    struct Tone {
        level: f64,
        presence: f64,
        body: f64,
    }
    impl Tone {
        fn json(&self) -> Value {
            json!({"level_lu": round_to(self.level, 2), "presence_db": round_to(self.presence, 2), "body_db": round_to(self.body, 2)})
        }
    }

    fn measure(f: &Frames, ids: &[usize]) -> Tone {
        let sum = |v: &[f64]| ids.iter().map(|&i| v[i]).sum::<f64>();
        Tone {
            level: pow_to_db(sum(&f.fk)) - pow_to_db(sum(&f.bk)),
            presence: pow_to_db(sum(&f.fp)) - pow_to_db(sum(&f.bp)),
            body: pow_to_db(sum(&f.fb)) - pow_to_db(sum(&f.fk)),
        }
    }

    struct Phrase {
        start: f64,
        end: f64,
        section: Option<String>,
        ids: Vec<usize>,
        before: Tone,
        neighbours: Option<Tone>,
        presence: f64,
        body: f64,
        fader: f64,
        note: Option<&'static str>,
    }

    fn phrases(f: &Frames, sections: &[crate::check::Section]) -> Vec<Phrase> {
        let gate = |v: &[f64], db: f64| quantile(&sorted(v.iter().map(|&p| pow_to_db(p))), 0.95).unwrap_or(-200.) - db;
        let (fg, bg) = (gate(&f.fk, FOCUS_GATE_DB), gate(&f.bk, BED_GATE_DB));
        let active: Vec<bool> = f.fk.iter().map(|&p| pow_to_db(p) > fg).collect();
        let mut runs: Vec<(usize, usize)> = vec![];
        for i in (0..active.len()).filter(|&i| active[i]) {
            match runs.last_mut() {
                Some(r) if f.time[i] - f.time[r.1] < SPLIT_S => r.1 = i,
                _ => runs.push((i, i)),
            }
        }
        let hop = if f.time.len() > 1 { f.time[1] - f.time[0] } else { 1. };
        runs.into_iter()
            .filter(|r| f.time[r.1] - f.time[r.0] >= MIN_PHRASE_S)
            .map(|(a, b)| {
                let (start, end) = (f.time[a] - hop / 2., f.time[b] + hop / 2.);
                let ids: Vec<usize> = (a..=b).filter(|&i| active[i] && pow_to_db(f.bk[i]) > bg).collect();
                let mid = (start + end) / 2.;
                let section = if sections.is_empty() { Some(String::new()) } else { sections.iter().find(|s| (s.start..s.end).contains(&mid)).map(|s| s.name.clone()) };
                let note = if section.is_none() {
                    Some("outside the sections")
                } else if (ids.len() as f64) * hop < MIN_MEASURED_S {
                    Some("no bed under it")
                } else {
                    None
                };
                Phrase { start, end, section, before: measure(f, &ids), ids, neighbours: None, presence: 0., body: 0., fader: 0., note }
            })
            .collect()
    }

    /// The median of up to NEIGHBOURS judged phrases on each side in the same section, by `values`.
    fn neighbours(p: &[Phrase], values: &[Tone], i: usize) -> Option<Tone> {
        let same = |j: usize| p[j].note.is_none() && p[j].section == p[i].section;
        let mut nb: Vec<usize> = (0..i).rev().filter(|&j| same(j)).take(NEIGHBOURS).collect();
        nb.extend((i + 1..p.len()).filter(|&j| same(j)).take(NEIGHBOURS));
        if nb.len() < 2 {
            return None;
        }
        let med = |g: fn(&Tone) -> f64| quantile(&sorted(nb.iter().map(|&j| g(&values[j]))), 0.5).unwrap();
        Some(Tone { level: med(|t| t.level), presence: med(|t| t.presence), body: med(|t| t.body) })
    }

    /// One lane: every phrase's value held over it, ramped in / out over RAMP_S in the pauses,
    /// the larger value where ramps meet. Points `t:v`, collinear points dropped.
    fn lane(p: &[Phrase], value: impl Fn(&Phrase) -> f64, base: f64, duration: f64) -> Option<String> {
        let moves: Vec<(f64, f64, f64)> = p.iter().map(|x| (x.start, x.end, value(x))).filter(|m| m.2 > 0.).collect();
        if moves.is_empty() {
            return None;
        }
        let at = |t: f64| moves.iter().map(|&(s, e, g)| g * ((t - (s - RAMP_S)) / RAMP_S).min(((e + RAMP_S) - t) / RAMP_S).clamp(0., 1.)).fold(0., f64::max);
        let mut times: Vec<f64> = vec![0., duration];
        for &(s, e, _) in &moves {
            times.extend([s - RAMP_S, s, e, e + RAMP_S].into_iter().filter(|t| (0. ..=duration).contains(t)));
        }
        times.sort_by(f64::total_cmp);
        let mut pts: Vec<(f64, f64)> = vec![];
        for t in times {
            let t = round_to(t, 3);
            let v = round_to(at(t), 2);
            if pts.last().is_some_and(|l| l.0 >= t) {
                continue;
            }
            // drop the middle of three points on one line
            if pts.len() >= 2 {
                let (a, b) = (pts[pts.len() - 2], pts[pts.len() - 1]);
                if ((b.1 - a.1) * (t - a.0) - (v - a.1) * (b.0 - a.0)).abs() < 1e-9 {
                    pts.pop();
                }
            }
            pts.push((t, v));
        }
        Some(pts.iter().map(|(t, v)| format!("{t}:{}", round_to(base + v, 2))).collect::<Vec<_>>().join(" "))
    }

    /// The mix lines for the focus track (fader lane relative to `base`).
    fn lines(p: &[Phrase], base: f64, duration: f64) -> String {
        let presence = lane(p, |x| x.presence, 0., duration);
        let body = lane(p, |x| x.body, 0., duration);
        let fader = lane(p, |x| x.fader, base, duration);
        let mut out = vec![];
        if presence.is_some() || body.is_some() {
            let mut eq = format!("eq as={SLOT}");
            if presence.is_some() {
                eq += &format!(" b1: on=on shape=bell freq={} q={}", PRESENCE_EQ.0, PRESENCE_EQ.1);
            }
            if body.is_some() {
                eq += &format!(" b2: on=on shape=lowshelf freq={} q={}", BODY_EQ.0, BODY_EQ.1);
            }
            out.push(eq);
        }
        if let Some(l) = presence {
            out.push(format!("auto {SLOT}.b1.gain {l}"));
        }
        if let Some(l) = body {
            out.push(format!("auto {SLOT}.b2.gain {l}"));
        }
        if let Some(l) = fader {
            out.push(format!("auto fader {l}"));
        }
        out.join("\n")
    }

    /// The focus through `lines` as `pult mix` renders the track (its output after the fader).
    fn render(focus: &Audio, lines: &str) -> Result<Audio, String> {
        if lines.is_empty() {
            return Ok(Audio { sr: focus.sr, ch: focus.ch.clone() });
        }
        let text = format!("track focus file=focus.wav\n{lines}\nsave focus\n");
        let ids = (FACTORY.ids)();
        let mix = pult_mix::parse(&text, &ids, Path::new("."), &|p| Err(format!("{}: not available", p.display())))?;
        let r = pult_mix::render(&mix, FACTORY, &mut |_| Ok(pult_mix::Audio { sr: focus.sr, ch: focus.ch.clone() }))?;
        let (_, mut ch) = r.tracks.into_iter().find(|(n, _)| n == "focus").ok_or("the mix lines did not render")?;
        ch.truncate(focus.ch.len());
        Ok(Audio { sr: focus.sr, ch })
    }

    pub(super) fn run(opts: &Options) -> Result<(), String> {
        let p = &opts.paths;
        let focus = load(p["--focus"])?;
        let bed = load(p["--bed"])?;
        if focus.sr != bed.sr || focus.len() != bed.len() {
            return Err(format!("unaligned pair: focus {} frames at {} Hz, bed {} frames at {} Hz", focus.len(), focus.sr, bed.len(), bed.sr));
        }
        let sections = read_sections(p.get("--sections").copied())?;
        if p.contains_key("--sections") && (sections.is_empty() || sections.windows(2).any(|s| s[1].start < s[0].end)) {
            return Err("sections must be nonempty, ordered and non-overlapping".into());
        }
        let f = frames(&focus, &bed);
        let mut ph = phrases(&f, &sections);
        let (a, max) = (opts.amount / 100., opts.limit);
        let duration = round_to(focus.seconds(), 3);
        // 1. tone: presence against the bed, body against the focus itself
        let before: Vec<Tone> = ph.iter().map(|x| x.before).collect();
        for i in 0..ph.len() {
            if ph[i].note.is_some() {
                continue;
            }
            let Some(nb) = neighbours(&ph, &before, i) else {
                ph[i].note = Some("fewer than two neighbours");
                continue;
            };
            ph[i].neighbours = Some(nb);
            let (dp, db) = (nb.presence - before[i].presence, nb.body - before[i].body);
            if dp >= SINK_DB {
                ph[i].presence = round_to((dp * a).min(max), 2);
            }
            if db >= THIN_DB {
                ph[i].body = round_to((db * a).min(max), 2);
            }
        }
        let first = render(&focus, &lines(&ph, 0., duration))?;
        // 2. level: what the tone moves left, against the neighbours as they are now
        let f1 = frames(&first, &bed);
        let mid: Vec<Tone> = ph.iter().map(|x| measure(&f1, &x.ids)).collect();
        for i in 0..ph.len() {
            if ph[i].neighbours.is_none() {
                continue;
            }
            let nb = neighbours(&ph, &mid, i).unwrap();
            let dl = nb.level - mid[i].level;
            if dl >= SINK_DB {
                ph[i].fader = round_to((dl * a).min(max), 2);
            }
        }
        let text = lines(&ph, 0., duration);
        let out = render(&focus, &text)?;
        let f2 = frames(&out, &bed);
        let after: Vec<Tone> = ph.iter().map(|x| measure(&f2, &x.ids)).collect();
        let moved = ph.iter().filter(|x| x.presence + x.body + x.fader > 0.).count();
        let rows: Vec<Value> = ph
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let c = x.ids.iter().fold((0., 0.), |s, &j| (s.0 + f.fc[j].0, s.1 + f.fc[j].1));
                let mut r = json!({
                    "start_s": round_to(x.start, 2), "end_s": round_to(x.end, 2), "section": x.section,
                    "before": before[i].json(), "centroid_hz": if c.1 > 0. { (c.0 / c.1).round() } else { 0. },
                    "move_db": {"presence": x.presence, "body": x.body, "fader": x.fader},
                    "after": after[i].json(),
                });
                if let Some(nb) = x.neighbours {
                    r["neighbours"] = nb.json();
                    r["neighbours_after"] = neighbours(&ph, &after, i).unwrap().json();
                }
                if let Some(n) = x.note {
                    r["note"] = json!(n);
                }
                r
            })
            .collect();
        let shown = lines(&ph, opts.fader, duration);
        let mut notes: Vec<String> = vec![];
        if moved == 0 {
            notes.push("no phrase sinks against its neighbours: nothing to write".into());
        } else {
            notes.push(format!(
                "paste the lines at the END of the focus track's chain in the .mix file (after its compressor: the focus WAV is what the track puts out); auto fader replaces the track's fader={} throughout",
                opts.fader
            ));
        }
        let report = json!({
            "mode": "tone", "amount_pct": opts.amount, "max_db": max, "fader_db": opts.fader,
            "presence_eq": {"shape": "bell", "freq_hz": PRESENCE_EQ.0, "q": PRESENCE_EQ.1, "measured_hz": [PRESENCE.0, PRESENCE.1]},
            "body_eq": {"shape": "lowshelf", "freq_hz": BODY_EQ.0, "q": BODY_EQ.1, "measured_hz": [BODY.0, BODY.1]},
            "phrases_found": ph.len(), "phrases_judged": ph.iter().filter(|x| x.neighbours.is_some()).count(), "phrases_moved": moved,
            "phrases": rows, "mix_lines": shown, "out": p.get("--out"), "lines_file": p.get("--lines"), "notes": notes,
        });
        let pretty = serde_json::to_string_pretty(&report).unwrap();
        // exclusive creation; on failure remove what this call created
        let mut created: Vec<&str> = vec![];
        let result = (|| {
            if let Some(path) = p.get("--out") {
                wav::write_new_float(Path::new(path), &out)?;
                created.push(path);
            }
            if let Some(path) = p.get("--lines") {
                let mut file = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
                created.push(path);
                writeln!(file, "{shown}").map_err(|e| format!("{path}: {e}"))?;
            }
            Ok::<(), String>(())
        })();
        if let Err(e) = result {
            for path in created {
                let _ = fs::remove_file(path);
            }
            return Err(e);
        }
        println!("{pretty}");
        Ok(())
    }
}
