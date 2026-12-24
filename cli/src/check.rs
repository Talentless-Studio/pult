//! Offline mix diagnostics. See cli/NOTES.md for windows, gates and units.
use crate::wav::{self, Audio};
use pult_dsp::{
    lufs::{loudness_range, LufsMeter},
    truepeak::TruePeakDetector,
    util::{lin_to_db, DB_FLOOR},
};
use pult_mix::fold::{FLAG_DB, KEEP_DB};
use realfft::RealFftPlanner;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub const HELP: &str = r#"pult check --vox vocals.wav --beat bed.wav [--mix master.wav] [--dry lead.wav]
           [--ref-vox rv.wav --ref-beat rb.wav [--ref-mix reference.wav]]
           [--from seconds] [--to seconds] [--sections parts.txt] [--json new.json]

Analyze aligned WAV stems before master processing. Pass --mix for the
finished master's loudness, range, true peak and spectrum. --dry flags
vocal bands more than 3 dB from the raw lead, relative to 640-1280 Hz.
Reference deltas are current minus reference. The time range applies to
all files. Sections use absolute start and end seconds followed by a name
per line, with # comments. Balance uses overlapping 3 s windows where
the vocal exceeds -40 LUFS-S. Null means no usable measurement. JSON goes
to stdout and optionally to a new file. No audio is written.

mono_fold: wide doubles that sit right in mono get loud in stereo (Lil
Krain narrows the doubles until both balances match). Over the balance
windows, the vocal's and the beat's loudness in stereo and folded to mono
((L+R)/2 on both sides; a mono file counts as playing on both), drop_db =
fold minus stereo (0 = centred, about -3 = two unrelated sides), the
vocal-minus-beat balance both ways and change_db = mono minus stereo. Past
1 dB: flag, a note and width / line: the `stereo` width (%, 100 = as now,
pult help stereo) for the end of the vocal bus that brings the two
balances within 0.2 dB, or why none can (a mono vocal against a wider
beat). The windows are the current vocal's; a new width keeps them.
A summed vocal hides its doubles: on a real stack with the doubles 2 LU
under the lead the vocal moved 0.5 dB against the beat while the doubles
moved 1.9 dB against the lead. `pult mix` reports each layer (fold)."#;

const EDGES: [usize; 10] = [40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 16000];
type Bands = BTreeMap<String, f64>;
fn db(power: f64) -> f64 {
    10. * (power + 1e-20).log10()
}
pub(crate) fn quantile(x: &[f64], p: f64) -> Option<f64> {
    if x.is_empty() {
        return None;
    }
    let i = (x.len() - 1) as f64 * p;
    let a = x[i.floor() as usize];
    Some(a + (x[i.ceil() as usize] - a) * i.fract())
}
pub(crate) fn sorted(x: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut v: Vec<_> = x.collect();
    v.sort_by(f64::total_cmp);
    v
}

// Reuse the FFT plan, buffers and symmetric Hann across frames.
fn spectra(x: &[f32], n: usize, step: usize, gate: f64, mut visit: impl FnMut(&[f64])) {
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n);
    let mut input = fft.make_input_vec();
    let mut output = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let mut powers = vec![0.; output.len()];
    let window: Vec<_> = (0..n)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos())
        .collect();
    for frame in x.windows(n).step_by(step) {
        if gate > 0. && energy(frame) < gate * gate * n as f64 {
            continue;
        }
        for i in 0..n {
            input[i] = frame[i] as f64 * window[i]
        }
        fft.process_with_scratch(&mut input, &mut output, &mut scratch)
            .unwrap();
        for (p, c) in powers.iter_mut().zip(&output) {
            *p = c.norm_sqr()
        }
        visit(&powers);
    }
}
fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| (v as f64).powi(2)).sum()
}
fn tilt(x: &[f32], rate: usize) -> Bands {
    const N: usize = 4096;
    let mut acc = vec![0.; N / 2 + 1];
    let mut count = 0;
    spectra(x, N, N / 2, 0.003, |s| {
        count += 1;
        for (a, b) in acc.iter_mut().zip(s) {
            *a += b
        }
    });
    if count == 0 {
        return Bands::new();
    }
    let level = |lo: usize, hi: usize| {
        let bin = |hz: usize| (hz * N).div_ceil(rate).min(acc.len());
        db(acc[bin(lo)..bin(hi)].iter().sum::<f64>() / count as f64)
    };
    let reference = level(640, 1280);
    EDGES
        .windows(2)
        .filter(|w| w[1] <= rate / 2)
        .map(|w| (format!("{}-{}", w[0], w[1]), level(w[0], w[1]) - reference))
        .collect()
}
fn sibilance(x: &[f32], rate: usize) -> Value {
    if rate < 20000 {
        return Value::Null;
    }
    let n = rate / 50;
    let mut frames = vec![];
    spectra(x, n, n, 0., |s| {
        let band = |lo: usize, hi: usize| {
            db(s.iter()
                .enumerate()
                .filter(|(i, _)| i * rate > lo * n && i * rate < hi * n)
                .map(|(_, p)| p)
                .sum())
        };
        let mid = band(300, 4000);
        frames.push((mid, band(5000, 10000) - mid))
    });
    let peak = frames.iter().map(|v| v.0).fold(-200., f64::max);
    let active = sorted(
        frames
            .iter()
            .filter(|v| v.0 > peak - 40. && v.0 > -200.)
            .map(|v| v.1),
    );
    json!({"p50":quantile(&active,0.5),"p99":quantile(&active,0.99)})
}
fn crest(x: &[f32], rate: usize) -> Option<f64> {
    let n = rate / 20;
    let frames: Vec<_> = x
        .chunks_exact(n)
        .map(|s| {
            (
                (energy(s) / n as f64).sqrt(),
                s.iter().map(|v| v.abs() as f64).fold(0., f64::max),
            )
        })
        .collect();
    let gate = frames.iter().map(|v| v.0).fold(0., f64::max) * 0.1;
    quantile(
        &sorted(
            frames
                .iter()
                .filter(|v| v.0 > gate)
                .map(|(r, p)| lin_to_db(p / r)),
        ),
        0.5,
    )
}
fn width(a: &Audio, mid: &[f32]) -> Option<f64> {
    let side: f64 =
        a.ch.get(1)?
            .iter()
            .zip(&a.ch[0])
            .map(|(&l, &r)| ((l as f64 - r as f64) * 0.5).powi(2))
            .sum();
    let m = energy(mid);
    (m > 0. && side > 0.).then(|| 10. * (side / m).log10())
}
/// Short-term windows of one stem: in stereo (a mono file as both sides) and folded to mono
/// ((L+R)/2 on both sides), as energies.
struct Folded {
    stereo: Vec<f64>,
    fold: Vec<f64>,
}
fn energy_of(lufs: f64) -> f64 {
    if lufs > DB_FLOOR {
        10f64.powf((lufs + 0.691) / 10.)
    } else {
        0.
    }
}
/// A file's short-term loudness as it plays: a one-channel file on both sides (as `pult mix` and
/// REAPER play it), so a mono vocal against a stereo beat is not read 3 dB low.
fn played(a: &Audio) -> Vec<f64> {
    if a.ch.len() == 1 {
        LufsMeter::timeline(&[a.ch[0].clone(), a.ch[0].clone()], a.sr as f64).1
    } else {
        LufsMeter::timeline(&a.ch, a.sr as f64).1
    }
}
/// `short` = `played(a)`.
#[allow(clippy::ptr_arg)]
fn folded(a: &Audio, short: &[f64], mono: &Vec<f32>) -> Folded {
    let fold = LufsMeter::timeline(std::slice::from_ref(mono), a.sr as f64).1;
    Folded {
        stereo: short.iter().map(|&l| energy_of(l)).collect(),
        fold: fold.iter().map(|&l| 2. * energy_of(l)).collect(),
    }
}
/// The vocal against the beat in stereo and in the mono fold over the windows `active` keeps, the
/// flag past FLAG_DB and the vocal width that brings the balances within KEEP_DB.
fn mono_fold(vox: &Folded, beat: &Folded, active: impl Fn(usize) -> bool, notes: &mut Vec<String>) -> Value {
    let (mut vs, mut vf, mut bs, mut bf, mut n) = (0., 0., 0., 0., 0usize);
    let len = vox.stereo.len().min(vox.fold.len()).min(beat.stereo.len()).min(beat.fold.len());
    for i in (0..len).filter(|&i| active(i)) {
        n += 1;
        vs += vox.stereo[i];
        vf += vox.fold[i];
        bs += beat.stereo[i];
        bf += beat.fold[i];
    }
    if vs <= 0. || bs <= 0. {
        return Value::Null;
    }
    let db = |x: f64| 10. * x.max(1e-30).log10();
    let r2 = |x: f64| (x * 100.).round() / 100.;
    let lufs = |e: f64| -0.691 + db(e);
    let (drop_vox, drop_beat) = (db(vf / vs), db(bf / bs));
    let (stereo, mono) = (db(vs / bs), db(vf / bf));
    let change = mono - stereo;
    let flag = change.abs() > FLAG_DB;
    let mut out = json!({
        "vox": {"stereo_lufs": r2(lufs(vs / n as f64)), "fold_lufs": r2(lufs(vf / n as f64)), "drop_db": r2(drop_vox)},
        "beat": {"stereo_lufs": r2(lufs(bs / n as f64)), "fold_lufs": r2(lufs(bf / n as f64)), "drop_db": r2(drop_beat)},
        "vox_minus_beat_lu": {"stereo": r2(stereo), "mono": r2(mono)},
        "change_db": r2(change), "flag": flag,
    });
    if !flag {
        return out;
    }
    let what = format!(
        "Vocal against beat: {:.1} dB {} in mono than in stereo (fold drop: vocal {drop_vox:.2} dB, beat {drop_beat:.2})",
        change.abs(),
        if change < 0. { "quieter" } else { "louder" }
    );
    // the vocal's side times k: stereo(k) = fold + k^2 (stereo - fold), window by window
    let target = drop_beat + if change < 0. { -KEEP_DB } else { KEEP_DB };
    let side = vs - vf;
    let k = (side > 1e-9 * vs && target < 0.).then(|| (vf * (10f64.powf(-target / 10.) - 1.) / side).sqrt());
    match k {
        Some(k) if k <= 2. => {
            let w = if change < 0. { (k * 1000.).floor() / 10. } else { (k * 1000.).ceil() / 10. };
            let line = format!("stereo width={w:.1}");
            notes.push(format!("{what}: end the vocal bus with `{line}` (the balances then within {KEEP_DB} dB)."));
            out["width"] = json!(w);
            out["line"] = json!(line);
        }
        _ => {
            let why = if side <= 1e-9 * vs {
                "the vocal is mono and the beat is the wider one: no width on the vocal changes that"
            } else {
                "the beat is the wider one, and widening the vocal to 200 % is not enough"
            };
            notes.push(format!("{what}: {why}."));
            out["width"] = Value::Null;
            out["why"] = json!(why);
        }
    }
    out
}
pub(crate) fn master(a: &Audio) -> Value {
    let (level, short) = LufsMeter::timeline(&a.ch, a.sr as f64);
    json!({"integrated_lufs":level,"lra_lu":loudness_range(&short),"true_peak_dbtp":true_peak(a),"tilt_db":tilt(&a.mono(),a.sr as usize)})
}
pub(crate) fn true_peak(a: &Audio) -> f64 {
    let mut peak = a.peak() as f64;
    for ch in &a.ch {
        let mut det = TruePeakDetector::new(if a.sr < 50000 { 4 } else { 2 }, 12);
        for v in ch.iter().copied().chain([0.; 12]) {
            peak = peak.max(det.process(v as f64))
        }
    }
    lin_to_db(peak)
}
pub(crate) struct Section {
    pub start: f64,
    pub end: f64,
    pub name: String,
}
struct Options<'a> {
    files: BTreeMap<&'a str, &'a str>,
    from: f64,
    to: f64,
    sections: Vec<Section>,
}
fn time(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x >= 0.)
        .ok_or_else(|| format!("invalid time: {s}"))
}
pub(crate) fn read_sections(path: Option<&str>) -> Result<Vec<Section>, String> {
    let mut sections = vec![];
    if let Some(path) = path {
        for (i, line) in fs::read_to_string(path)
            .map_err(|e| format!("{path}: {e}"))?
            .lines()
            .enumerate()
        {
            let mut words = line.split('#').next().unwrap().split_whitespace();
            let Some(first) = words.next() else { continue };
            let start = time(first)?;
            let end = time(words.next().unwrap_or(""))?;
            let name = words.collect::<Vec<_>>().join(" ");
            if name.is_empty() || end <= start {
                return Err(format!("invalid section at {path}:{}", i + 1));
            }
            sections.push(Section { start, end, name })
        }
    }
    Ok(sections)
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut files = BTreeMap::new();
        for pair in args.chunks(2) {
            let flag = pair[0].as_str();
            if !matches!(
                flag,
                "--vox"
                    | "--beat"
                    | "--mix"
                    | "--dry"
                    | "--ref-vox"
                    | "--ref-beat"
                    | "--ref-mix"
                    | "--from"
                    | "--to"
                    | "--sections"
                    | "--json"
            ) {
                return Err(format!("unknown check option: {flag}"));
            }
            let value = pair
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .ok_or_else(|| format!("{flag} requires a value"))?;
            if files.insert(flag, value.as_str()).is_some() {
                return Err(format!("duplicate {flag}"));
            }
        }
        for prefix in ["--", "--ref-"] {
            if prefix == "--" || files.keys().any(|k| k.starts_with(prefix)) {
                for role in ["vox", "beat"] {
                    let k = format!("{prefix}{role}");
                    if !files.contains_key(k.as_str()) {
                        return Err(format!("check requires {k}"));
                    }
                }
            }
        }
        let from = files
            .get("--from")
            .map(|v| time(v))
            .transpose()?
            .unwrap_or(0.);
        let to = files
            .get("--to")
            .map(|v| time(v))
            .transpose()?
            .unwrap_or(f64::INFINITY);
        if to <= from {
            return Err("--to must be after --from".into());
        }
        let sections = read_sections(files.get("--sections").copied())?;
        Ok(Self {
            files,
            from,
            to,
            sections,
        })
    }
    fn analyze(&self, prefix: &str) -> Result<Value, String> {
        let mut notes = Vec::<String>::new();
        let mut first = None;
        let mut load = |role: &str| -> Result<Audio, String> {
            let key = format!("{prefix}{role}");
            let mut a = wav::read(Path::new(self.files[key.as_str()]))?;
            if !(8000..=384000).contains(&a.sr) {
                return Err(format!("{key}: unsupported sample rate {}", a.sr));
            }
            if let Some((sr, duration)) = first {
                if sr != a.sr {
                    notes.push(format!(
                        "{key} has a different sample rate ({} Hz vs {sr} Hz).",
                        a.sr
                    ))
                }
                if f64::abs(duration - a.seconds()) > 1. / a.sr as f64 {
                    notes.push(format!("{key} has a different length from the vocals."))
                }
            } else {
                first = Some((a.sr, a.seconds()))
            }
            let start = (self.from * a.sr as f64).round() as usize;
            let end = a.len().min((self.to * a.sr as f64).round() as usize);
            if start >= end {
                return Err(format!("{key}: empty time range"));
            }
            for ch in &mut a.ch {
                ch.truncate(end);
                ch.drain(..start);
                if ch.iter().any(|v| !v.is_finite()) {
                    return Err(format!("{key}: non-finite samples"));
                }
            }
            Ok(a)
        };
        let vox = load("vox")?;
        let rate = vox.sr as usize;
        let x = vox.mono();
        let bands = tilt(&x, rate);
        let width = width(&vox, &x);
        let v = played(&vox);
        let vox_fold = folded(&vox, &v, &x);
        let mut result = json!({"vox":{"tilt_db":bands,"side_minus_mid_db":width,"crest_db":crest(&x,rate),"sibilance_db":sibilance(&x,rate)}});
        drop(x);
        drop(vox);
        let beat = load("beat")?;
        let b = played(&beat);
        let beat_fold = folded(&beat, &b, &beat.mono());
        drop(beat);
        if self.files.contains_key(format!("{prefix}mix").as_str()) {
            result["mix"] = master(&load("mix")?)
        }
        let dry = if prefix == "--" && self.files.contains_key("--dry") {
            let a = load("dry")?;
            Some(tilt(&a.mono(), a.sr as usize))
        } else {
            None
        };
        if width.is_none() {
            notes.push(
                "Vocal side-minus-mid is undefined for mono or silent mid/side channels.".into(),
            )
        }
        if bands.is_empty() {
            notes.push("No active vocal spectrum frames.".into())
        }
        if rate < 32000 {
            notes.push("Vocal spectrum is limited by the sample rate.".into())
        }
        if let Some(dry) = dry {
            let mut changes = Bands::new();
            let mut flags = vec![];
            for (key, val) in bands {
                if let Some(base) = dry.get(&key) {
                    let delta = val - base;
                    if delta.abs() > 3. {
                        flags.push(key.clone());
                        notes.push(format!(
                            "Vocal {key} Hz differs from dry by {delta:+.2} dB (outside +/-3 dB)."
                        ))
                    }
                    changes.insert(key, delta);
                }
            }
            if changes.is_empty() {
                notes.push("No comparable active dry and vocal frames.".into())
            }
            result["tone_vs_dry_db"] = json!(changes);
            result["outside_3_db_hz"] = json!(flags)
        }
        // FFmpeg metadata timestamps the beginning of the last 100 ms hop.
        let active: Vec<_> = v
            .iter()
            .zip(&b)
            .enumerate()
            .filter(|(_, (&level, _))| level > -40.)
            .map(|(i, (&level, &beat))| {
                (
                    self.from + (i + 29) as f64 / 10.,
                    level,
                    (beat > pult_dsp::util::DB_FLOOR).then_some(level - beat),
                )
            })
            .collect();
        let delta = sorted(active.iter().filter_map(|x| x.2));
        if delta.len() < active.len() {
            notes.push("Silent beat windows excluded from balance statistics.".into());
        }
        if active.is_empty() {
            notes.push("No active vocal in complete overlapping 3 s windows.".into())
        }
        result["vox_minus_beat_lu"] = json!({"p10":quantile(&delta,0.1),"p50":quantile(&delta,0.5),"p90":quantile(&delta,0.9)});
        // the same windows: the vocal active, the beat not silent
        result["mono_fold"] = mono_fold(&vox_fold, &beat_fold, |i| v[i] > -40. && b[i] > DB_FLOOR, &mut notes);
        let mut sections = vec![];
        for s in &self.sections {
            let rows = active.iter().filter(|x| x.0 >= s.start + 3. && x.0 < s.end);
            let levels = sorted(rows.clone().map(|x| x.1));
            let diffs = sorted(rows.filter_map(|x| x.2));
            if levels.is_empty() {
                notes.push(format!("{}: no complete active vocal windows.", s.name))
            }
            sections.push(json!({"name":s.name,"vox_lufs":quantile(&levels,0.5),"vox_minus_beat_lu":quantile(&diffs,0.5)}))
        }
        result["sections"] = json!(sections);
        result["notes"] = json!(notes);
        Ok(result)
    }
}
// Only compare numeric leaves present on both sides.
fn difference(a: &Value, b: &Value) -> Value {
    if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
        return json!(x - y);
    }
    let mut out = json!({});
    if let Some(map) = a.as_object() {
        for (k, v) in map {
            if !v.is_null() && !b[k].is_null() {
                out[k] = difference(v, &b[k])
            }
        }
    }
    out
}
pub fn run(args: &[String]) -> Result<(), String> {
    let opts = Options::parse(args)?;
    let mut report = opts.analyze("--")?;
    if opts.files.contains_key("--ref-vox") {
        let reference = opts.analyze("--ref-")?;
        for k in ["mix", "vox", "vox_minus_beat_lu"] {
            if report[k].is_object() && reference[k].is_object() {
                report["mix_minus_ref"][k] = difference(&report[k], &reference[k])
            }
        }
        report["ref"] = reference
    }
    let out = serde_json::to_string_pretty(&report).unwrap() + "\n";
    if let Some(path) = opts.files.get("--json") {
        fs::File::create_new(path)
            .and_then(|mut f| f.write_all(out.as_bytes()))
            .map_err(|e| format!("{path}: {e}"))?
    }
    print!("{out}");
    Ok(())
}
