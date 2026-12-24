//! Offline spectral ducking. Reconstruct only the removed signal, including
//! the final partial frame, so a zero mask is an exact bypass.
use crate::{
    check::{quantile, sorted, true_peak},
    wav::{self, Audio},
};
use pult_dsp::{
    db_to_lin,
    lufs::integrated,
    stft::Stft,
    util::{pow_to_db, round_to, tau_coef},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

pub const HELP: &str = r#"pult unmask --focus part.wav --bed rest.wav [--out new.wav] [--delta] [--mid]
            [--depth dB] [--low Hz] [--high Hz] [--attack ms] [--release ms]

Supply aligned stems at mix level, before mastering. Focus is the part
to bring forward. Bed is the competing instrument or bus, without focus.
Only the bed changes. Sum the output with the untouched focus. Both inputs
must have the same length and rate. Either can be mono or stereo.
With no --out the full preview is measured in memory. --out creates a
new float WAV. Check the peak before integer export or mastering.
--delta writes just what was removed from the bed instead (needs --out).
--mid analyzes the center of both inputs and preserves the stereo sides
of the bed. Default: identical gain on L and R, using mean channel power.
--depth 3     maximum spectral attenuation in dB (0..12)
--low 100     lower band edge in Hz (20 or higher)
--high 10000  upper edge in Hz (default limited to Nyquist)
--attack 18   onset time constant in ms (1..500)
--release 130 recovery time constant in ms (10..2000)

The report describes the processed bed even in delta mode. Hotspots show
the strongest sustained reductions, not a verdict on intelligibility.

  pult unmask --focus vocal.wav --bed band.wav --mid --out space.wav
  pult unmask --focus kick.wav --bed bass.wav --low 30 --high 180 --release 65 --out bass2.wav"#;

struct Config<'a> {
    files: BTreeMap<&'a str, &'a str>,
    mid: bool,
    delta: bool,
    depth: f64,
    low: f64,
    high: Option<f64>,
    attack: f64,
    release: f64,
}
impl<'a> Config<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut files = BTreeMap::new();
        let mut args = args.iter().map(String::as_str);
        while let Some(key) = args.next() {
            let v = match key {
                "--mid" | "--delta" => "",
                "--focus" | "--bed" | "--out" | "--low" | "--high" | "--depth" | "--attack"
                | "--release" => args
                    .next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| format!("{key} needs a value"))?,
                _ => return Err(format!("unknown unmask option {key}")),
            };
            if files.insert(key, v).is_some() {
                return Err(format!("duplicate {key}"));
            }
        }
        for k in ["--focus", "--bed"] {
            if !files.contains_key(k) {
                return Err(format!("unmask requires {k}"));
            }
        }
        let mid = files.contains_key("--mid");
        let delta = files.contains_key("--delta");
        if delta && !files.contains_key("--out") {
            return Err("--delta requires --out".into());
        }
        let number = |key: &str, lo: f64, hi: f64| -> Result<Option<f64>, String> {
            files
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
            mid,
            delta,
            depth: number("--depth", 0., 12.)?.unwrap_or(3.),
            low: number("--low", 20., 192000.)?.unwrap_or(100.),
            high: number("--high", 20., 192000.)?,
            attack: number("--attack", 1., 500.)?.unwrap_or(18.),
            release: number("--release", 10., 2000.)?.unwrap_or(130.),
            files,
        })
    }
}
fn read(path: &str) -> Result<Audio, String> {
    let a = wav::read(Path::new(path))?;
    if a.len() == 0
        || !(8000..=384000).contains(&a.sr)
        || a.ch.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(format!(
            "{path}: need finite nonempty audio at 8000..384000 Hz"
        ));
    }
    Ok(a)
}

// Four bands per octave above the bass. A frequency offset keeps the
// lowest bands at least one analysis main lobe wide.
fn position(hz: f64) -> f64 {
    4. * (1. + hz / 120.).log2()
}
fn center(i: usize) -> f64 {
    120. * (2f64.powf(i as f64 / 4.) - 1.)
}
struct Bin {
    lo: usize,
    frac: f64,
    weight: f64,
}
fn ramp(x: f64) -> f64 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn bins(sr: f64, n: usize, low: f64, high: f64) -> Vec<Bin> {
    (0..=n / 2)
        .map(|k| {
            let f = k as f64 * sr / n as f64;
            let p = position(f);
            let fade = ((high - low) * 0.25).min(low * 0.25);
            let weight =
                ramp((f - low) / fade) * ramp((high - f) / (high * 0.15).min((high - low) * 0.25));
            Bin {
                lo: p as usize,
                frac: p.fract(),
                weight,
            }
        })
        .collect()
}

struct Stream {
    channels: Vec<Stft>,
    energy: Vec<f64>,
    power: Vec<f64>,
    floor: f64,
    mid: bool,
}
impl Stream {
    fn new(a: &Audio, mid: bool, fft: usize, len: usize, count: usize) -> Self {
        let channels = if mid { 1 } else { a.ch.len() };
        // Reference power is the 90th percentile of non-silent 100 ms blocks.
        // Use the same channel convention here and when pooling FFT bins.
        let block = a.sr as usize / 10;
        let powers = sorted(
            (0..a.len())
                .step_by(block)
                .map(|i| {
                    let end = (i + block).min(a.len());
                    let mut sum = 0.;
                    for j in i..end {
                        let l = a.ch[0][j] as f64;
                        let r = a.ch[a.ch.len() - 1][j] as f64;
                        sum += if mid {
                            ((l + r) * 0.5).powi(2)
                        } else {
                            (l * l + r * r) * 0.5
                        }
                    }
                    sum / (end - i) as f64
                })
                .filter(|&x| x > 1e-9),
        );
        let floor = quantile(&powers, 0.9).unwrap_or(0.);
        Self {
            channels: (0..channels).map(|_| Stft::with_window(fft, len)).collect(),
            energy: vec![0.; count],
            power: vec![0.; fft / 2 + 1],
            floor,
            mid,
        }
    }
    fn push(&mut self, a: &Audio, i: usize) -> bool {
        let mut ready = false;
        for (c, stft) in self.channels.iter_mut().enumerate() {
            let x = if i >= a.len() {
                0.
            } else if self.mid && a.ch.len() == 2 {
                (a.ch[0][i] as f64 + a.ch[1][i] as f64) * 0.5
            } else {
                a.ch[c][i] as f64
            };
            ready = stft.push(x);
        }
        ready
    }
    fn analyze(&mut self, bins: &[Bin]) -> f64 {
        self.energy.fill(0.);
        self.power.fill(0.);
        let stft = &self.channels[0];
        // Parseval, one-sided spectrum and a square-root Hann window.
        let scale = 4. / (stft.frame() * stft.window_len() * self.channels.len()) as f64;
        for ch in &self.channels {
            for (i, (z, b)) in ch.spectrum().iter().zip(bins).enumerate() {
                let p = z.norm_sqr()
                    * scale
                    * if i == 0 || i + 1 == bins.len() {
                        0.5
                    } else {
                        1.
                    };
                self.power[i] += p;
                self.energy[b.lo] += p * (1. - b.frac);
                self.energy[b.lo + 1] += p * b.frac;
            }
        }
        let total = self.energy.iter().sum::<f64>();
        // Ignore leakage from louder notes and low-level tails. The local
        // threshold follows the current frame, with a track-relative lower bound.
        let reference = total.max(self.floor * 0.1).max(1e-8);
        let active = ramp((pow_to_db(total / self.floor.max(1e-8)) + 32.) / 16.);
        for p in &mut self.energy {
            if *p < reference * 0.0001 {
                *p = 0.
            }
        }
        active / reference
    }
}

#[derive(Clone, Default)]
struct Band {
    cut: f64,
    sum: f64,
    peak: f64,
    active: usize,
    at: f64,
    actual: f64,
    shared: f64,
}
struct Mask {
    bands: Vec<Band>,
    attack: f64,
    release: f64,
    depth: f64,
    frames: usize,
}
impl Mask {
    fn frame(&mut self, focus: &mut Stream, bed: &mut Stream, bins: &[Bin], time: f64) {
        let f_scale = focus.analyze(bins);
        let b_scale = bed.analyze(bins);
        self.frames += 1;
        // A pair of unrelated partials may be loud in the same broad band.
        // Measure frequency coincidence inside that band as the cosine
        // similarity of the two (weighted) magnitude spectra.
        for band in &mut self.bands {
            band.shared = 0.;
        }
        for ((bin, f), b) in bins.iter().zip(&focus.power).zip(&bed.power) {
            let shared = (f * b).sqrt() * bin.weight;
            self.bands[bin.lo].shared += shared * (1. - bin.frac);
            self.bands[bin.lo + 1].shared += shared * bin.frac;
        }
        for (i, band) in self.bands.iter_mut().enumerate() {
            let f = focus.energy[i];
            let b = bed.energy[i];
            // Both parts must carry appreciable energy here. Back off when
            // the focus already dominates. Never divide by a silent focus.
            let requested = if f > 0. && b > 0. {
                let presence = |x: f64| ramp((pow_to_db(x) + 26.) / 16.);
                let affinity = (band.shared / (f * b).sqrt()).clamp(0., 1.);
                let competition = ramp((pow_to_db(b / f) + 18.) / 21.);
                self.depth
                    * presence(f * f_scale)
                    * presence(b * b_scale)
                    * competition
                    * affinity.powi(2)
            } else {
                0.
            };
            let coeff = if requested > band.cut {
                self.attack
            } else {
                self.release
            };
            band.actual = 0.;
            band.cut += coeff * (requested - band.cut);
            if band.cut < 1e-7 {
                band.cut = 0.
            }
        }
        for (k, bin) in bins.iter().enumerate() {
            let lo = self.bands[bin.lo].cut;
            let db = (lo + (self.bands[bin.lo + 1].cut - lo) * bin.frac) * bin.weight;
            let index = bin.lo + usize::from(bin.frac >= 0.5);
            let band = &mut self.bands[index];
            if db > band.actual {
                band.actual = db;
            }
            // The same reduction on both channels. Only the removed part is synthesized.
            let removed = 1. - db_to_lin(-db);
            for ch in &mut bed.channels {
                ch.spectrum_mut()[k] *= removed
            }
        }
        for ch in &mut bed.channels {
            ch.synthesize()
        }
        for band in &mut self.bands {
            let cut = band.actual;
            band.sum += cut;
            if cut > band.peak {
                band.peak = cut;
                band.at = time
            }
            if cut >= 0.25 {
                band.active += 1
            }
        }
    }
}

fn process(focus: &Audio, bed: &mut Audio, cfg: &Config, high: f64) -> Result<Value, String> {
    let sr = bed.sr as f64;
    let hop = (sr * if cfg.low < 80. { 0.022 } else { 0.012 }).round() as usize;
    let len = hop * 4;
    let fft = len.next_power_of_two();
    let map = bins(sr, fft, cfg.low, high);
    if !map.iter().any(|b| b.weight > 0.) {
        return Err("frequency range too narrow for this analysis window".into());
    }
    let count = map.last().unwrap().lo + 2;
    let mut key = Stream::new(focus, cfg.mid, fft, len, count);
    let mut src = Stream::new(bed, cfg.mid, fft, len, count);
    let coef = |ms: f64| tau_coef(ms * 0.001, sr / hop as f64);
    let mut mask = Mask {
        bands: vec![Band::default(); count],
        attack: coef(cfg.attack),
        release: coef(cfg.release),
        depth: cfg.depth,
        frames: 0,
    };
    let pad = src.channels[0].latency();
    let mut delta = if cfg.delta {
        Some(Audio {
            sr: bed.sr,
            ch: vec![vec![0.; bed.len()]; bed.ch.len()],
        })
    } else {
        None
    };
    for i in 0..bed.len() + pad {
        key.push(focus, i);
        if src.push(bed, i) {
            mask.frame(
                &mut key,
                &mut src,
                &map,
                (i + 1).saturating_sub(len / 2).min(bed.len() - 1) as f64 / sr,
            )
        }
        for (c, ch) in bed.ch.iter_mut().enumerate() {
            let removed = src.channels[c.min(src.channels.len() - 1)].pop();
            if i >= pad {
                let j = i - pad;
                ch[j] = (ch[j] as f64 - removed) as f32;
                if !ch[j].is_finite() || !(removed as f32).is_finite() {
                    return Err("output exceeds float range".into());
                }
                if let Some(d) = &mut delta {
                    d.ch[c][j] = removed as f32
                }
            }
        }
    }
    let mut ranking: Vec<_> = mask
        .bands
        .iter()
        .enumerate()
        .filter(|(_, b)| b.peak >= 0.05)
        .collect();
    ranking.sort_by(|a, b| b.1.sum.total_cmp(&a.1.sum));
    let hotspots: Vec<_> = ranking
        .iter()
        .take(6)
        .map(|(i, b)| {
            json!({
                "center_hz": center(*i).clamp(cfg.low, high).round(),
                "mean_cut_db": round_to(b.sum / mask.frames as f64, 3),
                "peak_cut_db": round_to(b.peak, 3),
                "peak_time_s": round_to(b.at, 3),
                "active_pct": round_to(100. * b.active as f64 / mask.frames as f64, 2)
            })
        })
        .collect();
    let after = integrated(&bed.ch, sr);
    let peak = true_peak(bed);
    if let Some(path) = cfg.files.get("--out") {
        wav::write_new_float(Path::new(path), delta.as_ref().unwrap_or(bed))?
    }
    let mut notes = vec![];
    if peak > 0. {
        notes.push("Processed bed exceeds 0 dBTP. Leave headroom before integer export.");
    }
    if hotspots.is_empty() {
        notes.push("No band reached 0.05 dB attenuation.");
    }
    Ok(json!({
        "hotspots": hotspots, "after_lufs": after, "true_peak_dbtp": peak,
        "window_ms": 1000. * len as f64 / sr, "notes": notes
    }))
}
pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args,[v] if v=="--help"||v=="-h") {
        println!("{HELP}");
        return Ok(());
    }
    let cfg = Config::parse(args)?;
    let focus = read(cfg.files["--focus"])?;
    let mut bed = read(cfg.files["--bed"])?;
    let report = process_pair(&focus, &mut bed, &cfg)?;
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

pub(crate) fn in_memory(focus: &Audio, bed: &mut Audio, args: &[String]) -> Result<Value, String> {
    let cfg = Config::parse(args)?;
    if cfg.files.contains_key("--out") {
        return Err("in-memory unmask cannot write a stem".into());
    }
    process_pair(focus, bed, &cfg)
}

fn process_pair(focus: &Audio, bed: &mut Audio, cfg: &Config) -> Result<Value, String> {
    if focus.sr != bed.sr || focus.len() != bed.len() {
        return Err("focus and bed must have identical sample rates and lengths".into());
    }
    let high = cfg.high.unwrap_or(10000f64.min(bed.sr as f64 / 2.));
    if cfg.low >= high || high > bed.sr as f64 / 2. {
        return Err("need low < high <= Nyquist".into());
    }
    let before = integrated(&bed.ch, bed.sr as f64);
    let mut report = process(focus, bed, cfg, high)?;
    report["before_lufs"] = json!(before);
    report["change_lu"] = json!(report["after_lufs"].as_f64().unwrap() - before);
    report["settings"] = json!({
        "low_hz": cfg.low, "high_hz": high, "depth_db": cfg.depth,
        "attack_ms": cfg.attack,"release_ms": cfg.release,"mid": cfg.mid
    });
    report["out"] = json!(cfg.files.get("--out"));
    report["delta"] = json!(cfg.delta);
    Ok(report)
}
