//! Offline measurements for one master at a time. Every section starts with
//! fresh detector state and uses only samples in its own half-open interval.
use crate::{
    check::{quantile, sorted, true_peak, Section},
    wav::{self, Audio},
};
use pult_dsp::{
    lufs::{loudness_range, LufsMeter},
    spectrum::Ltas,
    util::{round_to, DB_FLOOR},
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

pub type Metrics = BTreeMap<&'static str, Option<f64>>;

// Inclusive nominal centre frequencies of adjacent Pult third-octave
// bands. Omit 20 kHz, which isn't complete at 44.1 kHz.
const BANDS: [(&str, usize, usize); 8] = [
    ("20-63", 0, 6),
    ("80-160", 6, 10),
    ("200-400", 10, 14),
    ("500-1000", 14, 18),
    ("1250-2500", 18, 22),
    ("3150-5000", 22, 25),
    ("6300-10000", 25, 28),
    ("12500-16000", 28, 30),
];

pub struct Profile {
    pub range_s: [f64; 2],
    pub levels: Metrics,
    power: Metrics,
}

pub struct Song {
    pub file: Value,
    pub overall: Profile,
    pub parts: Vec<Profile>,
}

fn spectrum(a: &mut Audio) -> Metrics {
    let mut ltas = Ltas::new(a.sr as f64, a.ch.len());
    let channels: Vec<_> = a.ch.iter_mut().map(Vec::as_mut_slice).collect();
    ltas.push_block(&channels);
    let db = ltas.bands_db();
    BANDS
        .iter()
        .map(|&(name, lo, hi)| {
            let power = db[lo..hi]
                .iter()
                .map(|level| {
                    level.map(|v| {
                        if v <= DB_FLOOR {
                            0.
                        } else {
                            10f64.powf(v / 10.)
                        }
                    })
                })
                .sum::<Option<f64>>();
            (name, power)
        })
        .collect()
}

impl Profile {
    // Both files use the same denominator bands even across sample rates.
    // Reject noise-floor ratios and retain zero-energy bands in the denominator.
    pub fn spectrum_db(&self, other: Option<&Profile>) -> Metrics {
        // A span too short for a single FFT should not erase the other profile.
        let other = other.filter(|p| p.power.values().any(Option::is_some));
        let shared = |k: &str| other.is_none_or(|o| o.power[k].is_some());
        let total: f64 = self
            .power
            .iter()
            .filter(|(k, _)| shared(k))
            .filter_map(|(_, p)| *p)
            .sum();
        self.power
            .iter()
            .map(|(&k, &p)| {
                let db = p
                    .filter(|&v| shared(k) && v > total * 1e-6 && v > 1e-12)
                    .map(|v| round_to(10. * (v / total).log10(), 3));
                (k, db)
            })
            .collect()
    }
}

fn stereo(a: &Audio, levels: &mut Metrics) {
    let mut side = 0.;
    let mut mid = 0.;
    let (mut ll, mut rr, mut lr) = (0., 0., 0.);
    if let [left, right] = &a.ch[..] {
        for (&l, &r) in left.iter().zip(right) {
            let (l, r) = (l as f64, r as f64);
            ll += l * l;
            rr += r * r;
            lr += l * r;
            mid += (l + r).powi(2);
            side += (l - r).powi(2);
        }
    }
    levels.insert(
        "lr_correlation",
        (ll > 0. && rr > 0.).then(|| (lr / (ll * rr).sqrt()).clamp(-1., 1.)),
    );
    levels.insert(
        "side_energy_pct",
        (mid + side > 0.).then(|| 100. * side / (mid + side)),
    );
    levels.insert(
        "side_minus_mid_db",
        (mid > 0. && side > 0.).then(|| 10. * (side / mid).log10()),
    );
}

// Median local sample crest across active frames. Use the mean channel
// power at each instant so a constant pan or polarity flip has no effect.
fn crest(a: &Audio) -> Option<f64> {
    let n = a.sr as usize / 20;
    let frames: Vec<_> = (0..a.len() / n)
        .map(|i| {
            let mut sum = 0.;
            let mut peak = 0.0f64;
            for t in i * n..(i + 1) * n {
                let power = a.ch.iter().map(|c| (c[t] as f64).powi(2)).sum::<f64>();
                sum += power;
                peak = peak.max(power);
            }
            (sum / n as f64, peak)
        })
        .collect();
    let gate = frames.iter().map(|x| x.0).fold(0., f64::max) * 0.01;
    let values = sorted(
        frames
            .into_iter()
            .filter(|x| x.0 > gate)
            .map(|(mean, peak)| 10. * (peak / mean).log10()),
    );
    quantile(&values, 0.5)
}

fn measure(a: &mut Audio, start: usize, song: Option<&Profile>) -> Profile {
    let sr = a.sr as f64;
    let (level, short) = LufsMeter::timeline(&a.ch, sr);
    let loudness = (level > DB_FLOOR).then_some(level);
    let peak = true_peak(a);
    let mut levels = Metrics::from([
        ("integrated_lufs", loudness),
        ("true_peak_dbtp", (peak > DB_FLOOR).then_some(peak)),
        ("plr_db", loudness.map(|v| peak - v)),
        ("lra_lu", loudness_range(&short)),
        ("crest_50ms_db", crest(a)),
    ]);
    if let Some(full) = song {
        levels.insert(
            "relative_to_song_lu",
            loudness
                .zip(full.levels["integrated_lufs"])
                .map(|(s, f)| s - f),
        );
    }
    stereo(a, &mut levels);
    for v in levels.values_mut().flatten() {
        *v = round_to(*v, 3);
    }
    Profile {
        range_s: [start as f64 / sr, (start + a.len()) as f64 / sr],
        levels,
        power: spectrum(a),
    }
}

pub fn analyze(path: &str, sections: &[Section]) -> Result<Song, String> {
    let mut a = wav::read(Path::new(path))?;
    if !(8000..=384000).contains(&a.sr) {
        return Err(format!("{path}: unsupported sample rate {}", a.sr));
    }
    if a.len() == 0 || a.ch.iter().flatten().any(|x| !x.is_finite()) {
        return Err(format!("{path}: empty audio or non-finite samples"));
    }
    let file = json!({"path":path, "sr":a.sr, "channels":a.ch.len(), "seconds":a.seconds()});
    let overall = measure(&mut a, 0, None);
    let mut parts = Vec::new();
    for s in sections {
        let start = (s.start * a.sr as f64).round() as usize;
        let end = (s.end * a.sr as f64).round() as usize;
        if start >= end || end > a.len() {
            return Err(format!(
                "{path}: section '{}' is empty or outside the file ({} s)",
                s.name,
                a.seconds()
            ));
        }
        let mut part = Audio {
            sr: a.sr,
            ch: a.ch.iter().map(|c| c[start..end].to_vec()).collect(),
        };
        parts.push(measure(&mut part, start, Some(&overall)));
    }
    Ok(Song {
        file,
        overall,
        parts,
    })
}
