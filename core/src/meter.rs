//! The meter the session puts before and after every module: loudness, peaks, crest and the
//! long-term spectrum. A module does not measure its own input and output levels: it gets these.
use pult_dsp::lufs::LufsMeter;
use pult_dsp::spectrum::{band_names, Ltas};
use pult_dsp::truepeak::TruePeakDetector;
use pult_dsp::util::{lin_to_db, pow_to_db, round_to, DB_FLOOR};
use serde_json::{json, Value};

pub struct IoMeter {
    lufs: LufsMeter,
    tp: Vec<TruePeakDetector>,
    ltas: Ltas,
    true_peak: f64,
    peak: f64,
    sum_sq: f64,
    samples: u64,
    channels: usize,
    sr: f64,
}

impl IoMeter {
    pub fn new(sr: f64, channels: usize) -> Self {
        // the BS.1770 meter: 4 points per sample, 12 taps per phase (2 points at 88.2 kHz and up)
        let os = if sr < 50_000.0 { 4 } else { 2 };
        IoMeter {
            lufs: LufsMeter::new(sr, channels),
            tp: (0..channels).map(|_| TruePeakDetector::new(os, 12)).collect(),
            ltas: Ltas::new(sr, channels),
            true_peak: 0.0,
            peak: 0.0,
            sum_sq: 0.0,
            samples: 0,
            channels,
            sr,
        }
    }

    pub fn reset(&mut self) {
        self.lufs.reset();
        self.tp.iter_mut().for_each(|d| d.reset());
        self.ltas.reset();
        self.true_peak = 0.0;
        self.peak = 0.0;
        self.sum_sq = 0.0;
        self.samples = 0;
    }

    pub fn push_block(&mut self, io: &[&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        for (c, ch) in io.iter().enumerate().take(self.channels) {
            let det = &mut self.tp[c];
            for &v in ch.iter() {
                let v = v as f64;
                let a = v.abs();
                if a > self.peak {
                    self.peak = a;
                }
                self.sum_sq += v * v;
                let t = det.process(v);
                if t > self.true_peak {
                    self.true_peak = t;
                }
            }
        }
        self.lufs.push_block(io);
        self.ltas.push_block(io);
        self.samples += n as u64;
    }

    pub fn seconds(&self) -> f64 {
        self.samples as f64 / self.sr
    }

    pub fn levels(&self) -> Levels {
        let rms = if self.samples > 0 { pow_to_db(self.sum_sq / (self.samples * self.channels as u64) as f64) } else { DB_FLOOR };
        let (peak, true_peak) = (lin_to_db(self.peak), lin_to_db(self.true_peak.max(self.peak)));
        Levels { lufs: self.lufs.integrated(), momentary_max: self.lufs.momentary_max(), peak, true_peak, rms }
    }

    pub fn bands_db(&self) -> Vec<Option<f64>> {
        self.ltas.bands_db()
    }
}

/// All in dB / LUFS; `DB_FLOOR` (-200) stands for silence.
#[derive(Clone, Copy, Debug)]
pub struct Levels {
    /// integrated loudness (gated: pauses do not count)
    pub lufs: f64,
    /// loudest 400 ms
    pub momentary_max: f64,
    /// sample peak, dBFS
    pub peak: f64,
    /// inter-sample peak, dBTP (BS.1770 meter)
    pub true_peak: f64,
    /// plain RMS over everything, pauses included
    pub rms: f64,
}

impl Levels {
    /// Peak over loudness: how far the peaks stand above the body of the sound. This is what a
    /// limiter or compressor reduces; "crest" in the reports.
    pub fn crest(&self) -> f64 {
        if self.lufs <= DB_FLOOR || self.true_peak <= DB_FLOOR {
            0.0
        } else {
            self.true_peak - self.lufs
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "lufs": round_to(self.lufs, 2), "momentary_max": round_to(self.momentary_max, 2),
            "true_peak_db": round_to(self.true_peak, 2), "peak_db": round_to(self.peak, 2),
            "rms_db": round_to(self.rms, 2), "crest_db": round_to(self.crest(), 2),
        })
    }
}

/// What changed between two meters: the level block and the tone (per third-octave band).
pub fn change_json(before: &IoMeter, after: &IoMeter) -> Value {
    let (a, b) = (before.levels(), after.levels());
    let silent = a.lufs <= DB_FLOOR || b.lufs <= DB_FLOOR;
    let d = |x: f64, y: f64| if x <= DB_FLOOR || y <= DB_FLOOR { Value::Null } else { json!(round_to(y - x, 2)) };
    let (ba, bb) = (before.bands_db(), after.bands_db());
    let names = band_names();
    // only bands that carry signal: within 50 dB of the strongest band of the input
    let top = ba.iter().flatten().cloned().fold(DB_FLOOR, f64::max);
    let mut changes: Vec<(usize, f64)> = Vec::new();
    for (i, (x, y)) in ba.iter().zip(&bb).enumerate() {
        if let (Some(x), Some(y)) = (x, y) {
            if *x > top - 50.0 && *x > -120.0 {
                changes.push((i, y - x));
            }
        }
    }
    // tone = band change relative to the typical (median) band change, so plain gain reads as 0
    let mut sorted: Vec<f64> = changes.iter().map(|c| c.1).collect();
    sorted.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let median = if sorted.is_empty() { 0.0 } else { sorted[sorted.len() / 2] };
    let tone: Vec<Value> = changes.iter().map(|&(i, c)| json!({"band": names[i], "in_db": ba[i], "db": round_to(c - median, 2)})).collect();
    let mut notable: Vec<(usize, f64)> = changes.iter().map(|&(i, c)| (i, c - median)).filter(|c| c.1.abs() >= 1.0).collect();
    notable.sort_by(|p, q| q.1.abs().partial_cmp(&p.1.abs()).unwrap());
    let notable: Vec<Value> = notable.iter().take(6).map(|&(i, c)| json!({"band": names[i], "db": round_to(c, 2)})).collect();
    json!({
        "lufs": if silent { Value::Null } else { json!(round_to(b.lufs - a.lufs, 2)) },
        "true_peak_db": d(a.true_peak, b.true_peak),
        "crest_db": if silent { Value::Null } else { json!(round_to(b.crest() - a.crest(), 2)) },
        "tone": tone,
        "tone_notable": notable,
    })
}
