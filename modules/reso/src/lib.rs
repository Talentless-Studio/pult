//! Pult Reso: dynamic resonance suppressor (the soothe2 slot).
//!
//! It looks at the spectrum the way a mixing engineer sweeps an EQ for what sticks out: where the
//! local level stands above the broad shape of the sound, it turns that region down, only while it
//! sticks out. Per STFT frame (`pult_dsp::stft`: a 42.7 ms window at every rate, 2048 samples at
//! 48 kHz, hop a quarter):
//!
//! ```text
//! L[k]    10*log10 of the power spectrum (the louder channel per bin)
//! G[j]    L (floored 90 dB under the frame's loudest bin) on a log-frequency grid: 24 points per
//!         octave from 60 Hz to 20 kHz, the same at every sample rate
//! fine    G smoothed along the grid, Gaussian of `width` octaves: the local level
//! coarse  G smoothed with a 1.6-octave Gaussian: the broad shape (in dB, so a peak hardly moves it)
//! excess  = fine - coarse + sensitivity(f) + depth
//! need    = SLOPE * KNEE * ln(1 + exp((excess - THR) / KNEE)), at most `max`     dB of reduction
//! red     = need followed per grid point in time (attack / release)
//! gain[k] = 10^(-red interpolated to the bins / 20), applied to every channel's spectrum
//! ```
//!
//! `tools/model.py` is the numpy twin this file must stay equal to (`tests/reso.rs` holds
//! reference numbers from it); the constants come from `tools/fit_soothe2_default.json`.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::delay::Delay;
use pult_dsp::smooth::Smoother;
use pult_dsp::stft::Stft;
use pult_dsp::util::round_to;
use serde_json::{json, Value};

// Grid
const PPO: f64 = 24.0;
const FMIN: f64 = 60.0;
/// The grid ends here at every sample rate: what the module hears and does must not depend on
/// how much empty spectrum a higher rate adds above the audio band.
const FMAX: f64 = 20000.0;
/// Levels more than this far under the loudest bin of a frame count as this: digital silence
/// (a band-limited source, an upsampled file) must not drag the broad shape down.
const FLOOR_DB: f64 = 90.0;
// Fitted to soothe2 at its defaults on two raw P120 vocal takes (2026-12-10): see NOTES.md
const COARSE_Q: f64 = 0.905; // sigma = 1 / (q ln 2) = 1.59 octaves
const THR: f64 = 29.800;
const KNEE: f64 = 6.661;
const SLOPE: f64 = 0.881;
const SENS_SCALE: f64 = 1.054; // dB of excess per dB of sensitivity
const TILT: f64 = 3.003; // dB of sensitivity per octave, around 1 kHz
const BELL_Q: f64 = 1.0;
/// Gaussian kernels are cut at this many sigmas
const KERNEL_CUT: f64 = 4.0;
const MAX_WIDTH_OCT: f64 = 0.5;
/// reduction at or above this counts as "working" in the report
const ACTIVE_DB: f64 = 1.0;
/// report bands: name, from Hz, to Hz
const BANDS: [(&str, f64, f64); 4] = [("300-1k", 300.0, 1000.0), ("1k-3k", 1000.0, 3000.0), ("3k-6k", 3000.0, 6000.0), ("6k-16k", 6000.0, 16000.0)];

const P_DEPTH: usize = 0;
const P_WIDTH: usize = 1;
const P_ATTACK: usize = 2;
const P_RELEASE: usize = 3;
const P_LO: usize = 4;
const P_HI: usize = 5;
const P_B1_FREQ: usize = 6;
const P_B1_GAIN: usize = 7;
const P_B2_FREQ: usize = 8;
const P_B2_GAIN: usize = 9;
const P_MAX: usize = 10;
const P_MIX: usize = 11;
const P_DELTA: usize = 12;

const HELP: &str = "\
Resonance suppressor: finds what sticks out of the spectrum at each moment (a harsh formant, a
ringing note, a boxy build-up) and turns down just that region while it sticks out. Not an EQ (it
has no fixed curve) and not a de-esser (it does not wait for sibilants). Put it after the EQ, before
or after compression; on a voice it takes the edge off without dulling the take.

How it decides: the level in a narrow region (`width` octaves) is compared with the broad shape of
the sound around it (about +-1.6 octaves). The more the region stands above that shape, the more
it is reduced; `depth` shifts how soon that starts (in dB: +2 dB makes it react to peaks 2 dB
smaller). Where it listens is set by `lo` / `hi` (below `lo` and above `hi` it grows deaf by
12 dB per octave) and two sensitivity bells (`b1`, `b2`: frequency and gain in dB, one octave
wide), plus a built-in rise of 3 dB per octave: the top is watched more closely than the low mids.
`release` is how fast a reduction lets go; `attack` 0 means it acts at once (it looks 43 ms
ahead: that is the latency). `max` caps the reduction. `mix` blends with the untouched signal
(the song chains run it at 50-60 %); `delta` plays only what is being removed: listen to it once,
it should sound like the harshness, not like the voice.

Coming from soothe2 (measured at its defaults: soft mode, sharpness 4.6, selectivity 3.6, attack
1.0, release fast): depth = 2 x (its depth - 3), so its 3 is 0 here, 4 is +2, 2.5 is -1; lo / hi
= its low cut / high cut (450 Hz / 16 kHz); b1 = its band 3 (5 kHz, +6), b2 = its band 2 (2.5 kHz,
0); mix = its mix. Its sharpness, selectivity, hard mode and per-band stereo balance are not
mapped: `width` 0.06 is what its sharpness 4.6 does.

How close to soothe2: on the user's vocal takes this module explains about 90 % of where and how
much soothe2 reduces (same places, same amounts within ~0.5 dB), and the two outputs null to
-23..-25 dB at full mix (the best any zero-phase processor reaches against it is about -27: soothe2
does not apply its gain with zero phase). A steady pure tone is reduced less than soothe2 does it
(2.6 dB against 6.4 dB for a tone 20 dB over noise): for feedback or a whistle use a notch.

Report (`did`): reduction {mean_db, p95_db, max_db}: energy-weighted over the run, i.e. how much
the parts that carry the sound were turned down; active_pct: share of the sound's energy that got
1 dB or more; bands_db: mean reduction per region (300-1k, 1k-3k, 3k-6k, 6k-16k); removed_db: the
level of what was taken out against the input (-18 dB is a clear effect, -30 dB a light touch).
How to read it: a voice at depth 0 shows mean ~0.5-1 dB, p95 ~3 dB, the most in 1k-3k and
6k-16k. mean above ~2 dB or active above ~60 % means it is reshaping the tone rather than
catching resonances: lower `depth` or `mix`. The session's `change.tone` shows the net effect per
third-octave.

Latency: 42.6 ms at every rate (2047 samples at 48 kHz, 1879 at 44.1 kHz, 4095 at 96 kHz),
reported to the host. Channels are linked: both get the gain the louder one needs.";

/// How a grid point reads the bins, and how a bin reads the grid.
#[derive(Clone, Copy)]
enum FromBins {
    /// mean of `count` bins from `first`
    Mean { first: usize, count: usize },
    /// (1 - t) * bin[k] + t * bin[k + 1]
    Lerp { k: usize, t: f64 },
}

struct Layout {
    /// transform size
    frame: usize,
    /// window length: the duration of 2048 samples at 48 kHz at any rate (a multiple of 4)
    window: usize,
    hop_s: f64,
    grid_hz: Vec<f64>,
    from_bins: Vec<FromBins>,
    /// per bin: grid index and fraction towards the next grid point
    to_bins: Vec<(usize, f64)>,
    /// which report band a bin belongs to (BANDS.len() = none)
    band_of_bin: Vec<usize>,
    /// the first bin above the grid's last point
    first_bin_above: usize,
}

impl Layout {
    fn new(sr: f64) -> Layout {
        let frame = if sr < 50_000.0 {
            2048
        } else if sr < 100_000.0 {
            4096
        } else {
            8192
        };
        let bins = frame / 2 + 1;
        let df = sr / frame as f64;
        let n = (((sr / 2.0).min(FMAX) / FMIN).log2() * PPO).floor() as usize + 1;
        let grid_hz: Vec<f64> = (0..n).map(|j| FMIN * 2f64.powf(j as f64 / PPO)).collect();
        let from_bins = grid_hz
            .iter()
            .map(|&fc| {
                let (lo, hi) = (fc * 2f64.powf(-0.5 / PPO), fc * 2f64.powf(0.5 / PPO));
                // bins with lo <= k * df < hi
                let first = (lo / df).ceil() as usize;
                let end = ((hi / df).ceil() as usize).min(bins);
                if end > first {
                    FromBins::Mean { first, count: end - first }
                } else {
                    let k = ((fc / df) as usize).min(bins - 2);
                    FromBins::Lerp { k, t: fc / df - k as f64 }
                }
            })
            .collect();
        let to_bins = (0..bins)
            .map(|k| {
                let x = ((k as f64 * df).max(1e-9) / FMIN).log2() * PPO;
                let x = x.clamp(0.0, (n - 1) as f64);
                let j = (x as usize).min(n - 2);
                (j, x - j as f64)
            })
            .collect();
        let band_of_bin = (0..bins).map(|k| BANDS.iter().position(|b| k as f64 * df >= b.1 && (k as f64 * df) < b.2).unwrap_or(BANDS.len())).collect();
        let window = ((sr * 2048.0 / 48000.0 / 4.0).round() as usize * 4).min(frame);
        let first_bin_above = ((grid_hz[n - 1] / df).floor() as usize + 1).min(bins);
        Layout { frame, window, hop_s: (window / 4) as f64 / sr, grid_hz, from_bins, to_bins, band_of_bin, first_bin_above }
    }
}

/// A Gaussian along the grid: `half` points each side, weights for offsets 0..=half.
struct Kernel {
    weights: Vec<f64>,
    half: usize,
}

impl Kernel {
    fn with_capacity(max_sigma_points: f64) -> Kernel {
        Kernel { weights: vec![0.0; (max_sigma_points * KERNEL_CUT).ceil() as usize + 2], half: 0 }
    }

    /// sigma in grid points
    fn set(&mut self, sigma: f64) {
        self.half = ((sigma * KERNEL_CUT).floor() as usize).min(self.weights.len() - 1);
        for d in 0..=self.half {
            let x = d as f64 / sigma;
            self.weights[d] = (-0.5 * x * x).exp();
        }
    }

    /// Smooth `src` into `dst`; near the ends the kernel is cut and renormalised.
    fn apply(&self, src: &[f64], dst: &mut [f64]) {
        let n = src.len();
        for j in 0..n {
            let (mut num, mut den) = (self.weights[0] * src[j], self.weights[0]);
            for d in 1..=self.half {
                let w = self.weights[d];
                if j >= d {
                    num += w * src[j - d];
                    den += w;
                }
                if j + d < n {
                    num += w * src[j + d];
                    den += w;
                }
            }
            dst[j] = num / den;
        }
    }
}

fn sigma_points(octaves: f64) -> f64 {
    octaves * PPO
}

pub struct Reso {
    // parameters
    depth: f64,
    width_oct: f64,
    attack_ms: f64,
    release_ms: f64,
    lo: f64,
    hi: f64,
    bells: [(f64, f64); 2],
    max_db: f64,
    mix: f64,
    delta: bool,
    // prepared
    sr: f64,
    channels: usize,
    layout: Option<Layout>,
    stft: Vec<Stft>,
    dry: Vec<Delay<f64>>,
    fine_kernel: Kernel,
    coarse_kernel: Kernel,
    sens: Vec<f64>,
    attack: f64,
    release: f64,
    mix_smooth: Smoother,
    // per frame scratch and state (grid / bins)
    level: Vec<f64>,
    grid: Vec<f64>,
    fine: Vec<f64>,
    coarse: Vec<f64>,
    red: Vec<f64>,
    power: Vec<f64>,
    // statistics (energy-weighted)
    energy: f64,
    red_energy: f64,
    active_energy: f64,
    band_energy: [f64; 4],
    band_red: [f64; 4],
    hist: Vec<f64>,
    max_red: f64,
    in_sq: f64,
    removed_sq: f64,
}

/// reduction histogram for the p95: 0.1 dB bins up to 36 dB, energy-weighted
const HIST_STEP: f64 = 0.1;
const HIST_BINS: usize = 361;

impl Reso {
    pub fn new() -> Self {
        Reso {
            depth: 0.0,
            width_oct: 0.06,
            attack_ms: 0.0,
            release_ms: 43.5,
            lo: 450.0,
            hi: 16000.0,
            bells: [(5000.0, 6.0), (2500.0, 0.0)],
            max_db: 18.0,
            mix: 1.0,
            delta: false,
            sr: 0.0,
            channels: 0,
            layout: None,
            stft: Vec::new(),
            dry: Vec::new(),
            fine_kernel: Kernel::with_capacity(sigma_points(MAX_WIDTH_OCT)),
            coarse_kernel: Kernel::with_capacity(sigma_points(1.0 / (COARSE_Q * std::f64::consts::LN_2))),
            sens: Vec::new(),
            attack: 1.0,
            release: 1.0,
            mix_smooth: Smoother::new(1.0, 0.02, 48000.0, 1e-6),
            level: Vec::new(),
            grid: Vec::new(),
            fine: Vec::new(),
            coarse: Vec::new(),
            red: Vec::new(),
            power: Vec::new(),
            energy: 0.0,
            red_energy: 0.0,
            active_energy: 0.0,
            band_energy: [0.0; 4],
            band_red: [0.0; 4],
            hist: vec![0.0; HIST_BINS],
            max_red: 0.0,
            in_sq: 0.0,
            removed_sq: 0.0,
        }
    }

    /// Sensitivity per grid point in dB of excess (the Python twin's `sens_curve`).
    fn update_sens(&mut self) {
        let Some(layout) = &self.layout else { return };
        for (s, &f) in self.sens.iter_mut().zip(&layout.grid_hz) {
            let mut v = 0.0;
            if self.lo > 0.0 {
                v += -10.0 * (1.0 + (self.lo / f).powi(4)).log10();
            }
            if self.hi > 0.0 {
                v += -10.0 * (1.0 + (f / self.hi).powi(4)).log10();
            }
            for &(bf, bg) in &self.bells {
                let x = BELL_Q * (f / bf - bf / f);
                v += bg / (1.0 + x * x);
            }
            *s = SENS_SCALE * v + TILT * (f / 1000.0).log2();
        }
    }

    fn update_times(&mut self) {
        let Some(layout) = &self.layout else { return };
        let coef = |ms: f64| if ms <= 0.0 { 1.0 } else { 1.0 - (-layout.hop_s / (ms * 0.001)).exp() };
        self.attack = coef(self.attack_ms);
        self.release = coef(self.release_ms);
    }

    fn clear_statistics(&mut self) {
        self.energy = 0.0;
        self.red_energy = 0.0;
        self.active_energy = 0.0;
        self.band_energy = [0.0; 4];
        self.band_red = [0.0; 4];
        self.hist.fill(0.0);
        self.max_red = 0.0;
        self.in_sq = 0.0;
        self.removed_sq = 0.0;
    }

    /// One hop: every channel's spectrum is ready. Work out the gains and apply them.
    fn frame(&mut self) {
        let layout = self.layout.as_ref().unwrap();
        let bins = layout.frame / 2 + 1;
        // the louder channel per bin
        for k in 0..bins {
            let mut p = 0.0f64;
            for st in &self.stft {
                p = p.max(st.spectrum()[k].norm_sqr());
            }
            self.power[k] = p;
            self.level[k] = 10.0 * (p + 1e-16).log10();
        }
        let floor = self.level.iter().cloned().fold(f64::MIN, f64::max) - FLOOR_DB;
        for l in self.level.iter_mut() {
            if *l < floor {
                *l = floor;
            }
        }
        for (g, map) in self.grid.iter_mut().zip(&layout.from_bins) {
            *g = match *map {
                FromBins::Mean { first, count } => self.level[first..first + count].iter().sum::<f64>() / count as f64,
                FromBins::Lerp { k, t } => (1.0 - t) * self.level[k] + t * self.level[k + 1],
            };
        }
        self.fine_kernel.apply(&self.grid, &mut self.fine);
        self.coarse_kernel.apply(&self.grid, &mut self.coarse);
        for j in 0..self.grid.len() {
            let excess = self.fine[j] - self.coarse[j] + self.sens[j] + self.depth;
            let z = (excess - THR) / KNEE;
            // ln(1 + e^z) without overflow
            let softplus = if z > 30.0 { z } else { z.exp().ln_1p() };
            let need = (SLOPE * KNEE * softplus).min(self.max_db);
            let prev = self.red[j];
            let c = if need > prev { self.attack } else { self.release };
            let mut r = prev + (need - prev) * c;
            if r < 1e-9 {
                r = 0.0; // a released band is exactly open again
            }
            self.red[j] = r;
        }
        // to the bins, onto every channel; statistics weighted by the energy that is there
        for k in 0..bins {
            let (j, t) = layout.to_bins[k];
            // above the grid's last point nothing is touched
            let r = if k >= layout.first_bin_above { 0.0 } else { (1.0 - t) * self.red[j] + t * self.red[j + 1] };
            let p = self.power[k];
            if p > 0.0 {
                self.energy += p;
                self.red_energy += p * r;
                if r >= ACTIVE_DB {
                    self.active_energy += p;
                }
                let b = layout.band_of_bin[k];
                if b < BANDS.len() {
                    self.band_energy[b] += p;
                    self.band_red[b] += p * r;
                }
                self.hist[((r / HIST_STEP) as usize).min(HIST_BINS - 1)] += p;
                if r > self.max_red {
                    self.max_red = r;
                }
            }
            if r > 0.0 {
                let g = 10f64.powf(-r / 20.0);
                for st in self.stft.iter_mut() {
                    st.spectrum_mut()[k] *= g;
                }
            }
        }
        for st in self.stft.iter_mut() {
            st.synthesize();
        }
    }
}

impl Default for Reso {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Reso {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "reso", name: "Reso", summary: "dynamic resonance suppressor: turns down what sticks out of the spectrum, while it sticks out", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("depth", "Depth", "dB", -12.0, 18.0, 0.0, 0.1).help("how soon it reacts: +2 dB catches peaks 2 dB smaller (soothe2's depth 3 = 0, each of its units = 2 dB)"),
            ParamSpec::log("width", "Width", "oct", 0.03, MAX_WIDTH_OCT, 0.06, 0.01).help("how narrow a region it judges and cuts: small = surgical, large = broad strokes"),
            ParamSpec::log("attack", "Attack", "ms", 0.0, 200.0, 0.0, 0.1).help("how fast a reduction comes in; 0 = at once"),
            ParamSpec::log("release", "Release", "ms", 5.0, 1000.0, 43.5, 0.1).help("how fast a reduction lets go"),
            ParamSpec::log("lo", "Low Limit", "Hz", 20.0, 2000.0, 450.0, 1.0).help("below this it listens less and less (12 dB per octave)"),
            ParamSpec::log("hi", "High Limit", "Hz", 2000.0, 20000.0, 16000.0, 1.0).help("above this it listens less and less (12 dB per octave)"),
            ParamSpec::log("b1.freq", "Bell 1 Frequency", "Hz", 100.0, 16000.0, 5000.0, 1.0).help("centre of the first sensitivity bell (one octave wide)"),
            ParamSpec::float("b1.gain", "Bell 1 Sensitivity", "dB", -12.0, 12.0, 6.0, 0.1).help("+ listens harder around b1.freq, - less"),
            ParamSpec::log("b2.freq", "Bell 2 Frequency", "Hz", 100.0, 16000.0, 2500.0, 1.0).help("centre of the second sensitivity bell"),
            ParamSpec::float("b2.gain", "Bell 2 Sensitivity", "dB", -12.0, 12.0, 0.0, 0.1).help("+ listens harder around b2.freq, - less"),
            ParamSpec::float("max", "Max Reduction", "dB", 0.0, 36.0, 18.0, 0.1).help("the most any region is turned down; 0 = off"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 100.0, 1.0).help("share of the processed signal; the rest is the untouched signal, time-aligned; 0 = bypass"),
            ParamSpec::boolean("delta", "Delta Listen", false).help("play only what is being removed (for checking by ear; never leave it on)"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        let layout = Layout::new(sample_rate);
        let (bins, n) = (layout.frame / 2 + 1, layout.grid_hz.len());
        self.stft = (0..channels).map(|_| Stft::with_window(layout.frame, layout.window)).collect();
        self.dry = (0..channels).map(|_| Delay::new(layout.window - 1)).collect();
        self.level = vec![0.0; bins];
        self.power = vec![0.0; bins];
        self.grid = vec![0.0; n];
        self.fine = vec![0.0; n];
        self.coarse = vec![0.0; n];
        self.red = vec![0.0; n];
        self.sens = vec![0.0; n];
        self.layout = Some(layout);
        self.fine_kernel.set(sigma_points(self.width_oct));
        self.coarse_kernel.set(sigma_points(1.0 / (COARSE_Q * std::f64::consts::LN_2)));
        self.mix_smooth.set_time(0.02, sample_rate);
        self.update_sens();
        self.update_times();
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        match index {
            P_DEPTH => self.depth = value,
            P_WIDTH => {
                self.width_oct = value;
                self.fine_kernel.set(sigma_points(value));
            }
            P_ATTACK => self.attack_ms = value,
            P_RELEASE => self.release_ms = value,
            P_LO => self.lo = value,
            P_HI => self.hi = value,
            P_B1_FREQ => self.bells[0].0 = value,
            P_B1_GAIN => self.bells[0].1 = value,
            P_B2_FREQ => self.bells[1].0 = value,
            P_B2_GAIN => self.bells[1].1 = value,
            P_MAX => self.max_db = value,
            P_MIX => {
                self.mix = value / 100.0;
                self.mix_smooth.set_target(self.mix);
                if self.sr == 0.0 {
                    self.mix_smooth.set_now(self.mix);
                }
            }
            P_DELTA => self.delta = value >= 0.5,
            _ => return,
        }
        match index {
            P_ATTACK | P_RELEASE => self.update_times(),
            P_LO | P_HI | P_B1_FREQ | P_B1_GAIN | P_B2_FREQ | P_B2_GAIN => self.update_sens(),
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.stft.iter_mut().for_each(Stft::reset);
        self.dry.iter_mut().for_each(Delay::reset);
        self.red.fill(0.0);
        self.mix_smooth.set_now(self.mix);
        self.clear_statistics();
    }

    fn latency(&self) -> usize {
        self.layout.as_ref().map_or(0, |l| l.window - 1)
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len());
        for i in 0..n {
            let mut ready = false;
            for c in 0..nch {
                ready = self.stft[c].push(io[c][i] as f64);
            }
            if ready {
                self.frame();
            }
            let mix = self.mix_smooth.next();
            for c in 0..nch {
                let wet = self.stft[c].pop();
                let dry = self.dry[c].process(io[c][i] as f64);
                self.in_sq += dry * dry;
                self.removed_sq += (dry - wet) * (dry - wet) * mix * mix;
                let out = if self.delta {
                    (dry - wet) * mix
                } else if mix >= 1.0 {
                    wet
                } else if mix <= 0.0 {
                    dry
                } else {
                    dry + (wet - dry) * mix
                };
                io[c][i] = out as f32;
            }
        }
    }

    fn clear_report(&mut self) {
        self.clear_statistics();
    }

    fn report(&self) -> Value {
        let e = self.energy;
        let mean = if e > 0.0 { self.red_energy / e } else { 0.0 };
        // energy-weighted 95th percentile of the reduction
        let mut p95 = 0.0;
        if e > 0.0 {
            let mut seen = 0.0;
            for (i, &w) in self.hist.iter().enumerate() {
                seen += w;
                if seen >= 0.95 * e {
                    p95 = (i as f64 + 0.5) * HIST_STEP;
                    break;
                }
            }
        }
        let bands: serde_json::Map<String, Value> =
            BANDS.iter().enumerate().map(|(b, band)| (band.0.to_string(), json!(round_to(if self.band_energy[b] > 0.0 { self.band_red[b] / self.band_energy[b] } else { 0.0 }, 2)))).collect();
        let removed = if self.in_sq > 0.0 && self.removed_sq > 0.0 { round_to(10.0 * (self.removed_sq / self.in_sq).log10(), 1) } else { pult_dsp::util::DB_FLOOR };
        json!({
            "reduction": {"mean_db": round_to(mean, 2), "p95_db": round_to(p95, 2), "max_db": round_to(self.max_red, 2)},
            "active_pct": round_to(if e > 0.0 { 100.0 * self.active_energy / e } else { 0.0 }, 1),
            "bands_db": bands,
            "removed_db": removed,
        })
    }
}
