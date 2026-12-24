//! Three complementary amplitude masks on one common STFT grid.
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::{
    envelope::{compressor_gain_db, AttackRelease},
    smooth::Smoother,
    stats::DbHistogram,
    stft::Stft,
    util::{db_to_lin, pow_to_db, round_to},
};
use serde_json::{json, Value};

const HELP: &str = "Three linked-stereo bands for controlling boom, vocal body or harsh highs
without ducking the whole mix (Pro-MB role). Set lower and upper in Hz.
For low, mid or high set thr (RMS dBFS), ratio, attack and release (ms),
range (maximum cut in dB, zero disables compression), gain (post trim in dB).
Example: multiband lower=200 upper=3000 mid.thr=-26 mid.range=3 mid.attack=5
Start with one band. For bass, try low.attack=30 low.release=180 low.range=2
to keep the leading edge. Check output peaks after boosts. Stereo uses the
louder channel per band. Soft 6 dB knee, overlapping 24 dB/oct masks.
Reports show peak frame RMS before trim/compression and reduction in dB.
active_pct counts frames with at least 0.1 dB reduction. Median and p95
cover active frames only. If p95 sits at range and activity is nearly
continuous, raise thr. The centered 20 ms window adds compensated latency
and can soften transients. Avoid on a live monitor path.";

const NAMES: [&str; 3] = ["low", "mid", "high"];
const WIDTH: usize = 6;
fn schema() -> Vec<ParamSpec> {
    let mut v = vec![
        ParamSpec::float("lower", "Low split", "Hz", 80., 800., 200., 1.)
            .help("low / mid crossover"),
        ParamSpec::float("upper", "High split", "Hz", 1200., 16000., 3000., 1.)
            .help("mid / high crossover (limited to 45% of sample rate)"),
    ];
    for name in NAMES {
        for (id, label, unit, min, max, default, step, help) in [
            (
                "thr",
                "Threshold",
                "dB",
                -72.,
                0.,
                -24.,
                0.1,
                "RMS threshold",
            ),
            (
                "ratio",
                "Ratio",
                ":1",
                1.,
                20.,
                2.,
                0.1,
                "input dB per output dB above knee",
            ),
            (
                "attack",
                "Attack",
                "ms",
                1.,
                200.,
                15.,
                1.,
                "gain reduction rise time",
            ),
            (
                "release",
                "Release",
                "ms",
                10.,
                1500.,
                120.,
                1.,
                "gain recovery time",
            ),
            (
                "range",
                "Range",
                "dB",
                0.,
                30.,
                0.,
                0.1,
                "maximum reduction (zero for trim only)",
            ),
            (
                "gain",
                "Gain",
                "dB",
                -18.,
                12.,
                0.,
                0.1,
                "post-compression trim",
            ),
        ] {
            v.push(
                ParamSpec::float(
                    &format!("{name}.{id}"),
                    &format!("{name} {label}"),
                    unit,
                    min,
                    max,
                    default,
                    step,
                )
                .help(help),
            );
        }
    }
    v
}

struct Band {
    envelope: AttackRelease,
    stats: DbHistogram,
    peak_power: f64,
}
impl Band {
    fn gain(&mut self, power: f64, p: &[f64], rate: f64) -> f64 {
        let [thr, ratio, attack, release, range, trim] = p else {
            unreachable!()
        };
        self.peak_power = self.peak_power.max(power);
        self.envelope
            .set_times(attack * 0.001, release * 0.001, rate);
        let cut = -compressor_gain_db(pow_to_db(power), *thr, *ratio, 6.);
        let gr = self.envelope.process(cut.min(*range)).min(*range);
        self.envelope.set(gr);
        self.stats.push(gr);
        db_to_lin(trim - gr)
    }
}

pub struct Multiband {
    params: [Smoother; 2 + 3 * WIDTH],
    bands: [Band; 3],
    engines: Vec<Stft>,
    masks: Vec<[f64; 3]>,
    sr: f64,
}

impl Default for Multiband {
    fn default() -> Self {
        Self::new()
    }
}
impl Multiband {
    pub fn new() -> Self {
        let specs = schema();
        Self {
            params: std::array::from_fn(|i| Smoother::new(specs[i].default, 0.02, 200., 1e-6)),
            bands: std::array::from_fn(|_| Band {
                envelope: AttackRelease::new(0., 0., 1.),
                stats: DbHistogram::gain_reduction(),
                peak_power: 0.,
            }),
            engines: vec![],
            masks: vec![],
            sr: 48000.,
        }
    }

    fn frame(&mut self) {
        let p = self.params.each_mut().map(Smoother::next);
        let fft = &self.engines[0];
        let rate = self.sr / fft.hop() as f64;
        let hz = self.sr / fft.frame() as f64;
        let lp = |f: f64, split: f64| 1. / (1. + (f / split.min(self.sr * 0.45)).powi(4));
        for (k, m) in self.masks.iter_mut().enumerate() {
            let f = k as f64 * hz;
            let a = lp(f, p[0]);
            let b = lp(f, p[1]);
            *m = [a, b - a, 1. - b];
        }
        // Parseval: one-sided spectrum, sqrt-Hann energy = window length / 2.
        let scale = 4. / (fft.frame() * fft.window_len()) as f64;
        let mut loudest = [0f64; 3];
        for engine in &self.engines {
            let mut sum = [0.; 3];
            for (k, (x, m)) in engine.spectrum().iter().zip(&self.masks).enumerate() {
                let energy = x.norm_sqr()
                    * if k == 0 || k + 1 == self.masks.len() {
                        0.5
                    } else {
                        1.
                    };
                for j in 0..3 {
                    sum[j] += energy * m[j] * m[j];
                }
            }
            for j in 0..3 {
                loudest[j] = loudest[j].max(sum[j] * scale);
            }
        }
        let mut gains = [0.; 3];
        for (j, band) in self.bands.iter_mut().enumerate() {
            let start = 2 + j * WIDTH;
            gains[j] = band.gain(loudest[j], &p[start..start + WIDTH], rate);
        }
        let [low, mid, high] = gains;
        for engine in &mut self.engines {
            for (x, m) in engine.spectrum_mut().iter_mut().zip(&self.masks) {
                // Factor out the common gain so equal trims are independent of split positions.
                *x *= mid + (low - mid) * m[0] + (high - mid) * m[2];
            }
            engine.synthesize();
        }
    }
}

impl Module for Multiband {
    fn info(&self) -> ModuleInfo {
        ModuleInfo {
            id: "multiband",
            name: "Multiband",
            summary: "Three-band linked compressor",
            help: HELP,
        }
    }
    fn params(&self) -> Vec<ParamSpec> {
        schema()
    }
    fn prepare(&mut self, sr: f64, channels: usize) {
        self.sr = sr;
        let hop = ((sr * 0.005).round() as usize).max(4);
        let len = 4 * hop;
        // Pad both halves to avoid circular wraparound across the window edges.
        let size = (2 * len).next_power_of_two();
        self.engines = (0..channels)
            .map(|_| Stft::with_window(size, len))
            .collect();
        self.masks.resize(size / 2 + 1, [0.; 3]);
        for s in &mut self.params {
            s.set_time(0.02, sr / hop as f64);
        }
        self.reset();
    }
    fn set(&mut self, index: usize, value: f64) {
        self.params[index].set_target(value);
    }
    fn reset(&mut self) {
        for s in &mut self.params {
            s.set_now(s.target());
        }
        for e in &mut self.engines {
            e.reset();
        }
        for b in &mut self.bands {
            b.envelope.set(0.);
        }
        self.clear_report();
    }
    fn latency(&self) -> usize {
        self.engines.first().map_or(0, Stft::latency)
    }
    fn process(&mut self, io: &mut [&mut [f32]]) {
        for i in 0..io[0].len() {
            let mut ready = false;
            for (e, ch) in self.engines.iter_mut().zip(io.iter()) {
                ready = e.push(ch[i] as f64);
            }
            if ready {
                self.frame();
            }
            for (e, ch) in self.engines.iter().zip(io.iter_mut()) {
                let y = e.pop().clamp(f32::MIN as f64, f32::MAX as f64);
                ch[i] = if y.abs() < 1e-30 { 0. } else { y as f32 };
            }
        }
    }
    fn clear_report(&mut self) {
        for b in &mut self.bands {
            b.stats.reset();
            b.peak_power = 0.;
        }
    }
    fn report(&self) -> Value {
        let mut out = json!({});
        for (name, b) in NAMES.iter().zip(&self.bands) {
            let s = b.stats.report(0.1);
            // A histogram bin center can exceed the measured maximum.
            out[*name] = json!({
                "peak_rms_db": round_to(pow_to_db(b.peak_power), 2),
                "active_pct": s.active_pct,
                "median_db": s.median_db.min(s.max_db),
                "p95_db": s.p95_db.min(s.max_db),
                "max_db": s.max_db,
                "mean_db": s.mean_db,
            });
        }
        out
    }
}
