use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::{oversample::Oversampler, smooth::Smoother, util::db_to_lin};
use serde_json::{json, Value};

struct Channel {
    os: Oversampler,
    dry: Vec<f64>,
    pad: Vec<f64>,
    pos: usize,
}
pub struct Distortion {
    channels: Vec<Channel>,
    controls: [Smoother; 5],
    latency: usize,
    frames: u64,
    active: u64,

    maximum: f64,
}
impl Default for Distortion {
    fn default() -> Self {
        Self::new()
    }
}
impl Distortion {
    pub fn new() -> Self {
        Self {
            channels: vec![],
            controls: [1., 0., 1., 0., 0.].map(|x| Smoother::new(x, 0.005, 48000., 1e-8)),
            latency: Oversampler::new(8).latency(),
            frames: 0,
            active: 0,
            maximum: 0.,
        }
    }
}
impl Module for Distortion {
    fn info(&self) -> ModuleInfo {
        ModuleInfo {
            id: "distortion",
            name: "Distortion",
            summary: "parallel waveshaping",
            help:
                "Parallel distortion for vocals, bass or drums. Start with drive=12 mix=10 out=-3.
Drive pushes only the processed path. Round uses tanh for smooth odd harmonics.
Grit compresses quiet details like Saturn Heavy Saturation. Fold turns peaks
back through zero for metallic tones. Reduce drive on bright material.
Mix blends from delayed original (0%) to effect alone (100%). Output trims
both paths in dB. active_pct counts oversamples changing by over 1% before
blend. max_change measures the largest absolute wet minus driven sample in
full-scale units. Check true peaks after blending and trim before export.
Fixed 8x oversampling. Controls glide over 5 ms (time constant).",
        }
    }
    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("drive", "Drive", "dB", 0., 36., 0., 0.01)
                .help("gain into waveshaper"),
            ParamSpec::float("mix", "Mix", "%", 0., 100., 0., 0.1)
                .help("parallel processed fraction"),
            ParamSpec::float("out", "Output", "dB", -36., 0., 0., 0.01).help("trim after blend"),
            ParamSpec::choice("style", "Style", &["round", "grit", "fold"], 0)
                .help("smooth saturation, power compression or sine folding"),
        ]
    }
    fn set(&mut self, index: usize, value: f64) {
        match index {
            0 | 2 => self.controls[index].set_target(db_to_lin(value)),
            1 => self.controls[1].set_target(value / 100.),
            3 => {
                self.controls[3].set_target((value == 1.) as u8 as f64);
                self.controls[4].set_target((value == 2.) as u8 as f64)
            }
            _ => (),
        }
    }
    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        for s in &mut self.controls {
            s.set_time(0.005, sample_rate);
        }
        // Keep the reported delay near 1.2 ms at high rates.
        let base = Oversampler::new(8).latency();
        self.latency = base.max((base as f64 * sample_rate / 48000.).round() as usize);
        self.channels = (0..channels)
            .map(|_| Channel {
                os: Oversampler::new(8),
                dry: vec![0.; base],
                pad: vec![0.; self.latency - base],
                pos: 0,
            })
            .collect();
        self.reset();
    }
    fn latency(&self) -> usize {
        self.latency
    }
    fn reset(&mut self) {
        for s in &mut self.controls {
            s.set_now(s.target());
        }
        for ch in &mut self.channels {
            ch.os.reset();
            ch.dry.fill(0.);
            ch.pad.fill(0.);
            ch.pos = 0;
        }
        self.clear_report();
    }
    fn process(&mut self, io: &mut [&mut [f32]]) {
        for i in 0..io.first().map_or(0, |c| c.len()) {
            let [drive, mix, out, grit, fold] = self.controls.each_mut().map(Smoother::next);
            for (ch, buf) in self.channels.iter_mut().zip(io.iter_mut()) {
                let mut input = buf[i] as f64;
                if !ch.pad.is_empty() {
                    let j = ch.pos % ch.pad.len();
                    std::mem::swap(&mut input, &mut ch.pad[j]);
                }
                let j = ch.pos % ch.dry.len();
                let dry = std::mem::replace(&mut ch.dry[j], input);
                ch.pos = ch.pos.wrapping_add(1);
                self.frames += 1;
                let wet = ch.os.process(input * drive, &mut |x| {
                    let round = x.tanh();
                    let mut y = round;
                    if grit > 0. {
                        let power = x * (x * x + 0.0004).powf(-0.12);
                        y += grit * (power.tanh() - round);
                    }
                    if fold > 0. {
                        y += fold * (x.sin() - round);
                    }
                    let diff = (y - x).abs();
                    self.active += (diff > 0.01 * x.abs()) as u64;
                    self.maximum = self.maximum.max(diff);
                    y
                });
                let result = (dry * (1. - mix) + wet * mix) * out;
                buf[i] = if result.abs() < 1e-29 {
                    0.
                } else {
                    result as f32
                };
            }
        }
    }
    fn clear_report(&mut self) {
        self.frames = 0;
        self.active = 0;
        self.maximum = 0.;
    }
    fn report(&self) -> Value {
        let n = self.frames.max(1) as f64;
        json!({"oversampling":8,"active_pct":100.*self.active as f64/(8.*n),"max_change":self.maximum})
    }
}
