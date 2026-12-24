use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::{oversample::Oversampler, smooth::Smoother, util::db_to_lin};
use serde_json::{json, Value};

struct Channel {
    os: Oversampler,
    dry: Vec<f64>,
    pad: Vec<f64>,
    pos: usize,
}
pub struct Clipper {
    channels: Vec<Channel>,
    controls: [Smoother; 3],
    latency: usize,
    frames: u64,
    active: u64,
    guard: u64,
    maximum: f64,
}
impl Default for Clipper {
    fn default() -> Self {
        Self::new()
    }
}
impl Clipper {
    pub fn new() -> Self {
        Self {
            channels: vec![],
            controls: [1., 1., 0.].map(|x| Smoother::new(x, 0.005, 48000., 1e-8)),
            latency: Oversampler::new(8).latency(),
            frames: 0,
            active: 0,
            guard: 0,
            maximum: 0.,
        }
    }
}
impl Module for Clipper {
    fn info(&self) -> ModuleInfo {
        ModuleInfo{id:"clipper",name:"Clipper",summary:"hard and soft clipping",help:"Shave drum peaks or round a loud vocal like Classic Clipper. Try drive=3 ceiling=-3 soft=25.
Drive raises input level. Ceiling limits output samples in dBFS. At soft=0 the
curve is linear up to the ceiling. At 50% rounding starts 6 dB below it and
at 100% it starts at zero amplitude. guard_pct counts samples caught after
downsampling. Check session true_peak_db for intersample peaks and leave margin.
active_pct counts oversamples in the knee or beyond. max_cut_db measures the
largest cut relative to driven input. Reduce drive if consonants break up.
Fixed 8x oversampling. Controls glide over 5 ms (time constant)."}
    }
    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("drive", "Drive", "dB", 0., 36., 0., 0.01)
                .help("gain before clipping"),
            ParamSpec::float("ceiling", "Ceiling", "dB", -36., 0., 0., 0.01)
                .help("sample ceiling after drive"),
            ParamSpec::float("soft", "Softness", "%", 0., 100., 0., 0.1)
                .help("width of rounded knee below ceiling"),
        ]
    }
    fn set(&mut self, index: usize, value: f64) {
        match index {
            0 | 1 => self.controls[index].set_target(db_to_lin(value)),
            2 => self.controls[2].set_target(value / 100.),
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
            let [drive, limit, soft] = self.controls.each_mut().map(Smoother::next);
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
                    let width = limit * soft;
                    let start = limit - width;
                    let a = x.abs();
                    if a <= start {
                        return 0.;
                    }
                    let y = if width == 0. {
                        limit
                    } else {
                        start + width * ((a - start) / width).tanh()
                    };
                    self.active += 1;
                    self.maximum = self.maximum.max(a / y);
                    y.copysign(x) - x
                });
                let sum = dry * drive + wet;
                self.guard += (sum.abs() > limit) as u64;
                let result = sum.clamp(-limit, limit);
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
        self.guard = 0;
        self.maximum = 0.;
    }
    fn report(&self) -> Value {
        let n = self.frames.max(1) as f64;
        json!({"oversampling":8,"active_pct":100.*self.active as f64/(8.*n),"guard_pct":100.*self.guard as f64/n,"max_cut_db":20.*self.maximum.max(1.).log10()})
    }
}
