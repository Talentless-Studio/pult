//! Pult Shift: pitch and formant shifter for a monophonic voice, in real time.
//!
//! TD-PSOLA: a pitch tracker (`track.rs`) finds the voice's periods, the engine (`engine.rs`) puts
//! one analysis mark per period and lays two-period grains at the new period: the pitch moves, the
//! spectral envelope inside each grain (the formants) stays. The formant moves by reading each
//! grain faster or slower. Unvoiced sound (consonants, breath) passes in place. See NOTES.md.
#[doc(hidden)]
pub mod engine;
#[doc(hidden)]
pub mod track;

use engine::{Engine, HIST_BINS, HIST_LO};
use pult_core::{Module, ModuleInfo, ParamSpec};
use pult_dsp::smooth::Smoother;
use pult_dsp::util::{db_to_lin, round_to};
use serde_json::{json, Value};

const P_PITCH: usize = 0;
const P_FORMANT: usize = 1;
const P_UNVOICED: usize = 2;
const P_MIX: usize = 3;
const P_OUT: usize = 4;

/// `unvoiced` at or below this is off
const UV_OFF_DB: f64 = -60.0;
/// Level of the voiced grains: a pitch ratio r and a formant ratio f change the energy per second
/// (more pulses per second, longer pulse responses), and when pitch != formant the overlapping
/// halves of neighbouring grains read different parts of the source period and add in power
/// (two Hann halves: -1.25 dB) instead of in amplitude. gain = r^-RHO_EXP * f^PHI_EXP *
/// MISMATCH_DB ramped in over the first semitone of |pitch - formant| keeps the loudness of the
/// shifted voice at the input's: fitted by tools/fitgain.py on both takes over pitch -12..12 x
/// formant -6..6, residual 0.32 dB rms, 1.1 dB worst (NOTES.md, "Level").
const RHO_EXP_UP: f64 = 0.51;
const RHO_EXP_DOWN: f64 = 0.46;
const PHI_EXP: f64 = 0.35;
const MISMATCH_DB: f64 = 1.24;

const HELP: &str = "\
Pitch and formant shifter for a monophonic voice (a lead vocal, a double, speech), for layers and
sends: a fifth or an octave over / under the lead, the whole voice an octave up without the
chipmunk, a formant-down body layer under the dry. Not a tuner (it moves everything by the same
interval; Kamerton does notes), and not for chords, a choir on one track or a full mix: it follows
one voice's period and turns anything else into grit.

How it works (pitch-synchronous overlap-add): it tracks the voice's period every 5 ms (70-1300 Hz),
puts a mark on every glottal pulse, cuts one grain of two periods around each mark and lays the
grains out again at the new period: closer together for up, further apart for down. Each grain
keeps the pulse's own ringing, so the formants stay where they were at any pitch. `formant`
resamples every grain on top of that: shorter grains = higher formants. What has no pitch
(consonants, breaths, noise) is not shifted at all: it stays in place at `unvoiced`.

Parameters: `pitch` in semitones (-24..24, 0.01 = one cent). `formant` in semitones (-12..12),
independent of the pitch: 0 = the voice's own formants at any pitch, equal to `pitch` = the
chipmunk / tape character, below 0 = bigger and darker, above 0 = smaller and brighter.
`unvoiced` (dB, -60 = off): level of the unshifted consonants and breaths; at 0 a layer has them at
full level, doubling the lead's; -60 leaves only the pitched part (a cleaner harmony layer, but
words lose their edges). `mix`: share of the shifted signal, the rest is the dry input,
time-aligned (100 for a layer or a send). `out`: output gain in dB. Pitch and formant glide over
30 ms when changed, so they can be automated without clicks.

Recipes (Lil Krain / Zilkov lessons, docs/recipes.md):
  fifth layer:      shift pitch=7              (on a send or a copy of the lead, under it)
  octave up:        shift pitch=12             (formant 0: an octave up, not a chipmunk)
  octave down:      shift pitch=-12
  body layer:       shift formant=-3           (then a high cut and a limiter, quiet under the dry)
  chipmunk / tape:  shift pitch=12 formant=12

How close to ReaPitch (élastique 3.3.3 Pro, Preserve Formants; Soloist Monophonic), measured on two
of the user's takes (modules/shift/NOTES.md has the table): pitch error median 1.5 c at +7 and
2.1 c at +12 (élastique 2.5 / 3.1, Soloist 2.9 / 4.4); wrong-period frames 1.2 % / 0.7 % (élastique
1.2 / 1.2, Soloist 1.0 / 0.8); formants kept within 0.0 st at +7 and +12 (élastique 0.4 / 0.3);
harmonics follow the input's spectral envelope within 2.0 dB rms at +7 (élastique 3.5, Soloist
2.9); transients not smeared (0 ms, élastique 1.5-2 ms). At pitch 0, formant -3 moves the envelope
by exactly -3.0 st (élastique -2.75; Soloist and Rubber Band ignore the formant at pitch 0).
Loudness stays within about 1 dB of the input (élastique loses 2-4.5 dB).

Where it is weaker: a note's first 10-30 ms, a creak or a very breathy tone can be read as
unpitched and pass unshifted (heard as a short blip of the original pitch in a layer: ~1 % of the
voiced time on the takes, about as often as Soloist); a period read an octave wrong comes out an
octave off for that stretch (the report's `jumps` counts them).

Report (`did`): voiced_pct: share of the audible time with a pitch (a sung take: 55-70 %);
f0_hz {p10, median, p90}: the input's pitch range; out_f0_hz: the median after the shift; runs:
voiced stretches; jumps: frames where the tracked pitch jumped by more than 6 semitones (octave
errors: up to ~10 a minute on a clean take, dozens mean the source is not one clean voice); grains {voiced,
unvoiced}; late_samples: must be 0 (grains that arrived after their output time).

Latency: 111 ms at every rate (5336 samples at 48 kHz, 4906 at 44.1 kHz, 10656 at 96 kHz),
reported to the host: fine for mixing, too much for monitoring while recording. Channels are
linked: the pitch is tracked on their mean and both get the same grains.";

fn comp_gain(rho: f64, phi: f64) -> f64 {
    if rho == 1.0 && phi == 1.0 {
        return 1.0;
    }
    let r = if rho >= 1.0 { rho.powf(-RHO_EXP_UP) } else { rho.powf(-RHO_EXP_DOWN) };
    let mismatch = (12.0 * (rho / phi).log2().abs()).min(1.0);
    r * phi.powf(PHI_EXP) * db_to_lin(MISMATCH_DB * mismatch)
}

fn ratio(st: f64) -> f64 {
    if st == 0.0 {
        1.0
    } else {
        2f64.powf(st / 12.0)
    }
}

pub struct Shift {
    pitch: f64,
    formant: f64,
    unvoiced_db: f64,
    mix: f64,
    out_db: f64,
    sr: f64,
    channels: usize,
    engine: Option<Engine>,
    pitch_s: Smoother,
    formant_s: Smoother,
    uv_s: Smoother,
    mix_s: Smoother,
    out_s: Smoother,
    // cached ratios for the smoothed values
    last_st: (f64, f64),
    rho: f64,
    phi: f64,
}

impl Shift {
    pub fn new() -> Self {
        Shift {
            pitch: 0.0,
            formant: 0.0,
            unvoiced_db: 0.0,
            mix: 1.0,
            out_db: 0.0,
            sr: 0.0,
            channels: 0,
            engine: None,
            pitch_s: Smoother::new(0.0, 0.03, 48000.0, 1e-4),
            formant_s: Smoother::new(0.0, 0.03, 48000.0, 1e-4),
            uv_s: Smoother::new(1.0, 0.02, 48000.0, 1e-6),
            mix_s: Smoother::new(1.0, 0.02, 48000.0, 1e-6),
            out_s: Smoother::new(1.0, 0.02, 48000.0, 1e-6),
            last_st: (0.0, 0.0),
            rho: 1.0,
            phi: 1.0,
        }
    }

    fn uv_gain(db: f64) -> f64 {
        if db <= UV_OFF_DB {
            0.0
        } else {
            db_to_lin(db)
        }
    }
}

impl Default for Shift {
    fn default() -> Self {
        Self::new()
    }
}

fn target(s: &mut Smoother, v: f64, sr: f64) {
    s.set_target(v);
    if sr == 0.0 {
        s.set_now(v);
    }
}

impl Module for Shift {
    fn info(&self) -> ModuleInfo {
        ModuleInfo { id: "shift", name: "Shift", summary: "pitch and formant shifter for a monophonic voice", help: HELP }
    }

    fn params(&self) -> Vec<ParamSpec> {
        vec![
            ParamSpec::float("pitch", "Pitch", "st", -24.0, 24.0, 0.0, 0.01).help("pitch shift in semitones (0.01 = one cent): +7 a fifth up, +12 an octave up; the formant stays unless `formant` moves it"),
            ParamSpec::float("formant", "Formant", "st", -12.0, 12.0, 0.0, 0.01).help("formant shift in semitones, independent of the pitch: 0 = the voice's own formants at any pitch, - = bigger / darker, + = smaller / brighter"),
            ParamSpec::float("unvoiced", "Unvoiced Level", "dB", UV_OFF_DB, 0.0, 0.0, 0.1).help("level of what has no pitch (consonants, breaths) in the shifted signal; they pass unshifted; -60 = removed"),
            ParamSpec::float("mix", "Mix", "%", 0.0, 100.0, 100.0, 1.0).help("share of the shifted signal; the rest is the dry input, time-aligned; 100 for a layer or a send"),
            ParamSpec::float("out", "Output", "dB", -24.0, 24.0, 0.0, 0.01).help("output gain"),
        ]
    }

    fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.sr = sample_rate;
        self.channels = channels;
        self.engine = Some(Engine::new(sample_rate, channels));
        for s in [&mut self.pitch_s, &mut self.formant_s] {
            s.set_time(0.03, sample_rate);
        }
        for s in [&mut self.uv_s, &mut self.mix_s, &mut self.out_s] {
            s.set_time(0.02, sample_rate);
        }
        self.reset();
    }

    fn set(&mut self, index: usize, value: f64) {
        let sr = self.sr;
        match index {
            P_PITCH => {
                self.pitch = value;
                target(&mut self.pitch_s, value, sr);
            }
            P_FORMANT => {
                self.formant = value;
                target(&mut self.formant_s, value, sr);
            }
            P_UNVOICED => {
                self.unvoiced_db = value;
                target(&mut self.uv_s, Self::uv_gain(value), sr);
            }
            P_MIX => {
                self.mix = value / 100.0;
                target(&mut self.mix_s, self.mix, sr);
            }
            P_OUT => {
                self.out_db = value;
                target(&mut self.out_s, db_to_lin(value), sr);
            }
            _ => {}
        }
    }

    fn reset(&mut self) {
        self.pitch_s.set_now(self.pitch);
        self.formant_s.set_now(self.formant);
        self.uv_s.set_now(Self::uv_gain(self.unvoiced_db));
        self.mix_s.set_now(self.mix);
        self.out_s.set_now(db_to_lin(self.out_db));
        self.last_st = (self.pitch, self.formant);
        self.rho = ratio(self.pitch);
        self.phi = ratio(self.formant);
        if let Some(e) = self.engine.as_mut() {
            e.reset();
        }
    }

    fn latency(&self) -> usize {
        self.engine.as_ref().map_or(0, |e| e.latency())
    }

    fn process(&mut self, io: &mut [&mut [f32]]) {
        let Some(e) = self.engine.as_mut() else { return };
        let n = io.first().map_or(0, |c| c.len());
        let nch = self.channels.min(io.len());
        let (mut input, mut wet, mut dry) = ([0.0f64; 2], [0.0f64; 2], [0.0f64; 2]);
        for i in 0..n {
            let st = (self.pitch_s.next(), self.formant_s.next());
            if st != self.last_st {
                self.last_st = st;
                self.rho = ratio(st.0);
                self.phi = ratio(st.1);
            }
            e.rho = self.rho;
            e.phi = self.phi;
            e.v_gain = comp_gain(self.rho, self.phi);
            e.uv_gain = self.uv_s.next();
            let mix = self.mix_s.next();
            let g = self.out_s.next();
            for c in 0..nch {
                input[c] = io[c][i] as f64;
            }
            e.step(&input[..nch], &mut wet[..nch], &mut dry[..nch]);
            for c in 0..nch {
                let y = if mix >= 1.0 {
                    wet[c]
                } else if mix <= 0.0 {
                    dry[c]
                } else {
                    dry[c] + (wet[c] - dry[c]) * mix
                };
                io[c][i] = (y * g) as f32;
            }
        }
    }

    fn clear_report(&mut self) {
        if let Some(e) = self.engine.as_mut() {
            e.clear_stats();
        }
    }

    fn report(&self) -> Value {
        let Some(e) = self.engine.as_ref() else { return json!({}) };
        let st = &e.stats;
        let total: u64 = st.hist.iter().sum();
        let pct = |q: f64| -> f64 {
            if total == 0 {
                return 0.0;
            }
            let want = q * total as f64;
            let mut seen = 0u64;
            for (b, &c) in st.hist.iter().enumerate() {
                seen += c;
                if seen as f64 >= want {
                    return HIST_LO * 2f64.powf((b as f64 + 0.5) * 10.0 / 1200.0);
                }
            }
            HIST_LO * 2f64.powf(HIST_BINS as f64 * 10.0 / 1200.0)
        };
        let median = pct(0.5);
        json!({
            "voiced_pct": round_to(if st.active > 0 { 100.0 * st.voiced as f64 / st.active as f64 } else { 0.0 }, 1),
            "f0_hz": {"p10": round_to(pct(0.1), 1), "median": round_to(median, 1), "p90": round_to(pct(0.9), 1)},
            "out_f0_hz": round_to(median * ratio(self.pitch), 1),
            "runs": st.runs,
            "jumps": st.jumps,
            "grains": {"voiced": st.voiced_grains, "unvoiced": st.unvoiced_grains},
            "late_samples": st.late,
        })
    }
}
