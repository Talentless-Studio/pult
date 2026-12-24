//! Every module of the suite by id. The CLI builds chains through this; a new module adds one
//! line to `create` and one to `ids` (and its crate to Cargo.toml).
use pult_core::{Factory, Module};

pub fn create(id: &str) -> Option<Box<dyn Module>> {
    Some(match id {
        "limiter" => Box::new(pult_limiter::Limiter::new()),
        "eq" => Box::new(pult_eq::Eq::new()),
        "comp" => Box::new(pult_comp::Comp::new()),
        "deess" => Box::new(pult_deess::Deess::new()),
        "sat" => Box::new(pult_sat::Sat::new()),
        "gate" => Box::new(pult_gate::Gate::new()),
        "reso" => Box::new(pult_reso::Reso::new()),
        "excite" => Box::new(pult_excite::Excite::new()),
        "reverb" => Box::new(pult_reverb::Reverb::new()),
        "delay" => Box::new(pult_delay::Delay::new()),
        "multiband" => Box::new(pult_multiband::Multiband::new()),
        "distortion" => Box::new(pult_distortion::Distortion::new()),
        "clipper" => Box::new(pult_clipper::Clipper::new()),
        "stereo" => Box::new(pult_stereo::Stereo::new()),
        "crush" => Box::new(pult_crush::Crush::new()),
        "chorus" => Box::new(pult_chorus::Chorus::new()),
        "transient" => Box::new(pult_transient::Transient::new()),
        "vocoder" => Box::new(pult_vocoder::Vocoder::new()),
        "shift" => Box::new(pult_shift::Shift::new()),
        _ => return None,
    })
}

pub fn ids() -> Vec<&'static str> {
    vec!["limiter", "eq", "comp", "deess", "sat", "gate", "reso", "excite", "reverb", "delay", "multiband", "distortion", "clipper", "stereo", "crush", "chorus", "transient", "vocoder", "shift"]
}

pub const FACTORY: Factory = Factory { create, ids };
