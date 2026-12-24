//! pult-dsp: building blocks shared by every Pult module. No plugin or protocol code here.
//!
//! Conventions: sample values and filter state are `f64` inside a module, `f32` only at the module
//! boundary. Everything is per-sample and deterministic: the same input gives the same output for
//! any block partition. Nothing here allocates after construction.
pub mod biquad;
pub mod delay;
pub mod envelope;
pub mod fir;
pub mod gainstage;
pub mod lufs;
pub mod oversample;
pub mod sliding;
pub mod smooth;
pub mod spectrum;
pub mod stats;
pub mod stft;
pub mod svf;
pub mod truepeak;
pub mod util;

pub use util::{db_to_lin, lin_to_db};
