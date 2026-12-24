//! Deterministic test signals.
use std::f64::consts::PI;

/// White noise, uniform in +-amplitude.
pub fn noise(n: usize, seed: u32, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1 << 23) as f32 - 1.0) * amplitude
        })
        .collect()
}

pub fn sine(sr: f64, freq: f64, seconds: f64, amplitude: f64) -> Vec<f32> {
    (0..(sr * seconds) as usize).map(|i| (amplitude * (2.0 * PI * freq * i as f64 / sr).sin()) as f32).collect()
}

/// Something like a voice with consonants, defined in continuous time so that every sample rate
/// gets the same sound: 48 partials from 90 Hz to 11 kHz with a 1/f-ish tilt, syllables at ~4 Hz
/// with pauses, and a sharp burst at the start of every third syllable (peaks ~12 dB over the
/// body). `peak_dbfs`: approximate sample peak.
pub fn programme(sr: f64, seconds: f64, peak_dbfs: f64) -> Vec<f32> {
    let n = (sr * seconds) as usize;
    let partials: Vec<(f64, f64, f64)> = (0..48)
        .map(|k| {
            let f = 90.0 * (11000.0f64 / 90.0).powf(k as f64 / 47.0);
            // fixed pseudo-random phases
            let phase = ((k * 7919 + 13) % 1000) as f64 / 1000.0 * 2.0 * PI;
            (f, phase, (200.0 / f).powf(0.6).min(1.0))
        })
        .collect();
    let scale = 10f64.powf(peak_dbfs / 20.0) / 6.3;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let syllable = (t * 4.0).fract();
            let index = (t * 4.0).floor() as usize;
            // every fifth syllable is a pause
            let env = if index % 5 == 4 { 0.0 } else { (PI * syllable).sin().powi(2) };
            let body: f64 = partials.iter().map(|&(f, p, a)| a * (2.0 * PI * f * t + p).sin()).sum();
            // a 6 ms burst (2.5 kHz and 5 kHz) at the start of every third syllable
            let burst = if index % 3 == 0 && syllable < 0.024 {
                let w = (PI * syllable / 0.024).sin().powi(2);
                w * 4.0 * ((2.0 * PI * 2500.0 * t).sin() + 0.7 * (2.0 * PI * 5000.0 * t).sin())
            } else {
                0.0
            };
            ((env * body + burst) * scale) as f32
        })
        .collect()
}
