//! Loudness after ITU-R BS.1770-4 / EBU R 128: K-weighting, 400 ms blocks every 100 ms, absolute
//! gate at -70 LUFS and relative gate 10 LU below the ungated level. Channels count with weight
//! 1.0 (mono and stereo only). No allocation after construction: gated blocks go into a histogram
//! that also keeps the energy sum of each bin, so the integrated value is exact apart from where
//! the relative gate cuts inside a 0.1 LU bin.
use crate::biquad::{Biquad, Coefs};
use crate::util::DB_FLOOR;
use std::f64::consts::PI;

const BIN_LU: f64 = 0.1;
const HIST_MIN: f64 = -70.0;
const HIST_BINS: usize = 800; // -70 .. +10 LUFS

/// The BS.1770 K-weighting at `sr`: (high shelf, high-pass), run in this order.
pub fn k_weighting(sr: f64) -> (Coefs, Coefs) {
    // constants as in libebur128 (the analog prototype behind the 48 kHz table of BS.1770)
    let (f0, g, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (PI * f0 / sr).tan();
    let vh = 10f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Coefs { b0: (vh + vb * k / q + k * k) / a0, b1: 2.0 * (k * k - vh) / a0, b2: (vh - vb * k / q + k * k) / a0, a1: 2.0 * (k * k - 1.0) / a0, a2: (1.0 - k / q + k * k) / a0 };
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (PI * f0 / sr).tan();
    let a0 = 1.0 + k / q + k * k;
    let hp = Coefs { b0: 1.0, b1: -2.0, b2: 1.0, a1: 2.0 * (k * k - 1.0) / a0, a2: (1.0 - k / q + k * k) / a0 };
    (shelf, hp)
}

#[inline]
fn energy_to_lufs(e: f64) -> f64 {
    if e <= 1e-20 {
        DB_FLOOR
    } else {
        -0.691 + 10.0 * e.log10()
    }
}

#[derive(Clone, Debug)]
pub struct LufsMeter {
    shelf: Coefs,
    hp: Coefs,
    filters: Vec<(Biquad, Biquad)>,
    hop: usize,
    /// K-weighted energy (summed over channels) of the hop being filled
    acc: f64,
    acc_n: usize,
    /// the last four complete hops
    hops: [f64; 4],
    hops_filled: usize,
    hist_count: Vec<u64>,
    hist_energy: Vec<f64>,
    momentary_max: f64,
    samples: u64,
}

impl LufsMeter {
    pub fn new(sr: f64, channels: usize) -> Self {
        let (shelf, hp) = k_weighting(sr);
        LufsMeter {
            shelf,
            hp,
            filters: vec![Default::default(); channels.max(1)],
            hop: (sr * 0.1).round() as usize,
            acc: 0.0,
            acc_n: 0,
            hops: [0.0; 4],
            hops_filled: 0,
            hist_count: vec![0; HIST_BINS],
            hist_energy: vec![0.0; HIST_BINS],
            momentary_max: 0.0,
            samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.filters.iter_mut().for_each(|f| *f = Default::default());
        self.acc = 0.0;
        self.acc_n = 0;
        self.hops = [0.0; 4];
        self.hops_filled = 0;
        self.hist_count.fill(0);
        self.hist_energy.fill(0.0);
        self.momentary_max = 0.0;
        self.samples = 0;
    }

    /// One frame: `frame(c)` gives the sample of channel `c`.
    #[inline]
    pub fn push(&mut self, frame: impl Fn(usize) -> f64) {
        for (c, (shelf, hp)) in self.filters.iter_mut().enumerate() {
            let y = hp.process(&self.hp, shelf.process(&self.shelf, frame(c)));
            self.acc += y * y;
        }
        self.acc_n += 1;
        self.samples += 1;
        if self.acc_n == self.hop {
            self.hops.rotate_left(1);
            self.hops[3] = self.acc;
            self.acc = 0.0;
            self.acc_n = 0;
            self.hops_filled = (self.hops_filled + 1).min(4);
            if self.hops_filled == 4 {
                let e = self.hops.iter().sum::<f64>() / (4 * self.hop) as f64;
                self.momentary_max = self.momentary_max.max(e);
                let l = energy_to_lufs(e);
                if l >= HIST_MIN {
                    let bin = (((l - HIST_MIN) / BIN_LU) as usize).min(HIST_BINS - 1);
                    self.hist_count[bin] += 1;
                    self.hist_energy[bin] += e;
                }
            }
        }
    }

    pub fn push_block(&mut self, channels: &[&mut [f32]]) {
        let n = channels.first().map_or(0, |c| c.len());
        for i in 0..n {
            self.push(|c| channels[c.min(channels.len() - 1)][i] as f64);
        }
    }

    /// Integrated loudness in LUFS ([`DB_FLOOR`] when nothing passed the absolute gate).
    pub fn integrated(&self) -> f64 {
        let (count, energy) = self.hist_count.iter().zip(&self.hist_energy).fold((0u64, 0.0), |(c, e), (&bc, &be)| (c + bc, e + be));
        if count == 0 {
            return DB_FLOOR;
        }
        let gate = energy_to_lufs(energy / count as f64) - 10.0;
        let first = if gate <= HIST_MIN { 0 } else { (((gate - HIST_MIN) / BIN_LU).ceil() as usize).min(HIST_BINS) };
        let (count, energy) = self.hist_count[first..].iter().zip(&self.hist_energy[first..]).fold((0u64, 0.0), |(c, e), (&bc, &be)| (c + bc, e + be));
        if count == 0 {
            DB_FLOOR
        } else {
            energy_to_lufs(energy / count as f64)
        }
    }

    /// Loudest 400 ms block in LUFS.
    pub fn momentary_max(&self) -> f64 {
        energy_to_lufs(self.momentary_max)
    }

    pub fn seconds(&self, sr: f64) -> f64 {
        self.samples as f64 / sr
    }
}

/// Integrated loudness of a whole buffer (planar channels).
pub fn integrated(channels: &[Vec<f32>], sr: f64) -> f64 {
    let mut m = LufsMeter::new(sr, channels.len());
    let n = channels.first().map_or(0, |c| c.len());
    for i in 0..n {
        m.push(|c| channels[c][i] as f64);
    }
    m.integrated()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_tone_reads_minus_three() {
        // BS.1770: a 0 dBFS 997 Hz sine in one channel reads -3.01 LKFS
        for sr in [44100.0, 48000.0, 96000.0] {
            let x: Vec<f32> = (0..(sr as usize * 5)).map(|i| (2.0 * PI * 997.0 * i as f64 / sr).sin() as f32).collect();
            let l = integrated(&[x], sr);
            assert!((l + 3.01).abs() < 0.02, "{sr}: {l}");
        }
    }

    #[test]
    fn gating_ignores_silence() {
        let sr = 48000.0;
        let tone = |i: usize| (0.1 * (2.0 * PI * 997.0 * i as f64 / sr).sin()) as f32;
        let loud: Vec<f32> = (0..(sr as usize * 4)).map(tone).collect();
        let mut with_gap = loud.clone();
        with_gap.extend(std::iter::repeat(0.0).take(sr as usize * 8));
        let (a, b) = (integrated(&[loud], sr), integrated(&[with_gap], sr));
        // the three blocks that straddle the end of the tone pass the gate and pull it down a little
        assert!((a - b).abs() < 0.25, "{a} vs {b}");
        assert!((a + 23.01).abs() < 0.05, "{a}");
    }

    #[test]
    fn stereo_reads_three_db_above_mono() {
        let sr = 48000.0;
        let x: Vec<f32> = (0..(sr as usize * 3)).map(|i| (0.25 * (2.0 * PI * 440.0 * i as f64 / sr).sin()) as f32).collect();
        let (m, s) = (integrated(&[x.clone()], sr), integrated(&[x.clone(), x], sr));
        assert!((s - m - 3.01).abs() < 0.02);
    }
}

impl LufsMeter {
    /// Offline analysis. Return integrated LUFS and complete 3 s windows every
    /// 100 ms. Reuse the meter's K-weighted hops without changing its live path.
    pub fn timeline(channels: &[Vec<f32>], sr: f64) -> (f64, Vec<f64>) {
        let (level, energy) = Self::hop_energy(channels, sr);
        let short = energy.windows(30).map(|w| energy_to_lufs(w.iter().sum::<f64>() / 30.0)).collect();
        (level, short)
    }

    /// Complete 400 ms K-weighted blocks at 100 ms intervals, with integrated loudness.
    pub fn momentary_timeline(channels: &[Vec<f32>], sr: f64) -> (f64, Vec<f64>) {
        let (level, energy) = Self::hop_energy(channels, sr);
        let momentary = energy.windows(4).map(|w| energy_to_lufs(w.iter().sum::<f64>() / 4.0)).collect();
        (level, momentary)
    }

    fn hop_energy(channels: &[Vec<f32>], sr: f64) -> (f64, Vec<f64>) {
        let mut meter = Self::new(sr, channels.len());
        let mut energy = Vec::new();
        for i in 0..channels.first().map_or(0, Vec::len) {
            meter.push(|c| channels[c][i] as f64);
            if meter.acc_n == 0 {
                energy.push(meter.hops[3] / meter.hop as f64);
            }
        }
        (meter.integrated(), energy)
    }
}

/// EBU Tech 3342: absolute gate, relative gate at -20 LU, 10th to 95th percentile.
pub fn loudness_range(short: &[f64]) -> Option<f64> {
    let mut active: Vec<_> = short.iter().copied().filter(|&x| x >= -70.0).collect();
    if active.is_empty() {
        return None;
    }
    let mean = active.iter().map(|x| 10f64.powf(*x / 10.0)).sum::<f64>() / active.len() as f64;
    active.retain(|&x| x >= 10.0 * mean.log10() - 20.0);
    active.sort_by(f64::total_cmp);
    let last = (active.len() - 1) as f64;
    Some(active[(last * 0.95).round() as usize] - active[(last * 0.10).round() as usize])
}
