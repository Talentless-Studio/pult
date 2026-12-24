//! Long-term average spectrum in third-octave bands: what a module did to the tone, as numbers.
use crate::util::{pow_to_db, round_to};
use realfft::{num_complex::Complex, RealFftPlanner, RealToComplex};
use std::f64::consts::PI;
use std::sync::Arc;

/// Centre frequencies of the report bands: 31 third-octave bands, 20 Hz .. 20 kHz.
pub fn band_centres() -> Vec<f64> {
    (-17..=13).map(|k| 1000.0 * 2f64.powf(k as f64 / 3.0)).collect()
}

/// Nominal names of the bands ("20", "25", ... "1k", ... "20k").
pub fn band_names() -> Vec<&'static str> {
    vec![
        "20", "25", "31", "40", "50", "63", "80", "100", "125", "160", "200", "250", "315", "400", "500", "630", "800", "1k", "1.25k", "1.6k", "2k", "2.5k", "3.15k", "4k", "5k", "6.3k", "8k",
        "10k", "12.5k", "16k", "20k",
    ]
}

/// Welch average of Hann-windowed frames (50 % overlap) over all channels.
pub struct Ltas {
    fft: Arc<dyn RealToComplex<f64>>,
    frame: usize,
    window: Vec<f64>,
    /// per channel: the last `frame` samples
    ring: Vec<Vec<f64>>,
    pos: usize,
    filled: usize,
    scratch_in: Vec<f64>,
    scratch_out: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    power: Vec<f64>,
    frames: u64,
    sr: f64,
}

impl Ltas {
    pub fn new(sr: f64, channels: usize) -> Self {
        // ~85 ms frames: 4096 at 44.1/48 kHz, 8192 at 88.2/96 kHz
        let frame = ((sr / 11.0) as usize).next_power_of_two();
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(frame);
        let scratch = fft.make_scratch_vec();
        let scratch_out = fft.make_output_vec();
        Ltas {
            window: (0..frame).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / frame as f64).cos()).collect(),
            ring: vec![vec![0.0; frame]; channels.max(1)],
            pos: 0,
            filled: 0,
            scratch_in: vec![0.0; frame],
            power: vec![0.0; scratch_out.len()],
            scratch_out,
            scratch,
            frames: 0,
            fft,
            frame,
            sr,
        }
    }

    pub fn reset(&mut self) {
        self.ring.iter_mut().for_each(|r| r.fill(0.0));
        self.pos = 0;
        self.filled = 0;
        self.power.fill(0.0);
        self.frames = 0;
    }

    pub fn push_block(&mut self, channels: &[&mut [f32]]) {
        let n = channels.first().map_or(0, |c| c.len());
        let nch = self.ring.len().min(channels.len());
        for i in 0..n {
            for c in 0..nch {
                self.ring[c][self.pos] = channels[c][i] as f64;
            }
            self.pos = (self.pos + 1) % self.frame;
            self.filled += 1;
            if self.filled >= self.frame && self.filled % (self.frame / 2) == 0 {
                self.analyse(nch);
            }
        }
    }

    fn analyse(&mut self, nch: usize) {
        for c in 0..nch {
            for i in 0..self.frame {
                self.scratch_in[i] = self.ring[c][(self.pos + i) % self.frame] * self.window[i];
            }
            if self.fft.process_with_scratch(&mut self.scratch_in, &mut self.scratch_out, &mut self.scratch).is_ok() {
                for (p, v) in self.power.iter_mut().zip(&self.scratch_out) {
                    *p += v.norm_sqr();
                }
            }
        }
        self.frames += nch as u64;
    }

    /// Level of each band of [`band_centres`] in dB (a full-scale sine reads about 0 dB in its
    /// band); `None` for bands above Nyquist or when no frame has been analysed yet.
    pub fn bands_db(&self) -> Vec<Option<f64>> {
        let centres = band_centres();
        if self.frames == 0 {
            return vec![None; centres.len()];
        }
        // Hann window: sum of w^2 = 3/8 N; a sine of amplitude A has power A^2/2
        let norm = 2.0 / (0.375 * self.frame as f64 * self.frame as f64 * self.frames as f64);
        let hz_per_bin = self.sr / self.frame as f64;
        centres
            .iter()
            .map(|&fc| {
                let (lo, hi) = (fc * 2f64.powf(-1.0 / 6.0), fc * 2f64.powf(1.0 / 6.0));
                if hi > self.sr * 0.5 {
                    return None;
                }
                // every bin counts with the share of its width that lies inside the band, so narrow
                // low bands still get a sensible value
                let mut sum = 0.0;
                let (first, last) = ((lo / hz_per_bin - 0.5).floor().max(1.0) as usize, ((hi / hz_per_bin + 0.5).ceil() as usize).min(self.power.len() - 1));
                for bin in first..=last {
                    let (b_lo, b_hi) = ((bin as f64 - 0.5) * hz_per_bin, (bin as f64 + 0.5) * hz_per_bin);
                    let overlap = (hi.min(b_hi) - lo.max(b_lo)).max(0.0) / hz_per_bin;
                    sum += self.power[bin] * overlap;
                }
                Some(round_to(pow_to_db(sum * norm), 2))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_lands_in_its_band() {
        let sr = 48000.0;
        let mut l = Ltas::new(sr, 1);
        let mut x: Vec<f32> = (0..96000).map(|i| (0.5 * (2.0 * PI * 1000.0 * i as f64 / sr).sin()) as f32).collect();
        l.push_block(&[&mut x[..]]);
        let b = l.bands_db();
        let i1k = band_names().iter().position(|&n| n == "1k").unwrap();
        // a sine reads its RMS power in the band it sits in
        assert!((b[i1k].unwrap() - (-9.03)).abs() < 0.3, "{:?}", b[i1k]);
        assert!(b[i1k - 3].unwrap() < -60.0);
        assert_eq!(b.len(), band_centres().len());
    }
}
