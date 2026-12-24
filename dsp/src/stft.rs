//! Short-time Fourier transform with overlap-add resynthesis, one channel, streaming.
//!
//! Per sample: `push(x)`; when it returns true a new spectrum is ready in `spectrum_mut()`: change
//! it (or read it and change another channel's), call `synthesize()`, then `pop()` gives the output
//! sample. Call `pop()` once per `push()`, after the frame work. With the spectrum left untouched
//! the output is the input delayed by `latency()` = window - 1 samples, to rounding error.
//!
//! Several channels: one `Stft` per channel, driven in lockstep (their `push` returns true on the
//! same sample), so a module can derive one set of gains from all channels and apply it to each.
//!
//! Windows: square-root Hann for analysis and synthesis, hop = window / 4: their product overlaps
//! to a constant, and a spectral gain is cross-faded between frames by the synthesis window.
//! The window may be shorter than the transform (`with_window`): the frame is zero-padded, so a
//! module can keep the same window DURATION at 44.1 and 48 kHz with a power-of-two transform.
//! Nothing allocates after construction.
use realfft::{num_complex::Complex, ComplexToReal, RealFftPlanner, RealToComplex};
use std::f64::consts::PI;
use std::sync::Arc;

pub struct Stft {
    /// transform size (a power of two)
    frame: usize,
    /// window length (<= frame, a multiple of 4)
    len: usize,
    hop: usize,
    window: Vec<f64>,
    /// the last `len` input samples (ring, oldest at `pos`)
    input: Vec<f64>,
    /// overlap-add accumulator for the times of the last `len` samples (same ring positions)
    output: Vec<f64>,
    pos: usize,
    since_hop: usize,
    fft: Arc<dyn RealToComplex<f64>>,
    ifft: Arc<dyn ComplexToReal<f64>>,
    time: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch_fwd: Vec<Complex<f64>>,
    scratch_inv: Vec<Complex<f64>>,
}

impl Stft {
    /// `frame`: a power of two, at least 16. The window is the whole frame, the hop a quarter of it.
    pub fn new(frame: usize) -> Self {
        Self::with_window(frame, frame)
    }

    /// A window of `len` samples (a multiple of 4, at most `frame`) inside a transform of `frame`
    /// (a power of two): the frame is zero-padded. The hop is `len / 4`, the latency `len - 1`.
    pub fn with_window(frame: usize, len: usize) -> Self {
        assert!(frame.is_power_of_two() && frame >= 16, "STFT frame must be a power of two >= 16");
        assert!(len % 4 == 0 && len >= 16 && len <= frame, "STFT window must be a multiple of 4 between 16 and the frame");
        let mut planner = RealFftPlanner::<f64>::new();
        let (fft, ifft) = (planner.plan_fft_forward(frame), planner.plan_fft_inverse(frame));
        Stft {
            len,
            hop: len / 4,
            // periodic Hann, square root; sum over the four overlapping frames of w^2 is 2
            window: (0..len).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / len as f64).cos()).sqrt()).collect(),
            input: vec![0.0; len],
            output: vec![0.0; len],
            pos: 0,
            since_hop: 0,
            time: vec![0.0; frame],
            spectrum: fft.make_output_vec(),
            scratch_fwd: fft.make_scratch_vec(),
            scratch_inv: ifft.make_scratch_vec(),
            fft,
            ifft,
            frame,
        }
    }

    pub fn frame(&self) -> usize {
        self.frame
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Number of bins: frame / 2 + 1 (bin k is at k * sample_rate / frame).
    pub fn bins(&self) -> usize {
        self.frame / 2 + 1
    }

    /// Window length in samples.
    pub fn window_len(&self) -> usize {
        self.len
    }

    /// Delay from `push` to `pop`, in samples.
    pub fn latency(&self) -> usize {
        self.len - 1
    }

    pub fn reset(&mut self) {
        self.input.fill(0.0);
        self.output.fill(0.0);
        self.pos = 0;
        self.since_hop = 0;
        self.spectrum.fill(Complex::new(0.0, 0.0));
    }

    /// Take one input sample. True when a hop is complete: the spectrum of the last `frame`
    /// samples is in `spectrum_mut()` and `synthesize()` must be called before the next `push`.
    #[inline]
    pub fn push(&mut self, x: f64) -> bool {
        // the slot at `pos` holds the oldest sample; its output was popped last time
        self.input[self.pos] = x;
        self.output[self.pos] = 0.0;
        self.pos = (self.pos + 1) % self.len;
        self.since_hop += 1;
        if self.since_hop < self.hop {
            return false;
        }
        self.since_hop = 0;
        for i in 0..self.len {
            self.time[i] = self.input[(self.pos + i) % self.len] * self.window[i];
        }
        self.time[self.len..].fill(0.0);
        let _ = self.fft.process_with_scratch(&mut self.time, &mut self.spectrum, &mut self.scratch_fwd);
        true
    }

    pub fn spectrum(&self) -> &[Complex<f64>] {
        &self.spectrum
    }

    pub fn spectrum_mut(&mut self) -> &mut [Complex<f64>] {
        &mut self.spectrum
    }

    /// Back to time and into the overlap-add. The spectrum is consumed (its content is undefined
    /// afterwards).
    pub fn synthesize(&mut self) {
        // realfft wants a purely real DC and Nyquist bin
        self.spectrum[0].im = 0.0;
        let last = self.spectrum.len() - 1;
        self.spectrum[last].im = 0.0;
        let _ = self.ifft.process_with_scratch(&mut self.spectrum, &mut self.time, &mut self.scratch_inv);
        // 1/frame: the inverse transform is unnormalised; 1/2: the overlap of w^2 at hop frame/4
        let scale = 0.5 / self.frame as f64;
        // what a changed spectrum spreads into the zero padding is cut off by the window
        for i in 0..self.len {
            self.output[(self.pos + i) % self.len] += self.time[i] * self.window[i] * scale;
        }
    }

    /// The output sample for the input pushed `latency()` samples ago.
    #[inline]
    pub fn pop(&self) -> f64 {
        // `pos` is the oldest slot: every frame that covers it has been added
        self.output[self.pos]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f64> {
        let mut s = 12345u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f64 / (1 << 23) as f64 - 1.0
            })
            .collect()
    }

    #[test]
    fn untouched_spectrum_is_a_pure_delay() {
        for frame in [64usize, 1024, 2048] {
            let mut st = Stft::new(frame);
            let x = noise(frame * 20);
            let y: Vec<f64> = x
                .iter()
                .map(|&v| {
                    if st.push(v) {
                        st.synthesize();
                    }
                    st.pop()
                })
                .collect();
            let lat = st.latency();
            // the first `frame` outputs are the window fading in over an incomplete overlap
            let err = (2 * frame..x.len()).map(|i| (y[i] - x[i - lat]).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-12, "frame {frame}: {err}");
        }
    }

    #[test]
    fn a_short_window_in_a_padded_frame_is_a_pure_delay_too() {
        let mut st = Stft::with_window(2048, 1880);
        assert_eq!((st.hop(), st.latency(), st.bins()), (470, 1879, 1025));
        let x = noise(2048 * 12);
        let y: Vec<f64> = x
            .iter()
            .map(|&v| {
                if st.push(v) {
                    st.synthesize();
                }
                st.pop()
            })
            .collect();
        let err = (4096..x.len()).map(|i| (y[i] - x[i - 1879]).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-12, "{err}");
    }

    #[test]
    fn a_gain_on_the_spectrum_is_a_gain_on_the_signal() {
        let mut st = Stft::new(1024);
        let x = noise(1024 * 16);
        let y: Vec<f64> = x
            .iter()
            .map(|&v| {
                if st.push(v) {
                    st.spectrum_mut().iter_mut().for_each(|b| *b *= 0.5);
                    st.synthesize();
                }
                st.pop()
            })
            .collect();
        let lat = st.latency();
        let err = (2048..x.len()).map(|i| (y[i] - 0.5 * x[i - lat]).abs()).fold(0.0f64, f64::max);
        assert!(err < 1e-12, "{err}");
    }

    #[test]
    fn a_tone_lands_in_its_bin() {
        let (frame, sr) = (1024usize, 48000.0);
        let mut st = Stft::new(frame);
        let bin = 64; // 3000 Hz
        let mut peak = (0usize, 0.0f64);
        for i in 0..frame * 4 {
            if st.push((2.0 * PI * bin as f64 * sr / frame as f64 * i as f64 / sr).sin()) {
                peak = st.spectrum().iter().enumerate().map(|(k, b)| (k, b.norm())).fold((0, 0.0), |m, v| if v.1 > m.1 { v } else { m });
                st.synthesize();
            }
        }
        assert_eq!(peak.0, bin);
    }
}
