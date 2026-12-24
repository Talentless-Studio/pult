//! Sliding-window minimum and moving average: the two halves of a look-ahead gain computer.

/// Minimum of the last `window` values (Lemire's monotonic wedge: O(1) amortised, exact).
#[derive(Clone, Debug)]
pub struct SlidingMin {
    /// ring of (index, value), values increasing from front to back
    ring: Vec<(u64, f64)>,
    head: usize,
    len: usize,
    window: usize,
    n: u64,
}

impl SlidingMin {
    pub fn new(window: usize) -> Self {
        let window = window.max(1);
        SlidingMin { ring: vec![(0, 0.0); window + 1], head: 0, len: 0, window, n: 0 }
    }

    /// Change the window (clamped to the one it was built with) and clear the history.
    pub fn set_window(&mut self, window: usize) {
        self.window = window.clamp(1, self.ring.len() - 1);
        self.reset();
    }

    pub fn window(&self) -> usize {
        self.window
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let cap = self.ring.len();
        // drop values that can never be the minimum again
        while self.len > 0 && self.ring[(self.head + self.len - 1) % cap].1 >= x {
            self.len -= 1;
        }
        self.ring[(self.head + self.len) % cap] = (self.n, x);
        self.len += 1;
        // drop the front once it has left the window
        if self.ring[self.head].0 + self.window as u64 <= self.n {
            self.head = (self.head + 1) % cap;
            self.len -= 1;
        }
        self.n += 1;
        self.ring[self.head].1
    }

    pub fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
        self.n = 0;
    }
}

/// Moving average over the last `window` values. The running sum is rebuilt from the stored
/// values once per window, so rounding errors cannot accumulate. Starts as if it had been fed
/// `initial` forever.
#[derive(Clone, Debug)]
pub struct Boxcar {
    buf: Vec<f64>,
    window: usize,
    pos: usize,
    sum: f64,
    initial: f64,
}

impl Boxcar {
    pub fn new(window: usize, initial: f64) -> Self {
        let window = window.max(1);
        Boxcar { buf: vec![initial; window], window, pos: 0, sum: initial * window as f64, initial }
    }

    /// Change the window (clamped to the one it was built with) and start over from `initial`.
    pub fn set_window(&mut self, window: usize) {
        self.window = window.clamp(1, self.buf.len());
        self.reset();
    }

    pub fn window(&self) -> usize {
        self.window
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let n = self.window;
        self.sum += x - self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
            self.sum = self.buf[..n].iter().sum();
        }
        self.sum / n as f64
    }

    pub fn reset(&mut self) {
        self.buf.fill(self.initial);
        self.pos = 0;
        self.sum = self.initial * self.window as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_min_matches_brute_force() {
        let mut seed = 7u32;
        let x: Vec<f64> = (0..5000)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f64 / (1 << 24) as f64
            })
            .collect();
        for w in [1usize, 2, 7, 48] {
            let mut m = SlidingMin::new(w);
            for i in 0..x.len() {
                let got = m.process(x[i]);
                let want = x[i.saturating_sub(w - 1)..=i].iter().cloned().fold(f64::INFINITY, f64::min);
                assert_eq!(got, want, "w={w} i={i}");
            }
        }
    }

    #[test]
    fn boxcar_averages() {
        let mut b = Boxcar::new(4, 1.0);
        assert_eq!(b.process(1.0), 1.0);
        assert_eq!(b.process(0.0), 0.75);
        for _ in 0..3 {
            b.process(0.0);
        }
        assert_eq!(b.process(0.0), 0.0);
        // constant input stays exactly constant
        let mut b = Boxcar::new(37, 1.0);
        for _ in 0..1000 {
            assert_eq!(b.process(1.0), 1.0);
        }
    }
}
