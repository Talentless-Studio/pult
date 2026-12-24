//! Fixed delay line (whole samples).

#[derive(Clone, Debug)]
pub struct Delay<T: Copy + Default> {
    buf: Vec<T>,
    len: usize,
    pos: usize,
}

impl<T: Copy + Default> Delay<T> {
    /// A delay of exactly `samples` (0 = pass through).
    pub fn new(samples: usize) -> Self {
        Delay { buf: vec![T::default(); samples], len: samples, pos: 0 }
    }

    /// Room for up to `max_samples`; the delay starts at `max_samples`. Change it with
    /// [`set_len`](Self::set_len) without allocating.
    pub fn with_capacity(max_samples: usize) -> Self {
        Self::new(max_samples)
    }

    /// Change the delay (clamped to the capacity) and clear the line.
    pub fn set_len(&mut self, samples: usize) {
        self.len = samples.min(self.buf.len());
        self.reset();
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Push `x`, get the sample pushed `len()` calls ago.
    #[inline]
    pub fn process(&mut self, x: T) -> T {
        if self.len == 0 {
            return x;
        }
        let y = std::mem::replace(&mut self.buf[self.pos], x);
        self.pos += 1;
        if self.pos == self.len {
            self.pos = 0;
        }
        y
    }

    pub fn reset(&mut self) {
        self.buf.fill(T::default());
        self.pos = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_by_its_length() {
        for n in [0usize, 1, 5] {
            let mut d = Delay::<f64>::new(n);
            let out: Vec<f64> = (0..10).map(|i| d.process(i as f64 + 1.0)).collect();
            for (i, &y) in out.iter().enumerate() {
                assert_eq!(y, if i >= n { (i - n) as f64 + 1.0 } else { 0.0 });
            }
        }
    }
}
