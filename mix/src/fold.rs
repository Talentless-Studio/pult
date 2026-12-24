//! The mono fold of a track. Lil Krain («Эта вещь даёт звучание Тёмного Принца», 10:20-11:54):
//! wide high doubles that sit right in mono stick out in stereo, so he puts the doubles in mono
//! and opens them back a little, until they sound the same against the lead both ways. Here that
//! is measured: a track's loudness in stereo and folded to mono ((L+R)/2 on both sides, what a
//! mono button plays), the fold drop (fold minus stereo, dB, never above 0: a centred source 0,
//! two unrelated sides -3), its balance against the lead both ways, and the `stereo` width at the
//! end of its chain that makes the two balances agree.
//!
//! Loudness as `pult_dsp::lufs` measures it (K-weighting, 400 ms blocks every 100 ms, absolute
//! gate -70 LUFS, relative gate -10 LU below the mean of what passed it), but exact (no 0.1 LU
//! histogram bins) and with the fold summed over the blocks the stereo version passes: the drop
//! compares the same moments, active ones only. Per block the energies are kept as quadratics in
//! the width factor k (the side of the chain's output times k, as `stereo width=100 k` does), with
//! the track's fader and pan (VCAs, blend, their curves) applied after it: a width is tried
//! without rendering again.
use pult_dsp::biquad::Biquad;
use pult_dsp::lufs::k_weighting;
use pult_dsp::util::DB_FLOOR;

/// A balance against the lead that moves more than this between stereo and mono is flagged (dB).
pub const FLAG_DB: f64 = 1.0;
/// The suggested width keeps the stereo and mono balances within this of each other (dB).
pub const KEEP_DB: f64 = 0.2;
/// A track whose fold drop is at least this is centred: it may be the lead (dB).
pub const CENTRED_DB: f64 = -0.5;
/// `stereo width` tops out at 200 %.
const K_MAX: f64 = 2.0;

fn lufs(e: f64) -> f64 {
    if e <= 1e-20 {
        DB_FLOOR
    } else {
        -0.691 + 10.0 * e.log10()
    }
}

/// K-weighted energy of a block as quadratics in k: stereo(k) = s0 + 2 k s1 + k^2 s2 (left plus
/// right), fold(k) = f0 + 2 k f1 + k^2 f2 ((L+R)/2 on both sides).
#[derive(Clone, Copy, Default, Debug)]
struct Sums {
    s: [f64; 3],
    f: [f64; 3],
}

impl Sums {
    fn stereo(&self, k: f64) -> f64 {
        self.s[0] + k * (2.0 * self.s[1] + k * self.s[2])
    }
    fn fold(&self, k: f64) -> f64 {
        self.f[0] + k * (2.0 * self.f[1] + k * self.f[2])
    }
    fn add(&mut self, o: &Sums, scale: f64) {
        for j in 0..3 {
            self.s[j] += o.s[j] * scale;
            self.f[j] += o.f[j] * scale;
        }
    }
}

/// A track measured for the fold: its blocks, ready to be evaluated at any width.
#[derive(Clone, Debug)]
pub struct Fold {
    blocks: Vec<Sums>,
    /// share of the K-weighted energy in the side of the chain's output (0: a width does nothing)
    side_share: f64,
}

/// Loudness at width factor k: (stereo LUFS, fold LUFS), None when no block passes the gates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub stereo: f64,
    pub fold: f64,
}

impl Level {
    pub fn drop_db(&self) -> f64 {
        self.fold - self.stereo
    }
}

/// Why no width brings a track's balance in line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoWidth {
    /// the chain's output has no side: the track's stereo comes from its pan
    NoSide,
    /// even folded to mono at the end of its chain it stays wider than the lead (its pan)
    PanTooWide,
    /// it is narrower than the lead, and 200 % is not wide enough
    LeadWider,
}

/// Measure `ch` (a chain's output, one or two channels) as it leaves the track: `gains(i)` are
/// the left and right gains after the chain at sample i (fader, pan, VCAs, blend); `fixed`: they
/// do not change (read once).
pub fn measure(sr: f64, ch: &[Vec<f32>], gains: &dyn Fn(usize) -> (f64, f64), fixed: bool) -> Fold {
    let (shelf, hp) = k_weighting(sr);
    let (mut m1, mut m2, mut s1, mut s2) = (Biquad::default(), Biquad::default(), Biquad::default(), Biquad::default());
    let hop = ((sr * 0.1).round() as usize).max(1);
    let left = &ch[0];
    let right = ch.get(1).unwrap_or(left);
    let g0 = fixed.then(|| gains(0));
    let mut hops: Vec<Sums> = Vec::with_capacity(left.len() / hop + 1);
    let (mut acc, mut count) = (Sums::default(), 0usize);
    let (mut mid_e, mut side_e) = (0.0f64, 0.0f64);
    for i in 0..left.len() {
        let (l, r) = (left[i] as f64, right[i] as f64);
        let m = m2.process(&hp, m1.process(&shelf, 0.5 * (l + r)));
        let s = s2.process(&hp, s1.process(&shelf, 0.5 * (l - r)));
        let (gl, gr) = g0.unwrap_or_else(|| gains(i));
        let (p, q) = (gl * gl + gr * gr, gl * gl - gr * gr);
        let (a, b) = (0.5 * (gl + gr), 0.5 * (gl - gr));
        let (mm, ms, ss) = (m * m, m * s, s * s);
        mid_e += mm;
        side_e += ss;
        acc.s[0] += p * mm;
        acc.s[1] += q * ms;
        acc.s[2] += p * ss;
        acc.f[0] += 2.0 * a * a * mm;
        acc.f[1] += 2.0 * a * b * ms;
        acc.f[2] += 2.0 * b * b * ss;
        count += 1;
        if count == hop {
            hops.push(acc);
            (acc, count) = (Sums::default(), 0);
        }
    }
    let per = 1.0 / (4 * hop) as f64;
    let blocks = hops
        .windows(4)
        .map(|w| {
            let mut b = Sums::default();
            w.iter().for_each(|h| b.add(h, per));
            b
        })
        .collect();
    let total = mid_e + side_e;
    Fold { blocks, side_share: if total > 0.0 { side_e / total } else { 0.0 } }
}

/// What two equal channels measure: the master's and the stems' fold (no width to try).
pub fn measure_plain(sr: f64, ch: &[Vec<f32>]) -> Fold {
    measure(sr, ch, &|_| (1.0, 1.0), true)
}

impl Fold {
    /// Stereo and fold loudness with the side of the chain's output times k, gated on the stereo
    /// blocks.
    pub fn at(&self, k: f64) -> Option<Level> {
        let absolute = 10f64.powf((-70.0 + 0.691) / 10.0);
        let (mut sum, mut n) = (0.0, 0usize);
        for b in &self.blocks {
            let e = b.stereo(k);
            if e >= absolute {
                sum += e;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let relative = sum / n as f64 * 0.1;
        let (mut st, mut fo, mut n) = (0.0, 0.0, 0usize);
        for b in &self.blocks {
            let e = b.stereo(k);
            if e >= absolute && e >= relative {
                st += e;
                fo += b.fold(k).max(0.0);
                n += 1;
            }
        }
        Some(Level { stereo: lufs(st / n as f64), fold: lufs(fo / n as f64) })
    }

    pub fn now(&self) -> Option<Level> {
        self.at(1.0)
    }

    /// Loudness over the whole render, silence included (no gates, LUFS): how loud AND how
    /// long a track plays. The lead sings the most; a back trimmed to the lead's level but
    /// singing a few lines is as loud while it sings, and far less present.
    pub fn presence(&self) -> f64 {
        if self.blocks.is_empty() {
            return DB_FLOOR;
        }
        lufs(self.blocks.iter().map(|b| b.stereo(1.0)).sum::<f64>() / self.blocks.len() as f64)
    }

    /// The `stereo width` (%, 0.1 steps) for the end of the chain, nearest to 100, at which the
    /// track's fold drop is within [`KEEP_DB`] of `lead_drop` (the balance against the lead then
    /// moves at most that much between stereo and mono). Ok(100) when it already is.
    pub fn width_for(&self, lead_drop: f64) -> Result<f64, NoWidth> {
        let change = |k: f64| self.at(k).map(|l| l.drop_db() - lead_drop);
        let Some(now) = change(1.0) else { return Ok(100.0) };
        if now.abs() <= KEEP_DB {
            return Ok(100.0);
        }
        if self.side_share < 1e-9 {
            return Err(NoWidth::NoSide);
        }
        // bisection between a width that keeps the balance (ok) and one that does not
        let solve = |mut ok: f64, mut bad: f64, inside: &dyn Fn(f64) -> bool| {
            for _ in 0..60 {
                let mid = 0.5 * (ok + bad);
                if inside(mid) {
                    ok = mid;
                } else {
                    bad = mid;
                }
            }
            ok
        };
        if now < 0.0 {
            // wider than the lead: narrower
            let inside = |k: f64| change(k).is_some_and(|c| c >= -KEEP_DB);
            if !inside(0.0) {
                return Err(NoWidth::PanTooWide);
            }
            let k = solve(0.0, 1.0, &inside);
            Ok((k * 1000.0).floor() / 10.0)
        } else {
            // narrower than the lead: wider
            let inside = |k: f64| change(k).is_some_and(|c| c <= KEEP_DB);
            if !inside(K_MAX) {
                return Err(NoWidth::LeadWider);
            }
            let k = solve(K_MAX, 1.0, &inside);
            Ok(((k * 1000.0).ceil() / 10.0).min(K_MAX * 100.0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u64, n: usize, amp: f64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp as f32
            })
            .collect()
    }

    #[test]
    fn centred_is_zero_unrelated_sides_minus_three_anti_phase_silent() {
        let mut seed = 7;
        let a = noise(&mut seed, 48000 * 4, 0.3);
        let b = noise(&mut seed, 48000 * 4, 0.3);
        let centred = measure_plain(48000.0, &[a.clone(), a.clone()]).now().unwrap();
        assert!(centred.drop_db().abs() < 1e-9, "{centred:?}");
        let wide = measure_plain(48000.0, &[a.clone(), b]).now().unwrap();
        assert!((wide.drop_db() + 3.01).abs() < 0.05, "{wide:?}");
        let anti: Vec<f32> = a.iter().map(|v| -v).collect();
        let out = measure_plain(48000.0, &[a.clone(), anti]).now().unwrap();
        assert!(out.drop_db() < -100.0, "{out:?}");
        // the stereo loudness is the meter's
        let meter = pult_dsp::lufs::integrated(&[a.clone(), a.clone()], 48000.0);
        assert!((centred.stereo - meter).abs() < 0.06, "{} vs {meter}", centred.stereo);
    }

    #[test]
    fn the_model_matches_a_render_at_any_width_and_pan() {
        // the side times k, then balance gains: the quadratic must equal measuring the result
        let mut seed = 3;
        let n = 48000 * 3;
        let a = noise(&mut seed, n, 0.2);
        let b = noise(&mut seed, n, 0.1);
        let l: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let r: Vec<f32> = a.iter().zip(&b).map(|(x, y)| 0.5 * x - y).collect();
        for (gl, gr) in [(1.0, 1.0), (0.4, 1.0), (1.0, 0.0), (0.7, 0.7)] {
            let model = measure(48000.0, &[l.clone(), r.clone()], &|_| (gl, gr), true);
            for k in [0.0, 0.3, 1.0, 1.7] {
                let (lo, ro): (Vec<f32>, Vec<f32>) = l
                    .iter()
                    .zip(&r)
                    .map(|(&x, &y)| {
                        let (m, s) = (0.5 * (x as f64 + y as f64), 0.5 * (x as f64 - y as f64) * k);
                        (((m + s) * gl) as f32, ((m - s) * gr) as f32)
                    })
                    .unzip();
                let got = model.at(k).unwrap();
                let want = measure_plain(48000.0, &[lo, ro]).now().unwrap();
                assert!((got.stereo - want.stereo).abs() < 1e-4 && (got.fold - want.fold).abs() < 1e-4, "gains {gl} {gr} k {k}: {got:?} vs {want:?}");
            }
        }
    }

    /// What the report costs per track (run by hand: `-- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn cost_of_measuring_a_track() {
        let mut seed = 1;
        let n = 48000 * 100;
        let ch = [noise(&mut seed, n, 0.2), noise(&mut seed, n, 0.2)];
        for fixed in [true, false] {
            let t = std::time::Instant::now();
            let f = measure(48000.0, &ch, &|i| (1.0, 0.7 + (i % 2) as f64 * 1e-9), fixed);
            let measured = t.elapsed();
            let t = std::time::Instant::now();
            let w = f.width_for(0.0);
            println!("100 s stereo, gains fixed {fixed}: measure {measured:?}, width {w:?} in {:?}", t.elapsed());
        }
    }

    #[test]
    fn the_width_keeps_the_balance_and_says_when_it_cannot() {
        let mut seed = 11;
        let n = 48000 * 4;
        let a = noise(&mut seed, n, 0.3);
        let b = noise(&mut seed, n, 0.3);
        // two unrelated sides against a centred lead: sqrt(10^(0.2/10) - 1) = 0.217
        let wide = measure_plain(48000.0, &[a.clone(), b.clone()]);
        let w = wide.width_for(0.0).unwrap();
        assert!((w - 21.7).abs() < 0.3, "{w}");
        let after = wide.at(w / 100.0).unwrap().drop_db();
        assert!(after >= -KEEP_DB && after < -KEEP_DB + 0.02, "{after}");
        // a mono source panned hard: no side to narrow
        let panned = measure(48000.0, &[a.clone(), a.clone()], &|_| (1.0, 0.0), true);
        assert_eq!(panned.width_for(0.0), Err(NoWidth::NoSide));
        // narrower than a wide lead: widen, within 200 %
        let half = measure_plain(48000.0, &[a.iter().zip(&b).map(|(x, y)| x + 0.3 * y).collect(), a.iter().zip(&b).map(|(x, y)| x - 0.3 * y).collect()]);
        let lead_drop = -1.0;
        let w = half.width_for(lead_drop).unwrap();
        assert!(w > 100.0 && w <= 200.0, "{w}");
        assert!((half.at(w / 100.0).unwrap().drop_db() - lead_drop) <= KEEP_DB + 1e-9);
        assert_eq!(measure_plain(48000.0, &[a.clone(), a.clone()]).width_for(-3.0), Err(NoWidth::NoSide));
    }
}
