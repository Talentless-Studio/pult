//! Measurements on files: what the agent looks at before it asks the user to listen.
//! `measure`: one file. `ab`: two processed versions of the same source.
use crate::wav::Audio;
use pult_core::meter::IoMeter;
use pult_dsp::spectrum::band_names;
use pult_dsp::util::round_to;
use realfft::RealFftPlanner;
use serde_json::{json, Value};

fn meter(a: &Audio) -> IoMeter {
    let mut m = IoMeter::new(a.sr as f64, a.ch.len());
    let mut copy = a.ch.clone();
    for start in (0..a.len()).step_by(8192) {
        let end = (start + 8192).min(a.len());
        let slices: Vec<&mut [f32]> = copy.iter_mut().map(|c| &mut c[start..end]).collect();
        m.push_block(&slices);
    }
    m
}

fn bands_json(m: &IoMeter) -> Value {
    let names = band_names();
    Value::Array(m.bands_db().iter().enumerate().filter_map(|(i, b)| b.map(|db| json!({"band": names[i], "db": db}))).collect())
}

pub fn measure(a: &Audio) -> Value {
    let m = meter(a);
    let mut v = m.levels().json();
    v["seconds"] = json!(round_to(a.seconds(), 3));
    v["sr"] = json!(a.sr);
    v["channels"] = json!(a.ch.len());
    v["bands"] = bands_json(&m);
    v
}

/// Delay of `b` against `a` in samples (positive: `b` is late), searched over +-`max_lag`.
pub fn lag(a: &[f32], b: &[f32], max_lag: usize) -> i64 {
    let n = a.len().min(b.len()).min(1 << 21);
    let size = (2 * n).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let (fwd, inv) = (planner.plan_fft_forward(size), planner.plan_fft_inverse(size));
    let pad = |x: &[f32]| {
        let mut v = vec![0.0f64; size];
        for (d, s) in v.iter_mut().zip(&x[..n]) {
            *d = *s as f64;
        }
        let mut spec = fwd.make_output_vec();
        fwd.process(&mut v, &mut spec).unwrap();
        spec
    };
    let (fa, fb) = (pad(a), pad(b));
    let mut cross: Vec<_> = fa.iter().zip(&fb).map(|(x, y)| x.conj() * y).collect();
    let mut corr = vec![0.0f64; size];
    inv.process(&mut cross, &mut corr).unwrap();
    let max_lag = max_lag.min(size / 2 - 1) as i64;
    let mut best = (0i64, f64::MIN);
    for l in -max_lag..=max_lag {
        let v = corr[l.rem_euclid(size as i64) as usize];
        if v > best.1 {
            best = (l, v);
        }
    }
    best.0
}

/// `x` moved earlier by `lag` samples (zeros where there is nothing), cut or padded to `len`.
fn shifted(x: &[f32], lag: i64, len: usize) -> Vec<f32> {
    (0..len as i64).map(|i| x.get((i + lag) as usize).copied().filter(|_| i + lag >= 0).unwrap_or(0.0)).collect()
}

/// Short-term level in dB: RMS over 2 ms windows, one value per ms.
fn envelope_db(x: &[f32], sr: u32) -> Vec<f64> {
    let (hop, win) = ((sr / 1000) as usize, (sr / 500) as usize);
    (0..x.len().saturating_sub(win) / hop)
        .map(|k| {
            let e: f64 = x[k * hop..k * hop + win].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / win as f64;
            10.0 * e.max(1e-20).log10()
        })
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((p / 100.0 * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1)]
}

/// The gain a process applied over time: level of `processed` over level of `src`, per ms, where
/// the source is not silent. Reported relative to the gain's own typical (median) value, so make-up
/// gain reads as 0 and reduction as negative numbers.
fn gain_curve(src: &[f32], processed: &[f32], sr: u32) -> (Vec<f64>, Value) {
    let (es, ep) = (envelope_db(src, sr), envelope_db(processed, sr));
    let top = es.iter().cloned().fold(f64::MIN, f64::max);
    let mut g: Vec<f64> = es.iter().zip(&ep).map(|(s, p)| if *s > top - 50.0 { p - s } else { f64::NAN }).collect();
    let mut sorted: Vec<f64> = g.iter().cloned().filter(|v| v.is_finite()).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = percentile(&sorted, 50.0);
    g.iter_mut().for_each(|v| *v -= median);
    let reduced: Vec<f64> = sorted.iter().map(|v| v - median).filter(|v| *v < -0.5).collect();
    let stats = json!({
        "typical_gain_db": round_to(median, 2),
        "reduced_pct": round_to(100.0 * reduced.len() as f64 / sorted.len().max(1) as f64, 2),
        "reduction_p50_db": round_to(-percentile(&reduced, 50.0), 2),
        "reduction_p95_db": round_to(-percentile(&reduced, 5.0), 2),
        "reduction_max_db": round_to(-(sorted.first().copied().unwrap_or(median) - median), 2),
    });
    (g, stats)
}

/// Compare two processed versions (`a`, `b`) of the same source. All three at one sample rate.
/// Both are aligned to the source and cut (or padded) to its length before anything is measured.
pub fn ab(src: &Audio, a: &Audio, b: &Audio) -> Result<Value, String> {
    if src.sr != a.sr || src.sr != b.sr {
        return Err(format!("sample rates differ: {} / {} / {} Hz", src.sr, a.sr, b.sr));
    }
    let sr = src.sr;
    let mut s = src.mono();
    let max_lag = sr as usize / 2;
    let (lag_a, lag_b) = (lag(&s, &a.mono(), max_lag), lag(&s, &b.mono(), max_lag));
    // Compare over the span all three cover: a render may be longer than the source (project
    // length) or a few samples shorter (REAPER rounds a render's end down), and neither the
    // extra silence nor the missing tail may count as a difference.
    let covered = |x: &Audio, lag: i64| (x.len() as i64 - lag).max(0) as usize;
    let n = s.len().min(covered(a, lag_a)).min(covered(b, lag_b));
    if n < sr as usize / 10 {
        return Err("the files overlap by less than 0.1 s after alignment".into());
    }
    s.truncate(n);
    let (am, bm) = (shifted(&a.mono(), lag_a, n), shifted(&b.mono(), lag_b, n));
    // Levels and band averages over the SOURCE's span only: a render that is longer than the
    // source (REAPER renders the whole project) would otherwise average its extra silence into
    // every band and read low by the same amount everywhere.
    // `a` and `b` with different channel counts (a mono render against a stereo one): loudness sums
    // the channels, so two identical channels read 3 LU over one and nothing nulls. Both are then
    // compared as their mono mix, and the result says so. The source keeps its own channels: only
    // b against a has to be like for like (a mono take through a stereo reverb is the normal case).
    let mixed = a.ch.len() != b.ch.len();
    let span = |x: &Audio, lag: i64| {
        if mixed && x.ch.len() > 1 {
            Audio { sr, ch: vec![shifted(&x.mono(), lag, n)] }
        } else {
            Audio { sr, ch: x.ch.iter().map(|c| shifted(c, lag, n)).collect() }
        }
    };
    let (ma, mb, ms) = (meter(&span(a, lag_a)), meter(&span(b, lag_b)), meter(&span(src, 0)));
    let (la, lb) = (ma.levels(), mb.levels());

    // gain curves against the source
    let (ga, stats_a) = gain_curve(&s, &am, sr);
    let (gb, stats_b) = gain_curve(&s, &bm, sr);
    let mut d: Vec<f64> = ga.iter().zip(&gb).filter(|(x, y)| x.is_finite() && y.is_finite()).map(|(x, y)| (x - y).abs()).collect();
    d.sort_by(|p, q| p.partial_cmp(q).unwrap());
    // correlation of the two curves where either reduces by 0.5 dB or more
    let pairs: Vec<(f64, f64)> = ga.iter().zip(&gb).filter(|(x, y)| x.is_finite() && y.is_finite() && (**x < -0.5 || **y < -0.5)).map(|(x, y)| (*x, *y)).collect();
    let corr = if pairs.len() > 10 {
        let (mx, my) = (pairs.iter().map(|p| p.0).sum::<f64>() / pairs.len() as f64, pairs.iter().map(|p| p.1).sum::<f64>() / pairs.len() as f64);
        let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
        for (x, y) in &pairs {
            sxy += (x - mx) * (y - my);
            sxx += (x - mx).powi(2);
            syy += (y - my).powi(2);
        }
        json!(round_to(sxy / (sxx * syy).sqrt().max(1e-12), 3))
    } else {
        Value::Null
    };

    // null: b matched to a in level, subtracted
    let k = 10f64.powf((la.lufs - lb.lufs) / 20.0);
    let (mut e_res, mut e_a) = (0.0f64, 0.0f64);
    for (x, y) in am.iter().zip(&bm) {
        e_res += (*x as f64 - k * *y as f64).powi(2);
        e_a += (*x as f64).powi(2);
    }
    let null_db = 10.0 * (e_res / e_a.max(1e-20)).max(1e-20).log10();

    // tone: band levels of b against a, loudness difference taken out
    let names = band_names();
    let (ba, bb) = (ma.bands_db(), mb.bands_db());
    let top = ba.iter().flatten().cloned().fold(f64::MIN, f64::max);
    let mut tone = Vec::new();
    let mut worst: f64 = 0.0;
    for (i, (x, y)) in ba.iter().zip(&bb).enumerate() {
        if let (Some(x), Some(y)) = (x, y) {
            if *x > top - 50.0 {
                let diff = y - x - (lb.lufs - la.lufs);
                worst = worst.max(diff.abs());
                tone.push(json!({"band": names[i], "db": round_to(diff, 2)}));
            }
        }
    }
    let mut result = json!({
        "compared_s": round_to(n as f64 / sr as f64, 3),
        "source": ms.levels().json(),
        "a": {"levels": la.json(), "lag": lag_a, "gain_curve": stats_a},
        "b": {"levels": lb.json(), "lag": lag_b, "gain_curve": stats_b},
        "b_minus_a": {
            "lufs": round_to(lb.lufs - la.lufs, 2),
            "true_peak_db": round_to(lb.true_peak - la.true_peak, 2),
            "crest_db": round_to(lb.crest() - la.crest(), 2),
            "null_db": round_to(null_db, 1),
            "gain_curve_diff_db": {"median": round_to(percentile(&d, 50.0), 2), "p95": round_to(percentile(&d, 95.0), 2), "max": round_to(d.last().copied().unwrap_or(0.0), 2)},
            "gain_curve_correlation": corr,
            "tone_max_db": round_to(worst, 2),
            "tone": tone,
        },
    });
    if mixed {
        result["note"] = json!(format!("channel counts differ (a {}, b {}): both were compared as their mono mix", a.ch.len(), b.ch.len()));
    }
    // stereo picture of each version: how alike the channels are and how much side there is
    for (key, x, lag) in [("a", a, lag_a), ("b", b, lag_b)] {
        if x.ch.len() == 2 {
            let (l, r) = (shifted(&x.ch[0], lag, n), shifted(&x.ch[1], lag, n));
            let (mut ll, mut rr, mut lr, mut mid, mut side) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (p, q) in l.iter().zip(&r) {
                let (p, q) = (*p as f64, *q as f64);
                ll += p * p;
                rr += q * q;
                lr += p * q;
                mid += (p + q) * (p + q) / 4.0;
                side += (p - q) * (p - q) / 4.0;
            }
            result[key]["stereo"] = json!({
                "correlation": round_to(lr / (ll * rr).sqrt().max(1e-30), 3),
                "side_re_mid_db": round_to(10.0 * (side.max(1e-30) / mid.max(1e-30)).log10(), 1),
                "right_re_left_db": round_to(10.0 * (rr.max(1e-30) / ll.max(1e-30)).log10(), 2),
            });
        }
    }
    Ok(result)
}
