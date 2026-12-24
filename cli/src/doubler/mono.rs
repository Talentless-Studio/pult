//! Measure the rendered channels, including short cancellations that an
//! average over a song would hide. Compare powers at equal channel count.
use crate::wav::Audio;
use pult_dsp::util::round_to;
use serde_json::{json, Value};

#[derive(Default)]
struct Energy {
    left: f64,
    right: f64,
    mid: f64,
    dry: f64,
}

impl Energy {
    fn stereo(&self) -> f64 {
        (self.left + self.right) * 0.5
    }
}

fn change(mid: f64, reference: f64) -> Option<f64> {
    (reference > 0.).then(|| 10. * (mid / reference).max(1e-20).log10())
}

fn windows(
    blocks: &[Energy],
    sr: u32,
    reference: fn(&Energy) -> f64,
    threshold: f64,
) -> (Value, bool) {
    let peak = blocks.iter().map(reference).fold(0., f64::max);
    let mut active = 0;
    let mut below = 0;
    let mut worst = None;
    for (i, b) in blocks.iter().enumerate() {
        let power = reference(b);
        if power <= 0. || power < peak * 0.001 {
            continue;
        }
        active += 1;
        let db = change(b.mid, power).unwrap();
        if db < threshold {
            below += 1;
        }
        if worst.is_none_or(|(_, min)| db < min) {
            worst = Some((i, db));
        }
    }
    (
        json!({
            "active": active, "below_threshold": below, "threshold_db": threshold,
            "min_db": worst.map(|(_,db)| round_to(db, 3)),
            "start_s": worst.map(|(i,_)| round_to((i * (sr/10) as usize) as f64 / sr as f64, 4))
        }),
        below > 0,
    )
}

pub(super) fn check(output: &Audio, dry: Option<&[f32]>) -> (Value, f64, bool) {
    let mut all = Energy::default();
    let mut lr = 0.;
    let mut meter = pult_dsp::lufs::LufsMeter::new(output.sr as f64, 2);
    let step = (output.sr / 10) as usize;
    let mut blocks = Vec::new();
    for start in (0..output.len()).step_by(step) {
        let mut b = Energy::default();
        let end = (start + step).min(output.len());
        for i in start..end {
            let l = output.ch[0][i] as f64;
            let r = output.ch[1][i] as f64;
            meter.push(|ch| if ch == 0 { l } else { r });
            b.left += l * l;
            b.right += r * r;
            lr += l * r;
            b.mid += ((l + r) * 0.5).powi(2);
            if let Some(x) = dry {
                b.dry += (x[i] as f64).powi(2);
            }
        }
        all.left += b.left;
        all.right += b.right;
        all.mid += b.mid;
        all.dry += b.dry;
        if end - start == step {
            blocks.push(b);
        }
    }
    let corr = (all.left * all.right > 0.).then(|| lr / (all.left * all.right).sqrt());
    let fold = change(all.mid, all.stereo());
    let vs_dry = change(all.mid, all.dry);
    const FOLD_LIMIT: f64 = -6.;
    const DRY_LIMIT: f64 = -3.;
    let (local, fold_risk) = windows(&blocks, output.sr, Energy::stereo, FOLD_LIMIT);
    let (local_dry, dry_risk) = if dry.is_some() {
        windows(&blocks, output.sr, |b| b.dry, DRY_LIMIT)
    } else {
        (Value::Null, false)
    };
    let risk = fold.is_some_and(|v| v < FOLD_LIMIT)
        || vs_dry.is_some_and(|v| v < DRY_LIMIT)
        || fold_risk
        || dry_risk;
    let report = json!({
        "lr_correlation": corr.map(|v| round_to(v, 5)),
        "fold_change_db": fold.map(|v| round_to(v, 3)),
        "vs_dry_db": vs_dry.map(|v| round_to(v, 3)),
        "fold_100ms": local, "vs_dry_100ms": local_dry, "risk": risk
    });
    (report, meter.integrated(), risk)
}
