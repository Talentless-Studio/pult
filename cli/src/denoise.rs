//! Linked spectral attenuation for offline recording cleanup.
use crate::wav::{self, Audio};
use realfft::RealFftPlanner;
use serde_json::json;
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub const HELP: &str = r#"pult denoise <in.wav> [--max-db 8] [--profile-ms 0]
pult deroom <in.wav> [--max-db 5] [--rt60-ms 450]
Both accept [--out clean.wav] [--delta removed.wav] [--json report.json]
Preview JSON on stdout by default. Use new paths in existing directories.
Mono/stereo WAV 16..192 kHz. Linked float output, unchanged timing.
Delta = input minus output. Listen for lost syllables and lower --max-db
(0..15 dB per band, 0 bypasses) if wanted sounds leak through.
Denoise estimates stationary noise from quiet moments in each band.
For sustained material specify an initial noise-only interval in ms
(>=100, zero selects automatic estimation). Drones may be mistaken for noise.
DeRoom reduces late spectral decay using an assumed room decay time
(100..2000 ms). It can shorten performed releases and cannot separate
early reflections or recover dry sound from dense reverb."#;

struct Options<'a> {
    input: &'a str,
    paths: BTreeMap<&'a str, &'a str>,
    max_db: f64,
    profile: f64,
    rt60: f64,
}
fn parse<'a>(room: bool, args: &'a [String]) -> Result<Options<'a>, String> {
    let mut it = args.iter().map(String::as_str);
    let input = it.next().filter(|x| !x.starts_with('-')).ok_or(HELP)?;
    let mut paths = BTreeMap::new();
    while let Some(k) = it.next() {
        if !matches!(k, "--out" | "--json" | "--delta" | "--max-db")
            && k != if room { "--rt60-ms" } else { "--profile-ms" }
        {
            return Err(format!("unknown option {k}"));
        }
        let v = it
            .next()
            .filter(|x| !x.starts_with("--") && !x.is_empty())
            .ok_or_else(|| format!("missing value for {k}"))?;
        if paths.insert(k, v).is_some() {
            return Err(format!("duplicate {k}"));
        }
    }
    let number = |k: &str, default: f64, min: f64, max: f64| match paths.get(k) {
        None => Ok(default),
        Some(s) => s
            .parse::<f64>()
            .ok()
            .filter(|x| (min..=max).contains(x))
            .ok_or_else(|| format!("{k} must be in {min}..{max}")),
    };
    let max_db = number("--max-db", if room { 5. } else { 8. }, 0., 15.)?;
    let profile = number("--profile-ms", 0., 0., f64::MAX)?;
    if profile > 0. && profile < 100. {
        return Err("profile needs at least 100 ms".into());
    }
    let rt60 = number("--rt60-ms", 450., 100., 2000.)?;
    Ok(Options {
        input,
        paths,
        max_db,
        profile,
        rt60,
    })
}
// Every write uses exclusive creation, including the report. If the last
// path is taken, roll back only files created by this call.
fn save(opts: &Options, audio: &Audio, delta: Option<&Audio>, report: &str) -> Result<(), String> {
    let mut created = vec![];
    let result = (|| {
        if let Some(out) = opts.paths.get("--out") {
            wav::write_new_float(Path::new(out), audio)?;
            created.push(out);
        }
        if let Some(d) = delta {
            let path = opts.paths.get("--delta").unwrap();
            wav::write_new_float(Path::new(path), d)?;
            created.push(path);
        }
        if let Some(path) = opts.paths.get("--json") {
            let mut file = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
            created.push(path);
            writeln!(file, "{report}").map_err(|e| format!("{path}: {e}"))?;
        }
        Ok(())
    })();
    if result.is_err() {
        for path in created {
            let _ = fs::remove_file(path);
        }
    }
    result
}

fn clean(x: &Audio, room: bool, opt: &Options) -> Audio {
    let n = (x.sr as usize / 32).next_power_of_two();
    let hop = n / 4;
    let bins = n / 2 + 1;
    // Narrow groups near the fundamental, wider groups in the sibilance range.
    let mut band = vec![0usize; bins];
    for k in 1..bins {
        let width = if k < 64 {
            3
        } else if k < 160 {
            6
        } else {
            12
        };
        band[k] = band[k - 1] + usize::from(k % width == 0);
    }
    let count = band[bins - 1] + 1;
    let win: Vec<_> = (0..n)
        .map(|i| (std::f64::consts::PI * i as f64 / n as f64).sin())
        .collect();
    let mut plan = RealFftPlanner::<f64>::new();
    let fft = plan.plan_fft_forward(n);
    let inv = plan.plan_fft_inverse(n);
    let mut buf = fft.make_input_vec();
    let mut scratch = vec![Default::default(); fft.get_scratch_len().max(inv.get_scratch_len())];
    let mut spectra = vec![fft.make_output_vec(); x.ch.len()];
    let mut power = vec![0.; count];
    let mut noise = vec![0.; count];
    let mut history = vec![0.; count];
    let mut cut = vec![0.; count];
    let mut y = Audio {
        sr: x.sr,
        ch: vec![vec![0.; x.len()]; x.ch.len()],
    };
    let dt = 1000. * hop as f64 / x.sr as f64;
    let decay = 10f64.powf(-6. * dt / opt.rt60);
    let delay = (40. / dt).round() as usize;
    let projection = decay.powi(delay as i32);
    let mut ring = vec![vec![0.; count]; delay];
    let mut analyze = |end: usize, spectra: &mut Vec<Vec<_>>, power: &mut [f64]| {
        power.fill(0.);
        for (c, s) in x.ch.iter().zip(spectra) {
            for i in 0..n {
                buf[i] = c
                    .get((end + i).wrapping_sub(n))
                    .copied()
                    .unwrap_or_default() as f64
                    * win[i];
            }
            fft.process_with_scratch(&mut buf, s, &mut scratch).unwrap();
            for (z, &b) in s.iter().zip(&band) {
                power[b] += z.norm_sqr();
            }
        }
    };
    if !room {
        // Bound profile storage even for a whole session. Avoid padded frames.
        let stop = if opt.profile > 0. {
            (opt.profile * x.sr as f64 / 1000.) as usize
        } else {
            x.len()
        };
        let mut samples = vec![Vec::new(); count];
        let stride = (stop / hop / 4096 + 1) * hop;
        for end in (n..=stop.max(n)).step_by(stride) {
            analyze(end, &mut spectra, &mut power);
            for b in 0..count {
                samples[b].push(power[b]);
            }
        }
        for (b, v) in samples.iter_mut().enumerate() {
            let idx = if opt.profile > 0. {
                v.len() / 2
            } else {
                v.len() / 10
            };
            noise[b] = *v.select_nth_unstable_by(idx, f64::total_cmp).1
                * if opt.profile > 0. { 1. } else { 1.5 };
        }
    }
    let mut time = inv.make_output_vec();
    let mut work = inv.make_scratch_vec();
    let mut gains = vec![1.; count];
    for (frame, end) in (hop..x.len() + n).step_by(hop).enumerate() {
        analyze(end, &mut spectra, &mut power);
        for b in 0..count {
            let p = power[b];
            let fraction = if room {
                // Delayed peak envelope projected to the current frame at the assumed RT60.
                let old = std::mem::replace(&mut ring[frame % delay][b], p);
                history[b] = (history[b] * decay).max(old * projection);
                let ratio = history[b] / (p + 1e-60);
                ((ratio - 0.5) / 1.5).clamp(0., 1.)
            } else {
                let ratio = p / (noise[b] + 1e-60);
                1. / (1. + (ratio / 4.).powi(2))
            };
            // Restore attacks immediately, ease into attenuation.
            cut[b] = if fraction < cut[b] {
                fraction
            } else {
                cut[b] + 0.35 * (fraction - cut[b])
            };
        }
        for b in 0..count {
            let smooth =
                (cut[b.saturating_sub(1)] + 2. * cut[b] + cut[(b + 1).min(count - 1)]) / 4.;
            // Do not let adjacent noise bands pull down a strong partial.
            let attenuation = if room { smooth } else { smooth.min(cut[b]) };
            gains[b] = 10f64.powf(-opt.max_db * attenuation / 20.);
        }
        for (c, s) in y.ch.iter_mut().zip(&mut spectra) {
            for (z, &b) in s.iter_mut().zip(&band) {
                *z *= gains[b];
            }
            inv.process_with_scratch(s, &mut time, &mut work).unwrap();
            // Four overlapping squared sine windows sum to two.
            for i in n.saturating_sub(end)..n.min(x.len() + n - end) {
                c[end + i - n] += (time[i] * win[i] / (2. * n as f64)) as f32;
            }
        }
    }
    y
}

pub fn run(mode: &str, args: &[String]) -> Result<(), String> {
    if matches!(args,[s] if s=="--help"||s=="-h") {
        println!("{HELP}");
        return Ok(());
    }
    let room = mode == "deroom";
    let opt = parse(room, args)?;
    let mut x = wav::read(Path::new(opt.input))?;
    if !(16000..=192000).contains(&x.sr)
        || x.len() == 0
        || opt.profile > x.seconds() * 1000.
        || x.ch.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("need finite nonempty WAV at 16..192 kHz covering the profile".into());
    }
    let y = if opt.max_db == 0. {
        Audio {
            sr: x.sr,
            ch: x.ch.clone(),
        }
    } else {
        clean(&x, room, &opt)
    };
    let energy = |a: &Audio| {
        a.ch.iter()
            .flatten()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
    };
    let before = energy(&x);
    for (a, b) in x.ch.iter_mut().flatten().zip(y.ch.iter().flatten()) {
        *a -= b;
    }
    if !energy(&x).is_finite() {
        return Err("output overflow".into());
    }
    let relative = |a: &Audio| 10. * ((energy(a) + 1e-90) / (before + 1e-90)).log10();
    let report = json!({
        "ok": true, "mode": mode, "frames": x.len(), "sample_rate": x.sr,
        "max_db": opt.max_db, "profile_ms": (!room).then_some(opt.profile),
        "rt60_ms": room.then_some(opt.rt60), "level_change_db": relative(&y),
        "delta_relative_db": (before > 0. && energy(&x) > 0.).then(|| relative(&x)),
        "output_peak": y.peak()
    })
    .to_string();
    save(
        &opt,
        &y,
        opt.paths.contains_key("--delta").then_some(&x),
        &report,
    )?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn db(a: &[f32], b: &[f32]) -> f64 {
        let power = |x: &[f32]| x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        10. * (power(a) / power(b)).log10()
    }
    fn signal(sr: usize, note: bool) -> Audio {
        let mut seed = 1u32;
        let c: Vec<f32> = (0..sr)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let t = i as f64 / sr as f64;
                let noise = 0.01 * (seed as i32 as f64 / i32::MAX as f64);
                let tone = if note && t > 0.3 && t < 0.7 {
                    0.2 * (t * 440. * std::f64::consts::TAU).sin()
                } else {
                    0.
                };
                (noise + tone) as f32
            })
            .collect();
        Audio {
            sr: sr as u32,
            ch: vec![c.clone(), c],
        }
    }
    #[test]
    fn quiet_floor_and_sustained_note() {
        for sr in [44100, 48000, 96000] {
            let x = signal(sr, true);
            let args = ["x".into()];
            let opt = parse(false, &args).unwrap();
            let y = clean(&x, false, &opt);
            assert_eq!(y.ch[0], y.ch[1]);
            for (r, lo, hi) in [
                (sr / 10..sr / 4, -8.1, -4.),
                (sr * 4 / 10..sr * 6 / 10, -0.3, 0.1),
            ] {
                let change = db(&y.ch[0][r.clone()], &x.ch[0][r]);
                assert!((lo..hi).contains(&change), "{sr} {change}");
            }
        }
    }
    #[test]
    fn room_keeps_attack_and_reduces_decay() {
        let sr = 48000;
        let mut x = signal(sr, false);
        x.ch.truncate(1);
        for (i, v) in x.ch[0].iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *v = if t < 0.1 {
                0.
            } else if t < 0.2 {
                *v
            } else {
                *v * 0.35 * 10f32.powf(-3. * (t - 0.2) / 0.45)
            };
        }
        let y = clean(&x, true, &parse(true, &["x".into()]).unwrap());
        let change = |r: std::ops::Range<usize>| db(&y.ch[0][r.clone()], &x.ch[0][r]);
        assert!(change(4800..6600) > -0.3);
        let tail = change(12000..18000);
        assert!(tail < -2., "{tail}");
    }
    #[test]
    fn reconstruction_including_edges() {
        let mut x = signal(48000, true);
        let args = ["x".into(), "--max-db".into(), "0".into()];
        let opt = parse(false, &args).unwrap();
        for len in [47973, 75, 1] {
            for c in &mut x.ch {
                c.truncate(len);
            }
            let y = clean(&x, false, &opt);
            for (a, b) in x.ch.iter().flatten().zip(y.ch.iter().flatten()) {
                assert!((a - b).abs() < 1e-7);
            }
        }
    }
}
