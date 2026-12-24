//! Absolute project-time curves. Resolve targets before loading audio.
use super::*;
use std::collections::BTreeMap;

pub type Curves = BTreeMap<String, Vec<(f64, f64)>>;

pub(super) fn parse_curve(curves: &mut Curves, words: &[String]) -> Result<(), String> {
    if words.len() < 3 {
        return Err("auto <target> <seconds>:<value> ...".into());
    }
    let target = &words[1];
    if curves.contains_key(target) {
        return Err(format!("duplicate automation for {target}"));
    }
    let mut points = Vec::new();
    for word in &words[2..] {
        let (time, raw) = word.split_once(':').ok_or_else(|| format!("expected seconds:value, got {word}"))?;
        let time = time.parse::<f64>().map_err(|_| format!("invalid time {time}"))?;
        if !time.is_finite() || time < 0.0 || points.last().is_some_and(|&(prev, _)| time <= prev) {
            return Err("automation times must be finite, non-negative and strictly increasing".into());
        }
        points.push((time, number(raw, target)?));
    }
    curves.insert(target.clone(), points);
    Ok(())
}

pub(super) fn at(points: &[(f64, f64)], time: f64) -> f64 {
    let i = points.partition_point(|&(t, _)| t <= time);
    if i == 0 {
        return points[0].1;
    }
    let (t, a) = points[i - 1];
    match points.get(i) {
        None => a,
        Some(&(end, b)) => a + (b - a) * ((time - t) / (end - t)),
    }
}

pub(super) struct Fx<'a> {
    slot: usize,
    param: usize,
    points: &'a [(f64, f64)],
    delay: usize,
}

pub(super) fn resolve<'a>(track: &'a Track, session: &mut Session) -> Result<Vec<Fx<'a>>, String> {
    let mut fx = Vec::new();
    for (target, points) in &track.automation {
        let range = match target.split_once('.') {
            None if target == "fader" => (-150., 24.),
            None if target == "pan" && track.name != "master" => (-100., 100.),
            Some((kind @ ("send" | "key"), dest)) => {
                if !track.sends.iter().any(|s| s.to == dest && s.key == (kind == "key")) {
                    return Err(format!("no matching route for auto {target}"));
                }
                (-150., 24.)
            }
            Some((name, id)) => {
                let status = session.handle(&json!({"cmd":"status"}));
                let slot = status["slots"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .position(|s| s["name"] == name)
                    .ok_or_else(|| format!("unknown automation slot {name}"))?;
                let (param, spec) = session
                    .specs(slot)
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.id == id)
                    .ok_or_else(|| format!("unknown parameter {target}"))?;
                // Keep delay lengths, algorithm selectors and topology fixed throughout a render.
                // Only parameters the module glides (no click on a change) are listed.
                let module = session.info(slot).id;
                let band = id.split_once('.').map(|(_, leaf)| leaf);
                if !matches!(spec.kind, pult_core::Kind::Float { .. })
                    || !(matches!(id, "mix" | "gain" | "thr" | "makeup" | "drive" | "ratio" | "knee" | "link")
                        || (module == "delay" && matches!(id, "feedback" | "wet" | "balance" | "width" | "cross"))
                        || (module == "eq" && (id == "out" || matches!(band, Some("freq" | "gain" | "q"))))
                        || (module == "stereo" && matches!(id, "mid" | "side" | "width"))
                        || (module == "transient" && matches!(id, "attack" | "sustain")))
                {
                    return Err(format!("unsupported automation target {target}"));
                }
                fx.push(Fx {
                    slot,
                    param,
                    points,
                    delay: 0,
                });
                (spec.min(), spec.max())
            }
            None => return Err(format!("unknown automation target {target}")),
        };
        for &(_, v) in points {
            if !(range.0..=range.1).contains(&v) {
                return Err(format!("auto {target}: {v} outside {}..{}", range.0, range.1));
            }
        }
    }
    // Initialize smoothing at the first point before prepare().
    for lane in &fx {
        session.set_value(lane.slot, lane.param, lane.points[0].1);
    }
    Ok(fx)
}

// Each slot follows its input clock, including compensation for earlier slots.
pub(super) fn align(session: &mut Session, fx: &mut [Fx]) {
    if fx.is_empty() {
        return;
    }
    let status = session.handle(&json!({"cmd":"status"}));
    for lane in fx {
        lane.delay = status["slots"].as_array().unwrap()[..lane.slot]
            .iter()
            .map(|s| s["latency"].as_u64().unwrap() as usize)
            .sum();
    }
}

// Coalesce consecutive samples that snap to the same host parameter value.
pub(super) fn run_end(session: &mut Session, fx: &[Fx], start: usize, end: usize) -> usize {
    let sr = session.sample_rate();
    let value = |lane: &Fx, i: usize| at(lane.points, i.saturating_sub(lane.delay) as f64 / sr);
    for lane in fx {
        session.set_value(lane.slot, lane.param, value(lane, start));
    }
    if fx.is_empty() {
        return end;
    }
    (start + 1..end)
        .find(|&i| {
            fx.iter().any(|lane| {
                let spec = &session.specs(lane.slot)[lane.param];
                spec.quantize(value(lane, i)) != session.value(lane.slot, lane.param)
            })
        })
        .unwrap_or(end)
}

/// What multiplies a track's fader besides its own value: the VCAs it follows (static gain or
/// their fader curve) and its side of a blend. It acts wherever the fader acts: the track's
/// output and its post-fader sends, not its pre-fader sends.
pub(super) struct Scale<'a> {
    pub vcas: Vec<(f64, Option<&'a Vec<(f64, f64)>>)>,
    pub blend: Option<(&'a blend::Law, bool, f64, Option<&'a Vec<(f64, f64)>>)>,
}

impl Scale<'_> {
    fn at(&self, time: f64) -> f64 {
        let mut g = 1.0;
        for &(gain, curve) in &self.vcas {
            g *= curve.map_or(gain, |c| db_gain(at(c, time)));
        }
        if let Some((law, is_b, value, curve)) = self.blend {
            let (ga, gb) = law.gains(curve.map_or(value, |c| at(c, time)));
            g *= if is_b { gb } else { ga };
        }
        g
    }

    fn fixed(&self) -> bool {
        self.vcas.iter().all(|v| v.1.is_none()) && self.blend.map_or(true, |b| b.3.is_none())
    }

    /// The gain now (static faders and values; the first point of a curve).
    pub fn now(&self) -> f64 {
        self.at(0.0)
    }
}

pub(super) struct Route<'a> {
    rate: f64,
    fader: f64,
    pan: f64,
    volume: Option<&'a Vec<(f64, f64)>>,
    balance: Option<&'a Vec<(f64, f64)>>,
    send: f64,
    level: Option<&'a Vec<(f64, f64)>>,
    /// None: nothing scales the fader (or a pre-fader send)
    scale: Option<&'a Scale<'a>>,
}

impl Route<'_> {
    pub(super) fn gains(&self, i: usize) -> (f64, f64) {
        let time = i as f64 / self.rate;
        let mut fader = self.volume.map_or(self.fader, |v| db_gain(at(v, time)));
        if let Some(s) = self.scale {
            fader *= s.at(time);
        }
        let (l, r) = pan_gains(self.balance.map_or(self.pan, |v| at(v, time)));
        let g = self.level.map_or(self.send, |v| db_gain(at(v, time)));
        (g * (fader * l), g * (fader * r))
    }

    pub(super) fn fixed(&self) -> bool {
        self.volume.is_none() && self.balance.is_none() && self.level.is_none() && self.scale.map_or(true, Scale::fixed)
    }

    pub(super) fn add(&self, io: &[Vec<f32>], acc: &mut Option<Stereo64>) {
        let n = io[0].len();
        if self.fixed() {
            return add_into(acc, n, io, self.gains(0));
        }
        let acc = acc.get_or_insert_with(|| [vec![0.; n], vec![0.; n]]);
        for i in 0..n {
            let (l, r) = self.gains(i);
            acc[0][i] += io[0][i] as f64 * l;
            acc[1][i] += io[1][i] as f64 * r;
        }
    }
}

/// What follows a track's chain on its way out: its fader (and curve), what scales the fader
/// (VCAs, blend), its pan (and curve).
pub(super) fn post<'a>(t: &'a Track, rate: f64, scale: Option<&'a Scale<'a>>) -> Route<'a> {
    Route {
        rate,
        fader: db_gain(t.fader_db),
        pan: t.pan,
        volume: t.automation.get("fader"),
        balance: t.automation.get("pan"),
        send: 1.,
        level: None,
        scale,
    }
}

pub(super) fn route(t: &Track, rate: f64, io: &mut [Vec<f32>], scale: Option<&Scale>, mut add: impl FnMut(Option<&Send>, &Route, &[Vec<f32>])) {
    let post = post(t, rate, scale);
    for s in &t.sends {
        let kind = if s.key { "key" } else { "send" };
        let level = t.automation.get(&format!("{kind}.{}", s.to));
        let mut route = Route {
            send: db_gain(s.db),
            level,
            ..post
        };
        if s.pre {
            route.volume = None;
            route.balance = None;
            route.fader = 1.;
            route.pan = 0.;
            route.scale = None;
        }
        add(Some(s), &route, io);
    }
    add(None, &post, io);
    let fixed = post.fixed().then(|| post.gains(0));
    // Saved tracks and meters use the same post-fader gains as the master and stems.
    for i in 0..io[0].len() {
        let (l, r) = fixed.unwrap_or_else(|| post.gains(i));
        io[0][i] = (io[0][i] as f64 * l) as f32;
        io[1][i] = (io[1][i] as f64 * r) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pult_registry::FACTORY;

    #[test]
    fn fx_follows_slot_input_across_block_sizes() {
        let text = "track a file=a.wav
                    limiter lookahead=3
                    comp as=trim style=clean ratio=1
                    auto trim.makeup 0:0 0.02:6 0.05:-3";
        let mix = parse(text, &(FACTORY.ids)(), Path::new("."), &|_| unreachable!()).unwrap();
        let run = |mix: &Mix, block| {
            let (mut session, mut fx) = resolved_chain(&mix.tracks[0], FACTORY).unwrap();
            session.prepare(48000., 2);
            let mut io = vec![vec![0.01; 4096]; 2];
            process_curves(&mut session, &mut io, None, &mut fx, block);
            io
        };
        let audio = run(&mix, 1);
        for block in [17, 256, 1023, 8192] {
            assert_eq!(audio, run(&mix, block));
        }
        let direct = parse(
            &text.replace("limiter lookahead=3", ""),
            &(FACTORY.ids)(),
            Path::new("."),
            &|_| unreachable!(),
        )
        .unwrap();
        assert_eq!(audio, run(&direct, 256));
        assert!(audio[0][960] > audio[0][0]);
        assert!(audio[0][4095] < audio[0][0]);
    }
}
