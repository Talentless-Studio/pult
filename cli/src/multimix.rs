//! Compile a role balance into an ordinary pult-mix session.
use crate::wav;
use pult_core::meter::{IoMeter, Levels};
use pult_registry::FACTORY;
use std::{collections::BTreeMap, fs, path::Path};

pub const HELP: &str = "pult multimix --track NAME ROLE WAV [--gain DB] [--pan PERCENT] [--group BUS] [--send DB] ...
  Repeat --track for each aligned mono/stereo WAV (same rate). Options modify the preceding track.
  Roles: lead, backing, drums, bass, music, fx, raw (unity). Gain trims the suggested fader.
  Each group is a VCA (vca_<group>): it moves its tracks' faders and their room sends together.
  --bus GROUP DB sets that VCA's fader. Sends feed one shared room after the track fader:
  EQ in (low cut 200 Hz, high cut 5.6 kHz) -> reverb 100 % wet -> EQ out (low cut 300 Hz,
  high cut 8 kHz).
  --target LUFS (default -18)  --ceiling DBTP (default -1, takes priority)
  --flat skips role normalization. Without --out, print the measured plan only.
  --out NEW_DIR writes session.mix, plan.txt and master.wav (stereo float).
Example: pult multimix --track vox lead lead.wav --send -16 --track band music band.wav --out take1";

/// The shared room: what goes in is cut below 200 Hz and above 5.6 kHz (no boom, no sibilants or
/// cymbal hash splashing through the tail; Zilkov cuts the top on the reverb's INPUT), the reverb
/// is 100 % wet, the return gets the low cut / high cut the reverb used to have built in.
const ROOM: &str = "track room
  eq as=room_in b1: on=on shape=lowcut freq=200 slope=24 b2: on=on shape=highcut freq=5600 slope=12
  reverb decay=1.1 mix=100
  eq as=room_out b1: on=on shape=lowcut freq=300 slope=24 b2: on=on shape=highcut freq=8000 slope=12
";

struct Track<'a> {
    name: &'a str,
    role: &'a str,
    file: String,
    group: &'a str,
    target: Option<f64>,
    trim: f64,
    pan: f64,
    send: Option<f64>,
}

fn measure(a: &mut [Vec<f32>], sr: u32) -> Result<Levels, String> {
    if a[0].is_empty() || a.iter().flatten().any(|v| !v.is_finite()) {
        return Err("empty or non-finite audio".into());
    }
    let mut meter = IoMeter::new(sr as f64, a.len());
    meter.push_block(&a.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>());
    Ok(meter.levels())
}

fn number(s: &str, min: f64, max: f64) -> Result<f64, String> {
    s.parse()
        .ok()
        .filter(|v| (min..=max).contains(v))
        .ok_or_else(|| format!("expected {min}..{max}, got {s}"))
}
fn id(s: &str) -> Result<&str, String> {
    if s.starts_with(|c: char| c.is_ascii_alphabetic())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
    {
        Ok(s)
    } else {
        Err(format!("invalid name: {s}"))
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut tracks: Vec<Track> = vec![];
    let mut buses = BTreeMap::new();
    let (mut target, mut ceiling, mut flat, mut out) = (-18., -1., false, None);
    let mut it = args.iter().map(String::as_str);
    while let Some(k) = it.next() {
        let mut next = || it.next().ok_or_else(|| format!("missing argument for {k}"));
        match k {
            "--out" => out = Some(Path::new(next()?)),
            "--flat" => flat = true,
            "--target" => target = number(next()?, -60., 0.)?,
            "--ceiling" => ceiling = number(next()?, -30., 0.)?,
            "--bus" => {
                let bus = id(next()?)?;
                buses.insert(bus, number(next()?, -150., 24.)?);
            }
            "--track" => {
                let name = id(next()?)?;
                let role = next()?;
                let (group, level) = match role {
                    "lead" => ("voices", Some(-22.)),
                    "backing" => ("voices", Some(-29.)),
                    "drums" => ("rhythm", Some(-23.)),
                    "bass" => ("rhythm", Some(-25.)),
                    "music" => ("band", Some(-24.)),
                    "fx" => ("effects", Some(-31.)),
                    "raw" => ("sources", None),
                    _ => return Err(format!("unknown role {role}")),
                };
                let path = next()?;
                let file = fs::canonicalize(path)
                    .map_err(|e| format!("{path}: {e}"))?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| "non-UTF8 path")?;
                if file.contains(['"', '\n', '\r']) {
                    return Err("path cannot be quoted in .mix".into());
                }
                tracks.push(Track {
                    name,
                    role,
                    file,
                    group,
                    target: level,
                    trim: 0.,
                    pan: 0.,
                    send: None,
                });
            }
            "--gain" | "--pan" | "--group" | "--send" => {
                let t = tracks.last_mut().ok_or("put track options after --track")?;
                match k {
                    "--gain" => t.trim = number(next()?, -150., 24.)?,
                    "--pan" => t.pan = number(next()?, -100., 100.)?,
                    "--group" => t.group = id(next()?)?,
                    _ => t.send = Some(number(next()?, -150., 24.)?),
                }
            }
            _ => return Err(format!("unknown option {k}\n{HELP}")),
        }
    }
    if tracks.len() < 2 {
        return Err(HELP.into());
    }
    if buses.keys().any(|b| !tracks.iter().any(|t| t.group == *b)) {
        return Err("unused --bus (check --group)".into());
    }
    let wet = tracks.iter().any(|t| t.send.is_some());
    let mut session = String::new();
    let mut rate = None;
    for t in tracks {
        let mut a = wav::read(Path::new(&t.file))?;
        if !(8000..=384000).contains(&a.sr) {
            return Err(format!("{}: unsupported rate {}", t.name, a.sr));
        }
        if *rate.get_or_insert(a.sr) != a.sr {
            return Err(format!("{}: sample rate mismatch", t.name));
        }
        if a.ch.len() == 1 {
            a.ch.push(a.ch[0].clone())
        }
        let l = measure(&mut a.ch, a.sr).map_err(|e| format!("{}: {e}", t.name))?;
        if l.true_peak <= -199. {
            return Err(format!("{}: silent input", t.name));
        }
        let auto = match t.target {
            Some(goal) if !flat && l.lufs > -199. => (goal - l.lufs).clamp(-36., 12.),
            _ => 0.,
        };
        buses.entry(t.group).or_insert(0.);
        session += &format!(
            "# {} input {:.2} LUFS, auto {auto:+.2} dB, trim {:+} dB\n",
            t.role, l.lufs, t.trim
        );
        session += &format!(
            "track {} file=\"{}\" fader={:.4} pan={} vca=vca_{}\n",
            t.name,
            t.file,
            auto + t.trim,
            t.pan,
            t.group
        );
        if let Some(db) = t.send {
            session += &format!("  send room {db}\n")
        }
    }
    // a group is a VCA, not a bus: a bus fader comes after the room sends and would leave the
    // group's reverb behind when pulled down; the VCA moves each track's fader and its send
    for (bus, db) in buses {
        session += &format!("vca vca_{bus} fader={db}\n")
    }
    if wet {
        session += ROOM;
        session += "tail 3\n";
    }
    let render = |text: &str| {
        let mix = pult_mix::parse(text, &(FACTORY.ids)(), Path::new("."), &|_| {
            Err("unexpected include".into())
        })?;
        let mut r = pult_mix::render_with_threads(
            &mix,
            FACTORY,
            &mut |p| wav::read(p).map(|a| pult_mix::Audio { sr: a.sr, ch: a.ch }),
            2,
        )?;
        let levels = measure(&mut r.master, r.sr)?;
        Ok::<_, String>((
            wav::Audio {
                sr: r.sr,
                ch: r.master,
            },
            levels,
        ))
    };
    let (draft, l) = render(&session)?;
    drop(draft);
    if l.true_peak <= -199. {
        return Err("silent master".into());
    }
    let desired = if l.lufs > -199. { target - l.lufs } else { 0. };
    let gain = desired.min(24.).min(ceiling - l.true_peak - 0.01);
    session += &format!("master fader={gain:.6}\n");
    let (audio, m) = render(&session)?;
    if m.true_peak > ceiling || m.peak > ceiling {
        return Err("master exceeds ceiling".into());
    }
    let plan = format!("{session}\nTarget {target} LUFS, ceiling {ceiling} dBTP\nBefore master: {:.2} LUFS, {:.2} dBTP\nMaster: {:.2} LUFS, {:.2} dBFS, {:.2} dBTP (PASS)\n",l.lufs,l.true_peak,m.lufs,m.peak,m.true_peak);
    if let Some(dir) = out {
        fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let write = |name: &str, data: &str| {
            fs::write(dir.join(name), data).map_err(|e| format!("{name}: {e}"))
        };
        write("session.mix", &session)?;
        write("plan.txt", &plan)?;
        wav::write_new_float(&dir.join("master.wav"), &audio)?;
    }
    print!("{plan}");
    Ok(())
}
