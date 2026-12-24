//! Two aligned stems, one linked ride, spectral space in the bed and a
//! bounded fader correction. Keep all audio in memory, including previews.
use crate::{
    check, ride, unmask,
    wav::{self, Audio},
};
use pult_dsp::{lufs::LufsMeter, util::round_to};
use pult_registry::FACTORY;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const HELP: &str = r#"pult automix --focus part.wav --bed rest.wav [--plan | --out new.wav | --project new-dir]
             [--json new.json]
             [--target LU] [--max-trim dB] [--ceiling dBTP]
             [--amount percent] [--max-db dB] [--window seconds] [--curve]
             [--depth dB] [--mid] [--low Hz] [--high Hz] [--attack ms] [--release ms]

Supply aligned pre-master WAVs of equal length and rate. Mono plays on
both sides as in pult mix. Use a separate bed without the focus in it.
Default or --plan: render and remeasure in memory. --out creates a new
stereo float WAV. JSON on stdout, optional copy to a new file with --json.

--project instead saves mix.wav, report.json, the processed focus.wav
and bed.wav before faders and an editable automix.mix in a new directory.
Run pult mix on that session to replay or change the faders.

1. Ride the focus around its own median (40%, +/-2 dB, 1.6 s).
   --curve includes the 100 ms automation points. --amount 0 bypasses it.
2. Unmask the bed keyed by the ridden focus (2 dB maximum, --depth 0
   bypasses). See pult help ride and pult help unmask for the controls.
3. --target sets median focus minus bed in LU (-40..40). Default: keep
   the original balance. The focus fader corrects the residual after both
   stages by at most --max-trim (0..24, default 6 dB). Measurements use
   the same active 400 ms windows throughout. No overlap: no correction.
4. Lower the master only if necessary to meet --ceiling (-24..0, default
   -1 dBTP). Recheck the final sum. No compression or loudness boost.

  pult automix --focus lead.wav --bed band.wav --plan
  pult automix --focus bass.wav --bed rest.wav --target -4 --low 40 --high 300 --out draft.wav"#;

struct Options<'a> {
    focus: &'a str,
    bed: &'a str,
    project: Option<&'a str>,
    out: Option<PathBuf>,
    json: Option<&'a str>,
    target: Option<f64>,
    max_trim: f64,
    ceiling: f64,
    ride: Vec<String>,
    unmask: Vec<String>,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut values = BTreeMap::new();
        let mut args = args.iter().map(String::as_str);
        while let Some(k) = args.next() {
            let v = match k {
                "--plan" | "--curve" | "--mid" => "",
                "--focus" | "--bed" | "--out" | "--project" | "--json" | "--target"
                | "--max-trim" | "--ceiling" | "--amount" | "--max-db" | "--window" | "--depth"
                | "--low" | "--high" | "--attack" | "--release" => args
                    .next()
                    .filter(|v| !v.is_empty() && !v.starts_with("--"))
                    .ok_or_else(|| format!("{k} needs a value"))?,
                _ => return Err(format!("unknown automix option {k}")),
            };
            if values.insert(k, v).is_some() {
                return Err(format!("duplicate {k}"));
            }
        }
        let get = |key: &str| values.get(key).copied();
        let focus = get("--focus").ok_or("automix requires --focus")?;
        let bed = get("--bed").ok_or("automix requires --bed")?;
        let project = get("--project");
        if project.is_some() && (get("--out").is_some() || get("--json").is_some()) {
            return Err("--project already includes the output WAV and JSON".into());
        }
        let out = project
            .map(|p| Path::new(p).join("mix.wav"))
            .or_else(|| get("--out").map(PathBuf::from));
        if out.is_some() && get("--plan").is_some() {
            return Err("choose --plan, --out or --project".into());
        }
        let number = |key: &str, lo: f64, hi: f64| {
            get(key)
                .map(|s| {
                    s.parse::<f64>()
                        .ok()
                        .filter(|v| (lo..=hi).contains(v))
                        .ok_or_else(|| format!("{key} must be in {lo}..{hi}"))
                })
                .transpose()
        };
        // Only pass the options each stage owns. In particular, --target
        // is a static mix decision, never part of the time-varying ride.
        let stage = |keys: &[&str], defaults: &[(&str, &str)]| {
            let mut args = vec!["--focus".into(), focus.into(), "--bed".into(), bed.into()];
            for &key in keys {
                if let Some(v) = get(key) {
                    args.push(key.into());
                    if !v.is_empty() {
                        args.push(v.into())
                    }
                }
            }
            for &(k, default) in defaults {
                args.extend([k.into(), get(k).unwrap_or(default).into()]);
            }
            args
        };
        Ok(Self {
            focus,
            bed,
            project,
            out,
            json: get("--json"),
            target: number("--target", -40., 40.)?,
            max_trim: number("--max-trim", 0., 24.)?.unwrap_or(6.),
            ceiling: number("--ceiling", -24., 0.)?.unwrap_or(-1.),
            ride: stage(
                &["--window", "--curve"],
                &[("--amount", "40"), ("--max-db", "2")],
            ),
            unmask: stage(
                &["--mid", "--low", "--high", "--attack", "--release"],
                &[("--depth", "2")],
            ),
        })
    }
}

fn read(path: &str) -> Result<Audio, String> {
    let mut audio = wav::read(Path::new(path))?;
    if audio.len() == 0
        || !(8000..=384000).contains(&audio.sr)
        || audio.sr % 10 != 0
        || audio.ch.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(format!(
            "{path}: need nonempty finite audio at 8000..384000 Hz divisible by 10"
        ));
    }
    // Ride and Check count the energy of each channel. Match the mixer's
    // dual-mono convention before measuring, especially with a stereo bed.
    if audio.ch.len() == 1 {
        audio.ch.push(audio.ch[0].clone());
    }
    Ok(audio)
}

// Fixed file slots keep arbitrary input paths out of the session language.
fn session(fader: f64, master: f64) -> String {
    format!(
        "track focus file=focus.wav fader={fader}\ntrack bed file=bed.wav\nmaster fader={master}\n"
    )
}

// Ask the mixer for the post-fader focus once, so the reported balance
// can be measured on the actual f32 output. The bed fader is always at unity.
fn mix(
    focus: &Audio,
    bed: &Audio,
    fader: f64,
    master: f64,
    save_focus: bool,
) -> Result<(Audio, Option<Audio>), String> {
    let mut mix = pult_mix::parse(
        &session(fader, master),
        &(FACTORY.ids)(),
        Path::new(""),
        &|_| Err("unexpected chain file".into()),
    )?;
    if save_focus {
        mix.save.push("focus".into());
    }
    let result = pult_mix::render(&mix, FACTORY, &mut |path| {
        let a = match path.to_str() {
            Some("focus.wav") => focus,
            Some("bed.wav") => bed,
            _ => return Err(format!("unexpected track file {}", path.display())),
        };
        Ok(pult_mix::Audio {
            sr: a.sr,
            ch: a.ch.clone(),
        })
    })?;
    let audio = Audio {
        sr: result.sr,
        ch: result.master,
    };
    if audio.ch.iter().flatten().any(|v| !v.is_finite()) {
        return Err("sum exceeds float range".into());
    }
    let saved = result
        .tracks
        .into_iter()
        .next()
        .map(|(_, ch)| Audio { sr: result.sr, ch });
    Ok((audio, saved))
}

fn balance(focus: &Audio, bed: &Audio, ids: &[usize]) -> Vec<f64> {
    let timeline = |a: &Audio| LufsMeter::momentary_timeline(&a.ch, a.sr as f64).1;
    let (f, b) = (timeline(focus), timeline(bed));
    check::sorted(ids.iter().map(|&i| f[i] - b[i]))
}

struct Render {
    mix: Audio,
    focus: Audio,
    bed: Audio,
    report: Value,
}

fn render(opts: &Options) -> Result<Render, String> {
    let focus = read(opts.focus)?;
    let mut bed = read(opts.bed)?;
    if focus.sr != bed.sr || focus.len() != bed.len() {
        return Err("focus and bed must have identical sample rates and lengths".into());
    }
    let before = check::master(&mix(&focus, &bed, 0., 0., false)?.0);
    let (focus, ride, ids) = ride::in_memory(focus, &bed, &opts.ride)?;
    let original = &ride["sections"][0]["before_lu"];
    let target = opts.target.or_else(|| original["p50"].as_f64());
    let unmask = unmask::in_memory(&focus, &mut bed, &opts.unmask)?;
    let levels = balance(&focus, &bed, &ids);
    let measured = check::quantile(&levels, 0.5);
    let requested = target.zip(measured).map(|(t, m)| t - m);
    let mut notes = vec![];
    let fader = match requested {
        None => {
            notes.push("No shared active 400 ms windows. Focus fader left at unity.");
            0.
        }
        Some(g) => {
            if round_to(g.abs(), 3) > opts.max_trim {
                notes.push("Focus trim reached its bound. Inspect the remaining balance error.");
            }
            round_to(g, 3).clamp(-opts.max_trim, opts.max_trim)
        }
    };
    let (mut audio, saved) = mix(&focus, &bed, fader, 0., true)?;
    let adjusted = balance(&saved.ok_or("missing focus output")?, &bed, &ids);
    let peak = check::true_peak(&audio);
    let mut master = 0.;
    if peak > opts.ceiling {
        // Leave 0.01 dB for the f32 round trip, then check the new render.
        master = round_to(opts.ceiling - peak - 0.01, 3);
        drop(audio);
        audio = mix(&focus, &bed, fader, master, false)?.0;
    }
    let after = check::master(&audio);
    if !after["true_peak_dbtp"]
        .as_f64()
        .is_some_and(|v| v <= opts.ceiling)
    {
        return Err("master did not pass the final true peak check".into());
    }
    let report = json!({
        "focus":opts.focus, "bed":opts.bed, "out":opts.out,
        "sample_rate_hz":audio.sr,"frames":audio.len(),"active_windows":ids.len(),
        "balance_window_ms":400,
        "plan":{
            "ride":ride, "unmask":unmask,
            "balance":{"target_lu":target,"source":if opts.target.is_some() {"explicit"} else {"input"},
                "measured_lu":measured, "requested_db":requested,
                "max_trim_db":opts.max_trim, "focus_fader_db":fader},
            "headroom":{"ceiling_dbtp":opts.ceiling,"pre_trim_dbtp":peak,"master_fader_db":master},
            "session":session(fader,master)
        },
        "before":{"focus_minus_bed_lu":original,"mix":before},
        "after":{"focus_minus_bed_lu":ride::stats(&adjusted),"mix":after},
        "notes":notes
    });
    Ok(Render {
        mix: audio,
        focus,
        bed,
        report,
    })
}

// Record ownership only after exclusive creation. This also handles paths
// that alias each other through a symlink or a case-insensitive volume.
fn write(opts: &Options, render: &Render, text: &str) -> Result<(), String> {
    let mut written = Vec::new();
    let project = opts.project.map(Path::new);
    if let Some(dir) = project {
        fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let save = |path: &Path, content: &str, written: &mut Vec<PathBuf>| {
        let mut f = fs::File::create_new(path).map_err(|e| format!("{}: {e}", path.display()))?;
        written.push(path.to_owned());
        f.write_all(content.as_bytes())
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let result = (|| {
        if let Some(dir) = project {
            let session = render.report["plan"]["session"]
                .as_str()
                .ok_or("missing mix session")?;
            save(&dir.join("automix.mix"), session, &mut written)?;
            save(&dir.join("report.json"), text, &mut written)?;
            for (file, audio) in [("focus.wav", &render.focus), ("bed.wav", &render.bed)] {
                let path = dir.join(file);
                wav::write_new_float(&path, audio)?;
                written.push(path);
            }
        }
        if let Some(file) = opts.json {
            save(Path::new(file), text, &mut written)?;
        }
        if let Some(path) = &opts.out {
            wav::write_new_float(path, &render.mix)?;
        }
        Ok(())
    })();
    if result.is_err() {
        for file in written {
            let _ = fs::remove_file(file);
        }
        if let Some(dir) = project {
            let _ = fs::remove_dir(dir);
        }
    }
    result
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args,[v] if v=="--help"||v=="-h") {
        println!("{HELP}");
        return Ok(());
    }
    let opts = Options::parse(args)?;
    let render = render(&opts)?;
    let text = serde_json::to_string_pretty(&render.report).unwrap() + "\n";
    write(&opts, &render, &text)?;
    print!("{text}");
    Ok(())
}
