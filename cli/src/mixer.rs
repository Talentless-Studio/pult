//! `pult mix`: a mix session file to a master, stems and reports (the engine is `pult-mix`).
use crate::wav;
use pult_registry::FACTORY;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: pult mix <session.mix> <out.wav> [--set <key>=<value>]... [--save <track>]... [--lead <track>] [--bits 24|16]   |   pult mix <session.mix> --plan [--set ...]   (`pult help mix`)";

fn num(v: &Value) -> String {
    match v.as_f64() {
        Some(x) if x > -199.0 => format!("{x:.1}"),
        _ => "-".into(),
    }
}

/// The mono fold of a page entry: its drop, and its balance change against the lead (`!` = flagged).
fn fold_cells(f: &Value) -> (String, String) {
    let drop = num(&f["drop_db"]);
    let against = if f["lead"] == json!(true) {
        "lead".to_string()
    } else {
        match f["change_db"].as_f64() {
            Some(c) => format!("{c:+.1}{}", if f["flag"] == json!(true) { " !" } else { "" }),
            None => "-".into(),
        }
    };
    (if f.is_object() { drop } else { "-".into() }, against)
}

/// The page `mix.json` holds, as a table.
fn print_page(page: &Value) {
    println!("{:<12} {:>8} {:>8} {:>8} {:>6} {:>5} {:>7}   chain", "track", "in LUFS", "out LUFS", "peak dBTP", "crest", "fold", "vs lead");
    for t in page["tracks"].as_array().into_iter().flatten() {
        if t["muted"] == json!(true) {
            println!("{:<12} muted", t["track"].as_str().unwrap_or(""));
            continue;
        }
        let chain: Vec<String> = t["chain"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| {
                let mut text = s["name"].as_str().unwrap_or("").to_string();
                if let Some(gr) = s.get("gain_reduction") {
                    text.push_str(&format!(" -{} dB (max {}, {}%)", num(&gr["median_db"]), num(&gr["max_db"]), num(&gr["active_pct"])));
                } else if let Some(x) = s["lufs_change"].as_f64() {
                    text.push_str(&format!(" {x:+.1} LU"));
                }
                if s["key"] == json!("missing") {
                    text.push_str(" KEY MISSING");
                } else if s["key"] == json!("ext") {
                    text.push_str(" keyed");
                }
                text
            })
            .collect();
        let (drop, against) = fold_cells(&t["fold"]);
        let against = if t["track"] == json!("master") { String::new() } else { against };
        println!("{:<12} {:>8} {:>8} {:>8} {:>6} {:>5} {:>7}   {}", t["track"].as_str().unwrap_or(""), num(&t["in_lufs"]), num(&t["out_lufs"]), num(&t["true_peak_db"]), num(&t["crest_db"]), drop, against, chain.join(" | "));
    }
    for (name, l) in page["stems"].as_object().into_iter().flatten() {
        println!("stem {:<7} {:>8} {:>8} {:>8} {:>6} {:>5}", name, "", num(&l["lufs"]), num(&l["true_peak_db"]), num(&l["crest_db"]), fold_cells(&l["fold"]).0);
    }
    let f = &page["fold"];
    if let Some(rule) = f["lead_rule"].as_str() {
        println!(
            "mono fold: fold = its drop in mono (dB); vs lead = how its balance against the lead moves in mono (dB), ! = past {} dB (a NOTE gives the width). Lead: {}",
            num(&f["flag_db"]),
            f["lead"].as_str().map_or(format!("none ({rule})"), |l| format!("{l} ({rule})")),
        );
    }
    for n in page["notes"].as_array().into_iter().flatten() {
        println!("NOTE: {}", n.as_str().unwrap_or(""));
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<&String> = Vec::new();
    let mut sets: Vec<(String, String)> = Vec::new();
    let (mut bits, mut plan_only) = (32u16, false);
    let mut saves: Vec<String> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--set" => {
                let kv = it.next().ok_or("--set needs <key>=<value>")?;
                let (k, v) = kv.split_once('=').ok_or_else(|| format!("--set {kv}: expected <key>=<value>"))?;
                sets.push((k.to_string(), v.to_string()));
            }
            "--bits" => bits = it.next().and_then(|b| b.parse().ok()).filter(|b| matches!(b, 16 | 24 | 32)).ok_or("--bits takes 16, 24 or 32")?,
            "--plan" => plan_only = true,
            "--save" => saves.push(it.next().ok_or("--save needs a track name")?.clone()),
            "--lead" => sets.push(("lead".to_string(), it.next().ok_or("--lead needs a track name")?.clone())),
            other if other.starts_with("--") => return Err(format!("{other}: unknown option. {USAGE}")),
            _ => positional.push(a),
        }
    }
    let session_path = Path::new(positional.first().ok_or(USAGE)?.as_str());
    let text = std::fs::read_to_string(session_path).map_err(|e| format!("{}: {e}", session_path.display()))?;
    // paths in the file are relative to it
    let base: PathBuf = std::fs::canonicalize(session_path).ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."));
    let ids = (FACTORY.ids)();
    let mut mix = pult_mix::parse(&text, &ids, &base, &|p| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display())))?;
    for (k, v) in &sets {
        mix.set(k, v, &base).map_err(|e| format!("--set {k}={v}: {e}"))?;
    }
    mix.save.extend(saves);
    if plan_only {
        println!("{}", serde_json::to_string_pretty(&pult_mix::plan(&mix, FACTORY)?).unwrap());
        return Ok(());
    }
    let out = Path::new(positional.get(1).ok_or(USAGE)?.as_str());
    let stem = out.file_stem().and_then(|s| s.to_str()).ok_or("the output needs a file name ending in .wav")?.to_string();
    let dir = out.parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let started = std::time::Instant::now();
    let r = pult_mix::render(&mix, FACTORY, &mut |p| wav::read(p).map(|a| pult_mix::Audio { sr: a.sr, ch: a.ch }))?;
    let mut outputs: Vec<(PathBuf, &Vec<Vec<f32>>)> = vec![(out.to_path_buf(), &r.master), (dir.join(format!("{stem}_pre.wav")), &r.pre)];
    outputs.extend(r.stems.iter().map(|(name, audio)| (dir.join(format!("{stem}_{name}.wav")), audio)));
    outputs.extend(r.tracks.iter().map(|(name, audio)| (dir.join(format!("{stem}_track_{name}.wav")), audio)));
    if bits != 32 {
        // an integer file cannot hold more than 0 dBFS, and the master's input or a stem often
        // does: say which before anything is written
        for (path, audio) in &outputs {
            let peak = audio.iter().flat_map(|c| c.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
            if peak > 1.0 {
                return Err(format!("{} would peak at {:+.2} dBFS: over full scale in a {bits}-bit file. Nothing was written: render float (the default), or bring that signal down", path.display(), 20.0 * peak.log10()));
            }
        }
    }
    for (path, audio) in &outputs {
        wav::write(path, &wav::Audio { sr: r.sr, ch: (*audio).clone() }, bits)?;
    }
    let reports = dir.join(format!("{stem}_reports"));
    std::fs::create_dir_all(&reports).map_err(|e| format!("{}: {e}", reports.display()))?;
    let save = |name: &str, v: &Value| std::fs::write(reports.join(format!("{name}.json")), serde_json::to_string_pretty(v).unwrap()).map_err(|e| format!("{}: {e}", reports.display()));
    for (name, report) in &r.reports {
        save(name, report)?;
    }
    let mut page = r.summary.clone();
    page["session"] = json!(session_path.display().to_string());
    page["overrides"] = json!(sets.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>());
    page["plan"] = pult_mix::plan(&mix, FACTORY)?;
    save("mix", &page)?;
    print_page(&r.summary);
    let m = &r.summary["master"];
    println!(
        "{}: {:.1} s, {} Hz, {} LUFS, true peak {} dBTP; stems: pre{}; reports in {}; rendered in {:.1} s",
        out.display(),
        r.summary["seconds"].as_f64().unwrap_or(0.0),
        r.sr,
        num(&m["lufs"]),
        num(&m["true_peak_db"]),
        r.stems.iter().map(|(n, _)| format!(", {n}")).collect::<String>(),
        reports.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
