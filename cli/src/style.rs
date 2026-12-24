//! Read-only master profiles and section comparisons. See docs/style.md.
mod measure;

use self::measure::{analyze, Metrics, Profile};
use crate::check::{read_sections, Section};
use pult_dsp::util::round_to;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, io::Write};

pub const HELP: &str = include_str!("../../docs/style.md");

fn parse(args: &[String]) -> Result<BTreeMap<&str, &str>, String> {
    let mut paths = BTreeMap::new();
    for pair in args.chunks(2) {
        let flag = pair[0].as_str();
        if !matches!(
            flag,
            "--ref" | "--mix" | "--sections" | "--mix-sections" | "--json"
        ) {
            return Err(format!("unknown style option: {flag}"));
        }
        let value = pair
            .get(1)
            .filter(|v| !v.is_empty() && !v.starts_with("--"))
            .ok_or_else(|| format!("{flag} needs a path"))?;
        if paths.insert(flag, value.as_str()).is_some() {
            return Err(format!("duplicate {flag}"));
        }
    }
    if !paths.contains_key("--ref") {
        return Err("style requires --ref <song.wav>. See pult help style".into());
    }
    if paths.contains_key("--mix-sections")
        && !(paths.contains_key("--mix") && paths.contains_key("--sections"))
    {
        return Err("--mix-sections requires --mix and --sections".into());
    }
    Ok(paths)
}

fn sections(path: Option<&str>) -> Result<Vec<Section>, String> {
    let parts = read_sections(path)?;
    if path.is_some() && parts.is_empty() {
        return Err("empty style sections file".into());
    }
    let mut end = 0.;
    for s in &parts {
        if s.start < end {
            return Err(format!("overlapping or unordered section '{}'", s.name));
        }
        end = s.end;
    }
    Ok(parts)
}

// A shared map is positional and may repeat a name. With two maps, match
// by unique name and keep reference order even if the songs differ.
fn paired(reference: &[Section], path: &str) -> Result<Vec<Section>, String> {
    let mut by_name = BTreeMap::new();
    for s in sections(Some(path))? {
        if by_name.insert(s.name.clone(), s).is_some() {
            return Err("duplicate name in --mix-sections".into());
        }
    }
    let mut matched = vec![];
    for s in reference {
        matched.push(
            by_name
                .remove(&s.name)
                .ok_or_else(|| format!("missing or duplicate section '{}'", s.name))?,
        );
    }
    if let Some((name, _)) = by_name.first_key_value() {
        return Err(format!("unmatched mix section '{name}'"));
    }
    Ok(matched)
}

fn differences(mix: &Metrics, reference: &Metrics) -> Metrics {
    reference
        .iter()
        .map(|(&k, &r)| {
            let name = match k {
                "integrated_lufs" => "integrated_lu",
                "true_peak_dbtp" => "true_peak_db",
                "side_energy_pct" => "side_energy_pp",
                _ => k,
            };
            (name, mix[k].zip(r).map(|(a, b)| round_to(a - b, 3)))
        })
        .collect()
}

fn hints(delta: &Metrics, bands: &Metrics, shared_layout: bool, duration: f64) -> Vec<Value> {
    let mut hints = Vec::new();
    if delta["integrated_lu"].is_none() || duration < 1. {
        return hints;
    }
    let mut check = |metric: &str, threshold: f64, unit: &str, test: &str| {
        if let Some(change) = delta[metric].filter(|v| v.abs() >= threshold) {
            hints.push(json!({"metric":metric,"delta":change,"unit":unit,
                               "threshold":threshold,"check":test}));
        }
    };
    if delta.contains_key("relative_to_song_lu") {
        check("relative_to_song_lu", 1., "LU",
            "Match the whole songs in loudness. Compare the transition into this part, then remeasure its level relative to the song.");
    } else if shared_layout {
        check("integrated_lu", 1., "LU",
            "Turn down the louder monitor feed by the absolute difference. Compare again at equal loudness.");
    }
    if shared_layout {
        check("plr_db", 2., "dB",
            "Compare a level-matched pre-master with the master. Remeasure PLR and listen for isolated peaks or softened hits.");
    }
    check("crest_50ms_db", 1.5, "dB",
        "Loop drum attacks at matched loudness. Compare the local crest before and after bus processing.");
    if duration >= 10. {
        check("lra_lu", 2., "LU",
            "Compare the quiet and loud phrases. Remeasure LRA on a version with master dynamics bypassed.");
    }
    let mono_test = "Fold both masters to mono and compare what disappears. Check panning and effect returns separately.";
    // A small percentage-point difference can be a substantial change in
    // the sides of a narrow mix. Avoid flagging tiny residuals in dual mono.
    if let Some(pp) = delta["side_energy_pp"].map(f64::abs) {
        if pp >= 5. {
            check("side_energy_pp", 5., "percentage points", mono_test);
        } else if pp >= 1. {
            check("side_minus_mid_db", 3., "dB", mono_test);
        }
    }
    // Avoid chasing tiny bands or a long list of correlated differences.
    let mut notable: Vec<_> = bands
        .iter()
        .filter_map(|(name, v)| Some((name, (*v)?)))
        .filter(|(_, v)| v.abs() >= 2.5)
        .collect();
    notable.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    for (band, change) in notable.into_iter().take(2) {
        hints.push(json!({"metric":"spectrum_db","band_hz":band,"delta":change,"unit":"dB","threshold":2.5,
            "check":"Listen to this band on both masters at matched loudness. Mute one instrumental bus at a time and remeasure its contribution."}));
    }
    hints
}

fn compare(reference: &Profile, mix: Option<&Profile>, shared_layout: bool) -> Value {
    let bands = reference.spectrum_db(mix);
    let profile = |p: &Profile, spectrum: &Metrics| {
        let mut row = json!(p.levels);
        row["range_s"] = json!(p.range_s);
        row["spectrum_db"] = json!(spectrum);
        let mut notes = vec![];
        if p.levels["integrated_lufs"].is_none() {
            notes.push("No complete 400 ms block above the loudness gate.");
        }
        if p.levels["true_peak_dbtp"].is_some_and(|v| v > 0.) {
            notes.push("True peak above 0 dBTP. Check headroom before encoding.");
        }
        if p.levels["lr_correlation"].is_some_and(|v| v < 0.) {
            notes.push("Negative channel correlation. Listen for cancellation in mono.");
        }
        if !notes.is_empty() {
            row["notes"] = json!(notes);
        }
        row
    };
    let mut result = json!({"ref":profile(reference, &bands)});
    if let Some(mix) = mix {
        let mix_bands = mix.spectrum_db(Some(reference));
        let delta = differences(&mix.levels, &reference.levels);
        let mut band_delta = differences(&mix_bands, &bands);
        for (k, v) in &mut band_delta {
            if bands[k].is_some_and(|db| db < -40.) || mix_bands[k].is_some_and(|db| db < -40.) {
                *v = None;
            }
        }
        let seconds = |p: &Profile| p.range_s[1] - p.range_s[0];
        result["mix"] = profile(mix, &mix_bands);
        result["mix_minus_ref"] = json!(delta);
        result["mix_minus_ref"]["spectrum_db"] = json!(band_delta);
        result["hints"] = json!(hints(
            &delta,
            &band_delta,
            shared_layout,
            seconds(mix).min(seconds(reference))
        ));
    }
    result
}

pub fn run(args: &[String]) -> Result<(), String> {
    if matches!(args, [s] if s == "-h" || s == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let paths = parse(args)?;
    let parts = sections(paths.get("--sections").copied())?;
    let other = paths
        .get("--mix-sections")
        .map(|path| paired(&parts, path))
        .transpose()?;
    let reference = analyze(paths["--ref"], &parts)?;
    let mix = paths
        .get("--mix")
        .map(|path| analyze(path, other.as_deref().unwrap_or(&parts)))
        .transpose()?;
    let mut files = json!({"ref":reference.file});
    let mut notes = vec![];
    let mut shared_layout = true;
    if let Some(m) = &mix {
        files["mix"] = m.file.clone();
        shared_layout = m.file["channels"] == reference.file["channels"];
        if !shared_layout {
            notes.push("Mono counts once. Channel count affects LUFS and PLR. Compare like layouts for those metrics.");
        }
        if m.file["sr"] != reference.file["sr"] {
            notes.push(
                "Different sample rates. Spectrum uses complete groups common to both files.",
            );
        }
    }
    let overall = compare(
        &reference.overall,
        mix.as_ref().map(|m| &m.overall),
        shared_layout,
    );
    let mut rows = Vec::new();
    for (i, s) in parts.iter().enumerate() {
        let mut row = compare(
            &reference.parts[i],
            mix.as_ref().map(|m| &m.parts[i]),
            shared_layout,
        );
        row["name"] = json!(s.name);
        rows.push(row);
    }
    let report = json!({"files":files,"overall":overall,"sections":rows,"notes":notes});
    let out = serde_json::to_string_pretty(&report).unwrap() + "\n";
    if let Some(path) = paths.get("--json") {
        let mut f = fs::File::create_new(path).map_err(|e| format!("{path}: {e}"))?;
        if let Err(e) = f.write_all(out.as_bytes()) {
            drop(f);
            let _ = fs::remove_file(path);
            return Err(format!("{path}: {e}"));
        }
    }
    print!("{out}");
    Ok(())
}
