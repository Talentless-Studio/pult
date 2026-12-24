//! A local ledger of explicit ballots from ab/taste.py. No scores from audio or playback.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const HELP: &str = "\
pult taste import <ratings.json> [--replace]
pult taste summary [--genre <name>] [--context <name>] [--details] [--file <ratings.json>]

Use ab/taste.py to add voting to a blind audition. Download the page's JSON after voting.
Import keeps one vote per audio pair in $PULT_HOME/taste.json (default ~/Library/Application
Support/Pult/taste.json). Reimporting the same records does nothing. Conflicting records fail
the entire import unless --replace is explicit. Back up the JSON before replacing votes.

Summary counts effect, baseline and ties separately for each comparison, context and genre.
Filters are exact, ignoring case. Use an empty string for an unset tag. --details includes
the individual votes and notes. --file reads an export instead of the ledger, without importing.";

const SCHEMA: &str = "pult.taste/v1";
type Votes = BTreeMap<String, Value>;

fn validate(r: &Value) -> Result<&str, &'static str> {
    for (name, limit, required) in [
        ("title", 200, true),
        ("effect", 100, true),
        ("baseline", 100, true),
        ("context", 100, false),
        ("genre", 100, false),
        ("note", 500, false),
    ] {
        let text = r[name].as_str().ok_or(name)?;
        if (required && text.is_empty())
            || text != text.trim()
            || text.chars().count() > limit
            || text.chars().any(char::is_control)
        {
            return Err(name);
        }
    }
    if r["effect"].as_str().unwrap().to_lowercase()
        == r["baseline"].as_str().unwrap().to_lowercase()
    {
        return Err("identical versions");
    }
    if !matches!(r["side"].as_str(), Some("A" | "B")) {
        return Err("side");
    }
    if !matches!(r["choice"].as_str(), Some("A" | "B" | "tie")) {
        return Err("choice");
    }
    if !matches!(r["time_ms"].as_u64(), Some(1..=9_007_199_254_740_991)) {
        return Err("time_ms");
    }
    let id = r["id"].as_str().ok_or("id")?;
    if id.len() != 64
        || !id
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return Err("id");
    }
    if r.as_object().unwrap().len() != 10 {
        return Err("unexpected fields");
    }
    Ok(id)
}

fn read(path: &Path, allow_missing: bool) -> Result<Votes, String> {
    let data = match fs::read(path) {
        Ok(data) => data,
        Err(e) if allow_missing && e.kind() == ErrorKind::NotFound => return Ok(Votes::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let doc: Value =
        serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
    if doc["schema"] != SCHEMA || doc.as_object().unwrap().len() != 2 {
        return Err(format!("{}: expected {SCHEMA}", path.display()));
    }
    let rows = doc["ratings"].as_array().ok_or("expected ratings array")?;
    let mut votes = Votes::new();
    for (i, r) in rows.iter().enumerate() {
        let id = validate(r)
            .map_err(|e| format!("{}: rating {}: invalid {e}", path.display(), i + 1))?;
        if votes.insert(id.to_owned(), r.clone()).is_some() {
            return Err(format!("duplicate pair in {}", path.display()));
        }
    }
    Ok(votes)
}

// A summary sees either complete version. Hold a separate lock across read/merge/rename
// so two imports cannot drop one another's votes when the ledger inode changes.
fn save(path: &Path, votes: &Votes) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&tmp)?;
    let result = (|| {
        let doc = json!({"schema":SCHEMA, "ratings":votes.values().collect::<Vec<_>>()});
        writeln!(file, "{}", serde_json::to_string_pretty(&doc)?)?;
        file.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn import(path: &Path, source: &Path, replace: bool) -> Result<Value, String> {
    let incoming = read(source, false)?;
    if incoming.is_empty() {
        return Err("no votes to import".into());
    }
    let io_error = |e| format!("{}: {e}", path.display());
    fs::create_dir_all(path.parent().unwrap()).map_err(io_error)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(path.with_extension("lock"))
        .map_err(io_error)?;
    lock.lock().map_err(io_error)?;
    if path.is_symlink() {
        return Err(format!("refusing to replace symlink {}", path.display()));
    }
    let mut votes = read(path, true)?;
    let (mut added, mut replaced, mut unchanged) = (0, 0, 0);
    for (id, r) in incoming {
        match votes.get(&id) {
            Some(old) if old == &r => {
                unchanged += 1;
                continue;
            }
            Some(_) if !replace => {
                return Err(format!(
                    "different vote for pair {id}; review before using --replace"
                ))
            }
            Some(_) => replaced += 1,
            None => added += 1,
        }
        votes.insert(id, r);
    }
    if added + replaced > 0 {
        save(path, &votes).map_err(io_error)?;
    }
    Ok(json!({"added":added, "replaced":replaced, "unchanged":unchanged, "total":votes.len()}))
}

fn summary(path: &Path, args: &[String]) -> Result<Value, String> {
    let (mut file, mut context, mut genre) = (None, None, None);
    let mut details = false;
    let mut it = args.iter();
    while let Some(opt) = it.next() {
        if opt == "--details" && !details {
            details = true;
            continue;
        }
        let value = it
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| format!("expected value for {opt}"))?;
        match opt.as_str() {
            "--file" if file.is_none() => file = Some(Path::new(value)),
            "--context" if context.is_none() => context = Some(value.trim().to_lowercase()),
            "--genre" if genre.is_none() => genre = Some(value.trim().to_lowercase()),
            _ => return Err(format!("unknown or repeated option {opt}")),
        }
    }
    let votes = read(file.unwrap_or(path), file.is_none())?;
    let mut groups = BTreeMap::new();
    let mut rows = Vec::new();
    let mut total = 0;
    for mut r in votes.into_values() {
        let text = |k: &str| r[k].as_str().unwrap();
        let c = text("context").to_lowercase();
        let g = text("genre").to_lowercase();
        if context.as_ref().is_some_and(|s| s != &c) || genre.as_ref().is_some_and(|s| s != &g) {
            continue;
        }
        let (index, preferred) = if r["choice"] == "tie" {
            (2, "tie")
        } else if r["choice"] == r["side"] {
            (0, "effect")
        } else {
            (1, "baseline")
        };
        let key = (c, g, text("effect").to_owned(), text("baseline").to_owned());
        groups.entry(key).or_insert([0usize; 3])[index] += 1;
        total += 1;
        if details {
            r["preferred"] = json!(preferred);
            rows.push(r);
        }
    }
    let groups: Vec<_> = groups
        .into_iter()
        .map(|((context, genre, effect, baseline), [a, b, ties])| {
            json!({"context":context, "genre":genre, "effect":effect, "baseline":baseline,
               "effect_votes":a, "baseline_votes":b, "ties":ties, "total":a+b+ties})
        })
        .collect();
    let mut result = json!({"total":total, "groups":groups});
    if details {
        result["ratings"] = Value::Array(rows);
    }
    Ok(result)
}

pub fn run(args: &[String]) -> Result<Value, String> {
    let path = crate::live::run_dir().parent().unwrap().join("taste.json");
    match args.split_first() {
        Some((cmd, args)) if cmd == "import" => match args {
            [source] => import(&path, Path::new(source), false),
            [source, flag] if flag == "--replace" => import(&path, Path::new(source), true),
            _ => Err("usage: pult taste import <ratings.json> [--replace]".into()),
        },
        Some((cmd, args)) if cmd == "summary" => summary(&path, args),
        _ => Err(HELP.into()),
    }
}
