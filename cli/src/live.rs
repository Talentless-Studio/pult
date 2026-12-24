//! Live plugin instances: each serves one JSON line per connection on a Unix socket under
//! `~/Library/Application Support/Pult/run/<id>.sock` (PULT_HOME overrides the folder).
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

pub fn run_dir() -> PathBuf {
    if let Ok(d) = std::env::var("PULT_HOME") {
        return PathBuf::from(d).join("run");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("Library/Application Support/Pult/run")
}

pub fn call(sock: &PathBuf, req: &Value) -> Result<Value, String> {
    let mut s = UnixStream::connect(sock).map_err(|e| format!("cannot reach the plugin at {}: {e}", sock.display()))?;
    s.set_read_timeout(Some(Duration::from_secs(30))).ok();
    let mut line = req.to_string();
    line.push('\n');
    s.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
    let mut out = String::new();
    BufReader::new(s).read_line(&mut out).map_err(|e| e.to_string())?;
    serde_json::from_str(&out).map_err(|e| format!("bad reply: {e}: {out}"))
}

/// Live instances as (id, status). Sockets of dead hosts are removed on the way.
pub fn instances() -> Vec<(String, Value)> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir(run_dir()) else { return v };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|x| x.to_str()) != Some("sock") {
            continue;
        }
        let id = p.file_stem().unwrap().to_string_lossy().to_string();
        match call(&p, &json!({"cmd": "status"})) {
            Ok(st) => v.push((id, st)),
            Err(_) => {
                let _ = std::fs::remove_file(&p);
                let _ = std::fs::remove_file(p.with_extension("json"));
            }
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// The socket of an instance by id or by label. A label two instances share is refused.
pub fn resolve(name: &str) -> Result<PathBuf, String> {
    let direct = run_dir().join(format!("{name}.sock"));
    if direct.exists() {
        return Ok(direct);
    }
    let hits: Vec<_> = instances().into_iter().filter(|(_, st)| st["label"].as_str() == Some(name)).collect();
    match hits.len() {
        1 => Ok(run_dir().join(format!("{}.sock", hits[0].0))),
        0 => Err(format!("no live instance '{name}'. `pult ls` lists them")),
        n => Err(format!("{n} instances are labelled '{name}' ({}): use the id, or relabel one with `pult @<id> label label=<new>`", hits.iter().map(|h| h.0.as_str()).collect::<Vec<_>>().join(", "))),
    }
}
