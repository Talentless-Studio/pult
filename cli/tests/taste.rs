//! All ballots here are synthetic fixtures in a private PULT_HOME.
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

struct TestDir(PathBuf);
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl TestDir {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pult-taste-{label}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_pult"));
        cmd.current_dir(&self.0)
            .env("PULT_HOME", self.0.join("home"))
            .arg("taste")
            .args(args);
        cmd
    }
    fn run(&self, args: &[&str]) -> Value {
        let out = self.command(args).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn fails(&self, args: &[&str]) {
        let out = self.command(args).output().unwrap();
        assert!(!out.status.success() && out.stdout.is_empty() && !out.stderr.is_empty());
    }
    fn write(&self, name: &str, ratings: &[Value]) {
        let doc = json!({"schema":"pult.taste/v1","ratings":ratings});
        fs::write(self.0.join(name), doc.to_string()).unwrap();
    }
    fn ledger(&self) -> PathBuf {
        self.0.join("home/taste.json")
    }
}

fn vote(n: u8, side: &str, choice: &str) -> Value {
    json!({"id":format!("{n:064x}"),"time_ms":1,"title":"Test","effect":"Test FX",
        "baseline":"Control","side":side,"choice":choice,"context":"Lead",
        "genre":"Рок","note":""})
}

#[test]
fn zero_and_preview_are_read_only() {
    let s = TestDir::new("preview");
    assert_eq!(s.run(&["summary"]), json!({"groups":[],"total":0}));
    s.write("page", &[vote(1, "B", "A")]);
    let v = s.run(&["summary", "--file", "page", "--details"]);
    assert_eq!(v["ratings"][0]["preferred"], "baseline");
    assert_eq!(v["groups"][0]["baseline_votes"], 1);
    s.fails(&["summary", "--file", "missing"]);
    s.fails(&["summary", "--genre"]);
    s.fails(&["summary", "--unknown", "x"]);
    assert!(!s.0.join("home").exists());
}

#[test]
fn resolve_sides_before_counting_and_separate_tags_and_comparisons() {
    let s = TestDir::new("groups");
    let mut rows = vec![
        vote(1, "A", "A"),
        vote(2, "B", "B"),
        vote(3, "A", "B"),
        vote(4, "B", "tie"),
        vote(5, "B", "A"),
        vote(6, "B", "tie"),
        vote(7, "A", "tie"),
    ];
    rows[0]["context"] = json!("lead");
    rows[1]["genre"] = json!("РОК");
    rows[4]["genre"] = json!("");
    rows[5]["context"] = json!("Bus");
    rows[6]["effect"] = json!("Other");
    s.write("page", &rows);
    s.run(&["import", "page"]);
    let v = s.run(&["summary"]);
    assert_eq!(v["total"], 7);
    assert_eq!(v["groups"].as_array().unwrap().len(), 4);
    assert!(v.get("ratings").is_none());
    assert_eq!(s.run(&["summary", "--genre", ""])["total"], 1);
    assert_eq!(s.run(&["summary", "--context", "bus"])["total"], 1);
    let filtered = s.run(&[
        "summary",
        "--genre",
        "рок",
        "--context",
        " LEAD ",
        "--details",
    ]);
    assert_eq!(filtered["total"], 5);
    let counts = filtered["groups"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["effect"] == "Test FX")
        .unwrap();
    assert_eq!(counts["effect_votes"], 2);
    assert_eq!(counts["baseline_votes"], 1);
    assert_eq!(counts["ties"], 1);
    assert_eq!(filtered["ratings"][3]["preferred"], "tie");
}

#[test]
fn reimport_is_idempotent_and_a_conflict_cannot_partially_merge() {
    let s = TestDir::new("conflict");
    s.write("first", &[vote(2, "B", "B")]);
    assert_eq!(s.run(&["import", "first"])["added"], 1);
    assert_eq!(s.run(&["import", "first"])["unchanged"], 1);
    let before = fs::read(s.ledger()).unwrap();
    s.write("second", &[vote(1, "A", "B"), vote(2, "B", "A")]);
    s.fails(&["import", "second"]);
    assert_eq!(fs::read(s.ledger()).unwrap(), before);
    assert_eq!(
        s.run(&["import", "second", "--replace"]),
        json!({"added":1,"replaced":1,"unchanged":0,"total":2})
    );
    assert_eq!(s.run(&["summary"])["groups"][0]["baseline_votes"], 2);
}

#[test]
fn corrupt_ledger_or_non_ballot_is_never_overwritten_or_counted() {
    let s = TestDir::new("invalid");
    let good = vote(1, "A", "B");
    s.write("batch", &[good.clone(), good.clone()]);
    s.fails(&["import", "batch"]);
    s.write("batch", &[]);
    s.fails(&["import", "batch"]);
    for (name, value) in [
        ("choice", json!("play")),
        ("choice", Value::Null),
        ("side", json!("C")),
        ("files", json!([])),
        ("id", json!("bad")),
        ("time_ms", json!(-1)),
        ("context", json!([])),
        ("genre", json!(" ")),
        ("effect", json!("control")),
        ("note", json!("a".repeat(501))),
    ] {
        let mut bad = vote(2, "A", "B");
        bad[name] = value;
        s.write("batch", &[good.clone(), bad]);
        s.fails(&["import", "batch"]);
    }
    fs::write(s.0.join("batch"), r#"{"schema":"other","ratings":[]}"#).unwrap();
    s.fails(&["summary", "--file", "batch"]);
    assert!(!s.ledger().exists());
    s.write("batch", &[good]);
    s.run(&["import", "batch"]);
    fs::write(s.ledger(), b"broken").unwrap();
    s.fails(&["import", "batch", "--replace"]);
    s.fails(&["summary"]);
    assert_eq!(fs::read(s.ledger()).unwrap(), b"broken");
}

#[test]
fn concurrent_imports_keep_both_pages() {
    let s = TestDir::new("lock");
    s.write("one", &[vote(1, "A", "A")]);
    s.write("two", &[vote(2, "A", "B")]);
    let mut first = s
        .command(&["import", "one"])
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    s.run(&["import", "two"]);
    assert!(first.wait().unwrap().success());
    assert_eq!(s.run(&["summary"])["total"], 2);
}
