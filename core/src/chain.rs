//! The text form of a chain: one module per line, parameters in real units.
//!
//! ```text
//! # main voice chain
//! eq       lc: on=on freq=80   b1: freq=120 gain=-4
//! comp     style=opto thr=-22 ratio=2
//! limiter  gain=6 ceiling=-1
//! ```
//!
//! - `#` starts a comment; a line that starts with white space continues the previous one;
//! - the first word is the module id; `as=<name>` names the instance (default: the id, with a
//!   number when the chain has several of the same module);
//! - `key=value`: values as `ParamSpec::parse` takes them (`-1`, `-1dB`, `1.2k`, `opto`, `on`);
//! - `prefix:` puts `prefix.` in front of the keys that follow it (`b1: freq=120 gain=-4` is
//!   `b1.freq=120 b1.gain=-4`); a lone `:` ends the prefix.
//!
//! A module's state is one such line, with only the parameters that differ from their defaults.
use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub module: String,
    pub name: Option<String>,
    pub args: Vec<(String, String)>,
}

/// `key=value` tokens with the `prefix:` sugar resolved. A token without `=` is an error.
pub fn parse_args<'a>(tokens: impl Iterator<Item = &'a str>) -> Result<Vec<(String, String)>, String> {
    let mut prefix = String::new();
    let mut out = Vec::new();
    for t in tokens {
        if let Some(p) = t.strip_suffix(':') {
            prefix = if p.is_empty() { String::new() } else { format!("{p}.") };
        } else if let Some((k, v)) = t.split_once('=') {
            if k.is_empty() {
                return Err(format!("'{t}': missing the parameter name before '='"));
            }
            out.push((format!("{prefix}{}", k.to_ascii_lowercase()), v.to_string()));
        } else {
            return Err(format!("'{t}': expected key=value"));
        }
    }
    Ok(out)
}

pub fn parse(text: &str) -> Result<Vec<Line>, String> {
    // join continuation lines first
    let mut joined: Vec<(usize, String)> = Vec::new();
    for (no, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with(char::is_whitespace) && !joined.is_empty() {
            let last = joined.last_mut().unwrap();
            last.1.push(' ');
            last.1.push_str(line.trim());
        } else {
            joined.push((no + 1, line.trim().to_string()));
        }
    }
    let mut lines = Vec::new();
    for (no, text) in joined {
        let mut tokens = text.split_whitespace();
        let module = tokens.next().unwrap().to_ascii_lowercase();
        if module.contains('=') || module.ends_with(':') {
            return Err(format!("line {no}: a line starts with the module id, got '{module}'"));
        }
        let mut args = parse_args(tokens).map_err(|e| format!("line {no}: {e}"))?;
        let name = args.iter().position(|(k, _)| k == "as").map(|i| args.remove(i).1);
        lines.push(Line { module, name, args });
    }
    Ok(lines)
}

/// Command-line words to a JSON request: the first word is `cmd`, the rest `key=value`
/// (with the `prefix:` sugar). Values stay strings: the session parses them against the schema.
pub fn request_from_words(words: &[String]) -> Result<Value, String> {
    let mut o = Map::new();
    let Some(cmd) = words.first() else { return Err("no command".into()) };
    o.insert("cmd".into(), Value::String(cmd.clone()));
    for (k, v) in parse_args(words[1..].iter().map(|s| s.as_str()))? {
        o.insert(k, Value::String(v));
    }
    Ok(Value::Object(o))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lines_prefixes_and_continuations() {
        let text = "# voice\neq lc: on=on freq=80 b1: freq=120 gain=-4 : out=1\n   b2: freq=3k\n\nlimiter as=master ceiling=-1dB # final\n";
        let l = parse(text).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].module, "eq");
        let a = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(l[0].args, vec![a("lc.on", "on"), a("lc.freq", "80"), a("b1.freq", "120"), a("b1.gain", "-4"), a("out", "1"), a("b2.freq", "3k")]);
        assert_eq!(l[1].name.as_deref(), Some("master"));
        assert_eq!(l[1].args, vec![a("ceiling", "-1dB")]);
        assert!(parse("limiter ceiling").is_err());
        assert!(parse("gain=3").is_err());
    }
}
