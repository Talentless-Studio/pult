//! Parameter schema. Values are `f64` in REAL units (dB, Hz, ms, %, index of a choice, 0/1): never
//! normalized. Every value a module sees has gone through [`ParamSpec::quantize`], which clamps to
//! the range and snaps to the step with the same f32 arithmetic the plugin host path uses, so a
//! value set offline and the same value set in the plugin are bit-identical.
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq)]
pub enum Scale {
    Linear,
    /// More resolution at the low end of the host's slider (frequencies, times). Only the
    /// plugin's generic UI and automation lanes see this; values stay in real units.
    Log,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Float { min: f64, max: f64, step: f64, scale: Scale },
    Int { min: i64, max: i64 },
    Bool,
    /// The value is the index of the choice.
    Enum(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamSpec {
    /// Stable identifier: the key in commands, chain files and the plugin's state. Lower case,
    /// `[a-z0-9_.]`. NEVER rename or reuse an id once a version with it has been used in a project.
    pub id: String,
    /// Name in the host's parameter list.
    pub name: String,
    /// "dB", "Hz", "ms", "%", "" ...
    pub unit: String,
    pub kind: Kind,
    pub default: f64,
    /// One line for `help`: what it does, in the words of someone turning it.
    pub help: String,
}

impl ParamSpec {
    /// A float with a linear host slider. `step` is the resolution (0.01 dB, 0.1 ms...).
    pub fn float(id: &str, name: &str, unit: &str, min: f64, max: f64, default: f64, step: f64) -> Self {
        ParamSpec { id: id.into(), name: name.into(), unit: unit.into(), kind: Kind::Float { min, max, step, scale: Scale::Linear }, default, help: String::new() }
    }

    /// A float whose host slider has more room at the low end (Hz, ms).
    pub fn log(id: &str, name: &str, unit: &str, min: f64, max: f64, default: f64, step: f64) -> Self {
        ParamSpec { kind: Kind::Float { min, max, step, scale: Scale::Log }, ..Self::float(id, name, unit, min, max, default, step) }
    }

    pub fn int(id: &str, name: &str, unit: &str, min: i64, max: i64, default: i64) -> Self {
        ParamSpec { id: id.into(), name: name.into(), unit: unit.into(), kind: Kind::Int { min, max }, default: default as f64, help: String::new() }
    }

    pub fn boolean(id: &str, name: &str, default: bool) -> Self {
        ParamSpec { id: id.into(), name: name.into(), unit: String::new(), kind: Kind::Bool, default: default as u8 as f64, help: String::new() }
    }

    /// `choices` are the names used in commands and chain files (lower case, no spaces).
    pub fn choice(id: &str, name: &str, choices: &[&str], default: usize) -> Self {
        ParamSpec { id: id.into(), name: name.into(), unit: String::new(), kind: Kind::Enum(choices.iter().map(|c| c.to_string()).collect()), default: default as f64, help: String::new() }
    }

    pub fn help(mut self, text: &str) -> Self {
        self.help = text.into();
        self
    }

    /// Clamp to the range and snap to the step / to a whole number.
    pub fn quantize(&self, value: f64) -> f64 {
        match &self.kind {
            Kind::Float { min, max, step, .. } => {
                // f32 on purpose: exactly what nih-plug's FloatRange::snap_to_step does in the plugin
                let (v, s) = (value as f32, *step as f32);
                (((v / s).round() * s).clamp(*min as f32, *max as f32)) as f64
            }
            Kind::Int { min, max } => value.round().clamp(*min as f64, *max as f64),
            Kind::Bool => (value >= 0.5) as u8 as f64,
            Kind::Enum(choices) => value.round().clamp(0.0, (choices.len() - 1) as f64),
        }
    }

    pub fn min(&self) -> f64 {
        match &self.kind {
            Kind::Float { min, .. } => *min,
            Kind::Int { min, .. } => *min as f64,
            _ => 0.0,
        }
    }

    pub fn max(&self) -> f64 {
        match &self.kind {
            Kind::Float { max, .. } => *max,
            Kind::Int { max, .. } => *max as f64,
            Kind::Bool => 1.0,
            Kind::Enum(c) => (c.len() - 1) as f64,
        }
    }

    fn decimals(&self) -> usize {
        match &self.kind {
            Kind::Float { step, .. } => {
                let mut d = 0;
                let mut s = *step;
                while d < 6 && (s - s.round()).abs() > 1e-9 {
                    s *= 10.0;
                    d += 1;
                }
                d
            }
            _ => 0,
        }
    }

    /// The value as it is written in chain files and accepted back by [`parse`](Self::parse):
    /// a number without unit, the name of a choice, `on` / `off`.
    pub fn plain(&self, value: f64) -> String {
        match &self.kind {
            Kind::Float { .. } => {
                let s = format!("{:.*}", self.decimals(), value);
                // "-0.00" and trailing zeros add nothing
                let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
                if s == "-0" {
                    "0".into()
                } else {
                    s
                }
            }
            Kind::Int { .. } => format!("{}", value.round() as i64),
            Kind::Bool => if value >= 0.5 { "on" } else { "off" }.into(),
            Kind::Enum(choices) => choices[(value.round().max(0.0) as usize).min(choices.len() - 1)].clone(),
        }
    }

    /// The value for a human or a host: with its unit ("-1 dB", "120 Hz", "opto", "on").
    pub fn display(&self, value: f64) -> String {
        let p = self.plain(value);
        if self.unit.is_empty() || matches!(self.kind, Kind::Bool | Kind::Enum(_)) {
            p
        } else {
            format!("{p} {}", self.unit)
        }
    }

    /// Parse what an agent or a chain file wrote. Accepts the unit as a suffix ("-1dB", "80 Hz"),
    /// "k" for thousands of Hz ("1.2k", "1.2kHz"), "s" where the unit is ms ("0.5s"), the name of
    /// a choice (any unambiguous prefix), on/off/true/false/yes/no. The result is quantized; a
    /// value outside the range is an error, not a silent clamp.
    pub fn parse(&self, text: &str) -> Result<f64, String> {
        let t = text.trim();
        let lower = t.to_ascii_lowercase();
        let raw = match &self.kind {
            Kind::Bool => match lower.as_str() {
                "on" | "true" | "yes" | "1" => 1.0,
                "off" | "false" | "no" | "0" => 0.0,
                _ => return Err(format!("{}: expected on or off, got '{t}'", self.id)),
            },
            Kind::Enum(choices) => {
                if let Some(i) = choices.iter().position(|c| c.eq_ignore_ascii_case(&lower)) {
                    i as f64
                } else {
                    let hits: Vec<usize> = choices.iter().enumerate().filter(|(_, c)| c.to_ascii_lowercase().starts_with(&lower) && !lower.is_empty()).map(|(i, _)| i).collect();
                    match (hits.len(), lower.parse::<usize>()) {
                        (1, _) => hits[0] as f64,
                        (_, Ok(i)) if i < choices.len() => i as f64,
                        _ => return Err(format!("{}: '{t}' is not one of: {}", self.id, choices.join(", "))),
                    }
                }
            }
            Kind::Float { .. } | Kind::Int { .. } => {
                let unit = self.unit.to_ascii_lowercase();
                let mut body = lower.replace(',', ".").replace(' ', "");
                let mut mul = 1.0;
                if !unit.is_empty() && body.ends_with(&unit) {
                    body.truncate(body.len() - unit.len());
                } else if unit == "ms" && body.ends_with('s') && !body.ends_with("ms") {
                    body.truncate(body.len() - 1);
                    mul = 1000.0;
                }
                if unit == "hz" && body.ends_with('k') {
                    body.truncate(body.len() - 1);
                    mul = 1000.0;
                }
                let v: f64 = body.parse().map_err(|_| format!("{}: '{t}' is not a number{}", self.id, if unit.is_empty() { String::new() } else { format!(" of {}", self.unit) }))?;
                if !v.is_finite() {
                    return Err(format!("{}: '{t}' is not a finite number", self.id));
                }
                v * mul
            }
        };
        self.check(raw)
    }

    /// Quantize a numeric value, refusing one outside the range.
    pub fn check(&self, raw: f64) -> Result<f64, String> {
        if !raw.is_finite() {
            return Err(format!("{}: not a finite number", self.id));
        }
        let (min, max) = (self.min(), self.max());
        // half a step of slack: 0.3000001 must not fail against a max of 0.3
        let slack = match &self.kind {
            Kind::Float { step, .. } => step * 0.5,
            _ => 0.49,
        };
        if raw < min - slack || raw > max + slack {
            return Err(format!("{}: {} is outside {} .. {}", self.id, self.display(raw), self.display(min), self.display(max)));
        }
        Ok(self.quantize(raw))
    }

    /// A value from a JSON request: a number, or a string in any form [`parse`](Self::parse) takes.
    pub fn from_json(&self, v: &Value) -> Result<f64, String> {
        match v {
            Value::Number(n) => self.check(n.as_f64().unwrap_or(f64::NAN)),
            Value::Bool(b) => self.check(*b as u8 as f64),
            Value::String(s) => self.parse(s),
            _ => Err(format!("{}: expected a number or a string", self.id)),
        }
    }

    /// The schema entry of the `params` command, with the current `value`.
    pub fn describe(&self, value: f64) -> Value {
        let mut o = json!({
            "id": self.id, "name": self.name, "unit": self.unit, "value": json_value(self, value),
            "display": self.display(value), "default": json_value(self, self.default), "help": self.help,
        });
        match &self.kind {
            Kind::Float { min, max, step, .. } => {
                o["type"] = json!("float");
                o["min"] = json!(min);
                o["max"] = json!(max);
                o["step"] = json!(step);
            }
            Kind::Int { min, max } => {
                o["type"] = json!("int");
                o["min"] = json!(min);
                o["max"] = json!(max);
            }
            Kind::Bool => o["type"] = json!("bool"),
            Kind::Enum(choices) => {
                o["type"] = json!("choice");
                o["choices"] = json!(choices);
            }
        }
        o
    }
}

/// A value as JSON: a number for floats and ints, the name for choices, a boolean for switches.
pub fn json_value(spec: &ParamSpec, value: f64) -> Value {
    match &spec.kind {
        Kind::Float { .. } => {
            // through the plain text: 0.30000001192092896 (an f32) reads as 0.3
            spec.plain(value).parse::<f64>().map(|v| json!(v)).unwrap_or(json!(value))
        }
        Kind::Int { .. } => json!(value.round() as i64),
        Kind::Bool => json!(value >= 0.5),
        Kind::Enum(_) => json!(spec.plain(value)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_display() {
        let c = ParamSpec::float("ceiling", "Ceiling", "dB", -30.0, 0.0, -1.0, 0.01);
        assert_eq!(c.parse("-1").unwrap(), -1.0);
        assert_eq!(c.parse("-1.5dB").unwrap(), -1.5);
        // the grid is k * step in f32 (as in the plugin), not the nearest f32 of the decimal
        assert_eq!(c.parse("-0,3 dB").unwrap(), (-30.0f32 * 0.01f32) as f64);
        assert!(c.parse("3").is_err());
        assert!(c.parse("loud").is_err());
        assert_eq!(c.display(-1.0), "-1 dB");
        assert_eq!(c.display(c.parse("-0.3").unwrap()), "-0.3 dB");
        let f = ParamSpec::log("freq", "Frequency", "Hz", 10.0, 22000.0, 1000.0, 0.1);
        assert_eq!(f.parse("1.2k").unwrap(), 1200.0);
        assert_eq!(f.parse("80Hz").unwrap(), 80.0);
        assert_eq!(f.parse("2.5kHz").unwrap(), 2500.0);
        let t = ParamSpec::log("release", "Release", "ms", 1.0, 2000.0, 100.0, 0.1);
        assert_eq!(t.parse("0.5s").unwrap(), 500.0);
        assert_eq!(t.parse("20ms").unwrap(), 20.0);
        let e = ParamSpec::choice("style", "Style", &["opto", "vocal", "clean"], 0);
        assert_eq!(e.parse("vocal").unwrap(), 1.0);
        assert_eq!(e.parse("CL").unwrap(), 2.0);
        assert!(e.parse("warm").unwrap_err().contains("opto, vocal, clean"));
        assert_eq!(e.display(2.0), "clean");
        let b = ParamSpec::boolean("tp", "True Peak", true);
        assert_eq!(b.parse("off").unwrap(), 0.0);
        assert_eq!(b.display(1.0), "on");
    }

    #[test]
    fn quantize_is_idempotent_and_round_trips_through_text() {
        let p = ParamSpec::float("x", "X", "dB", -60.0, 24.0, 0.0, 0.01);
        for i in 0..2000 {
            let v = -60.0 + i as f64 * 0.0421;
            let q = p.quantize(v);
            assert_eq!(p.quantize(q), q);
            assert_eq!(p.parse(&p.plain(q)).unwrap(), q, "{v}");
        }
    }
}
