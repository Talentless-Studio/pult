//! A chain of modules with a meter before and after each one, and the command handler.
//! `Session::handle` is the only API and `Session::process` the only audio path: the plugin and
//! the offline CLI are thin fronts over this file.
use crate::chain;
use crate::meter::{change_json, IoMeter};
use crate::module::{Module, ModuleInfo};
use crate::param::{json_value, ParamSpec};
use serde_json::{json, Map, Value};

/// How a session creates modules by id (the registry crate provides one for all modules).
#[derive(Clone, Copy)]
pub struct Factory {
    pub create: fn(&str) -> Option<Box<dyn Module>>,
    pub ids: fn() -> Vec<&'static str>,
}

/// A parameter changed by a command: the plugin shell forwards these to the host.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Change {
    pub slot: usize,
    pub index: usize,
    pub value: f64,
}

struct Slot {
    name: String,
    info: ModuleInfo,
    module: Box<dyn Module>,
    specs: Vec<ParamSpec>,
    values: Vec<f64>,
    /// `Module::keyed`, asked once
    keyed: bool,
}

/// The key signal is handed to the chain in pieces of at most this many samples (a keyed slot
/// behind modules with latency reads its key from a delay line through a scratch buffer of this
/// size; modules do not care how their input is cut).
const KEY_CHUNK: usize = 1024;
/// Longest delay the key can be given, in samples: the latency in front of a keyed slot.
const KEY_DELAY_MAX: usize = (1 << 17) - KEY_CHUNK;

/// The key (side chain) signal's way to the keyed slots of a chain.
struct KeyLine {
    /// one ring per channel, 1 << 17 samples
    ring: Vec<Vec<f32>>,
    scratch: Vec<Vec<f32>>,
    /// samples written so far
    pos: usize,
    /// blocks that came with / without a key, loudest key sample, samples of key that could not
    /// be delayed enough
    given: u64,
    absent: u64,
    peak: f32,
    late: u64,
}

impl KeyLine {
    fn new(channels: usize) -> KeyLine {
        KeyLine { ring: vec![vec![0.0; 1 << 17]; channels], scratch: vec![vec![0.0; KEY_CHUNK]; channels], pos: 0, given: 0, absent: 0, peak: 0.0, late: 0 }
    }

    fn clear(&mut self) {
        self.ring.iter_mut().for_each(|r| r.fill(0.0));
        self.pos = 0;
        self.clear_statistics();
    }

    fn clear_statistics(&mut self) {
        (self.given, self.absent, self.peak, self.late) = (0, 0, 0.0, 0);
    }
}

impl Slot {
    fn new(mut module: Box<dyn Module>, name: String) -> Slot {
        let specs = module.params();
        let values: Vec<f64> = specs.iter().map(|s| s.quantize(s.default)).collect();
        for (i, &v) in values.iter().enumerate() {
            module.set(i, v);
        }
        let keyed = module.keyed();
        Slot { name, info: module.info(), module, specs, values, keyed }
    }

    fn index_of(&self, id: &str) -> Result<usize, String> {
        self.specs.iter().position(|s| s.id == id).ok_or_else(|| {
            let ids: Vec<&str> = self.specs.iter().map(|s| s.id.as_str()).collect();
            format!("{} has no parameter '{id}'. Parameters: {}", self.info.id, ids.join(", "))
        })
    }

    /// `(index, value)` for every `key=value`, or the first error. Nothing is applied.
    fn resolve<'a>(&self, args: impl Iterator<Item = (&'a str, &'a Value)>) -> Result<Vec<(usize, f64)>, String> {
        let mut out = Vec::new();
        for (k, v) in args {
            let i = self.index_of(k)?;
            out.push((i, self.specs[i].from_json(v)?));
        }
        Ok(out)
    }

    fn state_line(&self) -> String {
        let mut line = self.info.id.to_string();
        if self.name != self.info.id {
            line.push_str(&format!(" as={}", self.name));
        }
        for (s, &v) in self.specs.iter().zip(&self.values) {
            if v != s.quantize(s.default) {
                line.push_str(&format!(" {}={}", s.id, s.plain(v)));
            }
        }
        line
    }

    fn values_json(&self) -> (Value, Value) {
        let (mut values, mut display) = (Map::new(), Map::new());
        for (s, &v) in self.specs.iter().zip(&self.values) {
            values.insert(s.id.clone(), json_value(s, v));
            display.insert(s.id.clone(), json!(s.display(v)));
        }
        (Value::Object(values), Value::Object(display))
    }
}

pub struct Session {
    factory: Option<Factory>,
    slots: Vec<Slot>,
    /// meters[k] sits before slot k; the last one after the chain. Empty until `prepare`.
    meters: Vec<IoMeter>,
    sr: f64,
    channels: usize,
    /// Meters cost a few % of a core per module; a front end that never asks for reports may
    /// switch them off.
    pub metering: bool,
    processed: u64,
    nonfinite: u64,
    /// non-finite samples that came IN (a broken plugin upstream), replaced by silence
    nonfinite_in: u64,
    previous: Option<Value>,
    changes: Vec<Change>,
    /// Some when the chain has a keyed slot (allocated in `prepare`)
    key: Option<KeyLine>,
}

impl Session {
    /// An empty chain that `load` can fill with any module the factory knows (offline use).
    pub fn chain(factory: Factory) -> Session {
        Session { factory: Some(factory), slots: Vec::new(), meters: Vec::new(), sr: 0.0, channels: 0, metering: true, processed: 0, nonfinite: 0, nonfinite_in: 0, previous: None, changes: Vec::new(), key: None }
    }

    /// A fixed chain of one module (a plugin instance).
    pub fn single(module: Box<dyn Module>) -> Session {
        let name = module.info().id.to_string();
        Session { factory: None, slots: vec![Slot::new(module, name)], meters: Vec::new(), sr: 0.0, channels: 0, metering: true, processed: 0, nonfinite: 0, nonfinite_in: 0, previous: None, changes: Vec::new(), key: None }
    }

    pub fn from_chain_text(factory: Factory, text: &str) -> Result<Session, String> {
        let mut s = Session::chain(factory);
        s.load_chain(text)?;
        Ok(s)
    }

    // ---------------------------------------------------------------------------------------
    // audio
    // ---------------------------------------------------------------------------------------

    pub fn prepare(&mut self, sample_rate: f64, channels: usize) {
        self.keep_previous();
        self.sr = sample_rate;
        self.channels = channels;
        for slot in &mut self.slots {
            slot.module.prepare(sample_rate, channels);
        }
        self.meters = (0..=self.slots.len()).map(|_| IoMeter::new(sample_rate, channels)).collect();
        self.key = self.slots.iter().any(|s| s.keyed).then(|| KeyLine::new(channels));
        self.processed = 0;
        self.nonfinite = 0;
        self.nonfinite_in = 0;
    }

    pub fn is_prepared(&self) -> bool {
        self.sr > 0.0
    }

    pub fn sample_rate(&self) -> f64 {
        self.sr
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Clear the audio state and the statistics. A run of half a second or more that carried
    /// signal is kept as the report's `previous` (a host resets a plugin when a render ends and
    /// then feeds it silence: the render's numbers must survive that).
    pub fn reset(&mut self) {
        self.keep_previous();
        for slot in &mut self.slots {
            slot.module.reset();
        }
        if let Some(key) = &mut self.key {
            key.clear();
        }
        self.clear_statistics();
    }

    /// Before the statistics are wiped (reset, or the host re-preparing the plugin around a
    /// render): keep them as `previous` if the run is worth keeping.
    fn keep_previous(&mut self) {
        let had_signal = self.meters.first().is_some_and(|m| m.levels().peak > -120.0);
        if self.is_prepared() && self.processed as f64 >= self.sr * 0.5 && had_signal {
            self.previous = Some(self.report());
        }
    }

    fn clear_statistics(&mut self) {
        self.meters.iter_mut().for_each(IoMeter::reset);
        if let Some(key) = &mut self.key {
            key.clear_statistics();
        }
        self.processed = 0;
        self.nonfinite = 0;
        self.nonfinite_in = 0;
    }

    /// Delay through the whole chain in samples.
    pub fn latency(&self) -> usize {
        self.slots.iter().map(|s| s.module.latency()).sum()
    }

    /// Process one block in place. `io`: the prepared number of channels, equal lengths.
    pub fn process(&mut self, io: &mut [&mut [f32]]) {
        self.process_keyed(io, None)
    }

    /// Does any module of the chain listen to a key signal? (Then the front end has one to give:
    /// the plugin's side chain input, `pult run --key`, a key send in `pult mix`.)
    pub fn keyed(&self) -> bool {
        self.slots.iter().any(|s| s.keyed)
    }

    /// `process` with the key (side chain) signal for the chain's keyed modules. `key`: one
    /// channel (used for every channel) or the prepared number of channels, the same length as
    /// `io`, aligned with `io` at the chain's INPUT; `None` when nothing is connected. Every
    /// keyed slot gets it delayed by the latency of the slots in front of it.
    pub fn process_keyed(&mut self, io: &mut [&mut [f32]], key: Option<&[&[f32]]>) {
        // an empty key is no key
        let key = key.filter(|k| !k.is_empty());
        debug_assert!(self.is_prepared() && io.len() == self.channels);
        debug_assert!(key.is_none_or(|k| (k.len() == 1 || k.len() == self.channels) && k.iter().all(|c| c.len() == io.first().map_or(0, |c| c.len()))));
        let n = io.first().map_or(0, |c| c.len());
        if self.key.is_none() || self.channels == 0 || self.channels > 2 {
            self.run(io, false);
            return;
        }
        // a chain with keyed slots: in pieces, the key through the delay line
        let mut start = 0;
        while start < n {
            let end = (start + KEY_CHUNK).min(n);
            if let Some(line) = &mut self.key {
                for (c, ring) in line.ring.iter_mut().enumerate() {
                    let mask = ring.len() - 1;
                    match key {
                        Some(k) => {
                            let src = &k[c.min(k.len() - 1)][start..end];
                            for (i, &v) in src.iter().enumerate() {
                                let v = if v.is_finite() { v } else { 0.0 };
                                line.peak = line.peak.max(v.abs());
                                ring[(line.pos + i) & mask] = v;
                            }
                        }
                        None => (0..end - start).for_each(|i| ring[(line.pos + i) & mask] = 0.0),
                    }
                }
                match key {
                    Some(_) => line.given += 1,
                    None => line.absent += 1,
                }
            }
            let (left, right) = io.split_at_mut(1);
            if right.is_empty() {
                self.run(&mut [&mut left[0][start..end]], key.is_some());
            } else {
                self.run(&mut [&mut left[0][start..end], &mut right[0][start..end]], key.is_some());
            }
            if let Some(line) = &mut self.key {
                line.pos = line.pos.wrapping_add(end - start);
            }
            start = end;
        }
    }

    /// One piece through every slot. With a key line, `io` is at most KEY_CHUNK long and the
    /// piece's key is already in the ring at `pos..pos + len`.
    fn run(&mut self, io: &mut [&mut [f32]], key_given: bool) {
        let metering = self.metering && self.meters.len() == self.slots.len() + 1;
        let len = io.first().map_or(0, |c| c.len());
        // A module promises finite output for finite input only, and one NaN can latch a
        // detector until the next reset: nothing non-finite goes into the chain.
        for ch in io.iter_mut() {
            for v in ch.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                    self.nonfinite_in += 1;
                }
            }
        }
        let mut delay = 0usize;
        for (k, slot) in self.slots.iter_mut().enumerate() {
            if metering {
                self.meters[k].push_block(io);
            }
            match (&mut self.key, slot.keyed) {
                (Some(line), true) if key_given => {
                    if delay > KEY_DELAY_MAX {
                        line.late += len as u64;
                    }
                    let back = delay.min(KEY_DELAY_MAX);
                    for (ring, scratch) in line.ring.iter().zip(line.scratch.iter_mut()) {
                        let mask = ring.len() - 1;
                        let from = line.pos.wrapping_sub(back);
                        for (i, s) in scratch[..len].iter_mut().enumerate() {
                            *s = ring[from.wrapping_add(i) & mask];
                        }
                    }
                    match line.scratch.as_slice() {
                        [a] => slot.module.process_keyed(io, Some(&[&a[..len]])),
                        [a, b] => slot.module.process_keyed(io, Some(&[&a[..len], &b[..len]])),
                        _ => slot.module.process_keyed(io, None),
                    }
                }
                (_, true) => slot.module.process_keyed(io, None),
                _ => slot.module.process(io),
            }
            delay += slot.module.latency();
            // safety net, not a licence: a module must never produce these (the shared tests
            // check the module itself). Subnormals are flushed so no later stage pays for them.
            for ch in io.iter_mut() {
                for v in ch.iter_mut() {
                    if v.abs() < 1e-30 {
                        *v = 0.0;
                    } else if !v.is_finite() {
                        *v = 0.0;
                        self.nonfinite += 1;
                    }
                }
            }
        }
        if metering {
            self.meters[self.slots.len()].push_block(io);
        }
        self.processed += len as u64;
    }

    // ---------------------------------------------------------------------------------------
    // parameters (for front ends; agents go through `handle`)
    // ---------------------------------------------------------------------------------------

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn specs(&self, slot: usize) -> &[ParamSpec] {
        &self.slots[slot].specs
    }

    pub fn info(&self, slot: usize) -> &ModuleInfo {
        &self.slots[slot].info
    }

    pub fn value(&self, slot: usize, index: usize) -> f64 {
        self.slots[slot].values[index]
    }

    /// Set one parameter from the host side (automation, state restore). Returns whether the
    /// value changed. Does not show up in `take_changes`.
    pub fn set_value(&mut self, slot: usize, index: usize, value: f64) -> bool {
        let s = &mut self.slots[slot];
        let q = s.specs[index].quantize(value);
        if s.values[index] == q {
            return false;
        }
        s.values[index] = q;
        s.module.set(index, q);
        true
    }

    /// Parameters changed by commands since the last call.
    pub fn take_changes(&mut self) -> Vec<Change> {
        std::mem::take(&mut self.changes)
    }

    fn apply(&mut self, slot: usize, sets: &[(usize, f64)]) {
        for &(index, value) in sets {
            if self.set_value(slot, index, value) {
                self.changes.push(Change { slot, index, value });
            }
        }
    }

    // ---------------------------------------------------------------------------------------
    // chain text
    // ---------------------------------------------------------------------------------------

    pub fn chain_text(&self) -> String {
        self.slots.iter().map(|s| s.state_line() + "\n").collect()
    }

    /// Replace the chain (or, for a fixed single-module session, that module's values) from text.
    /// On an error nothing changes.
    pub fn load_chain(&mut self, text: &str) -> Result<(), String> {
        let lines = chain::parse(text)?;
        let as_json: Vec<Vec<(String, Value)>> = lines.iter().map(|l| l.args.iter().map(|(k, v)| (k.clone(), Value::String(v.clone()))).collect()).collect();
        let Some(factory) = self.factory else {
            // fixed: exactly the line of our module; everything not mentioned goes to its default
            let slot = &self.slots[0];
            if lines.len() != 1 || lines[0].module != slot.info.id {
                return Err(format!("this instance is a fixed '{}': load takes one line that starts with '{}'", slot.info.id, slot.info.id));
            }
            let sets = slot.resolve(as_json[0].iter().map(|(k, v)| (k.as_str(), v)))?;
            let mut values: Vec<f64> = slot.specs.iter().map(|s| s.quantize(s.default)).collect();
            for (i, v) in sets {
                values[i] = v;
            }
            let all: Vec<(usize, f64)> = values.into_iter().enumerate().collect();
            self.apply(0, &all);
            return Ok(());
        };
        let mut slots: Vec<Slot> = Vec::new();
        for (line, args) in lines.iter().zip(&as_json) {
            let module = (factory.create)(&line.module).ok_or_else(|| format!("no module '{}'. Modules: {}", line.module, (factory.ids)().join(", ")))?;
            let name = match &line.name {
                Some(n) => n.clone(),
                None => {
                    let same = slots.iter().filter(|s| s.info.id == line.module).count();
                    if same == 0 {
                        line.module.clone()
                    } else {
                        format!("{}{}", line.module, same + 1)
                    }
                }
            };
            if slots.iter().any(|s| s.name == name) {
                return Err(format!("two slots are named '{name}'"));
            }
            let mut slot = Slot::new(module, name);
            for (i, v) in slot.resolve(args.iter().map(|(k, v)| (k.as_str(), v)))? {
                slot.values[i] = v;
                slot.module.set(i, v);
            }
            slots.push(slot);
        }
        self.slots = slots;
        self.previous = None;
        self.changes.clear();
        if self.is_prepared() {
            self.prepare(self.sr, self.channels);
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // reports
    // ---------------------------------------------------------------------------------------

    pub fn report(&self) -> Value {
        let n = self.slots.len();
        let metered = self.meters.len() == n + 1;
        let mut slots = Vec::new();
        for (k, slot) in self.slots.iter().enumerate() {
            let mut o = json!({"name": slot.name, "module": slot.info.id, "latency": slot.module.latency(), "did": slot.module.report()});
            if metered {
                o["in"] = self.meters[k].levels().json();
                o["out"] = self.meters[k + 1].levels().json();
                o["change"] = change_json(&self.meters[k], &self.meters[k + 1]);
            }
            slots.push(o);
        }
        let mut r = json!({
            "seconds": if self.sr > 0.0 { (self.processed as f64 / self.sr * 1000.0).round() / 1000.0 } else { 0.0 },
            "sr": self.sr, "channels": self.channels, "latency": self.latency(), "slots": slots,
        });
        if metered {
            r["in"] = self.meters[0].levels().json();
            r["out"] = self.meters[n].levels().json();
            if n > 1 {
                r["change"] = change_json(&self.meters[0], &self.meters[n]);
            }
        }
        let mut problems: Vec<String> = Vec::new();
        if let Some(line) = &self.key {
            // what the chain's keyed modules were given (each says in its own report whether it listened)
            r["key"] = json!({
                "given": line.given > 0,
                "peak_db": if line.peak > 0.0 { (200.0 * (line.peak as f64).log10()).round() / 10.0 } else { -200.0 },
            });
            if line.given > 0 && line.absent > 0 {
                r["key"]["note"] = json!("the key came and went during this run");
            }
            if line.late > 0 {
                problems.push(format!("the modules in front of a keyed module delay the signal by more than {KEY_DELAY_MAX} samples: its key arrives early"));
            }
        }
        if self.nonfinite_in > 0 {
            problems.push(format!("{} non-finite samples (NaN or infinity) arrived at the input and were replaced by silence: look at what feeds this chain", self.nonfinite_in));
        }
        if self.nonfinite > 0 {
            problems.push(format!("{} non-finite samples were produced and replaced by silence: a module is broken", self.nonfinite));
        }
        if !problems.is_empty() {
            r["problem"] = json!(problems.join("; "));
        }
        r
    }

    // ---------------------------------------------------------------------------------------
    // commands
    // ---------------------------------------------------------------------------------------

    /// Run one command. Never panics on bad input; a failed command changes nothing.
    pub fn handle(&mut self, req: &Value) -> Value {
        match self.dispatch(req) {
            Ok(mut v) => {
                v["ok"] = json!(true);
                v
            }
            Err(e) => json!({"ok": false, "error": e}),
        }
    }

    /// The slot `at` names (a name, or a number from 1), or the only slot.
    fn target(&self, req: &Value) -> Result<Option<usize>, String> {
        let names = || self.slots.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ");
        match req.get("at") {
            None | Some(Value::Null) => Ok(if self.slots.len() == 1 { Some(0) } else { None }),
            Some(v) => {
                let text = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if let Some(i) = self.slots.iter().position(|s| s.name == text) {
                    return Ok(Some(i));
                }
                match text.parse::<usize>() {
                    Ok(i) if i >= 1 && i <= self.slots.len() => Ok(Some(i - 1)),
                    _ => Err(format!("no slot '{text}'. Slots: {}", names())),
                }
            }
        }
    }

    fn need_target(&self, req: &Value) -> Result<usize, String> {
        self.target(req)?.ok_or_else(|| {
            if self.slots.is_empty() {
                "the chain is empty: load one first".to_string()
            } else {
                format!("the chain has several slots: say which with at=<slot>. Slots: {}", self.slots.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", "))
            }
        })
    }

    fn dispatch(&mut self, req: &Value) -> Result<Value, String> {
        let obj = req.as_object().ok_or("a request is a JSON object with a \"cmd\"")?;
        let cmd = obj.get("cmd").and_then(|c| c.as_str()).ok_or("a request needs \"cmd\"")?;
        let flag = |key: &str| matches!(obj.get(key), Some(Value::Bool(true))) || obj.get(key).and_then(|v| v.as_str()).is_some_and(|s| matches!(s, "true" | "on" | "yes" | "1"));
        match cmd {
            "ping" => Ok(json!({"pult": crate::VERSION})),
            "status" => {
                let slots: Vec<Value> = self.slots.iter().map(|s| json!({"name": s.name, "module": s.info.id, "latency": s.module.latency(), "keyed": s.keyed})).collect();
                let latency = self.latency();
                Ok(json!({
                    "pult": crate::VERSION, "prepared": self.is_prepared(), "sr": self.sr, "channels": self.channels,
                    "latency": latency, "latency_ms": if self.sr > 0.0 { (latency as f64 / self.sr * 1e5).round() / 100.0 } else { 0.0 },
                    "processed_s": if self.sr > 0.0 { (self.processed as f64 / self.sr * 1000.0).round() / 1000.0 } else { 0.0 },
                    "slots": slots,
                }))
            }
            "params" | "get" => {
                let one = |s: &Slot| {
                    if cmd == "params" {
                        json!({"name": s.name, "module": s.info.id, "params": s.specs.iter().zip(&s.values).map(|(p, &v)| p.describe(v)).collect::<Vec<_>>()})
                    } else {
                        let (values, display) = s.values_json();
                        json!({"name": s.name, "module": s.info.id, "values": values, "display": display})
                    }
                };
                match self.target(req)? {
                    Some(i) => Ok(one(&self.slots[i])),
                    None => Ok(json!({"slots": self.slots.iter().map(one).collect::<Vec<_>>()})),
                }
            }
            "set" => {
                let slot = self.need_target(req)?;
                let sets = self.slots[slot].resolve(obj.iter().filter(|(k, _)| !matches!(k.as_str(), "cmd" | "at")).map(|(k, v)| (k.as_str(), v)))?;
                if sets.is_empty() {
                    return Err("set needs at least one <id>=<value>".into());
                }
                let before = self.latency();
                self.apply(slot, &sets);
                let s = &self.slots[slot];
                let mut out = Map::new();
                for &(i, _) in &sets {
                    out.insert(s.specs[i].id.clone(), json!(s.specs[i].display(s.values[i])));
                }
                let mut r = json!({"name": s.name, "set": out});
                if self.latency() != before {
                    r["latency"] = json!(self.latency());
                }
                Ok(r)
            }
            "defaults" => {
                let slot = self.need_target(req)?;
                let all: Vec<(usize, f64)> = self.slots[slot].specs.iter().enumerate().map(|(i, s)| (i, s.quantize(s.default))).collect();
                self.apply(slot, &all);
                Ok(json!({"name": self.slots[slot].name, "chain": self.slots[slot].state_line()}))
            }
            "report" => {
                let mut r = self.report();
                if let Some(p) = &self.previous {
                    r["previous"] = p.clone();
                }
                if flag("reset") {
                    self.clear_statistics();
                    for slot in &mut self.slots {
                        slot.module.clear_report();
                    }
                    self.previous = None;
                }
                Ok(r)
            }
            "chain" | "state" => Ok(json!({"chain": self.chain_text()})),
            "load" => {
                let text = obj.get("chain").or_else(|| obj.get("text")).and_then(|v| v.as_str()).ok_or("load needs chain=<text>")?;
                self.load_chain(text)?;
                Ok(json!({"chain": self.chain_text(), "latency": self.latency()}))
            }
            "modules" => {
                let list: Vec<Value> = match self.factory {
                    Some(f) => (f.ids)().iter().filter_map(|id| (f.create)(id)).map(|m| json!({"id": m.info().id, "name": m.info().name, "summary": m.info().summary})).collect(),
                    None => self.slots.iter().map(|s| json!({"id": s.info.id, "name": s.info.name, "summary": s.info.summary})).collect(),
                };
                Ok(json!({"modules": list}))
            }
            "help" => {
                let topic = obj.get("topic").and_then(|v| v.as_str());
                let module_help = |m: &dyn Module| {
                    let info = m.info();
                    let mut text = format!("{} ({}): {}\n\n{}\n\nParameters:\n", info.name, info.id, info.summary, info.help.trim());
                    for p in m.params() {
                        text.push_str(&format!("  {:<12} {:<22} default {:<10} {}\n", p.id, param_range(&p), p.display(p.default), p.help));
                    }
                    text
                };
                let text = match topic {
                    None | Some("") => {
                        let mut t = include_str!("help.txt").to_string();
                        match self.factory {
                            Some(f) => {
                                t.push_str("\nModules:\n");
                                for id in (f.ids)() {
                                    if let Some(m) = (f.create)(id) {
                                        t.push_str(&format!("  {:<10} {}\n", id, m.info().summary));
                                    }
                                }
                            }
                            None => {
                                t.push_str("\nThis instance:\n\n");
                                t.push_str(&module_help(self.slots[0].module.as_ref()));
                            }
                        }
                        t
                    }
                    Some(id) => {
                        if let Some(s) = self.slots.iter().find(|s| s.info.id == id || s.name == id) {
                            module_help(s.module.as_ref())
                        } else if let Some(m) = self.factory.and_then(|f| (f.create)(id)) {
                            module_help(m.as_ref())
                        } else {
                            return Err(format!("no help topic '{id}'"));
                        }
                    }
                };
                Ok(json!({"text": text}))
            }
            other => Err(format!("unknown command '{other}'. Commands: status, params, get, set, defaults, report, chain, load, modules, help")),
        }
    }
}

fn param_range(p: &ParamSpec) -> String {
    use crate::param::Kind;
    match &p.kind {
        Kind::Float { min, max, .. } => format!("{} .. {}", p.plain(*min), p.display(*max)),
        Kind::Int { min, max } => format!("{min} .. {max} {}", p.unit),
        Kind::Bool => "on | off".into(),
        Kind::Enum(c) => c.join(" | "),
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    use crate::module::{Module, ModuleInfo};

    /// A pure delay of `n` samples.
    struct Late {
        n: usize,
        buf: Vec<Vec<f32>>,
        pos: usize,
    }

    /// Replaces its input by its key (silence without one), and says so.
    struct Echo;

    fn info(id: &'static str) -> ModuleInfo {
        ModuleInfo { id, name: id, summary: "", help: "" }
    }

    impl Module for Late {
        fn info(&self) -> ModuleInfo {
            info("late")
        }
        fn params(&self) -> Vec<ParamSpec> {
            Vec::new()
        }
        fn prepare(&mut self, _sr: f64, channels: usize) {
            self.buf = vec![vec![0.0; self.n]; channels];
            self.pos = 0;
        }
        fn set(&mut self, _index: usize, _value: f64) {}
        fn reset(&mut self) {
            self.buf.iter_mut().for_each(|b| b.fill(0.0));
            self.pos = 0;
        }
        fn latency(&self) -> usize {
            self.n
        }
        fn process(&mut self, io: &mut [&mut [f32]]) {
            for i in 0..io[0].len() {
                for (c, ch) in io.iter_mut().enumerate() {
                    std::mem::swap(&mut ch[i], &mut self.buf[c][self.pos]);
                }
                self.pos = (self.pos + 1) % self.n;
            }
        }
        fn clear_report(&mut self) {}
        fn report(&self) -> Value {
            json!({})
        }
    }

    impl Module for Echo {
        fn info(&self) -> ModuleInfo {
            info("echo")
        }
        fn params(&self) -> Vec<ParamSpec> {
            Vec::new()
        }
        fn prepare(&mut self, _sr: f64, _channels: usize) {}
        fn set(&mut self, _index: usize, _value: f64) {}
        fn reset(&mut self) {}
        fn latency(&self) -> usize {
            0
        }
        fn process(&mut self, io: &mut [&mut [f32]]) {
            self.process_keyed(io, None)
        }
        fn keyed(&self) -> bool {
            true
        }
        fn process_keyed(&mut self, io: &mut [&mut [f32]], key: Option<&[&[f32]]>) {
            for (c, ch) in io.iter_mut().enumerate() {
                match key {
                    Some(k) => ch.copy_from_slice(k[c]),
                    None => ch.fill(0.0),
                }
            }
        }
        fn clear_report(&mut self) {}
        fn report(&self) -> Value {
            json!({})
        }
    }

    fn toy(id: &str) -> Option<Box<dyn Module>> {
        match id {
            "late" => Some(Box::new(Late { n: 3000, buf: Vec::new(), pos: 0 })),
            "echo" => Some(Box::new(Echo)),
            _ => None,
        }
    }

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|i| ((i * 7919) % 1000) as f32 * scale).collect()
    }

    fn run(session: &mut Session, x: &[Vec<f32>], key: Option<&[Vec<f32>]>, block: usize) -> Vec<Vec<f32>> {
        let mut out = x.to_vec();
        let n = out[0].len();
        let mut pos = 0;
        while pos < n {
            let end = (pos + block).min(n);
            let mut io: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[pos..end]).collect();
            let k: Option<Vec<&[f32]>> = key.map(|k| k.iter().map(|c| &c[pos..end]).collect());
            session.process_keyed(&mut io, k.as_deref());
            pos = end;
        }
        out
    }

    /// The key reaches a keyed slot delayed by the latency in front of it, whatever the block
    /// size; a one-channel key serves both channels; no key = None for the module.
    #[test]
    fn the_key_is_delayed_with_the_signal() {
        let factory = Factory { create: toy, ids: || vec!["late", "echo"] };
        let n = 20_000;
        let x = vec![ramp(n, 0.001), ramp(n, -0.0005)];
        let key = vec![ramp(n, 0.0003), ramp(n, 0.0002)];
        for block in [1usize, 100, 1024, 1025, 4096, n] {
            let mut s = Session::from_chain_text(factory, "late\nlate\necho").unwrap();
            s.prepare(48000.0, 2);
            assert!(s.keyed());
            let y = run(&mut s, &x, Some(&key), block);
            for c in 0..2 {
                assert!(y[c][..6000].iter().all(|v| *v == 0.0), "block {block}: the key arrived early");
                assert!(y[c][6000..] == key[c][..n - 6000], "block {block}: the key is not delayed by the 6000 samples in front of the slot");
            }
            assert_eq!(s.report()["key"]["given"], json!(true));
            // one key channel for both
            let mut s = Session::from_chain_text(factory, "late\necho").unwrap();
            s.prepare(48000.0, 2);
            let y = run(&mut s, &x, Some(&key[..1]), block);
            assert!(y[0][3000..] == key[0][..n - 3000] && y[1] == y[0], "block {block}: mono key");
            // nothing connected
            let mut s = Session::from_chain_text(factory, "echo").unwrap();
            s.prepare(48000.0, 2);
            let y = run(&mut s, &x, None, block);
            assert!(y.iter().all(|c| c.iter().all(|v| *v == 0.0)));
            assert_eq!(s.report()["key"]["given"], json!(false));
        }
        // a long run: the delay line wraps around several times
        let long = 400_000;
        let (lx, lkey) = (vec![ramp(long, 0.001)], vec![ramp(long, 0.0003)]);
        let mut s = Session::from_chain_text(factory, "late\necho").unwrap();
        s.prepare(48000.0, 1);
        let y = run(&mut s, &lx, Some(&lkey), 4096);
        assert!(y[0][3000..] == lkey[0][..long - 3000], "the key after the delay line wrapped");
        // an empty key is no key
        let mut io = vec![0.5f32; 64];
        s.process_keyed(&mut [&mut io[..]], Some(&[]));
        assert!(io.iter().all(|v| *v == 0.0));
        // `reset` empties the line
        s.reset();
        let y = run(&mut s, &[vec![0.0; 6000]], Some(&[vec![0.0; 6000]]), 512);
        assert!(y[0].iter().all(|v| *v == 0.0), "the key of before the reset came out after it");
        // a chain without a keyed slot ignores the key and reports none
        let mut s = Session::from_chain_text(factory, "late").unwrap();
        s.prepare(48000.0, 2);
        assert!(!s.keyed());
        let y = run(&mut s, &x, Some(&key), 512);
        assert!(y[0][3000..] == x[0][..n - 3000]);
        assert!(s.report().get("key").is_none());
    }
}
