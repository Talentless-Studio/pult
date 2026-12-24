//! The tests every Pult module must pass, and the signals and helpers for a module's own tests.
//!
//! A module's `tests/standard.rs` is one macro call:
//!
//! ```ignore
//! pult_testkit::standard_tests! {
//!     module: pult_limiter::Limiter::new(),
//!     // settings under which the module must not change the signal (apart from its latency)
//!     neutral: [("gain", "0"), ("ceiling", "0")],
//!     // settings under which it clearly works on the test programme
//!     active: [("gain", "12")],
//! }
//! ```
//!
//! What is checked (one `#[test]` each, so a failure names the rule):
//! schema sanity; neutral settings are a pure delay of exactly `latency()` samples; the latency
//! at the defaults; block-size independence (bit-exact); determinism and `reset`; finite output
//! and no denormals under abuse; agreement between 44.1 / 48 / 96 kHz; mono == dual mono;
//! parameter changes while running; no allocation in `process` / `set` / `reset`; the report;
//! the key (side chain) input, for a module that has one.
//!
//! "REAPER render == offline render" needs a REAPER and lives in `reaper/e2e.py`.
pub mod signal;

pub use pult_core::Module;
use pult_core::{ParamSpec, Session, RESERVED_IDS};
use serde_json::Value;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

pub struct Suite {
    pub make: fn() -> Box<dyn Module>,
    pub neutral: Vec<(&'static str, &'static str)>,
    pub active: Vec<(&'static str, &'static str)>,
    /// false for a module that treats the two channels differently on purpose
    pub dual_mono: bool,
}

pub const RATES: [f64; 3] = [44100.0, 48000.0, 96000.0];

// -------------------------------------------------------------------------------------------
// helpers (also for a module's own tests)
// -------------------------------------------------------------------------------------------

/// Set parameters by id from text values ("-1dB", "opto", "on"), as a chain file would.
pub fn apply(module: &mut dyn Module, settings: &[(&str, &str)]) {
    let specs = module.params();
    for (id, text) in settings {
        let i = specs.iter().position(|s| s.id == *id).unwrap_or_else(|| panic!("no parameter '{id}'"));
        let v = specs[i].parse(text).unwrap_or_else(|e| panic!("{e}"));
        module.set(i, v);
    }
}

/// A fresh module with `settings`, prepared.
pub fn prepared(suite: &Suite, settings: &[(&str, &str)], sr: f64, channels: usize) -> Box<dyn Module> {
    let mut m = (suite.make)();
    set_defaults(m.as_mut());
    apply(m.as_mut(), settings);
    m.prepare(sr, channels);
    m
}

/// A session around a fresh module with `settings`. The settings go in THROUGH the session: a
/// session puts every parameter of a module it is given at its default, so settings applied to
/// the module beforehand would be lost (the first version of two tests here ran at the defaults
/// because of that, and missed a rate-dependent filter).
pub fn session_with(suite: &Suite, settings: &[(&str, &str)]) -> Session {
    let mut s = Session::single((suite.make)());
    for (id, text) in settings {
        let i = s.specs(0).iter().position(|p| p.id == *id).unwrap_or_else(|| panic!("no parameter '{id}'"));
        let v = s.specs(0)[i].parse(text).unwrap_or_else(|e| panic!("{e}"));
        s.set_value(0, i, v);
    }
    for (id, text) in settings {
        let i = s.specs(0).iter().position(|p| p.id == *id).unwrap();
        assert_eq!(s.value(0, i), s.specs(0)[i].parse(text).unwrap(), "the session did not take {id}={text}");
    }
    s
}

pub fn set_defaults(module: &mut dyn Module) {
    for (i, s) in module.params().iter().enumerate() {
        module.set(i, s.quantize(s.default));
    }
}

/// Run planar audio through a module in blocks of the given sizes (cycled).
pub fn run(module: &mut dyn Module, input: &[Vec<f32>], blocks: &[usize]) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = input.to_vec();
    let n = out[0].len();
    let (mut pos, mut b) = (0, 0);
    while pos < n {
        let len = blocks[b % blocks.len()].max(1).min(n - pos);
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[pos..pos + len]).collect();
        module.process(&mut slices);
        pos += len;
        b += 1;
    }
    out
}

/// `run` with a key signal (None: nothing connected), through `process_keyed`.
pub fn run_keyed(module: &mut dyn Module, input: &[Vec<f32>], key: Option<&[Vec<f32>]>, blocks: &[usize]) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = input.to_vec();
    let n = out[0].len();
    let (mut pos, mut b) = (0, 0);
    while pos < n {
        let len = blocks[b % blocks.len()].max(1).min(n - pos);
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[pos..pos + len]).collect();
        let k: Option<Vec<&[f32]>> = key.map(|k| k.iter().map(|c| &c[pos..pos + len]).collect());
        module.process_keyed(&mut slices, k.as_deref());
        pos += len;
        b += 1;
    }
    out
}

/// The same through a `Session` (what actually ships: meters and the output safety net included).
pub fn run_session(session: &mut Session, input: &[Vec<f32>], block: usize) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = input.to_vec();
    let n = out[0].len();
    let mut pos = 0;
    while pos < n {
        let len = block.min(n - pos);
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[pos..pos + len]).collect();
        session.process(&mut slices);
        pos += len;
    }
    out
}

pub fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Largest |a - b| in dB relative to full scale (-200 when identical).
pub fn diff_db(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let d = a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs()));
    if d == 0.0 {
        -200.0
    } else {
        20.0 * d.log10()
    }
}

/// Lag (in samples, 0..=max_lag) at which `out` correlates best with `input`.
pub fn best_lag(input: &[f32], out: &[f32], max_lag: usize) -> usize {
    let n = input.len() - max_lag;
    let mut best = (0, f64::MIN);
    for lag in 0..=max_lag {
        let c: f64 = (0..n).map(|i| input[i] as f64 * out[i + lag] as f64).sum();
        if c > best.1 {
            best = (lag, c);
        }
    }
    best.0
}

fn lcg(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed >> 8
}

fn channels_of(mono: &[f32], channels: usize) -> Vec<Vec<f32>> {
    // the second channel is a different signal (reversed in time and softer), not a copy
    let mut v = vec![mono.to_vec()];
    if channels == 2 {
        v.push(mono.iter().rev().map(|x| x * 0.7).collect());
    }
    v
}

// -------------------------------------------------------------------------------------------
// the rules
// -------------------------------------------------------------------------------------------

pub fn params_are_sane(suite: &Suite) {
    let m = (suite.make)();
    let info = m.info();
    assert!(!info.id.is_empty() && info.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()), "module id '{}' must be lower-case letters and digits", info.id);
    assert!(info.help.len() > 200, "the module needs a manual (ModuleInfo::help): when to use it, how to read its report");
    let specs = m.params();
    assert_eq!(specs, m.params(), "params() must return the same list every time");
    let mut seen = std::collections::HashSet::new();
    for s in &specs {
        assert!(seen.insert(s.id.clone()), "duplicate parameter id '{}'", s.id);
        assert!(!RESERVED_IDS.contains(&s.id.as_str()), "parameter id '{}' is reserved by the protocol", s.id);
        assert!(!s.id.is_empty() && s.id.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '.'), "parameter id '{}': use [a-z0-9_.]", s.id);
        assert!(!s.help.is_empty(), "parameter '{}' needs a help line", s.id);
        assert!(
            !["wet", "bypass", "delta"].contains(&s.name.to_ascii_lowercase().as_str()),
            "parameter '{}' is displayed as '{}': REAPER adds its own 'Wet', 'Bypass' and 'Delta' to every plugin, and a script that looks a parameter up by name gets the wrong one; pick another display name (the id can stay)",
            s.id,
            s.name
        );
        assert!(s.min() < s.max(), "parameter '{}': empty range", s.id);
        let d = s.quantize(s.default);
        assert!((d - s.default).abs() < 1e-6, "parameter '{}': the default {} is not on the step grid or outside the range", s.id, s.default);
        for v in [s.min(), s.max(), s.default] {
            let q = s.quantize(v);
            assert_eq!(s.parse(&s.plain(q)).unwrap(), q, "parameter '{}': {} does not survive plain text", s.id, q);
            assert_eq!(s.parse(&s.display(q)).unwrap(), q, "parameter '{}': {} does not survive display text", s.id, q);
        }
    }
    for (id, _) in suite.neutral.iter().chain(&suite.active) {
        assert!(specs.iter().any(|s| s.id == *id), "the suite names an unknown parameter '{id}'");
    }
}

pub fn neutral_is_a_pure_delay(suite: &Suite) {
    for sr in RATES {
        for channels in [1usize, 2] {
            let mut m = prepared(suite, &suite.neutral, sr, channels);
            let lat = m.latency();
            // an impulse comes out exactly `latency` samples later, unchanged
            let mut imp = vec![vec![0.0f32; lat + 4096]; channels];
            for c in imp.iter_mut() {
                c[100] = 0.5;
            }
            let out = run(m.as_mut(), &imp, &[512]);
            for c in 0..channels {
                let at = out[c].iter().position(|v| v.abs() > 1e-4).unwrap_or_else(|| panic!("{sr} Hz, {channels} ch: the impulse never came out"));
                assert_eq!(at, 100 + lat, "{sr} Hz, {channels} ch: latency() says {lat}, the impulse arrived after {}", at as i64 - 100);
            }
            // programme material is untouched
            m.reset();
            let x = channels_of(&signal::programme(sr, 2.0, -12.0), channels);
            let y = run(m.as_mut(), &x, &[1024]);
            for c in 0..channels {
                let d = diff_db(&x[c][..x[c].len() - lat], &y[c][lat..]);
                assert!(d <= -120.0, "{sr} Hz, {channels} ch, channel {c}: neutral settings change the signal ({d:.1} dB; must be below -120)");
            }
        }
    }
}

pub fn latency_is_exact_at_defaults(suite: &Suite) {
    for sr in RATES {
        let mut m = prepared(suite, &[], sr, 1);
        let lat = m.latency();
        // quiet, so dynamics stay out of it
        let x = vec![signal::noise((sr * 1.5) as usize + lat, 3, 0.001)];
        let y = run(m.as_mut(), &x, &[777]);
        let lag = best_lag(&x[0], &y[0], lat + 64);
        assert_eq!(lag, lat, "{sr} Hz: latency() says {lat}, the output lines up at {lag}");
    }
}

pub fn block_size_does_not_matter(suite: &Suite) {
    let sr = 48000.0;
    for (name, settings) in [("default", &Vec::new()), ("neutral", &suite.neutral), ("active", &suite.active)] {
        for channels in [1usize, 2] {
            let x = channels_of(&signal::programme(sr, 2.0, -3.0), channels);
            let reference = run(prepared(suite, settings, sr, channels).as_mut(), &x, &[x[0].len()]);
            let mut seed = 99u32;
            let random: Vec<usize> = (0..64).map(|_| 1 + (lcg(&mut seed) % 700) as usize).collect();
            for blocks in [&[1usize][..], &[64], &[480], &[4096], &random] {
                let y = run(prepared(suite, settings, sr, channels).as_mut(), &x, blocks);
                for c in 0..channels {
                    assert!(y[c] == reference[c], "{name} settings, {channels} ch: blocks of {:?}.. give a different output ({:.1} dB)", &blocks[..blocks.len().min(3)], diff_db(&y[c], &reference[c]));
                }
            }
        }
    }
}

pub fn deterministic_and_reset_restores(suite: &Suite) {
    let sr = 48000.0;
    let x = channels_of(&signal::programme(sr, 1.5, -3.0), 2);
    let mut a = prepared(suite, &suite.active, sr, 2);
    let first = run(a.as_mut(), &x, &[512]);
    let report_first = a.report();
    a.reset();
    let again = run(a.as_mut(), &x, &[512]);
    assert!(first == again, "the same input after reset() gives a different output: reset() leaves state behind");
    assert_eq!(report_first, a.report(), "the same run after reset() gives a different report");
    let fresh = run(prepared(suite, &suite.active, sr, 2).as_mut(), &x, &[512]);
    assert!(first == fresh, "two instances with the same settings disagree");
    // settings fully determine the behaviour: wander through other values, come back, reset
    let mut b = prepared(suite, &[], sr, 2);
    run(b.as_mut(), &x, &[512]);
    set_defaults(b.as_mut());
    apply(b.as_mut(), &suite.active);
    b.reset();
    let wandered = run(b.as_mut(), &x, &[512]);
    assert!(first == wandered, "an instance that had other settings before differs from a fresh one");
}

pub fn finite_and_no_denormals(suite: &Suite) {
    let sr = 48000.0;
    for settings in [&Vec::new(), &suite.active] {
        let mut s = session_with(suite, settings);
        s.prepare(sr, 2);
        let n = sr as usize;
        let mut abuse: Vec<f32> = Vec::new();
        abuse.extend(std::iter::repeat(0.0).take(n / 4)); // silence
        abuse.extend(std::iter::repeat(1e-30).take(n / 4)); // almost nothing
        abuse.extend((0..n / 2).map(|i| if (i / 37) % 2 == 0 { 1.0 } else { -1.0 })); // full-scale square
        abuse.extend(signal::noise(n / 2, 5, 4.0)); // +12 dBFS noise
        abuse.extend(std::iter::repeat(0.9).take(n / 4)); // DC
        abuse.extend((0..n / 4).map(|i| if i % 1000 == 0 { 1.0 } else { 0.0 })); // clicks
        abuse.extend(signal::programme(sr, 1.0, 0.0));
        abuse.extend(std::iter::repeat(0.0).take(3 * n)); // long silence: tails decay through tiny values
        // both channels go silent together (the second is softer, not reversed as in
        // `channels_of`): a module that couples the channels (delay, reverb) must be judged after
        // ALL its input has stopped
        let x = vec![abuse.clone(), abuse.iter().map(|v| v * 0.7).collect()];
        let y = run_session(&mut s, &x, 256);
        for (c, ch) in y.iter().enumerate() {
            for (i, &v) in ch.iter().enumerate() {
                assert!(v.is_finite(), "channel {c}, sample {i}: {v}");
                assert!(v == 0.0 || v.abs() >= f32::MIN_POSITIVE, "channel {c}, sample {i}: denormal {v:e}");
                assert!(v.abs() < 1e4, "channel {c}, sample {i}: {v} (runaway)");
            }
        }
        let report = s.report();
        assert!(report.get("problem").is_none(), "{}", report["problem"]);
        let tail = &y[0][y[0].len() - n / 2..];
        assert!(peak(tail) < 1e-3, "2.5 s after the input stopped the output is still at {:.1} dBFS", 20.0 * (peak(tail) as f64).log10());
    }
}

pub fn rates_agree(suite: &Suite) {
    // The programme is defined in continuous time, so every rate gets the same sound. Twice: loud
    // (the module works) and quiet (-40 dBFS: what is left is the module's linear response, which
    // a loud pass can hide behind its own distortion: a filter designed for 48 kHz and reused at
    // 96 kHz was found that way).
    for level in [-3.0, -40.0] {
        let mut results: Vec<(f64, Value, f64)> = Vec::new();
        for sr in RATES {
            let mut s = session_with(suite, &suite.active);
            s.prepare(sr, 1);
            let x = vec![signal::programme(sr, 4.0, level)];
            run_session(&mut s, &x, 1024);
            results.push((sr, s.report(), s.latency() as f64 / sr * 1000.0));
        }
        let (_, base, base_ms) = &results[1];
        for (sr, r, ms) in &results {
            let d = |path: &[&str]| {
                let get = |v: &Value| path.iter().fold(v.clone(), |v, k| v[*k].clone()).as_f64().unwrap();
                get(r) - get(base)
            };
            let at = format!("{sr} Hz, programme at {level} dBFS");
            assert!(d(&["out", "lufs"]).abs() < 0.3, "{at}: output loudness differs from 48 kHz by {:.2} LU", d(&["out", "lufs"]));
            assert!(d(&["out", "true_peak_db"]).abs() < 0.5, "{at}: output true peak differs from 48 kHz by {:.2} dB", d(&["out", "true_peak_db"]));
            // within half a millisecond, or 10 % for a block transform whose frame is a power of two
            // samples (2048 samples are 46.4 ms at 44.1 kHz and 42.7 ms at 48 kHz)
            assert!((ms - base_ms).abs() < 0.5f64.max(0.1 * base_ms), "{at}: latency {ms:.2} ms vs {base_ms:.2} ms at 48 kHz");
            // tone: the bands that carry the programme (within 30 dB of its strongest band), up to 12.5 kHz
            let (tone, base_tone) = (r["slots"][0]["change"]["tone"].as_array().unwrap(), base["slots"][0]["change"]["tone"].as_array().unwrap());
            let top = base_tone.iter().map(|b| b["in_db"].as_f64().unwrap()).fold(f64::MIN, f64::max);
            for b in base_tone {
                let name = b["band"].as_str().unwrap();
                if matches!(name, "16k" | "20k") || b["in_db"].as_f64().unwrap() < top - 30.0 {
                    continue;
                }
                if let Some(t) = tone.iter().find(|t| t["band"] == b["band"]) {
                    let diff = t["db"].as_f64().unwrap() - b["db"].as_f64().unwrap();
                    assert!(diff.abs() < 0.75, "{at}: the {name} Hz band changes by {diff:.2} dB more than at 48 kHz");
                }
            }
        }
    }
}

pub fn mono_equals_dual_mono(suite: &Suite) {
    if !suite.dual_mono {
        return;
    }
    let sr = 48000.0;
    let x = signal::programme(sr, 2.0, -3.0);
    let mono = run(prepared(suite, &suite.active, sr, 1).as_mut(), &[x.clone()], &[512]);
    let stereo = run(prepared(suite, &suite.active, sr, 2).as_mut(), &[x.clone(), x], &[512]);
    assert!(stereo[0] == stereo[1], "identical channels come out different ({:.1} dB)", diff_db(&stereo[0], &stereo[1]));
    assert!(mono[0] == stereo[0], "mono and dual mono differ ({:.1} dB)", diff_db(&mono[0], &stereo[0]));
}

pub fn parameter_changes_are_safe(suite: &Suite) {
    let sr = 48000.0;
    let mut m = prepared(suite, &[], sr, 2);
    let specs: Vec<ParamSpec> = m.params();
    let x = channels_of(&signal::programme(sr, 3.0, -3.0), 2);
    let mut out = x.clone();
    let mut seed = 2024u32;
    let mut pos = 0;
    while pos < out[0].len() {
        // a new random value for one parameter every 64 samples
        let i = (lcg(&mut seed) as usize) % specs.len();
        let t = lcg(&mut seed) as f64 / (1u32 << 24) as f64;
        m.set(i, specs[i].quantize(specs[i].min() + t * (specs[i].max() - specs[i].min())));
        let len = 64.min(out[0].len() - pos);
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|c| &mut c[pos..pos + len]).collect();
        m.process(&mut slices);
        pos += len;
    }
    for ch in &out {
        assert!(ch.iter().all(|v| v.is_finite() && v.abs() < 1e4), "parameter changes while running produce non-finite or runaway output");
    }
    assert!(m.latency() < sr as usize, "latency {} after random settings", m.latency());
}

pub fn process_does_not_allocate(suite: &Suite) {
    let sr = 48000.0;
    let mut m = prepared(suite, &suite.active, sr, 2);
    let specs = m.params();
    let mut x = channels_of(&signal::programme(sr, 1.0, -3.0), 2);
    let before = allocations();
    {
        let (l, r) = x.split_at_mut(1);
        let (l, r) = (&mut l[0], &mut r[0]);
        for (k, (a, b)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
            if k % 16 == 5 {
                // every parameter to its extremes and back, mid-stream
                for (i, s) in specs.iter().enumerate() {
                    m.set(i, s.quantize(if k % 32 == 5 { s.min() } else { s.max() }));
                }
            }
            if k == 100 {
                m.reset();
            }
            m.process(&mut [a, b]);
        }
        m.clear_report();
    }
    let count = allocations() - before;
    assert_eq!(count, 0, "process / set / reset / clear_report allocated {count} times: allocate in prepare()");
}

/// The settings that make a keyed module listen to its key: `active` plus every parameter named
/// `key` or `<something>.key` at its last choice (`ext` by convention).
fn key_settings(suite: &Suite) -> Vec<(usize, f64)> {
    let m = (suite.make)();
    m.params().iter().enumerate().filter(|(_, s)| s.id == "key" || s.id.ends_with(".key")).map(|(i, s)| (i, s.quantize(s.max()))).collect()
}

/// The key (side chain) input. A module without one: nothing to check, but it may not have a
/// `key` parameter either. A keyed module: `process` is `process_keyed(None)`; with its `key`
/// parameters at `ext` the key changes what it does, the result does not depend on the block
/// size, stays finite for an ugly key, and nothing allocates.
pub fn key_input_works(suite: &Suite) {
    let sr = 48000.0;
    let listen = key_settings(suite);
    let make = |channels: usize, ext: bool| {
        let mut m = prepared(suite, &suite.active, sr, channels);
        if ext {
            for &(i, v) in &listen {
                m.set(i, v);
            }
            m.reset();
        }
        m
    };
    if !(suite.make)().keyed() {
        assert!(listen.is_empty(), "the module has a `key` parameter but `keyed()` is false: the session will never hand it a key");
        return;
    }
    assert!(!listen.is_empty(), "a keyed module names the parameter that chooses the key `key` or `<band>.key` (last choice: ext)");
    for channels in [1usize, 2] {
        let x = channels_of(&signal::programme(sr, 2.0, -3.0), channels);
        // a key that is loud for the middle second only, a different signal from the input
        let n = x[0].len();
        let burst: Vec<f32> = signal::noise(n, 5, 0.5).iter().enumerate().map(|(i, v)| if i > n / 4 && i < 3 * n / 4 { *v } else { 0.0 }).collect();
        let key = channels_of(&burst, channels);
        let silent = vec![vec![0.0f32; n]; channels];
        // 1. `process` == `process_keyed(None)`, whatever the key parameter says
        for ext in [false, true] {
            let a = run(make(channels, ext).as_mut(), &x, &[512]);
            let b = run_keyed(make(channels, ext).as_mut(), &x, None, &[512]);
            assert!(a == b, "{channels} ch: process() and process_keyed(None) differ");
        }
        // 2. listening to itself, the key is ignored
        let a = run(make(channels, false).as_mut(), &x, &[512]);
        let b = run_keyed(make(channels, false).as_mut(), &x, Some(&key), &[512]);
        assert!(a == b, "{channels} ch: the key changes the output while every key parameter says self");
        // 3. listening to the key: it matters, and the block size does not
        let reference = run_keyed(make(channels, true).as_mut(), &x, Some(&key), &[n]);
        let quiet = run_keyed(make(channels, true).as_mut(), &x, Some(&silent), &[n]);
        assert!(reference != quiet, "{channels} ch: with the key parameters at ext a loud key and a silent key give the same output");
        let mut seed = 7u32;
        let random: Vec<usize> = (0..64).map(|_| 1 + (lcg(&mut seed) % 700) as usize).collect();
        for blocks in [&[1usize][..], &[64], &[4096], &random] {
            let y = run_keyed(make(channels, true).as_mut(), &x, Some(&key), blocks);
            for c in 0..channels {
                assert!(y[c] == reference[c], "{channels} ch, keyed: blocks of {:?}.. give a different output ({:.1} dB)", &blocks[..blocks.len().min(3)], diff_db(&y[c], &reference[c]));
            }
        }
        // 4. an ugly key: huge, tiny, DC; the output stays finite and free of denormals
        let ugly: Vec<f32> = (0..n).map(|i| match (i / 3000) % 4 { 0 => 1.0e6, 1 => 1.0e-35, 2 => -4.0, _ => 0.0 }).collect();
        let y = run_keyed(make(channels, true).as_mut(), &x, Some(&channels_of(&ugly, channels)), &[256]);
        for ch in &y {
            assert!(ch.iter().all(|v| v.is_finite() && (*v == 0.0 || v.abs() > 1e-30)), "{channels} ch: non-finite or denormal output for an ugly key");
        }
    }
    // 5. no allocation with a key
    let mut m = make(2, true);
    let mut x = channels_of(&signal::programme(sr, 1.0, -3.0), 2);
    let key = channels_of(&signal::noise(x[0].len(), 5, 0.5), 2);
    let before = allocations();
    {
        let (l, r) = x.split_at_mut(1);
        for (k, (a, b)) in l[0].chunks_mut(256).zip(r[0].chunks_mut(256)).enumerate() {
            let (s, e) = (k * 256, k * 256 + a.len());
            m.process_keyed(&mut [a, b], Some(&[&key[0][s..e], &key[1][s..e]]));
        }
    }
    let count = allocations() - before;
    assert_eq!(count, 0, "process_keyed allocated {count} times");
}

pub fn report_works(suite: &Suite) {
    let sr = 48000.0;
    let mut m = prepared(suite, &suite.active, sr, 2);
    let empty = m.report();
    assert!(empty.is_object(), "report() must be a JSON object");
    let x = channels_of(&signal::programme(sr, 2.0, -3.0), 2);
    run(m.as_mut(), &x, &[512]);
    let busy = m.report();
    assert_ne!(busy, empty, "with the suite's `active` settings the report does not change after 2 s of programme: either the settings do nothing or the report says nothing");
    m.clear_report();
    assert_eq!(m.report(), empty, "clear_report() leaves statistics behind");
    run(m.as_mut(), &x, &[512]);
    m.reset();
    assert_eq!(m.report(), empty, "reset() leaves statistics behind");
    serde_json::to_string(&busy).expect("the report serialises");
}

// -------------------------------------------------------------------------------------------
// allocation counter
// -------------------------------------------------------------------------------------------

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Counts allocations per thread. Installed by `standard_tests!` as the test binary's allocator.
pub struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        System.realloc(ptr, layout, new_size)
    }
}

/// Allocations made by this thread so far (0 unless `CountingAlloc` is the global allocator).
pub fn allocations() -> u64 {
    ALLOCATIONS.with(|c| c.get())
}

#[macro_export]
macro_rules! standard_tests {
    (module: $make:expr, neutral: [$(($nk:expr, $nv:expr)),* $(,)?], active: [$(($ak:expr, $av:expr)),* $(,)?] $(, dual_mono: $dm:expr)? $(,)?) => {
        #[global_allocator]
        static PULT_TEST_ALLOCATOR: $crate::CountingAlloc = $crate::CountingAlloc;

        fn pult_suite() -> $crate::Suite {
            #[allow(unused_mut)]
            let mut dual_mono = true;
            $(dual_mono = $dm;)?
            $crate::Suite {
                make: || -> Box<dyn $crate::Module> { Box::new($make) },
                neutral: vec![$(($nk, $nv)),*],
                active: vec![$(($ak, $av)),*],
                dual_mono,
            }
        }

        $crate::standard_tests!(@tests params_are_sane neutral_is_a_pure_delay latency_is_exact_at_defaults block_size_does_not_matter
            deterministic_and_reset_restores finite_and_no_denormals rates_agree mono_equals_dual_mono parameter_changes_are_safe
            process_does_not_allocate report_works key_input_works);
    };
    (@tests $($name:ident)*) => {
        $(
            #[test]
            fn $name() {
                $crate::$name(&pult_suite());
            }
        )*
    };
}
