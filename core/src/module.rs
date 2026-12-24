//! The trait a Pult processor implements. Everything else (plugin, CLI, meters, state, tests) is
//! generic over it.
use crate::param::ParamSpec;
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct ModuleInfo {
    /// Short lower-case id: the word in chain files and `pult help <id>`. Never changes.
    pub id: &'static str,
    /// Display name, e.g. "Limiter" (the plugin is "Pult Limiter").
    pub name: &'static str,
    /// One line: what it is for.
    pub summary: &'static str,
    /// The agent's manual for this module: when to use it, how the parameters interact, how to
    /// read its report, typical settings. Plain text.
    pub help: &'static str,
}

/// A processor. Life cycle: construct (parameters at their defaults) -> any number of `set` ->
/// `prepare(sr, channels)` -> `process` blocks, with `set` / `reset` in between; `prepare` again
/// when the rate or the channel count changes.
///
/// Rules every module keeps (the shared tests in `pult-testkit` check them):
/// - `process` is deterministic and independent of how the input is split into blocks;
/// - `process`, `set` and `reset` do not allocate, lock or do I/O (they run on the audio thread);
/// - a parameter change is smoothed by the module itself where a jump would click;
/// - `latency()` is exact: with settings under which the module should not change the signal,
///   the output is the input delayed by exactly that many samples;
/// - the output is finite for any finite input.
pub trait Module: Send {
    fn info(&self) -> ModuleInfo;

    /// The parameter list. Fixed for the life of the module (same ids, same order, every time).
    fn params(&self) -> Vec<ParamSpec>;

    /// Allocate for this sample rate and channel count (1 or 2) and clear all audio state.
    fn prepare(&mut self, sample_rate: f64, channels: usize);

    /// Set parameter `index` (position in `params()`) to `value`: real units, already clamped and
    /// snapped by `ParamSpec::quantize`. May be called before `prepare`.
    fn set(&mut self, index: usize, value: f64);

    /// Clear the audio state and the statistics (as after `prepare`), keep the parameters.
    /// Smoothed parameters jump to their targets.
    fn reset(&mut self);

    /// Delay through the module in samples, for the current parameters and sample rate.
    fn latency(&self) -> usize;

    /// Process one block in place. `io` has the prepared number of channels, all the same length.
    fn process(&mut self, io: &mut [&mut [f32]]);

    /// Does this module listen to a key (side chain) signal: another signal that decides when it
    /// works, e.g. the vocal bus that makes a dynamic EQ band on the beat dip? Fixed for the life
    /// of the module. A keyed module has a parameter that chooses between its own input and the
    /// key (by convention `key=self|ext` or `<band>.key`), and implements `process_keyed`.
    fn keyed(&self) -> bool {
        false
    }

    /// `process` with the key signal: called INSTEAD of `process` for a module that is `keyed()`.
    /// `key`: the prepared number of channels, the same length as `io`, aligned in time with
    /// `io` (sample i of the key belongs to sample i of the module's input: the session has
    /// already delayed it by the latency of the modules before this one; a module with its own
    /// look-ahead delays the key as it delays its input). `None`: nothing is connected (the
    /// plugin's side chain input is not routed, an offline run without a key file): a setting
    /// that asks for the key then hears silence and the report must say so (`key: "missing"`).
    /// A host gives a plugin silence on an unrouted side chain, so `None` is an offline case.
    /// `process(io)` must be exactly `process_keyed(io, None)`. Same rules as `process`.
    fn process_keyed(&mut self, io: &mut [&mut [f32]], key: Option<&[&[f32]]>) {
        let _ = key;
        self.process(io)
    }

    /// Clear the statistics behind `report()` WITHOUT touching the audio state (an agent resets
    /// the numbers between two passes while audio keeps running).
    fn clear_report(&mut self);

    /// What the module did since the last `reset` / `clear_report`: a JSON object with the numbers an agent needs
    /// to judge the settings without listening (gain-reduction statistics, share of time active,
    /// detected levels). Levels and spectra before/after are added by the session around every
    /// module: do not repeat them here.
    fn report(&self) -> Value;
}
