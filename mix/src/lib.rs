//! pult-mix: a whole mix as text, rendered offline.
//!
//! A mix session is what a REAPER project is for the user's songs, in the same terms: tracks
//! (a file and / or what other tracks send in, a chain of Pult modules, a fader, a pan), where
//! each track's output goes (the master, another track, nowhere), sends (to another track's
//! input or to its side chain), a master chain, and named stems. Every track is two channels,
//! as in REAPER (a mono file plays on both). Each chain is a `pult_core::Session`: the mixer adds
//! no audio path of its own to the modules, only gains and sums between them.
//!
//! The text form ([`parse`]): one statement per line, the first word says what it is; a line
//! that starts with `key=value` or `prefix:` continues the statement before it (so a chain line
//! may run over several lines, indented or not). `#` starts a comment, `"..."` keeps a value
//! with spaces together.
//!
//! ```text
//! tail 4                                   # seconds kept after the longest file
//! track lead file="takes/lead final.wav" fader=-1 out=vbus
//!   eq b1: on=on shape=lowcut freq=90 slope=24
//!   comp style=clean thr=-24 ratio=3
//!   send plate -3                          # post-fader; `pre` = before the fader and pan
//!   send beat 0 key                        # to the side chain of track `beat`
//! track beat file=beat.wav fader=-8
//!   comp key=ext thr=-30
//! track vbus fader=5.8                     # no file: a bus
//!   comp style=clean thr=-20 ratio=2
//! track plate fader=-15
//!   reverb decay=1.1 mix=100
//! master
//!   limiter gain=7 ceiling=-1
//! stem vox vbus plate
//! stem beat beat
//! ```
//!
//! Also: `rate <Hz>` (every file must have it; default: the first file's), `use <chain file>`
//! (its lines join the track's chain), `set <slot>.<param>=<value> ...` (changes a value of the
//! chain so far: a shared chain file plus what differs on this track).
mod automation;
mod blend;
pub mod fold;
use automation::{at, route, Fx, Scale};
use pult_core::meter::IoMeter;
use pult_core::{Factory, Session};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The manual of the session file (`pult help mix`).
pub const HELP: &str = "\
pult mix <session.mix> <out.wav> [--set <key>=<value>]... [--save <track>]... [--lead <track>]
         [--bits 24|16]
pult mix <session.mix> --plan [--set ...]

A mix session is a REAPER project in text: tracks, where each goes, sends, a master chain. Every
track is two channels (a mono file plays on both sides, as on a REAPER track); every chain is the
same code as the plugin (`pult run` of that chain on that audio gives the track's output).

One statement per line; the first word says what it is. A line that starts with key=value or
`prefix:` continues the statement before it, so a chain line may run over several lines.
Indentation is free. # starts a comment. \"...\" keeps a value with spaces together. Paths are
relative to the session file.

  track <name> [file=<wav>] [fader=<dB>] [pan=<-100..100>] [out=<track>|master|none] [mute=on]
        [vca=<vca>[,<vca>...]]
      A track: the file (if any) plus everything sent to it, through its chain, then the fader
      and the pan (as REAPER's stereo balance at pan law 0 dB: the centre is unity on both
      sides, a pan turns the far side down linearly: pan=30 is left x 0.7, pan=-95 right x
      0.05), then to `out` (default: the master). A track without a file is a bus.
  vca <name> [fader=<dB>]
      A fader with no audio of its own (REAPER's VCA lead): every track with vca=<name> has its
      fader moved by it, dB for dB, and with the fader its post-fader sends and key sends; `pre`
      sends stay. A track may follow several VCAs (their dB add; -150 on any = silence); a bus
      may follow one. After `vca`: only `auto fader`. Move a group with a VCA, not with the
      fader of the bus it goes through: sends are taken before that bus, so pulling the bus down
      leaves the group's reverb where it was; a VCA moves the dry and its sends together.
  blend <name> <track a> <track b> <0..100>
      One value between two tracks that carry the same performance (two takes, dry and
      processed, lead and double): 0 = only a, 100 = only b, and in between the loudness of
      their sum stays on the line between the ends: flat when a and b alone are equally loud
      at their faders (mix.json says by how much they differ and the fader that matches).
      Shape: cos/sin of the value on the two tracks scaled to equal loudness (50 = both at
      the same loudness); level: MEASURED on the tracks' own audio (integrated loudness of the
      sum every 10 % and at every value the session uses, linear in dB between), so it holds
      for a correlated pair (dry / processed: a plain equal-power law would add up to +3 dB at
      50) and an independent one (two takes: a linear law would lose up to 3 dB) alike.
      Works as a fader on both: post-fader sends move with it, pre-fader sends stay; VCAs act
      on top. A track is in one blend at most; the two must not feed each other; their own
      fader and pan stay fixed (no `auto fader` / `auto pan` on them).
  <module> key=value ...
      A chain line, exactly as in a chain file (`pult help <module>`); the lines after a `track`
      are its chain, in order. After `master`: the master chain.
  use <chain file>
      The lines of a chain file join the chain (one vocal chain for every layer).
  set <slot>.<param>=<value> ...
      Change a value of this track's chain (what differs here from the shared file). Sets are
      applied in order once the whole chain of the track is built. <slot>: the module id (the
      second comp is comp2), or its `as=` name, or its number.
  auto <target> <seconds>:<value> ...
      Absolute values from project start, linear in real units, held outside the points.
      One lane per target. Example: auto fader 0:-6 1:0 12:0 14:-150
      Track: fader (dB), pan (-100..100), send.<dest> or key.<dest> (dB).
      VCA: fader (dB). Blend: `auto blend.<name> <s>:<0..100> ...`, on any line after it.
      Track or master: <slot name>.<parameter> (float mix/gain/thr/makeup/drive/ratio/knee/link
      where present, plus feedback/wet/balance/width/cross on delay, out and bN.freq/bN.gain/bN.q on eq:
      `auto eq.b2.gain 3.1:0 3.4:2`, mid/side/width on stereo, attack/sustain on transient).
      Master also accepts fader.
      Curves replace static values throughout. Times must increase strictly, in seconds.
      REAPER export stops on automation. Use rendered WAVs to preserve the result.
      (Export, static: a VCA becomes a REAPER VCA group the user can move; a blend is baked
      into the two faders, as REAPER has no constant-loudness link.)
  send <track> <dB> [pre] [key]
      A copy of this track to another track's input: after the fader and pan, or `pre` (after
      the chain, before the fader and pan). `key`: to the other track's SIDE CHAIN instead: its
      modules set to listen (comp key=ext, a keyed EQ band) then follow this track.
  master [fader=<dB>]
      The master chain follows. Everything with out=master is summed into it.
  stem <name> <track> [<track> ...]
      A stem file: what these tracks put into the master (they must have out=master: name the
      bus, not what feeds it). Written as <out>_<name>.wav.
  save <track> [<track> ...]
      Also write these tracks' own outputs (after fader and pan) as <out>_track_<name>.wav: to
      hand a track to a tool outside Pult, or to listen to one layer.
  lead <track>
      The track the mono-fold balances are taken against (below). Without it: of the tracks
      that play a mono file and stay centred, the most present (loudest over the whole song).
  tail <seconds>     kept after the longest file (reverb and delay tails). Default 0. A muted
                     track's file still counts for the length and the rate.
  rate <Hz>          every file must have this rate (default: the first file's). No resampling.

Latency: every chain's latency is taken out (as REAPER's delay compensation does), so tracks,
sends and keys line up to the sample.

Output: <out>.wav (the master, 32-bit float unless --bits), <out>_pre.wav (the master's input),
<out>_<stem>.wav, and the folder <out>_reports/: <track>.json per track and master.json (the
report `pult run --json` writes: levels in and out, every module's `did`, tone change; plus
`mix`: fader, pan, routing, the level after the fader; a track without a chain has `mix`
only) and mix.json, the whole mix on one page
(per track: loudness in and out, true peak, crest, each module's gain reduction; the stems'
levels; `vcas` and their members; `blends`: each track's loudness alone at its fader, their
difference, the measured correlation, the gains now and the correction per point; `notes`: what
looks wrong, e.g. a module set to key=ext that no track sends a key to). A track's `mix` report
gives `scale_db`: what its VCAs and blend do to its fader now.
The same page is printed.

Mono fold (`fold`: on each track's page entry and in its report's `mix`, on the master's entry,
in each stem's levels; the page's `fold` names the lead). Wide doubles that sit right against the
lead in mono stick out in stereo (Lil Krain narrows the doubles bus until both balances match),
so for every track and bus, measured on its way out (after fader and pan):
  lufs, fold_lufs   loudness in stereo and folded to mono: (L+R)/2 on both sides, what a mono
                    button plays. Integrated (BS.1770 gates: -70 LUFS, then -10 LU), active
                    blocks only, the fold over the blocks the stereo passes; exact, so lufs may
                    differ from out_lufs (0.1 LU bins) by a few hundredths.
  drop_db           fold_lufs - lufs, never above 0: centred 0, a mono source panned hard -3,
                    two unrelated sides (a double pair, a wide synth) about -3, anti-phase lower.
  lead              true on the lead: the `lead <track>` line, --lead <track>, --set lead=<track>;
                    else, of the tracks that play a mono file (or two equal channels) and stay
                    centred (drop within 0.5 dB), the most present: the loudest over the whole
                    song, silence included (a back trimmed to the lead's level that sings a few
                    lines is as loud while it sings, and far less present); else the most
                    present centred track; else none (a note). Never a track with out=none.
                    The page's fold.lead_rule says which rule chose it: name the lead when the
                    rule picks a mono kick.
  vs_lead_db, vs_lead_fold_db   its loudness minus the lead's, in stereo and in the fold (each
                    on its own active blocks, as out_lufs).
  change_db         vs_lead_fold_db - vs_lead_db = its drop - the lead's: how much it moves
                    against the lead when the mix goes mono (-2 = 2 dB quieter in mono).
  flag              |change_db| > 1 dB. Not for a track with out=none, nor for an effect return
                    (`return`: no file, fed by sends only): a reverb is meant to be wide and to
                    sink in mono. A flagged track gets:
  width, line       the `stereo` width (%, Ozone law: the side times width/100, 100 = as now)
                    that brings its drop within 0.2 dB of the lead's, nearest to 100, as a ready
                    chain line for the END of that track's chain: `stereo width=29.4`. Widths
                    multiply, so it may follow another stereo slot. Narrower when it is the
                    wider one, wider (up to 200) when the lead is. Two unrelated sides against a
                    centred lead come out near width=22: almost mono, as Lil Krain leaves them.
  why               no width can do it: its chain's output is centred and the pan makes it
                    wide (a mono double panned hard: narrow the pan, or the bus it feeds), or it
                    is the narrower one and 200 is not enough. Fix the bus a pair goes through:
                    the pair's own tracks are flagged too, with a `why`.
A flag also makes a note. The width is computed from the measured blocks with the side of the
chain's output scaled and the track's fader and pan after it, exactly as a render with that line
measures (fader / pan curves: to the K-filter's few ms).

--set <key>=<value> changes one value for this render (the file is not rewritten), any number of
times: <track>.fader, <track>.pan, <track>.mute, <track>.out, <track>.vca (a list, or none),
<track>.file (relative to the session file), <track>.send.<dest> and <track>.key.<dest> (dB of
a send / a key send), <vca>.fader, blend.<name> (0..100), master.fader, tail, lead (a track's
name: the mono fold's lead; --lead <track> says the same), and
<track>.<slot>.<param> / master.<slot>.<param> for a value of a chain:
    pult mix song.mix out/b.wav --set vox.fader=-2 --set blend.double=35 --set lead.comp.thr=-26
--plan prints the resolved session as JSON (chains with every set applied, files, an order in
which every track comes after what feeds it) and renders nothing.

Example:
  tail 4
  track lead file=\"takes/lead final.wav\" fader=-1 out=vbus vca=vox
    use vocal.chain
    set comp.thr=-26
    send plate -3
    send beat 0 key
  track dbl file=\"takes/double.wav\" out=vbus vca=vox
    use vocal.chain
    send plate -3
  blend double lead dbl 30       # 30 % of the way from the lead to the double, same loudness
  vca vox fader=-1.5
  track beat file=beat.wav fader=-8
    eq b3: on=on freq=2600 q=1.2 dyn=on range=-3 key=ext
  track vbus fader=5.8
    comp style=clean thr=-20 ratio=2 attack=10 release=120 knee=12
  track plate fader=-15
    reverb decay=1.1 predelay=30 mix=100
  master
    limiter gain=7 ceiling=-1
  stem vox vbus plate
  stem beat beat
";

pub const CHANNELS: usize = 2;
const BLOCK: usize = 4096;

/// Planar audio as the front end reads it from a file.
pub struct Audio {
    pub sr: u32,
    pub ch: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Master,
    Track(String),
    Nowhere,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Send {
    pub to: String,
    pub db: f64,
    /// before the fader and the pan (after the chain)
    pub pre: bool,
    /// to the destination's side chain (key) input instead of its audio input
    pub key: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub name: String,
    pub file: Option<PathBuf>,
    pub fader_db: f64,
    /// -100 (left) .. 100 (right)
    pub pan: f64,
    pub out: Out,
    pub mute: bool,
    /// chain text, one module per line
    pub chain: String,
    /// (slot, parameter, value) applied to the chain in this order
    pub sets: Vec<(String, String, String)>,
    pub automation: automation::Curves,
    pub sends: Vec<Send>,
    /// the VCAs this track follows (their faders multiply its fader)
    pub vca: Vec<String>,
}

impl Track {
    fn new(name: &str) -> Track {
        Track { name: name.to_string(), file: None, fader_db: 0.0, pan: 0.0, out: Out::Master, mute: false, chain: String::new(), sets: Vec::new(), automation: BTreeMap::new(), sends: Vec::new(), vca: Vec::new() }
    }
}

/// A fader with no audio of its own: it scales its members' faders, and with them their
/// post-fader sends (REAPER's VCA lead; the members are its followers).
#[derive(Clone, Debug, PartialEq)]
pub struct Vca {
    pub name: String,
    pub fader_db: f64,
    /// only `fader`
    pub automation: automation::Curves,
}

/// One value between two tracks that carry the same performance: 0 = only `a`, 100 = only `b`,
/// the loudness of their sum held (see `blend.rs`).
#[derive(Clone, Debug, PartialEq)]
pub struct Blend {
    pub name: String,
    pub a: String,
    pub b: String,
    /// 0..100
    pub value: f64,
    pub automation: Option<Vec<(f64, f64)>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    pub rate: Option<u32>,
    pub tail_s: f64,
    pub tracks: Vec<Track>,
    /// the master: chain, sets and fader are used
    pub master: Track,
    pub stems: Vec<(String, Vec<String>)>,
    /// tracks whose own output (after fader and pan) is kept as audio too
    pub save: Vec<String>,
    pub vcas: Vec<Vca>,
    pub blends: Vec<Blend>,
    /// the track the mono-fold balances are taken against (`lead <track>`); None: chosen by rule
    pub lead: Option<String>,
}

const KEYWORDS: [&str; 13] = ["auto", "rate", "tail", "track", "master", "send", "stem", "save", "use", "set", "vca", "blend", "lead"];
/// Words a track may not be called: they address the mixer's own values in an override.
const RESERVED: [&str; 13] = ["master", "fader", "pan", "mute", "file", "send", "key", "out", "tail", "none", "mix", "blend", "vca"];

/// Split a line into words; `"..."` keeps spaces, `#` outside quotes ends the line.
fn words(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let (mut quoted, mut any) = (false, false);
    for c in line.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            '#' if !quoted => break,
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            c => {
                cur.push(c);
                any = true;
            }
        }
    }
    if quoted {
        return Err("a \" is not closed".into());
    }
    if any {
        out.push(cur);
    }
    Ok(out)
}

fn number(text: &str, what: &str) -> Result<f64, String> {
    let t = text.trim_end_matches("dB").trim_end_matches("db").trim_end_matches('%');
    t.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("{what}: '{text}' is not a number"))
}

fn on_off(text: &str, what: &str) -> Result<bool, String> {
    match text.to_ascii_lowercase().as_str() {
        "on" | "1" | "true" | "yes" => Ok(true),
        "off" | "0" | "false" | "no" => Ok(false),
        _ => Err(format!("{what}: '{text}' is not on or off")),
    }
}

fn vca_fader(name: &str, value: &str) -> Result<f64, String> {
    let what = format!("{name}.fader");
    number(value, &what).and_then(|v| if (-150.0..=24.0).contains(&v) { Ok(v) } else { Err(format!("{what}: {v} dB is outside -150..24")) })
}

fn blend_value(name: &str, value: &str) -> Result<f64, String> {
    let what = format!("blend {name}");
    number(value, &what).and_then(|v| if (0.0..=100.0).contains(&v) { Ok(v) } else { Err(format!("{what}: {v} is outside 0..100 (0 = only the first track, 100 = only the second)")) })
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') && !name.chars().next().unwrap().is_ascii_digit()
}

fn track_value(track: &mut Track, key: &str, value: &str, base: &Path) -> Result<(), String> {
    let what = format!("{}.{key}", track.name);
    match key {
        "file" => track.file = Some(if Path::new(value).is_absolute() { PathBuf::from(value) } else { base.join(value) }),
        "fader" => track.fader_db = number(value, &what).and_then(|v| if (-150.0..=24.0).contains(&v) { Ok(v) } else { Err(format!("{what}: {v} dB is outside -150..24")) })?,
        "pan" => track.pan = number(value, &what).and_then(|v| if (-100.0..=100.0).contains(&v) { Ok(v) } else { Err(format!("{what}: {v} is outside -100..100 (left..right)")) })?,
        "mute" => track.mute = on_off(value, &what)?,
        "vca" => {
            let names: Vec<String> = if value.is_empty() || value == "none" { Vec::new() } else { value.split(',').map(|v| v.trim().to_string()).collect() };
            for (k, n) in names.iter().enumerate() {
                if names[..k].contains(n) {
                    return Err(format!("{what}: {n} twice"));
                }
            }
            track.vca = names;
        }
        "out" => {
            track.out = match value {
                "master" => Out::Master,
                "none" => Out::Nowhere,
                other => Out::Track(other.to_string()),
            }
        }
        _ => return Err(format!("{what}: a track has file, fader, pan, out, mute, vca")),
    }
    Ok(())
}

/// Parse a mix session. `module_ids`: the words that start a chain line. `base`: the folder
/// relative paths are resolved against. `read_text`: reads a `use`d chain file.
pub fn parse(text: &str, module_ids: &[&str], base: &Path, read_text: &dyn Fn(&Path) -> Result<String, String>) -> Result<Mix, String> {
    // statements: (line number, words), continuation lines joined
    let mut statements: Vec<(usize, Vec<String>)> = Vec::new();
    for (no, raw) in text.lines().enumerate() {
        let w = words(raw).map_err(|e| format!("line {}: {e}", no + 1))?;
        let Some(first) = w.first() else { continue };
        let head = first.to_ascii_lowercase();
        if KEYWORDS.contains(&head.as_str()) || module_ids.contains(&head.as_str()) {
            statements.push((no + 1, w));
        } else if first.contains('=') || first.ends_with(':') {
            match statements.last_mut() {
                Some(last) => last.1.extend(w),
                None => return Err(format!("line {}: '{first}' continues nothing", no + 1)),
            }
        } else {
            return Err(format!("line {}: '{first}' is neither a statement ({}) nor a module ({})", no + 1, KEYWORDS.join(", "), module_ids.join(", ")));
        }
    }
    let mut mix = Mix { rate: None, tail_s: 0.0, tracks: Vec::new(), master: Track::new("master"), stems: Vec::new(), save: Vec::new(), vcas: Vec::new(), blends: Vec::new(), lead: None };
    // what the lines that follow belong to
    #[derive(Clone, Copy)]
    enum At {
        Nothing,
        Master,
        Track(usize),
        Vca(usize),
        Blend,
    }
    let mut current = At::Nothing;
    let mut master_seen = false;
    for (no, w) in statements {
        let at = |e: String| format!("line {no}: {e}");
        let head = w[0].to_ascii_lowercase();
        // the track a chain line, send, use or set belongs to (usize::MAX: the master)
        let here = |current: At| -> Result<usize, String> {
            match current {
                At::Nothing | At::Blend => Err(format!("line {no}: '{head}' belongs to a track: start one with `track <name>` (or `master`)")),
                At::Vca(i) => Err(format!("line {no}: '{head}' after `vca {}`: a VCA has no audio, chain or sends, only its fader (and `auto fader`)", mix.vcas[i].name)),
                At::Master => Ok(usize::MAX),
                At::Track(i) => Ok(i),
            }
        };
        // a name for a track or a VCA: both are addressed as <name>.fader
        let fresh = |name: &str, mix: &Mix| -> Result<(), String> {
            if !valid_name(name) || RESERVED.contains(&name) || module_ids.contains(&name) {
                return Err(format!("'{name}' cannot be a track's name or a VCA's (ASCII letters, digits, _ and -, starting with a letter; not a module id, not one of {})", RESERVED.join(", ")));
            }
            // names become file names: two that differ only in case are one file on this disk
            if mix.tracks.iter().map(|t| &t.name).chain(mix.vcas.iter().map(|v| &v.name)).any(|n| n.eq_ignore_ascii_case(name)) {
                return Err(format!("two tracks or VCAs are called '{name}'"));
            }
            Ok(())
        };
        match head.as_str() {
            "rate" | "tail" | "use" | "lead" if w.len() != 2 => {
                return Err(at(format!("{head} takes one value, got '{}' (a line that starts with key=value continues the line before it: is a `set` missing?)", w[1..].join(" "))));
            }
            "rate" => {
                let v = w.get(1).ok_or_else(|| at("rate <Hz>".into())).and_then(|t| number(t, "rate").map_err(at))?;
                if !(8000.0..=384000.0).contains(&v) || v.fract() != 0.0 {
                    return Err(at(format!("rate {v}: a whole number of Hz, 8000..384000")));
                }
                mix.rate = Some(v as u32);
            }
            "tail" => {
                let v = w.get(1).ok_or_else(|| at("tail <seconds>".into())).and_then(|t| number(t, "tail").map_err(at))?;
                if !(0.0..=600.0).contains(&v) {
                    return Err(at(format!("tail {v}: 0..600 seconds")));
                }
                mix.tail_s = v;
            }
            "lead" => {
                if mix.lead.is_some() {
                    return Err(at("`lead` appears twice".into()));
                }
                mix.lead = Some(w[1].clone());
            }
            "track" => {
                let name = w.get(1).ok_or_else(|| at("track <name> [file=...] [fader=<dB>] [pan=<-100..100>] [out=<track>|master|none] [mute=on] [vca=<vca>[,<vca>...]]".into()))?;
                fresh(name, &mix).map_err(at)?;
                let mut track = Track::new(name);
                for kv in &w[2..] {
                    let (k, v) = kv.split_once('=').ok_or_else(|| at(format!("'{kv}': expected key=value")))?;
                    track_value(&mut track, &k.to_ascii_lowercase(), v, base).map_err(at)?;
                }
                mix.tracks.push(track);
                current = At::Track(mix.tracks.len() - 1);
            }
            "vca" => {
                let name = w.get(1).ok_or_else(|| at("vca <name> [fader=<dB>]".into()))?;
                fresh(name, &mix).map_err(at)?;
                let mut vca = Vca { name: name.clone(), fader_db: 0.0, automation: BTreeMap::new() };
                for kv in &w[2..] {
                    match kv.split_once('=') {
                        Some((k, v)) if k.eq_ignore_ascii_case("fader") => vca.fader_db = vca_fader(name, v)?,
                        _ => return Err(at(format!("'{kv}': a VCA has fader=<dB> only (its members name it: track <name> ... vca={name})"))),
                    }
                }
                mix.vcas.push(vca);
                current = At::Vca(mix.vcas.len() - 1);
            }
            "blend" => {
                let usage = || at("blend <name> <track a> <track b> <0..100>   (0 = only a, 100 = only b)".into());
                if w.len() != 5 {
                    return Err(usage());
                }
                let name = &w[1];
                if !valid_name(name) || mix.blends.iter().any(|b| b.name.eq_ignore_ascii_case(name)) {
                    return Err(at(format!("'{name}' cannot be this blend's name (ASCII letters, digits, _ and -, starting with a letter; not twice)")));
                }
                let value = blend_value(name, &w[4]).map_err(at)?;
                mix.blends.push(Blend { name: name.clone(), a: w[2].clone(), b: w[3].clone(), value, automation: None });
                current = At::Blend;
            }
            "master" => {
                if master_seen {
                    return Err(at("`master` appears twice".into()));
                }
                master_seen = true;
                for kv in &w[1..] {
                    match kv.split_once('=') {
                        Some((k, v)) if k.eq_ignore_ascii_case("fader") => track_value(&mut mix.master, "fader", v, base).map_err(at)?,
                        _ => return Err(at(format!("'{kv}': the master has fader=<dB> only"))),
                    }
                }
                current = At::Master;
            }
            "auto" => {
                let target = w.get(1).map(String::as_str).unwrap_or("");
                if let Some(name) = target.strip_prefix("blend.") {
                    // a blend is addressed by its name, from anywhere after it
                    let blend = mix.blends.iter_mut().find(|b| b.name == name).ok_or_else(|| at(format!("auto {target}: there is no blend '{name}' above this line (`blend {name} <a> <b> <0..100>` first)")))?;
                    if blend.automation.is_some() {
                        return Err(at(format!("duplicate automation for {target}")));
                    }
                    let mut lanes = automation::Curves::new();
                    automation::parse_curve(&mut lanes, &w).map_err(at)?;
                    blend.automation = lanes.remove(target);
                } else if let At::Vca(i) = current {
                    if target != "fader" {
                        return Err(at(format!("auto {target}: a VCA automates its fader only (`auto fader <s>:<dB> ...`)")));
                    }
                    automation::parse_curve(&mut mix.vcas[i].automation, &w).map_err(at)?;
                } else {
                    let i = here(current)?;
                    let track = if i == usize::MAX { &mut mix.master } else { &mut mix.tracks[i] };
                    automation::parse_curve(&mut track.automation, &w).map_err(at)?;
                }
            }
            "send" => {
                let i = here(current)?;
                if i == usize::MAX {
                    return Err(at("the master sends nowhere".into()));
                }
                let usage = || at("send <track> <dB> [pre] [key]".into());
                let to = w.get(1).ok_or_else(usage)?.clone();
                let db = w.get(2).ok_or_else(usage).and_then(|t| number(t, "send").map_err(at))?;
                if !(-150.0..=24.0).contains(&db) {
                    return Err(at(format!("send {db} dB is outside -150..24")));
                }
                let mut send = Send { to, db, pre: false, key: false };
                for flag in &w[3..] {
                    match flag.to_ascii_lowercase().as_str() {
                        "pre" => send.pre = true,
                        "post" => send.pre = false,
                        "key" => send.key = true,
                        other => return Err(at(format!("send: '{other}' is neither pre, post nor key"))),
                    }
                }
                mix.tracks[i].sends.push(send);
            }
            "stem" => {
                let name = w.get(1).ok_or_else(|| at("stem <name> <track> [<track> ...]".into()))?;
                if !valid_name(name) || name == "pre" || name.starts_with("track_") || mix.stems.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
                    return Err(at(format!("'{name}' cannot be this stem's name (ASCII letters, digits, _ and -; not `pre`, not `track_...`; not twice)")));
                }
                if w.len() < 3 {
                    return Err(at(format!("stem {name}: name the tracks it sums")));
                }
                mix.stems.push((name.clone(), w[2..].to_vec()));
            }
            "save" => {
                if w.len() < 2 {
                    return Err(at("save <track> [<track> ...]".into()));
                }
                mix.save.extend(w[1..].iter().cloned());
            }
            "use" => {
                let i = here(current)?;
                let path = w.get(1).ok_or_else(|| at("use <chain file>".into()))?;
                let path = if Path::new(path).is_absolute() { PathBuf::from(path) } else { base.join(path) };
                let text = read_text(&path).map_err(at)?;
                pult_core::chain::parse(&text).map_err(|e| at(format!("{}: {e}", path.display())))?;
                let track = if i == usize::MAX { &mut mix.master } else { &mut mix.tracks[i] };
                track.chain.push_str(text.trim_end());
                track.chain.push('\n');
            }
            "set" => {
                let i = here(current)?;
                if w.len() < 2 {
                    return Err(at("set <slot>.<param>=<value> ...".into()));
                }
                let track = if i == usize::MAX { &mut mix.master } else { &mut mix.tracks[i] };
                for kv in &w[1..] {
                    let parsed = kv.split_once('=').and_then(|(k, v)| k.split_once('.').map(|(slot, param)| (slot.to_string(), param.to_ascii_lowercase(), v.to_string())));
                    track.sets.push(parsed.ok_or_else(|| at(format!("set: '{kv}' is not <slot>.<param>=<value>")))?);
                }
            }
            _ => {
                // a chain line
                let i = here(current)?;
                let track = if i == usize::MAX { &mut mix.master } else { &mut mix.tracks[i] };
                let line = w.join(" ");
                pult_core::chain::parse(&line).map_err(at)?;
                track.chain.push_str(&line);
                track.chain.push('\n');
            }
        }
    }
    mix.check()?;
    Ok(mix)
}

impl Mix {
    fn index(&self, name: &str) -> Option<usize> {
        self.tracks.iter().position(|t| t.name == name)
    }

    /// Everything that can be wrong without building a chain: unknown tracks, loops, stems.
    fn check(&self) -> Result<(), String> {
        let names = || self.tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");
        for t in &self.tracks {
            if let Out::Track(to) = &t.out {
                if self.index(to).is_none() {
                    return Err(format!("track {}: out={to}, but there is no such track ({})", t.name, names()));
                }
            }
            for s in &t.sends {
                if self.index(&s.to).is_none() {
                    return Err(format!("track {}: send {}, but there is no such track ({})", t.name, s.to, names()));
                }
                if s.to == t.name {
                    return Err(format!("track {} sends to itself", t.name));
                }
            }
        }
        for (name, tracks) in &self.stems {
            for t in tracks {
                match self.index(t) {
                    None => return Err(format!("stem {name}: there is no track '{t}' ({})", names())),
                    Some(i) if self.tracks[i].out != Out::Master => {
                        return Err(format!("stem {name}: track {t} does not go to the master (a stem sums what its tracks put into the master; name the track {t} goes through instead)"))
                    }
                    _ => {}
                }
            }
        }
        for t in &self.save {
            if self.index(t).is_none() {
                return Err(format!("save: there is no track '{t}' ({})", names()));
            }
        }
        if let Some(t) = &self.lead {
            if self.index(t).is_none() {
                return Err(format!("lead {t}: there is no such track ({})", names()));
            }
        }
        let vcas = || self.vcas.iter().map(|v| v.name.as_str()).collect::<Vec<_>>().join(", ");
        for t in &self.tracks {
            for v in &t.vca {
                if !self.vcas.iter().any(|x| &x.name == v) {
                    return Err(format!("track {}: vca={v}, but there is no `vca {v}` ({})", t.name, if self.vcas.is_empty() { "none declared".to_string() } else { vcas() }));
                }
            }
        }
        for v in &self.vcas {
            for &(_, db) in v.automation.get("fader").into_iter().flatten() {
                if !(-150.0..=24.0).contains(&db) {
                    return Err(format!("auto fader of vca {}: {db} outside -150..24", v.name));
                }
            }
        }
        let order = self.order()?;
        let mut member: Vec<Option<&str>> = vec![None; self.tracks.len()];
        for b in &self.blends {
            if b.a == b.b {
                return Err(format!("blend {}: a track cannot blend with itself", b.name));
            }
            let mut pair = [0usize; 2];
            for (k, name) in [&b.a, &b.b].into_iter().enumerate() {
                let i = self.index(name).ok_or_else(|| format!("blend {}: there is no track '{name}' ({})", b.name, names()))?;
                if let Some(other) = member[i] {
                    return Err(format!("blend {}: track {name} is already in blend {other} (one blend per track)", b.name));
                }
                member[i] = Some(&b.name);
                for lane in ["fader", "pan"] {
                    if self.tracks[i].automation.contains_key(lane) {
                        return Err(format!("blend {}: track {name} has `auto {lane}`; a blend's tracks keep a fixed fader and pan (automate the blend, or put both on a VCA and automate that)", b.name));
                    }
                }
                pair[k] = i;
            }
            for (x, y) in [(pair[0], pair[1]), (pair[1], pair[0])] {
                if self.reaches(x, y) {
                    return Err(format!("blend {}: track {} feeds track {}; a blend's two tracks must run side by side (the same performance on two tracks)", b.name, self.tracks[x].name, self.tracks[y].name));
                }
            }
            for &(_, v) in b.automation.iter().flatten() {
                if !(0.0..=100.0).contains(&v) {
                    return Err(format!("auto blend.{}: {v} outside 0..100", b.name));
                }
            }
        }
        self.levels(&order).map(|_| ())
    }

    /// The tracks a track sends to or goes out to.
    fn feeds(&self, i: usize) -> Vec<usize> {
        let t = &self.tracks[i];
        let mut to: Vec<usize> = t.sends.iter().filter_map(|s| self.index(&s.to)).collect();
        if let Out::Track(name) = &t.out {
            to.extend(self.index(name));
        }
        to
    }

    /// Whether audio of track `from` reaches track `to` (through any chain of sends and outs).
    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.tracks.len()];
        let mut stack = vec![from];
        while let Some(i) = stack.pop() {
            for d in self.feeds(i) {
                if d == to {
                    return true;
                }
                if !seen[d] {
                    seen[d] = true;
                    stack.push(d);
                }
            }
        }
        false
    }

    /// Each track's level: 0 = fed by no track, k = fed by tracks of lower levels only. The two
    /// tracks of a blend share a level (their outputs are routed together, after both chains ran).
    pub fn levels(&self, order: &[usize]) -> Result<Vec<usize>, String> {
        let n = self.tracks.len();
        let mut level = vec![0usize; n];
        let feeds: Vec<Vec<usize>> = (0..n).map(|i| self.feeds(i)).collect();
        let pairs: Vec<(usize, usize)> = self.blends.iter().filter_map(|b| Some((self.index(&b.a)?, self.index(&b.b)?))).collect();
        loop {
            for &i in order {
                for &d in &feeds[i] {
                    level[d] = level[d].max(level[i] + 1);
                }
            }
            let mut changed = false;
            for &(a, b) in &pairs {
                let top = level[a].max(level[b]);
                if level[a] != top || level[b] != top {
                    (level[a], level[b]) = (top, top);
                    changed = true;
                }
            }
            if !changed {
                return Ok(level);
            }
            if level.iter().any(|&l| l > n) {
                let names: Vec<&str> = self.blends.iter().map(|b| b.name.as_str()).collect();
                return Err(format!("the blends {} feed each other (a track of one blend feeds the other blend's partner and back)", names.join(", ")));
            }
        }
    }

    /// The tracks in an order in which every track comes after all that feed it.
    pub fn order(&self) -> Result<Vec<usize>, String> {
        let n = self.tracks.len();
        let mut feeds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut waiting = vec![0usize; n];
        for i in 0..n {
            for d in self.feeds(i) {
                feeds[i].push(d);
                waiting[d] += 1;
            }
        }
        let mut order = Vec::with_capacity(n);
        let mut done = vec![false; n];
        while order.len() < n {
            // the first track in file order that waits for nothing
            match (0..n).find(|&i| !done[i] && waiting[i] == 0) {
                Some(i) => {
                    done[i] = true;
                    order.push(i);
                    for &d in &feeds[i] {
                        waiting[d] -= 1;
                    }
                }
                None => {
                    let stuck: Vec<&str> = (0..n).filter(|&i| !done[i]).map(|i| self.tracks[i].name.as_str()).collect();
                    return Err(format!("the routing has a loop among: {}", stuck.join(", ")));
                }
            }
        }
        Ok(order)
    }

    /// One override, as `--set <key>=<value>` gives it. Keys: `<track>.fader|pan|mute|file|out`,
    /// `<track>.send.<dest>` and `<track>.key.<dest>` (dB of the send / the key send),
    /// `master.fader`, `tail`, and `<track>.<slot>.<param>` /
    /// `master.<slot>.<param>` for a value of a chain.
    pub fn set(&mut self, key: &str, value: &str, base: &Path) -> Result<(), String> {
        if key == "tail" {
            self.tail_s = number(value, "tail").and_then(|v| if (0.0..=600.0).contains(&v) { Ok(v) } else { Err(format!("tail {v}: 0..600 seconds")) })?;
            return Ok(());
        }
        if key == "lead" {
            if self.index(value).is_none() {
                let names = self.tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");
                return Err(format!("lead={value}: there is no such track ({names})"));
            }
            self.lead = Some(value.to_string());
            return Ok(());
        }
        let (name, rest) = key.split_once('.').ok_or_else(|| format!("'{key}': expected <track>.<what>=<value>"))?;
        if let Some(v) = self.vcas.iter_mut().find(|v| v.name == name) {
            if rest != "fader" {
                return Err(format!("'{key}': a VCA has fader only"));
            }
            if v.automation.contains_key("fader") {
                return Err(format!("'{key}' is automated: edit its auto points"));
            }
            v.fader_db = vca_fader(name, value)?;
            return Ok(());
        }
        if name == "blend" {
            let names = self.blends.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ");
            let b = self.blends.iter_mut().find(|b| b.name == rest).ok_or_else(|| format!("'{key}': there is no blend '{rest}' ({names})"))?;
            if b.automation.is_some() {
                return Err(format!("'{key}' is automated: edit its auto points"));
            }
            b.value = blend_value(rest, value)?;
            return Ok(());
        }
        let track = if name == "master" {
            &mut self.master
        } else {
            let names = self.tracks.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");
            let i = self.tracks.iter().position(|t| t.name == name).ok_or_else(|| format!("'{key}': there is no track or VCA '{name}' ({names}, master)"))?;
            &mut self.tracks[i]
        };
        if track.automation.contains_key(rest) {
            return Err(format!("'{key}' is automated: edit its auto points"));
        }
        match rest.split_once('.') {
            None if name == "master" && rest != "fader" => Err(format!("'{key}': the master has fader and its chain (master.<slot>.<param>)")),
            None => track_value(track, rest, value, base),
            Some((kind @ ("send" | "key"), dest)) if name != "master" => {
                let db = number(value, key)?;
                if !(-150.0..=24.0).contains(&db) {
                    return Err(format!("'{key}': {db} dB is outside -150..24"));
                }
                let mut hit = false;
                for s in track.sends.iter_mut().filter(|s| s.to == dest && s.key == (kind == "key")) {
                    s.db = db;
                    hit = true;
                }
                if hit { Ok(()) } else { Err(format!("'{key}': track {name} has no {} to {dest}", if kind == "key" { "key send" } else { "send" })) }
            }
            Some((slot, param)) => {
                track.sets.push((slot.to_string(), param.to_ascii_lowercase(), value.to_string()));
                Ok(())
            }
        }
    }
}

/// REAPER's pan (stereo balance, pan law 0 dB, as measured in REAPER 7: `reaper/mix_rpp.py`
/// sets exactly that on every track): the centre is unity on both sides and a pan turns the far
/// side down linearly, 30 % right = left x 0.7. `pan` -100..100; returns (left, right) gains.
pub fn pan_gains(pan: f64) -> (f64, f64) {
    let p = (pan / 100.0).clamp(-1.0, 1.0);
    (if p <= 0.0 { 1.0 } else { 1.0 - p }, if p >= 0.0 { 1.0 } else { 1.0 + p })
}

fn db_gain(db: f64) -> f64 {
    if db <= -150.0 {
        0.0
    } else {
        10f64.powf(db / 20.0)
    }
}

/// A chain for one track: the session built from its text, with its sets applied.
pub fn build_chain(track: &Track, factory: Factory) -> Result<Session, String> {
    resolved_chain(track, factory).map(|(session, _)| session)
}

fn resolved_chain(track: &Track, factory: Factory) -> Result<(Session, Vec<Fx<'_>>), String> {
    let label = |e: String| format!("track {}: {e}", track.name);
    let mut session = Session::from_chain_text(factory, &track.chain).map_err(label)?;
    for (slot, param, value) in &track.sets {
        let reply = session.handle(&json!({"cmd": "set", "at": slot, param.as_str(): value}));
        if reply["ok"] != json!(true) {
            return Err(label(format!("set {slot}.{param}={value}: {}", reply["error"].as_str().unwrap_or("failed"))));
        }
    }
    let fx = automation::resolve(track, &mut session).map_err(label)?;
    Ok((session, fx))
}

/// Run `ch` (equal lengths) through a prepared session in place, the session's latency taken
/// out: the output lines up with the input. `key`: one channel or as many as `ch`; shorter than
/// `ch` = silence after its end.
pub fn process_aligned(session: &mut Session, ch: &mut [Vec<f32>], key: Option<&[Vec<f32>]>) {
    process_curves(session, ch, key, &mut [], BLOCK)
}

fn process_curves(session: &mut Session, ch: &mut [Vec<f32>], key: Option<&[Vec<f32>]>, fx: &mut [Fx], block: usize) {
    automation::align(session, fx);
    let n = ch.first().map_or(0, |c| c.len());
    let latency = session.latency();
    for c in ch.iter_mut() {
        c.resize(n + latency, 0.0);
    }
    // the key as long as what is processed
    let key: Option<Vec<Vec<f32>>> = key.filter(|k| !k.is_empty()).map(|k| {
        k.iter()
            .map(|c| {
                let mut v = c.clone();
                v.resize(n + latency, 0.0);
                v
            })
            .collect()
    });
    let mut start = 0;
    while start < n + latency {
        let end = automation::run_end(session, fx, start, (start + block).min(n + latency));
        let mut io: Vec<&mut [f32]> = ch.iter_mut().map(|c| &mut c[start..end]).collect();
        match &key {
            Some(k) => {
                let slices: Vec<&[f32]> = k.iter().map(|c| &c[start..end]).collect();
                session.process_keyed(&mut io, Some(&slices));
            }
            None => session.process(&mut io),
        }
        start = end;
    }
    for c in ch.iter_mut() {
        c.drain(..latency);
    }
}

fn levels(sr: f64, ch: &[Vec<f32>]) -> Value {
    let mut meter = IoMeter::new(sr, ch.len());
    let n = ch.first().map_or(0, |c| c.len());
    let mut copy: Vec<Vec<f32>> = vec![vec![0.0; BLOCK]; ch.len()];
    let mut start = 0;
    while start < n {
        let end = (start + BLOCK).min(n);
        for (c, dst) in copy.iter_mut().enumerate() {
            dst[..end - start].copy_from_slice(&ch[c][start..end]);
        }
        let io: Vec<&mut [f32]> = copy.iter_mut().map(|c| &mut c[..end - start]).collect();
        meter.push_block(&io);
        start = end;
    }
    meter.levels().json()
}

type Stereo64 = [Vec<f64>; CHANNELS];

fn add_into(acc: &mut Option<Stereo64>, n: usize, src: &[Vec<f32>], gains: (f64, f64)) {
    let acc = acc.get_or_insert_with(|| [vec![0.0; n], vec![0.0; n]]);
    for (c, g) in [gains.0, gains.1].into_iter().enumerate() {
        if g != 0.0 {
            for (a, &s) in acc[c].iter_mut().zip(&src[c]) {
                *a += s as f64 * g;
            }
        }
    }
}

fn to_f32(x: &Stereo64) -> Vec<Vec<f32>> {
    x.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect()
}

/// A rendered mix. Audio is two channels at `sr`.
pub struct Rendered {
    pub sr: u32,
    /// after the master chain and fader
    pub master: Vec<Vec<f32>>,
    /// the master's input: the sum of everything that goes to the master
    pub pre: Vec<Vec<f32>>,
    pub stems: Vec<(String, Vec<Vec<f32>>)>,
    /// the tracks named by `save`: each one's own output after its fader and pan
    pub tracks: Vec<(String, Vec<Vec<f32>>)>,
    /// one report per track (tracks fed by no other track first, then what they feed, file order
    /// within each; a track without a chain has only `mix`), then `master`: the session's report (the shape
    /// `pult run --json` writes) plus `mix` (fader, pan, routing, the level after the fader)
    pub reports: Vec<(String, Value)>,
    /// the whole mix on one page: per track the levels in and out and what its modules did
    pub summary: Value,
}

/// What a module's `did` boils down to on the summary page: its gain reduction, if it has one.
fn short_did(slot: &Value) -> Value {
    let did = &slot["did"];
    let mut o = json!({"module": slot["module"], "name": slot["name"], "lufs_change": slot["change"]["lufs"]});
    for key in ["gain_reduction", "reduction"] {
        if let Some(gr) = did.get(key).filter(|v| v.is_object()) {
            o["gain_reduction"] = json!({"median_db": gr["median_db"], "max_db": gr["max_db"], "active_pct": gr["active_pct"]});
        }
    }
    if let Some(k) = did.get("key") {
        o["key"] = k.clone();
    }
    o
}

/// One track's turn in a group of tracks that run side by side.
struct Job<'a> {
    io: Vec<Vec<f32>>,
    key: Option<Vec<Vec<f32>>>,
    session: &'a mut Session,
    fx: Vec<Fx<'a>>,
    report: Value,
}

fn routing(t: &Track) -> Value {
    json!({
        "fader_db": t.fader_db, "pan": t.pan, "automation": t.automation, "vca": t.vca,
        "out": match &t.out { Out::Master => "master".to_string(), Out::Nowhere => "none".to_string(), Out::Track(d) => d.clone() },
        "sends": t.sends.iter().map(|s| json!({"to": s.to, "db": s.db, "pre": s.pre, "key": s.key})).collect::<Vec<_>>(),
        "file": t.file.as_ref().map(|p| p.display().to_string()),
    })
}

/// Render the mix. `load` reads a track's file.
pub fn render(mix: &Mix, factory: Factory, load: &mut dyn FnMut(&Path) -> Result<Audio, String>) -> Result<Rendered, String> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    render_with_threads(mix, factory, load, threads)
}

/// `render` with a given number of tracks side by side. The result (audio, reports, their
/// order) does not depend on it.
pub fn render_with_threads(mix: &Mix, factory: Factory, load: &mut dyn FnMut(&Path) -> Result<Audio, String>, threads: usize) -> Result<Rendered, String> {
    mix.check()?;
    let order = mix.order()?;
    // chains first: a wrong parameter should fail before any audio is read
    let mut sessions = Vec::new();
    for t in &mix.tracks {
        sessions.push(resolved_chain(t, factory)?);
    }
    let (mut master_session, mut master_fx) = resolved_chain(&mix.master, factory)?;
    for t in &mix.tracks {
        for s in t.sends.iter().filter(|s| s.key) {
            let d = mix.index(&s.to).unwrap();
            if !sessions[d].0.keyed() {
                return Err(format!("track {} sends a key to {}, but no module of {} listens to a key (comp key=ext, a keyed EQ band)", t.name, s.to, s.to));
            }
        }
    }
    // files
    let mut files: Vec<Option<Audio>> = Vec::new();
    let mut sr = mix.rate;
    let mut longest = 0usize;
    for t in &mix.tracks {
        // a muted track's file is read too: muting must not change the length or the rate
        files.push(match &t.file {
            Some(path) => {
                let a = load(path).map_err(|e| format!("track {}: {e}", t.name))?;
                if a.ch.is_empty() || a.ch.len() > CHANNELS {
                    return Err(format!("track {}: {} has {} channels; mono or stereo", t.name, path.display(), a.ch.len()));
                }
                match sr {
                    None => sr = Some(a.sr),
                    Some(r) if r != a.sr => return Err(format!("track {}: {} is {} Hz, the mix {} Hz (one rate for every file; `rate <Hz>` names it)", t.name, path.display(), a.sr, r)),
                    _ => {}
                }
                longest = longest.max(a.ch[0].len());
                Some(a)
            }
            None => None,
        });
    }
    let sr = sr.ok_or("no track has a file: nothing to mix")?;
    let n = longest + (mix.tail_s * sr as f64).round() as usize;
    if n == 0 {
        return Err("the files are empty".into());
    }
    let rate = sr as f64;
    // a mono source: one channel, or two equal ones (a lead candidate for the mono fold)
    let mono_src: Vec<bool> = files.iter().map(|f| f.as_ref().is_some_and(|a| a.ch.len() == 1 || a.ch[0] == a.ch[1])).collect();

    let count = mix.tracks.len();
    let mut inputs: Vec<Option<Stereo64>> = (0..count).map(|_| None).collect();
    let mut keys: Vec<Option<Stereo64>> = (0..count).map(|_| None).collect();
    let mut master_in: Option<Stereo64> = Some([vec![0.0; n], vec![0.0; n]]);
    let mut stems: Vec<Option<Stereo64>> = mix.stems.iter().map(|_| Some([vec![0.0; n], vec![0.0; n]])).collect();
    let mut reports: Vec<(String, Value)> = Vec::new();
    let mut page: Vec<Value> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut saved: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
    // each track's mono fold, measured on its way out (report only)
    let mut folds: Vec<Option<fold::Fold>> = (0..count).map(|_| None).collect();

    // Tracks that do not feed each other run side by side: level 0 = fed by no track, level k =
    // fed by tracks of lower levels. What they give is added up afterwards, level by level and
    // in file order within a level, so the result does not depend on the number of threads.
    let level = mix.levels(&order)?;
    // the VCAs each track follows: (static gain, fader curve)
    let vca_lanes: Vec<Vec<(f64, Option<&Vec<(f64, f64)>>)>> = mix
        .tracks
        .iter()
        .map(|t| {
            t.vca
                .iter()
                .map(|name| {
                    let v = mix.vcas.iter().find(|v| &v.name == name).unwrap();
                    (db_gain(v.fader_db), v.automation.get("fader"))
                })
                .collect()
        })
        .collect();
    // blends: which blend a track is in, and as which side (true = b)
    let mut blend_of: Vec<Option<(usize, bool)>> = vec![None; count];
    for (k, b) in mix.blends.iter().enumerate() {
        blend_of[mix.index(&b.a).unwrap()] = Some((k, false));
        blend_of[mix.index(&b.b).unwrap()] = Some((k, true));
    }
    let mut laws: Vec<Option<blend::Law>> = mix.blends.iter().map(|_| None).collect();
    // a blend's track whose partner has not run yet: its output and report wait (both are
    // routed once the second one has run, the first first: the same order for any thread count)
    let mut waiting: Vec<Option<(Vec<Vec<f32>>, Value)>> = (0..count).map(|_| None).collect();
    let threads = threads.clamp(1, 64);
    let mut slots: Vec<_> = sessions.iter_mut().map(Some).collect();
    for lvl in 0..=level.iter().copied().max().unwrap_or(0) {
        let members: Vec<usize> = (0..count).filter(|&i| level[i] == lvl).collect();
        for group in members.chunks(threads) {
            // what each track of the group is given (None: muted)
            let mut jobs: Vec<Option<Job>> = Vec::new();
            for &i in group {
                let t = &mix.tracks[i];
                if t.mute {
                    (inputs[i], keys[i], files[i]) = (None, None, None);
                    jobs.push(None);
                    continue;
                }
                // the file (a mono file on both channels) plus what was sent here
                let mut acc = inputs[i].take();
                if let Some(a) = files[i].take() {
                    let right = a.ch.get(1).unwrap_or(&a.ch[0]).clone();
                    let mut both = vec![a.ch[0].clone(), right];
                    both.iter_mut().for_each(|c| c.resize(n, 0.0));
                    add_into(&mut acc, n, &both, (1.0, 1.0));
                }
                let io: Vec<Vec<f32>> = match &acc {
                    Some(a) => to_f32(a),
                    None => vec![vec![0.0; n]; CHANNELS],
                };
                let key: Option<Vec<Vec<f32>>> = keys[i].take().map(|k| to_f32(&k));
                let (session, fx) = slots[i].take().unwrap();
                jobs.push(Some(Job { io, key, session, fx: std::mem::take(fx), report: json!({}) }));
            }
            // the chains
            std::thread::scope(|scope| {
                for job in jobs.iter_mut().flatten() {
                    scope.spawn(move || {
                        if job.session.slot_count() > 0 {
                            job.session.prepare(rate, CHANNELS);
                            process_curves(job.session, &mut job.io, job.key.as_deref(), &mut job.fx, BLOCK);
                            job.report = job.session.report();
                        }
                        job.key = None;
                    });
                }
            });
            // a blend's two tracks: measured once both have run
            let mut ready: Vec<(usize, Option<(Vec<Vec<f32>>, Value)>)> = Vec::new();
            for (job, &i) in jobs.into_iter().zip(group) {
                let Some(job) = job else {
                    ready.push((i, None));
                    continue;
                };
                let Some((k, is_b)) = blend_of[i] else {
                    ready.push((i, Some((job.io, job.report))));
                    continue;
                };
                let b = &mix.blends[k];
                let partner = mix.index(if is_b { &b.a } else { &b.b }).unwrap();
                if mix.tracks[partner].mute {
                    laws[k] = Some(blend::Law::fallback(format!("{} is muted: equal power, not measured", mix.tracks[partner].name)));
                    ready.push((i, Some((job.io, job.report))));
                } else if let Some((other, other_report)) = waiting[partner].take() {
                    let at_fader = |t: &Track, io: &[Vec<f32>]| -> Vec<Vec<f32>> {
                        let f = db_gain(t.fader_db);
                        let (l, r) = pan_gains(t.pan);
                        io.iter().zip([l, r]).map(|(c, g)| c.iter().map(|&v| (v as f64 * (f * g)) as f32).collect()).collect()
                    };
                    let mine = at_fader(&mix.tracks[i], &job.io);
                    let theirs = at_fader(&mix.tracks[partner], &other);
                    let (a, bb) = if is_b { (&theirs, &mine) } else { (&mine, &theirs) };
                    let mut points: Vec<f64> = vec![b.value];
                    points.extend(b.automation.iter().flatten().map(|&(_, v)| v));
                    laws[k] = Some(blend::measure(rate, a, bb, &points));
                    ready.push((partner, Some((other, other_report))));
                    ready.push((i, Some((job.io, job.report))));
                } else {
                    waiting[i] = Some((job.io, job.report));
                }
            }
            // fader, pan, and where it goes
            for (i, job) in ready {
                let t = &mix.tracks[i];
                let Some((mut io, mut report)) = job else {
                    reports.push((t.name.clone(), json!({"mix": routing(t), "muted": true})));
                    page.push(json!({"track": t.name, "muted": true}));
                    continue;
                };
                if let Some(p) = report["problem"].as_str() {
                    notes.push(format!("{}: {p}", t.name));
                }
                for slot in report["slots"].as_array().into_iter().flatten() {
                    if slot["did"]["key"] == json!("missing") {
                        notes.push(format!("{}: {} is set to listen to a key, but no track sends one here (`send {} <dB> key`): it did nothing", t.name, slot["name"].as_str().unwrap_or("a module"), t.name));
                    }
                }
                let scale = Scale {
                    vcas: vca_lanes[i].clone(),
                    blend: blend_of[i].map(|(k, is_b)| {
                        let b = &mix.blends[k];
                        (laws[k].as_ref().unwrap(), is_b, b.value, b.automation.as_ref())
                    }),
                };
                let scaled = !scale.vcas.is_empty() || scale.blend.is_some();
                let post = automation::post(t, rate, scaled.then_some(&scale));
                folds[i] = Some(fold::measure(rate, &io, &|k| post.gains(k), post.fixed()));
                route(t, rate, &mut io, scaled.then_some(&scale), |send, gains, src| {
                    if let Some(s) = send {
                        let d = mix.index(&s.to).unwrap();
                        gains.add(src, if s.key { &mut keys[d] } else { &mut inputs[d] });
                        return;
                    }
                    match &t.out {
                        Out::Master => {
                            gains.add(src, &mut master_in);
                            for (k, (_, tracks)) in mix.stems.iter().enumerate() {
                                if tracks.contains(&t.name) {
                                    gains.add(src, &mut stems[k]);
                                }
                            }
                        }
                        Out::Track(d) => gains.add(src, &mut inputs[mix.index(d).unwrap()]),
                        Out::Nowhere => {}
                    }
                });
                let after = levels(rate, &io);
                let mut m = routing(t);
                if scaled {
                    // what the VCAs and the blend do to the fader now (at the first point of a curve)
                    m["scale_db"] = json!(20.0 * scale.now().max(1e-30).log10());
                }
                m["post_fader"] = after.clone();
                report["mix"] = m;
                page.push(json!({
                    "track": t.name, "in_lufs": report["in"]["lufs"], "out_lufs": after["lufs"], "true_peak_db": after["true_peak_db"], "crest_db": after["crest_db"],
                    "chain": report["slots"].as_array().map(|s| s.iter().map(short_did).collect::<Vec<_>>()).unwrap_or_default(),
                }));
                reports.push((t.name.clone(), report));
                if mix.save.contains(&t.name) {
                    saved.push((t.name.clone(), io));
                }
            }
        }
    }

    // the fold's notes come last on the page
    let mut fold_notes = Vec::new();
    let fold_head = fold_section(mix, &folds, &mono_src, &mut page, &mut reports, &mut fold_notes);

    // master
    let pre = to_f32(&master_in.take().unwrap());
    let mut master = pre.clone();
    let mut report = json!({});
    if master_session.slot_count() > 0 {
        master_session.prepare(rate, CHANNELS);
        process_curves(&mut master_session, &mut master, None, &mut master_fx, BLOCK);
        report = master_session.report();
        if let Some(p) = report["problem"].as_str() {
            notes.push(format!("master: {p}"));
        }
        for slot in report["slots"].as_array().into_iter().flatten() {
            if slot["did"]["key"] == json!("missing") {
                notes.push(format!("master: {} is set to listen to a key, but the master has no side chain: it did nothing", slot["name"].as_str().unwrap_or("a module")));
            }
        }
    }
    let fader = db_gain(mix.master.fader_db);
    if let Some(points) = mix.master.automation.get("fader") {
        for i in 0..n {
            let g = db_gain(at(points, i as f64 / rate));
            for c in &mut master {
                c[i] = (c[i] as f64 * g) as f32;
            }
        }
    } else if fader != 1.0 {
        master.iter_mut().for_each(|c| c.iter_mut().for_each(|v| *v = (*v as f64 * fader) as f32));
    }
    let master_levels = levels(rate, &master);
    let pre_levels = levels(rate, &pre);
    let master_fold = plain_fold(rate, &master);
    report["mix"] = json!({"fader_db": mix.master.fader_db, "automation": mix.master.automation, "pre": pre_levels, "post_fader": master_levels, "fold": master_fold});
    page.push(json!({
        "track": "master", "in_lufs": pre_levels["lufs"], "out_lufs": master_levels["lufs"], "true_peak_db": master_levels["true_peak_db"], "crest_db": master_levels["crest_db"],
        "chain": report["slots"].as_array().map(|s| s.iter().map(short_did).collect::<Vec<_>>()).unwrap_or_default(),
        "fold": master_fold,
    }));
    reports.push(("master".to_string(), report));

    let stems: Vec<(String, Vec<Vec<f32>>)> = mix.stems.iter().zip(stems.iter()).map(|((name, _), s)| (name.clone(), to_f32(s.as_ref().unwrap()))).collect();
    let mut stem_levels = BTreeMap::new();
    for (name, audio) in &stems {
        let mut l = levels(rate, audio);
        l["fold"] = plain_fold(rate, audio);
        stem_levels.insert(name.clone(), l);
    }
    if master_levels["true_peak_db"].as_f64().unwrap_or(-200.0) > 0.0 {
        notes.push(format!("the master peaks at {:+.2} dBTP: over full scale", master_levels["true_peak_db"].as_f64().unwrap_or(0.0)));
    }
    debug_assert!(waiting.iter().all(Option::is_none), "a blend's track was never routed");
    let mut blends = Vec::new();
    for (b, law) in mix.blends.iter().zip(&laws) {
        let page = blend_page(b, law.as_ref());
        if let Some(why) = page["fallback"].as_str() {
            notes.push(format!("blend {}: {why}", b.name));
        }
        if page["clamped"] == json!(true) {
            notes.push(format!("blend {}: the two nearly cancel somewhere between 0 and 100 (opposite polarity?): the level correction hit its limit (+{} dB)", b.name, blend::MAX_BOOST_DB));
        }
        if let Some(d) = page["ends_db"].as_f64().filter(|d| d.abs() > 0.5) {
            let fb = mix.tracks[mix.index(&b.b).unwrap()].fader_db;
            notes.push(format!("blend {}: {} alone is {d:+.1} LU against {} alone, so the sum moves {d:+.1} LU from 0 to 100; {}.fader={:.2} makes it flat", b.name, b.b, b.a, b.b, fb - d));
        }
        blends.push(page);
    }
    notes.extend(fold_notes);
    let summary = json!({
        "sr": sr, "seconds": (n as f64 / rate * 1000.0).round() / 1000.0,
        "master": master_levels, "pre": pre_levels, "stems": stem_levels,
        "tracks": page, "vcas": vca_page(mix), "blends": blends, "fold": fold_head, "notes": notes,
    });
    Ok(Rendered { sr, master, pre, stems, tracks: saved, reports, summary })
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The fold of a two-channel signal (the master, a stem): stereo and fold loudness, the drop.
fn plain_fold(rate: f64, audio: &[Vec<f32>]) -> Value {
    match fold::measure_plain(rate, audio).now() {
        Some(l) => json!({"lufs": r2(l.stereo), "fold_lufs": r2(l.fold), "drop_db": r2(l.drop_db())}),
        None => json!({"silent": true}),
    }
}

/// The mono fold of every track (`fold` on its page entry and in its report's `mix`): its
/// loudness in stereo and folded to mono, the drop, its balance against the lead both ways, a
/// flag past [`fold::FLAG_DB`] and the width that brings it within [`fold::KEEP_DB`]. Returns
/// the page's `fold` (the lead and why it was chosen); flags become notes.
fn fold_section(mix: &Mix, folds: &[Option<fold::Fold>], mono_src: &[bool], page: &mut [Value], reports: &mut [(String, Value)], notes: &mut Vec<String>) -> Value {
    let now: Vec<Option<fold::Level>> = folds.iter().map(|f| f.as_ref().and_then(fold::Fold::now)).collect();
    let centred = |i: usize| mix.tracks[i].out != Out::Nowhere && now[i].is_some_and(|l| l.drop_db() >= fold::CENTRED_DB);
    // the most present of the tracks `pick` takes (loudness over the whole render: how loud and
    // how long it plays); the first in file order on a tie
    let presence: Vec<f64> = folds.iter().map(|f| f.as_ref().map_or(f64::NEG_INFINITY, fold::Fold::presence)).collect();
    let loudest = |pick: &dyn Fn(usize) -> bool| -> Option<usize> {
        let mut best: Option<usize> = None;
        for i in (0..mix.tracks.len()).filter(|&i| pick(i)) {
            if best.map_or(true, |b| presence[i] > presence[b]) {
                best = Some(i);
            }
        }
        best
    };
    let (lead, rule) = match &mix.lead {
        Some(name) => {
            let i = mix.index(name).unwrap();
            if now[i].is_some() {
                (Some(i), "named (a `lead` line, --lead or --set lead=)".to_string())
            } else {
                (None, format!("{name} is named the lead, but it is muted or silent"))
            }
        }
        None => match loudest(&|i| centred(i) && mono_src[i]) {
            Some(i) => (Some(i), format!("auto: of the tracks that play a mono file and stay centred (fold drop within {} dB), the most present (loudest over the whole song)", -fold::CENTRED_DB)),
            None => match loudest(&centred) {
                Some(i) => (Some(i), format!("auto: of the centred tracks (fold drop within {} dB; none plays a mono file), the most present (loudest over the whole song)", -fold::CENTRED_DB)),
                None => (None, format!("none: no track stays centred (fold drop within {} dB)", -fold::CENTRED_DB)),
            },
        },
    };
    let lead_level = lead.and_then(|i| now[i]);
    // an effect return (no file, fed by sends only): a reverb is meant to be wide and to sink in
    // mono, so it is measured but not flagged
    let is_return = |i: usize| {
        let name = &mix.tracks[i].name;
        mix.tracks[i].file.is_none() && !mix.tracks.iter().any(|t| t.out == Out::Track(name.clone())) && mix.tracks.iter().any(|t| t.sends.iter().any(|s| !s.key && &s.to == name))
    };
    if lead.is_none() && now.iter().flatten().count() > 1 {
        notes.push(format!("mono fold: no lead ({rule}), so no balances against it: name one with `lead <track>` or --lead <track>"));
    }
    let mut flagged = Vec::new();
    let mut entries: Vec<Value> = Vec::new();
    for (i, t) in mix.tracks.iter().enumerate() {
        let Some(level) = now[i] else {
            entries.push(if folds[i].is_some() { json!({"silent": true}) } else { Value::Null });
            continue;
        };
        let mut o = json!({"lufs": r2(level.stereo), "fold_lufs": r2(level.fold), "drop_db": r2(level.drop_db())});
        match (lead, lead_level) {
            (Some(l), _) if l == i => o["lead"] = json!(true),
            (Some(l), Some(ll)) => {
                let lead_name = &mix.tracks[l].name;
                let (st, mo) = (level.stereo - ll.stereo, level.fold - ll.fold);
                let change = mo - st;
                o["vs_lead_db"] = json!(r2(st));
                o["vs_lead_fold_db"] = json!(r2(mo));
                o["change_db"] = json!(r2(change));
                // a track that goes nowhere is not heard as it is
                let flag = change.abs() > fold::FLAG_DB && t.out != Out::Nowhere && !is_return(i);
                o["flag"] = json!(flag);
                if is_return(i) {
                    o["return"] = json!(true);
                }
                if flag {
                    flagged.push(t.name.clone());
                    let what = format!(
                        "{}: against {lead_name} it is {:.1} dB {} in mono than in stereo ({:+.1} LU stereo, {:+.1} mono; fold drop {:.2} dB, {lead_name}'s {:.2})",
                        t.name,
                        change.abs(),
                        if change < 0.0 { "quieter" } else { "louder" },
                        st,
                        mo,
                        level.drop_db(),
                        ll.drop_db()
                    );
                    let bus = match &t.out {
                        Out::Track(b) => format!(", or the bus it feeds (`{b}`)"),
                        _ => String::new(),
                    };
                    let pan = if t.automation.contains_key("pan") { "its pan curve".to_string() } else { format!("pan={}", t.pan) };
                    match folds[i].as_ref().unwrap().width_for(ll.drop_db()) {
                        Ok(w) => {
                            let line = format!("stereo width={w:.1}");
                            o["width"] = json!(w);
                            o["line"] = json!(line);
                            notes.push(format!("{what}: end its chain with `{line}` (the two balances then within {} dB)", fold::KEEP_DB));
                        }
                        Err(e) => {
                            let why = match (e, change < 0.0) {
                                (fold::NoWidth::NoSide, true) => format!("its chain's output is centred and {pan} makes it wide: a width at the end of its chain cannot change that; narrow the pan{bus}"),
                                (fold::NoWidth::PanTooWide, _) => format!("even folded to mono at the end of its chain it stays too wide: {pan} does it; narrow the pan{bus}"),
                                (fold::NoWidth::NoSide, false) => format!("it is the narrower one: its chain's output has no side to widen ({lead_name} is wider)"),
                                (fold::NoWidth::LeadWider, _) => format!("it is the narrower one, and width=200 is not enough ({lead_name} is wider)"),
                            };
                            o["width"] = Value::Null;
                            o["why"] = json!(why);
                            notes.push(format!("{what}: {why}"));
                        }
                    }
                }
            }
            _ => {}
        }
        entries.push(o);
    }
    for entry in page.iter_mut() {
        if let Some(i) = entry["track"].as_str().and_then(|n| mix.index(n)) {
            if !entries[i].is_null() {
                entry["fold"] = entries[i].clone();
            }
        }
    }
    for (name, report) in reports.iter_mut() {
        if let Some(i) = mix.index(name) {
            if report["mix"].is_object() && !entries[i].is_null() {
                report["mix"]["fold"] = entries[i].clone();
            }
        }
    }
    json!({
        "lead": lead.map(|i| mix.tracks[i].name.clone()), "lead_rule": rule,
        "flag_db": fold::FLAG_DB, "keep_db": fold::KEEP_DB, "centred_db": fold::CENTRED_DB, "flagged": flagged,
    })
}

fn vca_page(mix: &Mix) -> Value {
    json!(mix
        .vcas
        .iter()
        .map(|v| json!({
            "name": v.name, "fader_db": v.fader_db, "automation": v.automation,
            "members": mix.tracks.iter().filter(|t| t.vca.contains(&v.name)).map(|t| t.name.clone()).collect::<Vec<_>>(),
        }))
        .collect::<Vec<_>>())
}

/// A blend on the summary page: the measured ends and law, the gains at its value.
fn blend_page(b: &Blend, law: Option<&blend::Law>) -> Value {
    let mut o = json!({"name": b.name, "a": b.a, "b": b.b, "value": b.value, "automation": b.automation});
    let Some(law) = law else {
        o["inactive"] = json!("both tracks are muted");
        return o;
    };
    // full precision: the REAPER export bakes these into faders
    let db = |g: f64| if g > 0.0 { json!(20.0 * g.log10()) } else { json!(-150.0) };
    let (ga, gb) = law.gains(b.value);
    let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
    o["gain_a_db"] = db(ga);
    o["gain_b_db"] = db(gb);
    o["lufs_a"] = json!(law.la.map(r3));
    o["lufs_b"] = json!(law.lb.map(r3));
    o["ends_db"] = json!(r3(law.ends_db));
    o["rho"] = json!(law.rho.map(r3));
    o["correction_db"] = json!(law.nodes.iter().map(|&(x, c)| [r3(x * 100.0), r3(c)]).collect::<Vec<_>>());
    o["fallback"] = json!(law.fallback);
    o["clamped"] = json!(law.clamped);
    o
}

/// The session as data, resolved (chains with their sets applied, files absolute, the order of
/// processing): what a front end needs to build the same mix elsewhere (the REAPER export).
pub fn plan(mix: &Mix, factory: Factory) -> Result<Value, String> {
    mix.check()?;
    let order = mix.order()?;
    let chain = |t: &Track| -> Result<Value, String> {
        let s = build_chain(t, factory)?;
        Ok(json!(s.chain_text().lines().map(str::to_string).collect::<Vec<_>>()))
    };
    let mut tracks = Vec::new();
    for t in &mix.tracks {
        let (l, r) = pan_gains(t.pan);
        tracks.push(json!({
            "name": t.name, "file": t.file.as_ref().map(|p| p.display().to_string()), "fader_db": t.fader_db, "pan": t.pan, "automation": t.automation,
            "pan_gains": [l, r], "mute": t.mute, "vca": t.vca,
            "out": match &t.out { Out::Master => "master".to_string(), Out::Nowhere => "none".to_string(), Out::Track(d) => d.clone() },
            "sends": t.sends.iter().map(|s| json!({"to": s.to, "db": s.db, "pre": s.pre, "key": s.key})).collect::<Vec<_>>(),
            "chain": chain(t)?,
        }));
    }
    Ok(json!({
        "rate": mix.rate, "tail_s": mix.tail_s, "tracks": tracks,
        "order": order.iter().map(|&i| mix.tracks[i].name.clone()).collect::<Vec<_>>(),
        "master": {"fader_db": mix.master.fader_db, "automation": mix.master.automation, "chain": chain(&mix.master)?},
        "stems": mix.stems.iter().map(|(n, t)| json!({"name": n, "tracks": t})).collect::<Vec<_>>(),
        "vcas": vca_page(mix),
        "blends": mix.blends.iter().map(|b| json!({"name": b.name, "a": b.a, "b": b.b, "value": b.value, "automation": b.automation})).collect::<Vec<_>>(),
        "lead": mix.lead,
    }))
}
