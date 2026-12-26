//! pult: the command line for agents.
//!
//!   pult help [module]                      the protocol, or a module's manual
//!   pult run <chain> <in.wav> <out.wav>     render a chain offline (the engine the plugins run)
//!   pult -f <chain file> <cmd> [k=v ...]    a command on a chain file (set / defaults rewrite it)
//!   pult ls                                 live plugin instances
//!   pult @<id|label> <cmd> [k=v ...]        a command to a live instance
//!   pult measure <a.wav>                    levels and spectrum of a file
//!   pult ab <src.wav> <a.wav> <b.wav>       two processed versions of one source, in numbers
#[macro_use]
mod output;

mod analyze;
mod automaster;
mod automix;
mod check;
mod denoise;
mod doctor;
mod doubler;
mod live;
mod mixer;
mod multimix;
mod restore;
mod ride;
mod sibilants;
mod stack;
mod style;
mod taste;
mod unmask;
mod unstable;
mod wav;

use pult_core::{chain, Session};
use pult_registry::FACTORY;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const USAGE: &str = "\
pult: audio modules operated by commands (real units, reports, offline = live)

  pult help [command|module]               protocol, command help or a module manual
  pult modules                             the modules of this build
  pult run <chain> <in.wav> <out.wav> [--json <report.json>] [--bits 24|16] [--stereo]
           [--tail <seconds>] [--key <key.wav>] [--raw-latency] [--delta]
                                           render offline. <chain>: a chain file, or the chain
                                           itself in quotes ('limiter gain=6 ceiling=-1';
                                           several modules: separate with ' / '). Prints the
                                           report. The output has the input's length and timing
                                           (latency removed) and is 32-bit float unless --bits.
                                           --stereo: a mono input becomes two equal channels
                                           first, as on a DAW track (for reverb, left/right
                                           delays). --tail: that many seconds of silence after
                                           the input, so what rings on is in the file. --key:
                                           the side chain signal for the modules set to listen
                                           to it (comp key=ext, a keyed EQ band): same rate,
                                           starts with the input, mono or stereo.
                                           --delta: write what the chain did (output minus
                                           the latency-aligned input) instead of the output;
                                           its level is printed (null test).
  pult mix <session.mix> <out.wav> [--set <key>=<value>]... [--save <track>]...
           [--lead <track>] [--bits 24|16]
  pult mix <session.mix> --plan [--set ...]
                                           render a whole mix: tracks (file, chain, fader, pan),
                                           buses, sends, key sends, a master chain, stems
                                           (`pult help mix` has the file format). Writes
                                           <out>.wav, <out>_pre.wav (the master's input),
                                           <out>_<stem>.wav and <out>_reports/ (one report per
                                           track, master.json, mix.json = the whole mix on one
                                           page; each track's mono fold: stereo vs (L+R)/2,
                                           its balance against the lead both ways, the width
                                           that keeps it). --set changes a value for this render:
                                           vbus.fader=5.8, lead.send.plate=-6,
                                           lead.comp.thr=-26, master.limiter.gain=7, tail=4.
                                           --plan: the resolved session as JSON, no audio.
  pult -f <chain file> <cmd> [k=v ...]     run a command on a chain file: params, get, chain,
                                           set at=<slot> ..., defaults at=<slot> (these two
                                           rewrite the file)
  pult ls                                  live plugin instances: id, module, label, host
  pult @<id|label> <cmd> [k=v ...]         send a command to a live instance, e.g.
                                             pult @lead-lim set gain=4.5 ceiling=-1
                                             pult @lead-lim report reset=true
  pult automix --focus <part.wav> --bed <rest.wav> [--target <LU>] [--out <new.wav>]
                                           preview or render a two-stem mix. See pult help automix
  pult unmask --focus <part.wav> --bed <rest.wav> [--out <new.wav>] [--delta] [--mid]
              [--depth <dB>] [--low <Hz>] [--high <Hz>] [--attack <ms>] [--release <ms>]
                                           spectral space in the bed. See pult help unmask
  pult ride --focus <part.wav> --bed <rest.wav> [--out <new.wav>]  preview or render a level ride
            [--target <LU> | --ref-focus <part.wav> --ref-bed <rest.wav>]
            [--amount <percent>] [--max-db <dB>] [--window <seconds>] [--sections <file>]
            [--curve] | --tone [--lines <new.txt>] [--fader <dB>]   tone first: see pult help ride
  pult sibilants <vox.wav> [--depth <dB>] [--out <new.wav>] [--against <processed.wav>]
                                           every s / sh leveled by clip gain to one level
                                           under its phrase (pult help sibilants)
  pult style --ref <song.wav> [--mix <master.wav>]  spectrum, dynamics and stereo by section
             [--sections <file>] [--mix-sections <file>] [--json <new-file>]  see pult help style
  pult restore <in.wav> [--out <new.wav>] [--delta <removed.wav>] [--json <report.json>]
                                           preview or repair short vocal clicks (pult help restore)
  pult taste import <ratings.json>         save explicit blind votes locally (pult help taste)
  pult taste summary [--genre <name>] [--context <name>]   summarize votes by comparison
  pult doubler <part.wav> [--out <new.wav>] [--wet-only]   make two doubles (pult help doubler)
               [--timing-ms <ms>] [--detune-cents <cents>] [--width <%>] [--level-db <dB>] [--seed <n>]
  pult multimix --track <name> <role> <wav> ...   build and render a mix. See pult help multimix
  pult denoise <in.wav> [--out <new.wav>]    reduce stationary noise
  pult deroom <in.wav> [--out <new.wav>]     attenuate late decay
  pult stack --lead <lead.wav> --out <new.mix>  group vocal layers (pult help stack)
  pult doctor <mix.wav>                    read-only mix diagnostics with timestamps (JSON)
  pult unstable <track.wav> [--max N] [--range dB] [--json <new>] [--chain <new>]
                                           bands that jump: dynamic EQ for before the comp
  pult automaster <mix.wav> [--lufs -14] [--tp -1] [--gentle] [--out <new.wav>]
                                           preview or master a finished mix. See pult help automaster
  pult check --vox <vocals.wav> --beat <beat.wav>   vocal balance, width, crest and sibilance
             [--mix <master.wav>] [--dry <raw.wav>]  loudness and tone changes beyond +/-3 dB
             [--ref-vox <v.wav> --ref-beat <b.wav> [--ref-mix <m.wav>]]  reference and deltas
             [--from <seconds>] [--to <seconds>]    time range for all files
             [--sections <file>]  absolute start_s end_s name per line, # comments
             [--json <new-file>]  also save stdout JSON to a new file
  pult measure <a.wav>                     LUFS, true peak, crest, third-octave levels
  pult ab <src.wav> <a.wav> <b.wav>        compare two processed versions of one source:
                                           levels, gain curves against the source, null, tone

Answers are JSON on stdout (`run` prints a readable report; add --json to keep the full one).
Exit code 1 and the message on stderr when a command fails.";

fn fail(msg: impl AsRef<str>) -> ! {
    eprintln!("pult: {}", msg.as_ref());
    std::process::exit(1)
}

fn print_reply(v: &Value) {
    if v["ok"] == json!(false) {
        fail(v["error"].as_str().unwrap_or("failed"));
    }
    // help text reads better as text
    if let (Some(text), true) = (v["text"].as_str(), v.as_object().is_some_and(|o| o.len() == 2)) {
        println!("{text}");
    } else {
        println!("{}", serde_json::to_string_pretty(v).unwrap());
    }
}

/// A chain argument: a file, or inline text with ' / ' between modules.
fn chain_text(arg: &str) -> Result<String, String> {
    if Path::new(arg).is_file() {
        return std::fs::read_to_string(arg).map_err(|e| format!("{arg}: {e}"));
    }
    if arg.contains('=') || (FACTORY.ids)().iter().any(|id| arg.split_whitespace().next() == Some(id)) {
        return Ok(arg.replace(" / ", "\n"));
    }
    Err(format!("'{arg}' is neither a chain file nor chain text"))
}

fn levels_line(v: &Value) -> String {
    let f = |k: &str| v[k].as_f64().unwrap_or(-200.0);
    if f("lufs") <= -199.0 {
        return "silence".into();
    }
    format!("{:>6.1} LUFS   true peak {:>6.2} dBTP   crest {:>5.1} dB", f("lufs"), f("true_peak_db"), f("crest_db"))
}

/// A JSON object as `key value, key value` (nested objects in braces): compact and readable.
fn flat(v: &Value) -> String {
    match v {
        Value::Object(o) => o.iter().map(|(k, v)| if v.is_object() { format!("{k} {{{}}}", flat(v)) } else { format!("{k} {}", flat(v)) }).collect::<Vec<_>>().join(", "),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn print_report(r: &Value) {
    println!("in   {}", levels_line(&r["in"]));
    for (i, s) in r["slots"].as_array().into_iter().flatten().enumerate() {
        let ch = &s["change"];
        let num = |v: &Value| v.as_f64().map(|x| format!("{x:+.2}")).unwrap_or_else(|| "n/a".into());
        println!("{:>2}. {:<10} loudness {} LU, true peak {} dB, crest {} dB", i + 1, s["name"].as_str().unwrap_or(""), num(&ch["lufs"]), num(&ch["true_peak_db"]), num(&ch["crest_db"]));
        println!("      did: {}", flat(&s["did"]));
        let notable: Vec<String> = ch["tone_notable"].as_array().into_iter().flatten().map(|t| format!("{} Hz {:+.1} dB", t["band"].as_str().unwrap_or(""), t["db"].as_f64().unwrap_or(0.0))).collect();
        println!("      tone: {}", if notable.is_empty() { "no band moved 1 dB or more".to_string() } else { notable.join(", ") });
    }
    println!("out  {}", levels_line(&r["out"]));
    if let Some(k) = r["key"].as_object() {
        let wanted = r["slots"].as_array().into_iter().flatten().any(|s| s["did"]["key"] == json!("missing") || s["did"].to_string().contains("\"key\":\"missing\""));
        if k["given"] == json!(true) {
            println!("key  given, peak {} dBFS", k["peak_db"]);
        } else if wanted {
            println!("key  NOT GIVEN: a module set to listen to the key hears silence (--key <file>)");
        }
    }
    if let Some(p) = r["problem"].as_str() {
        println!("PROBLEM: {p}");
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut positional = Vec::new();
    let (mut json_out, mut bits, mut raw_latency) = (None, 32u16, false);
    let (mut stereo, mut tail_s, mut delta) = (false, 0.0f64, false);
    let mut key_path: Option<String> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json_out = Some(it.next().ok_or("--json needs a file")?.clone()),
            "--bits" => bits = it.next().and_then(|b| b.parse().ok()).filter(|b| matches!(b, 16 | 24 | 32)).ok_or("--bits takes 16, 24 or 32")?,
            "--raw-latency" => raw_latency = true,
            "--stereo" => stereo = true,
            "--delta" => delta = true,
            "--key" => key_path = Some(it.next().ok_or("--key needs a file")?.clone()),
            "--tail" => tail_s = it.next().and_then(|t| t.parse::<f64>().ok()).filter(|t| (0.0..=600.0).contains(t)).ok_or("--tail takes seconds (0..600)")?,
            _ => positional.push(a.clone()),
        }
    }
    let [chain_arg, input, output] = &positional[..] else {
        return Err("usage: pult run <chain> <in.wav> <out.wav> [--json <report.json>] [--bits 24|16] [--stereo] [--tail <s>] [--key <key.wav>] [--raw-latency] [--delta]".into());
    };
    if delta && raw_latency {
        return Err("--delta lines the output up with the input: it cannot keep the latency (--raw-latency)".into());
    }
    let text = chain_text(chain_arg)?;
    let mut session = Session::from_chain_text(FACTORY, &text)?;
    if session.slot_count() == 0 {
        return Err("the chain is empty".into());
    }
    let mut audio = wav::read(Path::new(input))?;
    if stereo && audio.ch.len() == 1 {
        // what a DAW track does with a mono item: both channels carry it, and a module that makes
        // the channels differ (reverb, a left/right delay) has two channels to work with
        let copy = audio.ch[0].clone();
        audio.ch.push(copy);
    }
    // room for what rings after the input ends (reverb and delay tails)
    let tail = (tail_s * audio.sr as f64).round() as usize;
    for c in audio.ch.iter_mut() {
        c.extend(std::iter::repeat(0.0).take(tail));
    }
    let n = audio.len();
    let dry = delta.then(|| audio.ch.clone());
    session.prepare(audio.sr as f64, audio.ch.len());
    let latency = session.latency();
    // feed `latency` samples of silence after the end and drop as many from the start: the
    // output lines up with the input
    let pad = if raw_latency { 0 } else { latency };
    for c in audio.ch.iter_mut() {
        c.extend(std::iter::repeat(0.0).take(pad));
    }
    // the key: as long as what is processed (silence where it ends), one channel or the input's
    let key: Option<Vec<Vec<f32>>> = match &key_path {
        None => None,
        Some(path) => {
            if !session.keyed() {
                return Err("--key: no module of this chain listens to a key (comp key=ext, an EQ band's key)".into());
            }
            let k = wav::read(Path::new(path))?;
            if k.sr != audio.sr {
                return Err(format!("{path} is {} Hz, the input {} Hz: the key must have the input's rate", k.sr, audio.sr));
            }
            let mut ch = k.ch;
            if ch.len() > audio.ch.len() {
                // a stereo key for a mono chain: its mid
                let mid: Vec<f32> = (0..ch[0].len()).map(|i| ch.iter().map(|c| c[i]).sum::<f32>() / ch.len() as f32).collect();
                ch = vec![mid];
            }
            ch.truncate(audio.ch.len());
            ch.iter_mut().for_each(|c| c.resize(n + pad, 0.0));
            Some(ch)
        }
    };
    const BLOCK: usize = 4096;
    for start in (0..n + pad).step_by(BLOCK) {
        let end = (start + BLOCK).min(n + pad);
        let mut slices: Vec<&mut [f32]> = audio.ch.iter_mut().map(|c| &mut c[start..end]).collect();
        let k: Option<Vec<&[f32]>> = key.as_ref().map(|k| k.iter().map(|c| &c[start..end]).collect());
        session.process_keyed(&mut slices, k.as_deref());
    }
    for c in audio.ch.iter_mut() {
        c.drain(..pad);
    }
    let mut report = session.report();
    if let Some(dry) = dry {
        report["delta"] = delta_of(&mut audio, &dry);
    }
    wav::write(Path::new(output), &audio, bits)?;
    print!("{}", session.chain_text());
    print_report(&report);
    if let Some(d) = report.get("delta") {
        if d["peak_db"].as_f64() == Some(-200.0) {
            println!("delta (written instead of the output): exact null, the output is the input sample for sample");
        } else {
            println!("delta (written instead of the output): peak {} dBFS, rms {} dBFS, {} dB under the input (rms)", d["peak_db"], d["rms_db"], d["below_input_db"]);
        }
    }
    println!("{output}: {:.2} s, {} Hz, {} ch, {}; chain latency {latency} samples ({:.2} ms){}", audio.seconds(), audio.sr, audio.ch.len(), if bits == 32 { "32-bit float".to_string() } else { format!("{bits}-bit") }, latency as f64 / audio.sr as f64 * 1000.0, if raw_latency { ", left in the file" } else { ", removed" });
    if let Some(path) = json_out {
        std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}

/// Replace the output by output - input (both aligned) and measure what is left.
fn delta_of(out: &mut wav::Audio, dry: &[Vec<f32>]) -> Value {
    let (mut peak, mut sum, mut dry_sum) = (0.0f64, 0.0f64, 0.0f64);
    for (o, d) in out.ch.iter_mut().zip(dry) {
        for (y, &x) in o.iter_mut().zip(d) {
            *y -= x;
            peak = peak.max(y.abs() as f64);
            sum += (*y as f64).powi(2);
            dry_sum += (x as f64).powi(2);
        }
    }
    let db = |p: f64| if p > 0.0 { (10.0 * p.log10() * 100.0).round() / 100.0 } else { -200.0 };
    let n = (out.len() * out.ch.len()).max(1) as f64;
    let rms = db(sum / n);
    // silence reads -200 dB: an exact null is "200 dB" under a full-scale input
    json!({"peak_db": db(peak * peak), "rms_db": rms, "below_input_db": ((db(dry_sum / n) - rms) * 100.0).round() / 100.0})
}

fn on_file(path: &str, words: &[String]) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut session = Session::from_chain_text(FACTORY, &text)?;
    let req = chain::request_from_words(words)?;
    let reply = session.handle(&req);
    if reply["ok"] == json!(true) && matches!(req["cmd"].as_str(), Some("set" | "defaults" | "load")) {
        std::fs::write(path, session.chain_text()).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(reply)
}

fn command_help(topic: &str) -> Option<&'static str> {
    Some(match topic {
        "automix" => automix::HELP,
        "check" => check::HELP,
        "doubler" => doubler::HELP,
        "mix" => pult_mix::HELP,
        "restore" => restore::HELP,
        "ride" => ride::HELP,
        "sibilants" => sibilants::HELP,
        "style" => style::HELP,
        "taste" => taste::HELP,
        "multimix" => multimix::HELP,
        "denoise" | "deroom" => denoise::HELP,
        "stack" => stack::HELP,
        "doctor" => doctor::HELP,
        "automaster" => automaster::HELP,
        "unmask" => unmask::HELP,
        "unstable" => unstable::HELP,
        _ => return None,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let topic = match args.as_slice() {
        [cmd, topic, ..] if cmd == "help" => command_help(topic),
        [cmd, flag] if flag == "-h" || flag == "--help" => command_help(cmd),
        _ => None,
    };
    if let Some(text) = topic {
        println!("{}", text.trim_end());
        return;
    }
    let result: Result<(), String> = (|| {
        match args.first().map(|s| s.as_str()) {
            None | Some("-h" | "--help") => println!("{USAGE}"),
            Some("help") => {
                let mut req = json!({"cmd": "help"});
                if let Some(topic) = args.get(1) {
                    req["topic"] = json!(topic);
                }
                if args.len() == 1 {
                    println!("{USAGE}\n");
                }
                print_reply(&Session::chain(FACTORY).handle(&req));
            }
            Some("modules") => print_reply(&Session::chain(FACTORY).handle(&json!({"cmd": "modules"}))),
            Some("run") => run(&args[1..])?,
            Some("-f") => {
                let path = args.get(1).ok_or("usage: pult -f <chain file> <cmd> [k=v ...]")?;
                print_reply(&on_file(path, &args[2..])?);
            }
            Some("ls") => {
                let list: Vec<Value> = live::instances().into_iter().map(|(id, st)| json!({"id": id, "module": st["slots"][0]["module"], "label": st["label"], "host": st["host"]})).collect();
                println!("{}", serde_json::to_string_pretty(&json!({"ok": true, "instances": list})).unwrap());
            }
            Some(target) if target.starts_with('@') => {
                let sock: PathBuf = live::resolve(&target[1..])?;
                let req = chain::request_from_words(&args[1..])?;
                print_reply(&live::call(&sock, &req)?);
            }
            Some("automix") => automix::run(&args[1..])?,
            Some("mix") => mixer::run(&args[1..])?,
            Some("unmask") => unmask::run(&args[1..])?,
            Some("ride") => ride::run(&args[1..])?,
            Some("sibilants") => sibilants::run(&args[1..])?,
            Some("style") => style::run(&args[1..])?,
            Some("restore") => restore::run(&args[1..])?,
            Some("taste") => print_reply(&taste::run(&args[1..])?),
            Some("doubler") => doubler::run(&args[1..])?,
            Some("multimix") => multimix::run(&args[1..])?,
            Some(mode @ ("denoise" | "deroom")) => denoise::run(mode, &args[1..])?,
            Some("stack") => stack::run(&args[1..])?,
            Some("doctor") => doctor::run(&args[1..])?,
            Some("unstable") => unstable::run(&args[1..])?,
            Some("automaster") => automaster::run(&args[1..])?,
            Some("check") => check::run(&args[1..])?,
            Some("measure") => {
                let path = args.get(1).ok_or("usage: pult measure <a.wav>")?;
                println!("{}", serde_json::to_string_pretty(&analyze::measure(&wav::read(Path::new(path))?)).unwrap());
            }
            Some("ab") => {
                let [src, a, b] = &args[1..] else { return Err("usage: pult ab <src.wav> <a.wav> <b.wav>".into()) };
                let v = analyze::ab(&wav::read(Path::new(src))?, &wav::read(Path::new(a))?, &wav::read(Path::new(b))?)?;
                println!("{}", serde_json::to_string_pretty(&v).unwrap());
            }
            Some(other) => return Err(format!("unknown command '{other}'. `pult --help` lists them")),
        }
        Ok(())
    })();
    if let Err(e) = result {
        fail(e);
    }
}
