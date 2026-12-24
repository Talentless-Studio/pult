//! Write a vocal submix. Leave timing, pitch and the song mix to their editors.
use crate::{doubler, wav};
use pult_registry::FACTORY;
use std::{fs, io::Write, path::Path};

pub const HELP: &str = r#"pult stack --lead lead.wav --out new.mix [--double take.wav]...
           [--harmony part.wav]... [--back answer.wav]... [--synthetic] [--air]

Use aligned mono or stereo WAVs at one rate, including leading silence.
Repeat each role in left/right order. An odd last take stays centered.
Active RMS trims compensate up to 12 dB. Inspect the editable bus faders
and post-fader room sends before mixing. No tuning or time alignment.
Each role is a bus; its room send leaves after the bus fader, so moving
a bus moves its dry and its reverb together. The lead bus has no chain.
Doubles, harmonies and backs (and the synthetic pair) get the backing
treatment: a de-esser 10 dB under the lead chain's threshold (-22 at
-23 LUFS, set from the lead's measured loudness), range 12 dB, and
-3 dB at 280 Hz (q 1). The room is EQ in (low cut 250 Hz, high cut
5.6 kHz: no sibilants into the plate), reverb 100 % wet, EQ out (low cut
300 Hz, high cut 8 kHz).
--synthetic adds a separate wet-only Doubler pair beside the new session
(new.doubler.wav). --air (off by default: the P120 is bright already)
adds a parallel air bus fed by the lead bus: exciter, then a 24 dB/oct
low cut at 3.5 kHz, 15 dB under the dry: +1.4 dB at 5-10 kHz, +2.3
at 10-16 kHz on a lead (cli/STACK.md has the numbers and why not steeper). Keep the original files in place. Nothing is overwritten.
Render with pult mix new.mix vocals.wav. Check peaks and listen in mono."#;

/// Backing vocals against the lead (Zilkov): de-essed much harder, thinner in the low mids.
/// The de-esser threshold sits this far under the lead chain's (-22 dB for a voice at -23
/// LUFS), measured from the lead's loudness. On a double take (cli/STACK.md): the lead chain's
/// setting took p95 1.9 / max 2.7 dB off 1.7 % of the time; this one 7.2 / 9.3 dB, 5.7 %.
const BACKS_DEESS_BELOW_LEAD_DB: f64 = 10.0;
const BACKS_DEESS_RANGE_DB: f64 = 12.0;
const BACKS_EQ: &str = "eq as=thin b1: on=on shape=bell freq=280 gain=-3 q=1";
/// The room: EQ in -> reverb 100 % wet -> EQ out. The top is cut on the INPUT (Zilkov, Shipyashchie
/// 17:21: a return EQ "muddies the vowels and the S still fly").
const ROOM: &str = "track room out=vocals
  eq as=room_in b1: on=on shape=lowcut freq=250 slope=24 b2: on=on shape=highcut freq=5600 slope=12
  reverb style=modern decay=1.1 predelay=30 mix=100
  eq as=room_out b1: on=on shape=lowcut freq=300 slope=24 b2: on=on shape=highcut freq=8000 slope=12
";
/// The opt-in air bus: the lead's own top, excited, the rest cut (24 dB/oct under 3.5 kHz), low
/// under the dry. Steeper or higher cuts are minimum phase and near anti-phase to the dry just
/// above their corner: 48 dB/oct at 7 kHz took 2.7 dB OFF 10-16 kHz (cli/STACK.md).
const AIR: &str = "track air out=vocals fader=-15
  excite mix=0
  eq as=top b1: on=on shape=lowcut freq=3500 slope=24
";

fn level(audio: &wav::Audio) -> Result<f64, String> {
    // Gate whole 100 ms blocks so sparse answers keep their intended level.
    let mut power = Vec::new();
    let size = audio.sr as usize / 10;
    for start in (0..audio.len()).step_by(size) {
        let end = (start + size).min(audio.len());
        let sum: f64 = audio
            .ch
            .iter()
            .flat_map(|c| &c[start..end])
            .map(|&x| f64::from(x).powi(2))
            .sum();
        if !sum.is_finite() {
            return Err("non-finite samples".into());
        }
        power.push(sum / ((end - start) * audio.ch.len()) as f64);
    }
    let peak = power.iter().copied().fold(0., f64::max);
    if peak == 0. {
        return Err("empty or silent take".into());
    }
    power.retain(|p| *p >= peak * 0.001);
    Ok(10. * (power.iter().sum::<f64>() / power.len() as f64).log10())
}

fn quoted(path: &Path) -> Result<&str, String> {
    path.to_str()
        .filter(|s| !s.contains(['"', '\r', '\n']))
        .ok_or_else(|| format!("unsupported mix path: {}", path.display()))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut groups: [Vec<&str>; 4] = Default::default();
    let mut out = None;
    let (mut synthetic, mut air) = (false, false);
    let mut it = args.iter().map(String::as_str);
    while let Some(key) = it.next() {
        if key == "--synthetic" && !synthetic {
            synthetic = true;
            continue;
        }
        if key == "--air" && !air {
            air = true;
            continue;
        }
        let value = it
            .next()
            .filter(|s| !s.starts_with("--") && !s.is_empty())
            .ok_or_else(|| format!("missing value or invalid option: {key}"))?;
        match key {
            "--lead" if groups[0].is_empty() => groups[0].push(value),
            "--double" => groups[1].push(value),
            "--harmony" => groups[2].push(value),
            "--back" => groups[3].push(value),
            "--out" if out.is_none() => out = Some(Path::new(value)),
            _ => return Err(format!("unknown or repeated option: {key}")),
        }
    }
    let out = out
        .filter(|p| p.extension().is_some_and(|s| s == "mix"))
        .ok_or("expected --out new.mix")?;
    if groups[0].is_empty() {
        return Err("expected --lead lead.wav".into());
    }
    let side = out.with_extension("doubler.wav");
    let mut session = String::from("# Vocal Stack. Faders and sends in dB.\ntail 2\nlead lead\n");
    let mut rate = 0;
    let mut reference = 0.;
    let mut backs_chain = String::new();
    let mut pair = None;
    let roles: [(_, _, i32, _, _); 4] = [
        ("lead", "leads", 0, 0, -22),
        ("double", "doubles", 85, -8, -17),
        ("harmony", "harmonies", 60, -9, -15),
        ("back", "backs", 75, -10, -13),
    ];
    for ((name, bus, width, gain, send), files) in roles.into_iter().zip(groups) {
        let n = files.len();
        if n == 0 {
            continue;
        }
        for (i, file) in files.into_iter().enumerate() {
            let path = fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?;
            let audio = wav::read(&path)?;
            if !(8000..=384000).contains(&audio.sr) || rate != 0 && rate != audio.sr {
                return Err(format!(
                    "{file}: expected matching rates in 8000..384000 Hz"
                ));
            }
            let rms = level(&audio).map_err(|e| format!("{file}: {e}"))?;
            if rate == 0 {
                rate = audio.sr;
                reference = rms;
                // the lead's loudness per channel (a mono take plays on both sides)
                let lufs = pult_dsp::lufs::integrated(&audio.ch, audio.sr as f64) - 10. * (audio.ch.len() as f64).log10();
                if lufs <= -70. {
                    return Err(format!("{file}: the lead is below -70 LUFS"));
                }
                let thr = (-22. + (lufs + 23.) - BACKS_DEESS_BELOW_LEAD_DB).clamp(-60., -1.);
                backs_chain = format!("  # backing: de-essed harder than the lead (lead at {lufs:.1} LUFS), thinner low mids\n  deess thr={thr:.1} range={BACKS_DEESS_RANGE_DB}\n  {BACKS_EQ}\n");
                if synthetic {
                    let wet = doubler::stack_pair(&audio)?;
                    level(&wet).map_err(|e| format!("Doubler: {e}"))?;
                    pair = Some(wet);
                }
            }
            let pan = if i % 2 == 1 {
                width
            } else if i + 1 == n {
                0
            } else {
                -width
            };
            // Compensate linear balance, then share power among takes.
            let (left, right) = pult_mix::pan_gains(pan as f64);
            let balance = (left * left + right * right) / 2.;
            let trim = (reference - rms).clamp(-12., 12.) - 10. * (balance * n as f64).log10();
            let id = if name == "lead" {
                name.to_string()
            } else {
                format!("{name}{}", i + 1)
            };
            session += &format!(
                "track {id} file=\"{}\" fader={trim:.2} pan={pan} out={bus}\n",
                quoted(&path)?
            );
        }
        session += &format!("track {bus} fader={gain} out=vocals\n");
        if name != "lead" {
            session += &backs_chain;
        }
        session += &format!("  send room {send}\n");
        if name == "lead" && air {
            session += "  send air 0\n";
        }
        session += "\n";
    }
    if synthetic {
        let file = quoted(Path::new(side.file_name().unwrap()))?;
        session +=
            &format!("track synthetic file=\"{file}\" fader=-14 out=vocals\n{backs_chain}  send room -18\n");
    }
    session += ROOM;
    if air {
        session += AIR;
    }
    session += "track vocals fader=-6\n";
    let mix = pult_mix::parse(&session, &(FACTORY.ids)(), out.parent().unwrap(), &|_| {
        Err("unexpected include".into())
    })?;
    pult_mix::plan(&mix, FACTORY)?;
    let mut dest = fs::File::create_new(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let result = dest
        .write_all(session.as_bytes())
        .map_err(|e| e.to_string())
        .and_then(|_| {
            if let Some(audio) = pair {
                wav::write_new_float(&side, &audio)?
            }
            Ok(())
        });
    if result.is_err() {
        let _ = fs::remove_file(out);
    }
    result?;
    println!(
        "{}",
        serde_json::json!({"ok":true,"session":out,"sr":rate,"synthetic":synthetic.then_some(side),"air":air})
    );
    Ok(())
}
