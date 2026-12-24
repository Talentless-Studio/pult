//! The mono fold on the mix page: a centred lead and wide doubles (Lil Krain's case), the flag,
//! the width it suggests, and that rendering with that width brings the stereo and mono balances
//! together; the lead rule; returns and pan-made width.
use pult_mix::{parse, render, Audio, Mix, Rendered};
use pult_registry::FACTORY;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

const SR: u32 = 48_000;

/// Noise in bursts (a voice-like on / off pattern), deterministic per seed.
fn bursts(seed: u64, amp: f64, seconds: f64, lead_in: f64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let n = (seconds * SR as f64) as usize;
    let skip = (lead_in * SR as f64) as usize;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * amp;
            if i < skip || ((i - skip) / 24_000) % 3 == 2 {
                0.0
            } else {
                v as f32
            }
        })
        .collect()
}

fn mix_of(text: &str) -> Mix {
    parse(text, &(FACTORY.ids)(), Path::new("/f"), &|_| Err("no chain files".into())).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn rendered(mix: &Mix, files: &HashMap<&str, Vec<Vec<f32>>>) -> Rendered {
    render(mix, FACTORY, &mut |p| files.get(p.file_name().unwrap().to_str().unwrap()).map(|ch| Audio { sr: SR, ch: ch.clone() }).ok_or_else(|| format!("no file {}", p.display()))).unwrap_or_else(|e| panic!("{e}"))
}

fn fold_of<'a>(r: &'a Rendered, track: &str) -> &'a Value {
    let entry = r.summary["tracks"].as_array().unwrap().iter().find(|t| t["track"] == track).unwrap_or_else(|| panic!("no {track}"));
    &entry["fold"]
}

fn files() -> HashMap<&'static str, Vec<Vec<f32>>> {
    let mut f = HashMap::new();
    f.insert("lead.wav", vec![bursts(1, 0.25, 8.0, 0.0)]);
    // a double pair in one stereo file: the same phrasing, two unrelated takes
    f.insert("pair.wav", vec![bursts(2, 0.2, 8.0, 0.0), bursts(3, 0.2, 8.0, 0.0)]);
    f.insert("dl.wav", vec![bursts(4, 0.2, 8.0, 0.0)]);
    f.insert("dr.wav", vec![bursts(5, 0.2, 8.0, 0.0)]);
    // a beat louder than the voice, almost centred (its side 20 dB under the mid)
    let mid = bursts(6, 0.4, 8.0, 0.0);
    let side = bursts(7, 0.04, 8.0, 0.0);
    // a back trimmed above the lead's level that sings one line (the first second)
    let mut back = bursts(8, 0.3, 8.0, 0.0);
    back[SR as usize..].iter_mut().for_each(|v| *v = 0.0);
    f.insert("back.wav", vec![back]);
    f.insert("beat.wav", vec![mid.iter().zip(&side).map(|(m, s)| m + s).collect(), mid.iter().zip(&side).map(|(m, s)| m - s).collect()]);
    f
}

#[test]
fn a_wide_double_against_a_centred_lead_gets_the_width_that_fixes_it() {
    let files = files();
    let session = "track lead file=lead.wav
        send room -12
      track dbl file=pair.wav fader=-6
      track beat file=beat.wav
      track back file=back.wav
      track room
        reverb decay=1.2 mix=100";
    let r = rendered(&mix_of(session), &files);
    let head = &r.summary["fold"];
    // the mono voice, not the louder (and almost centred) beat, nor the back that is louder
    // while it sings one line
    assert_eq!(head["lead"], "lead", "{head}");
    assert!(fold_of(&r, "back")["lufs"].as_f64().unwrap() > fold_of(&r, "lead")["lufs"].as_f64().unwrap() + 1.0, "{}", fold_of(&r, "back"));
    assert!(head["lead_rule"].as_str().unwrap().contains("mono file"));
    let beat = fold_of(&r, "beat");
    assert!(beat["lufs"].as_f64().unwrap() > fold_of(&r, "lead")["lufs"].as_f64().unwrap() + 3.0, "{beat}");
    assert!(beat["drop_db"].as_f64().unwrap() > -0.1, "{beat}");
    assert_eq!(fold_of(&r, "lead")["lead"], true);
    assert_eq!(fold_of(&r, "lead")["drop_db"], 0.0);
    // the pair: -3 dB in the fold, so 3 dB quieter against the lead in mono; flagged
    let dbl = fold_of(&r, "dbl");
    let change = dbl["change_db"].as_f64().unwrap();
    assert!((change + 3.0).abs() < 0.1, "{dbl}");
    assert!((dbl["vs_lead_fold_db"].as_f64().unwrap() - dbl["vs_lead_db"].as_f64().unwrap() - change).abs() < 0.011);
    assert_eq!(dbl["flag"], true);
    let w = dbl["width"].as_f64().unwrap();
    assert!((w - 21.7).abs() < 1.0, "{dbl}");
    assert_eq!(dbl["line"], format!("stereo width={w:.1}"));
    // the room (a reverb return) is wide but not flagged
    let room = fold_of(&r, "room");
    assert!(room["drop_db"].as_f64().unwrap() < -1.0 && room["flag"] == false && room["return"] == true, "{room}");
    // one fold note, for the double, with the line
    let fold_notes = |r: &Rendered| -> Vec<String> { r.summary["notes"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).filter(|n| n.contains("in mono than in stereo")).collect() };
    let notes = fold_notes(&r);
    assert!(notes.len() == 1 && notes[0].starts_with("dbl:") && notes[0].contains(dbl["line"].as_str().unwrap()), "{notes:?}");
    // the report of the track has the same
    let report = &r.reports.iter().find(|(n, _)| n == "dbl").unwrap().1;
    assert_eq!(&report["mix"]["fold"], dbl);
    // the master and stems are measured too
    assert!(r.summary["tracks"].as_array().unwrap().last().unwrap()["fold"]["drop_db"].as_f64().unwrap() < 0.0);

    // render with the suggested line at the end of the double's chain: the balances agree
    let fixed = session.replace("track dbl file=pair.wav fader=-6", &format!("track dbl file=pair.wav fader=-6\n  {}", dbl["line"].as_str().unwrap()));
    let r2 = rendered(&mix_of(&fixed), &files);
    let after = fold_of(&r2, "dbl");
    println!("dbl now {dbl}\ndbl with {}: {after}", dbl["line"]);
    let change = after["change_db"].as_f64().unwrap();
    assert!(change.abs() < 0.3, "{after}");
    assert_eq!(after["flag"], false);
    // what was predicted from the blocks is what the render measures
    assert!((change + 0.2).abs() < 0.02, "{after}");
    // the stereo loudness of the double fell, its fold did not move (the mid is untouched)
    assert!((after["fold_lufs"].as_f64().unwrap() - dbl["fold_lufs"].as_f64().unwrap()).abs() < 0.01, "{after} {dbl}");
    assert!(fold_notes(&r2).is_empty(), "{}", r2.summary["notes"]);
}

#[test]
fn a_panned_pair_through_a_bus_is_fixed_on_the_bus() {
    let files = files();
    let session = "track lead file=lead.wav
      track dl file=dl.wav pan=-85 out=dbus fader=-4
      track dr file=dr.wav pan=85 out=dbus fader=-4
      track dbus fader=-2
        comp style=clean thr=-30 ratio=2";
    let r = rendered(&mix_of(session), &files);
    assert_eq!(r.summary["fold"]["lead"], "lead");
    // each double is a mono file panned: no side to narrow, the pan does it; the note says so
    for t in ["dl", "dr"] {
        let f = fold_of(&r, t);
        assert!((f["drop_db"].as_f64().unwrap() + 1.89).abs() < 0.05, "{f}");
        assert!(f["flag"] == true && f["width"].is_null(), "{f}");
        let why = f["why"].as_str().unwrap();
        assert!(why.contains("pan=") && why.contains("`dbus`"), "{why}");
    }
    let bus = fold_of(&r, "dbus");
    assert!(bus["flag"] == true, "{bus}");
    let line = bus["line"].as_str().unwrap().to_string();
    let fixed = session.replace("comp style=clean thr=-30 ratio=2", &format!("comp style=clean thr=-30 ratio=2\n        {line}"));
    let after = fold_of(&rendered(&mix_of(&fixed), &files), "dbus").clone();
    println!("dl {}\ndbus now {bus}\ndbus with {line}: {after}", fold_of(&r, "dl"));
    assert!(after["change_db"].as_f64().unwrap().abs() < 0.3 && after["flag"] == false, "{line}: {after}");
}

#[test]
fn the_lead_can_be_named_and_silence_does_not_count() {
    let mut files = files();
    let session = "track lead file=lead.wav
      track dbl file=pair.wav fader=-6
      track beat file=beat.wav";
    // named: the beat (a statement, or the override)
    let mut named = mix_of(&format!("{session}\nlead beat"));
    let r = rendered(&named, &files);
    assert_eq!(r.summary["fold"]["lead"], "beat");
    assert!(r.summary["fold"]["lead_rule"].as_str().unwrap().starts_with("named"));
    named.set("lead", "dbl", Path::new("/f")).unwrap();
    assert_eq!(rendered(&named, &files).summary["fold"]["lead"], "dbl");
    assert!(named.set("lead", "nope", Path::new("/f")).unwrap_err().contains("no such track"));
    assert!(parse(&format!("{session}\nlead nope"), &(FACTORY.ids)(), Path::new("/f"), &|_| unreachable!()).unwrap_err().contains("lead nope"));
    assert!(parse(&format!("{session}\nlead beat\nlead dbl"), &(FACTORY.ids)(), Path::new("/f"), &|_| unreachable!()).unwrap_err().contains("twice"));
    assert_eq!(pult_mix::plan(&named, FACTORY).unwrap()["lead"], "dbl");
    // a double that starts 3 s late (silence first): the same fold, measured while it sings (its
    // loudness moves by the three 400 ms blocks that straddle its first onset, as any meter's)
    let base = rendered(&mix_of(session), &files);
    let late: Vec<Vec<f32>> = files["pair.wav"].iter().map(|c| [vec![0.0; 3 * SR as usize], c.clone()].concat()).collect();
    files.insert("pair.wav", late);
    let shifted = rendered(&mix_of(session), &files);
    for (key, tol) in [("lufs", 0.1), ("drop_db", 0.02), ("change_db", 0.02), ("width", 0.3)] {
        let (a, b) = (fold_of(&base, "dbl")[key].as_f64().unwrap(), fold_of(&shifted, "dbl")[key].as_f64().unwrap());
        assert!((a - b).abs() < tol, "{key}: {a} vs {b}");
    }
    // no centred track at all: no lead, a note
    let wide = rendered(&mix_of("track a file=pair.wav\ntrack b file=pair.wav pan=50"), &files);
    assert!(wide.summary["fold"]["lead"].is_null());
    assert!(wide.summary["notes"].as_array().unwrap().iter().any(|n| n.as_str().unwrap().contains("no lead")));
}
