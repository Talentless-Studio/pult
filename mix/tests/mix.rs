//! The mixer's arithmetic and routing, on synthetic audio (no files: `load` hands out vectors).
use pult_mix::{pan_gains, parse, plan, process_aligned, render, render_with_threads, Audio, Mix, Out, Rendered};
use pult_registry::FACTORY;
use std::collections::HashMap;
use std::path::Path;

const SR: u32 = 48_000;

fn ids() -> Vec<&'static str> {
    (FACTORY.ids)()
}

fn tone(freq: f64, amp: f64, seconds: f64) -> Vec<f32> {
    (0..(seconds * SR as f64) as usize).map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / SR as f64).sin()) as f32).collect()
}

/// A voice-like test signal: a tone in bursts.
fn bursts(freq: f64, amp: f64, seconds: f64) -> Vec<f32> {
    tone(freq, amp, seconds).iter().enumerate().map(|(i, v)| if (i / 12_000) % 2 == 0 { *v } else { 0.0 }).collect()
}

fn mix_of(text: &str) -> Mix {
    parse(text, &ids(), Path::new("/files"), &|p| match p.to_str() {
        Some("/files/vocal.chain") => Ok("eq b1: on=on shape=lowcut freq=90 slope=24\ncomp style=clean thr=-24 ratio=3\n".to_string()),
        other => Err(format!("no chain file {other:?}")),
    })
    .unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn rendered(mix: &Mix, files: &[(&str, Vec<Vec<f32>>)]) -> Rendered {
    let map: HashMap<String, Vec<Vec<f32>>> = files.iter().map(|(k, v)| (format!("/files/{k}"), v.clone())).collect();
    render(mix, FACTORY, &mut |p| map.get(p.to_str().unwrap()).map(|ch| Audio { sr: SR, ch: ch.clone() }).ok_or_else(|| format!("no file {}", p.display()))).unwrap_or_else(|e| panic!("{e}"))
}

fn close(a: &[f32], b: impl Iterator<Item = f64>, tol: f64, what: &str) {
    let mut worst = 0.0f64;
    let mut n = 0;
    for (x, y) in a.iter().zip(b) {
        worst = worst.max((*x as f64 - y).abs());
        n += 1;
    }
    assert_eq!(n, a.len(), "{what}: lengths");
    assert!(worst <= tol, "{what}: off by {worst:e}");
}

#[test]
fn the_documented_session_parses() {
    let mix = mix_of(
        "tail 4                                   # seconds kept after the longest file
         track lead file=\"takes/lead final.wav\" fader=-1 out=vbus
           eq b1: on=on shape=lowcut freq=90 slope=24
              b2: on=on freq=320 gain=-2.5 q=1.1
           comp style=clean thr=-24 ratio=3
           send plate -3
           send beat 0 key
         track beat file=beat.wav fader=-8
           comp key=ext thr=-30
         track vbus fader=5.8
           comp style=clean thr=-20 ratio=2
         track plate fader=-15
           reverb decay=1.1 mix=100
         master
           limiter gain=7 ceiling=-1
         stem vox vbus plate
         stem beat beat",
    );
    assert_eq!(mix.tail_s, 4.0);
    assert_eq!(mix.tracks.len(), 4);
    let lead = &mix.tracks[0];
    assert_eq!(lead.file.as_deref(), Some(Path::new("/files/takes/lead final.wav")));
    assert_eq!((lead.fader_db, &lead.out), (-1.0, &Out::Track("vbus".into())));
    assert_eq!(lead.chain.lines().count(), 2, "{}", lead.chain);
    assert!(lead.chain.contains("b2: on=on freq=320"), "the continuation line belongs to the eq: {}", lead.chain);
    assert!(lead.sends[1].key && !lead.sends[0].key && lead.sends[0].db == -3.0);
    assert_eq!(mix.master.chain.trim(), "limiter gain=7 ceiling=-1");
    assert_eq!(mix.stems[0], ("vox".to_string(), vec!["vbus".to_string(), "plate".to_string()]));
    // the order: lead before everything it feeds
    let order = mix.order().unwrap();
    let pos = |name: &str| order.iter().position(|&i| mix.tracks[i].name == name).unwrap();
    assert!(pos("lead") < pos("beat") && pos("lead") < pos("vbus") && pos("lead") < pos("plate"));
}

#[test]
fn mistakes_are_named() {
    let bad = |text: &str, part: &str| {
        let e = parse(text, &ids(), Path::new("/files"), &|_| Err("no file".into())).err().unwrap_or_else(|| panic!("accepted:\n{text}"));
        assert!(e.contains(part), "'{e}' does not mention '{part}'");
    };
    bad("comp thr=-20", "belongs to a track");
    bad("track a file=a.wav\nsend b 0", "no such track");
    bad("track a file=a.wav out=b", "no such track");
    bad("track a file=a.wav\nsend b 0\ntrack b\nsend a 0", "loop");
    bad("track a file=a.wav\nsend a 0", "itself");
    bad("track a file=a.wav\nwarp speed=9", "neither a statement");
    bad("track a file=a.wav\ncomp thr", "line 2");
    bad("track comp file=a.wav", "cannot be a track's name");
    bad("track a file=a.wav\ntrack a", "two tracks");
    bad("track a file=a.wav fader=40", "outside");
    bad("track a file=a.wav out=b\ntrack b\nstem s a", "does not go to the master");
    bad("track a file=\"a.wav", "not closed");
    // a forgotten `set`: the line would otherwise continue `use` and vanish
    bad("track a file=a.wav\nuse vocal.chain\ncomp.thr=-26", "is a `set` missing");
    bad("tail 4 5", "takes one value");
    bad("track a file=a.wav\ntrack A", "two tracks");
    bad("track none file=a.wav", "cannot be a track's name");
    bad("track mix file=a.wav", "cannot be a track's name");
    bad("track a file=a.wav\nstem track_a a", "cannot be this stem's name");
    bad("track a file=a.wav\nsave b", "no track 'b'");
    // a wrong parameter is found when the chain is built, with the track's name
    let mix = mix_of("track a file=a.wav\ncomp thr=-20 warp=9");
    let e = render(&mix, FACTORY, &mut |_| Ok(Audio { sr: SR, ch: vec![vec![0.0; 100]] })).err().unwrap();
    assert!(e.contains("track a") && e.contains("warp"), "{e}");
    // rates must agree
    let mix = mix_of("track a file=a.wav\ntrack b file=b.wav");
    let e = render(&mix, FACTORY, &mut |p| Ok(Audio { sr: if p.ends_with("a.wav") { 48_000 } else { 44_100 }, ch: vec![vec![0.0; 100]] })).err().unwrap();
    assert!(e.contains("44100") && e.contains("track b"), "{e}");
}

#[test]
fn fader_pan_bus_and_sends_are_plain_arithmetic() {
    let a = tone(440.0, 0.5, 0.5);
    let b = vec![tone(300.0, 0.25, 0.25), tone(500.0, 0.25, 0.25)]; // stereo, shorter
    let mix = mix_of(
        "track a file=a.wav fader=-6 pan=-50 out=bus
           send fx -12
           send fx2 -3 pre
         track b file=b.wav pan=100
         track bus fader=3
         track fx fader=-20
         track fx2 out=none
           send fx 0
         stem buses bus fx
         stem other b",
    );
    let r = rendered(&mix, &[("a.wav", vec![a.clone()]), ("b.wav", b.clone())]);
    let n = a.len();
    assert_eq!((r.sr, r.master[0].len(), r.master.len()), (SR, n, 2));
    let db = |d: f64| 10f64.powf(d / 20.0);
    let (pl, pr) = pan_gains(-50.0);
    assert_eq!((pl, pr), (1.0, 0.5), "pan -50: REAPER's balance is linear");
    assert!((pan_gains(30.0).0 - 0.7).abs() < 1e-12 && (pan_gains(-95.0).1 - 0.05).abs() < 1e-12);
    assert_eq!(pan_gains(0.0), (1.0, 1.0));
    assert_eq!(pan_gains(100.0).1, 1.0);
    assert!(pan_gains(100.0).0.abs() < 1e-12 && pan_gains(-100.0).1.abs() < 1e-12);
    // a after its fader and pan, per side
    let post = [db(-6.0) * pl, db(-6.0) * pr];
    // fx gets a post-fader at -12 and, through fx2 (no chain, unity, no pan), a pre-fader at -3
    let fx = |c: usize, i: usize| a[i] as f64 * (post[c] * db(-12.0) + db(-3.0)) * db(-20.0);
    let bus = |c: usize, i: usize| a[i] as f64 * post[c] * db(3.0);
    // b: stereo, pan 100 = its left side off, its right side untouched
    let bb = |c: usize, i: usize| if c == 1 && i < b[1].len() { b[1][i] as f64 } else { 0.0 };
    for c in 0..2 {
        close(&r.pre[c], (0..n).map(|i| bus(c, i) + fx(c, i) + bb(c, i)), 2e-7, "the master's input");
        close(&r.stems[0].1[c], (0..n).map(|i| bus(c, i) + fx(c, i)), 2e-7, "stem buses");
        close(&r.stems[1].1[c], (0..n).map(|i| bb(c, i)), 1e-9, "stem other");
        // no master chain: the master is its input
        assert!(r.master[c] == r.pre[c]);
        // the stems cover every track that goes to the master: they sum to its input
        close(&r.pre[c], (0..n).map(|i| r.stems[0].1[c][i] as f64 + r.stems[1].1[c][i] as f64), 2e-7, "stems sum to the input of the master");
    }
    // reports: one per track in processing order, then the master; routing and levels in `mix`
    let names: Vec<&str> = r.reports.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.last(), Some(&"master"));
    assert_eq!(names.len(), 6);
    let a_report = &r.reports.iter().find(|(n, _)| n == "a").unwrap().1;
    assert_eq!(a_report["mix"]["fader_db"], -6.0);
    assert_eq!(a_report["mix"]["out"], "bus");
    assert!((a_report["mix"]["post_fader"]["peak_db"].as_f64().unwrap() - (-6.02 - 6.0)).abs() < 0.05, "{}", a_report["mix"]["post_fader"]);
    assert_eq!(r.summary["tracks"].as_array().unwrap().len(), 6);
    assert!(r.summary["stems"]["buses"]["lufs"].is_number());
}

#[test]
fn a_chain_on_a_track_is_the_session_and_its_latency_is_taken_out() {
    let voice = bursts(220.0, 0.6, 1.0);
    let n = voice.len();
    // a limiter that does nothing is a pure delay: the mix must hide it exactly
    let mix = mix_of("track v file=v.wav\nlimiter gain=0 ceiling=0 lookahead=5");
    let r = rendered(&mix, &[("v.wav", vec![voice.clone()])]);
    assert!(r.master[0] == voice && r.master[1] == voice, "a neutral limiter with look-ahead moved the audio");
    let report = &r.reports[0].1;
    assert!(report["latency"].as_u64().unwrap() > 200, "{}", report["latency"]);
    // a working chain: what the track gives is what the same chain gives the same audio directly
    let text = "comp style=clean thr=-20 ratio=4 attack=5 release=80\nlimiter gain=6 ceiling=-3";
    let mix = mix_of(&format!("tail 0.5\ntrack v file=v.wav fader=-2\n{text}\nmaster\nlimiter gain=3 ceiling=-6"));
    let r = rendered(&mix, &[("v.wav", vec![voice.clone()])]);
    let total = n + SR as usize / 2;
    assert_eq!(r.master[0].len(), total, "the tail");
    let mut direct = vec![voice.clone(), voice.clone()];
    direct.iter_mut().for_each(|c| c.resize(total, 0.0));
    let mut s = pult_core::Session::from_chain_text(FACTORY, text).unwrap();
    s.prepare(SR as f64, 2);
    process_aligned(&mut s, &mut direct, None);
    let g = 10f64.powf(-2.0 / 20.0);
    close(&r.pre[0], direct[0].iter().map(|v| *v as f64 * g), 1e-7, "track chain");
    // the report is the session's own, slot by slot
    let report = &r.reports[0].1;
    assert_eq!(report["slots"].as_array().unwrap().len(), 2);
    assert!(report["slots"][0]["did"]["gain_reduction"]["max_db"].as_f64().unwrap() > 3.0);
    // and the master chain worked on the sum
    let master = &r.reports[1].1;
    assert!(master["slots"][0]["did"]["gain_reduction"]["max_db"].as_f64().unwrap() > 0.5, "{}", master["slots"][0]["did"]);
    assert!(master["mix"]["post_fader"]["true_peak_db"].as_f64().unwrap() <= -5.9);
    assert!(r.summary["tracks"][0]["chain"][0]["gain_reduction"]["max_db"].as_f64().unwrap() > 3.0);
}

#[test]
fn a_key_send_ducks_the_other_track() {
    let voice = bursts(220.0, 0.5, 2.0);
    let bed = tone(1000.0, 0.1, 2.0);
    let comp = "comp style=clean thr=-30 ratio=4 knee=0 attack=5 release=80 key=ext";
    let mix = mix_of(&format!("track voice file=voice.wav fader=-3\nsend bed 0 key\ntrack bed file=bed.wav\n{comp}\nstem bed bed"));
    let r = rendered(&mix, &[("voice.wav", vec![voice.clone()]), ("bed.wav", vec![bed.clone()])]);
    // the same thing by hand: the bed through the comp with the voice (after its fader) as key
    let g = 10f64.powf(-3.0 / 20.0);
    let key: Vec<f32> = voice.iter().map(|v| (*v as f64 * g) as f32).collect();
    let mut direct = vec![bed.clone(), bed.clone()];
    let mut s = pult_core::Session::from_chain_text(FACTORY, comp).unwrap();
    s.prepare(SR as f64, 2);
    process_aligned(&mut s, &mut direct, Some(&[key.clone(), key]));
    assert!(r.stems[0].1[0] == direct[0], "the bed stem is not the keyed chain's output");
    // ducked while the voice sounds, untouched in its gaps
    let rms = |x: &[f32]| (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    let (during, between) = (rms(&direct[0][6000..11000]), rms(&direct[0][20000..23000]));
    assert!(during < 0.5 * rms(&bed[6000..11000]) && (between / rms(&bed[20000..23000]) - 1.0).abs() < 0.01, "{during} {between}");
    let bed_report = &r.reports.iter().find(|(n, _)| n == "bed").unwrap().1;
    assert_eq!(bed_report["slots"][0]["did"]["key"], "ext");
    assert_eq!(bed_report["key"]["given"], true);
    assert!(r.summary["notes"].as_array().unwrap().is_empty(), "{}", r.summary["notes"]);
    // a key send to a track where no module can listen is refused; a listener without a send is a note
    let mix = mix_of("track voice file=voice.wav\nsend bed 0 key\ntrack bed file=bed.wav\nlimiter gain=3");
    let e = render(&mix, FACTORY, &mut |_| Ok(Audio { sr: SR, ch: vec![vec![0.0; 100]] })).err().expect("a key sent to a limiter");
    assert!(e.contains("listens to a key"), "{e}");
    let mix = mix_of(&format!("track bed file=bed.wav\n{comp}"));
    let r = rendered(&mix, &[("bed.wav", vec![bed.clone()])]);
    assert!(r.summary["notes"][0].as_str().unwrap().contains("no track sends one"), "{}", r.summary["notes"]);
}

#[test]
fn use_set_and_overrides() {
    let voice = bursts(220.0, 0.6, 1.0);
    let files = [("v.wav", vec![voice.clone()])];
    let base = Path::new("/files");
    // a shared chain file, one value changed on this track
    let mut mix = mix_of("track v file=v.wav\nuse vocal.chain\nset comp.thr=-30\nsend echo -10\ntrack echo fader=-6\nmaster fader=-1\nlimiter gain=0 ceiling=-1");
    let p = plan(&mix, FACTORY).unwrap();
    let chain: Vec<&str> = p["tracks"][0]["chain"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(chain.len(), 2);
    assert!(chain[0].starts_with("eq ") && chain[1].contains("thr=-30") && chain[1].contains("style=clean"), "{chain:?}");
    assert_eq!(p["order"][0], "v");
    assert_eq!(p["master"]["fader_db"], -1.0);
    let before = rendered(&mix, &files);
    // overrides: fader, a send, a chain value, the master, the tail
    mix.set("v.fader", "-4", base).unwrap();
    mix.set("v.send.echo", "-20", base).unwrap();
    mix.set("v.comp.thr", "-12", base).unwrap();
    mix.set("master.limiter.ceiling", "-3", base).unwrap();
    mix.set("master.fader", "0", base).unwrap();
    mix.set("tail", "0.25", base).unwrap();
    assert_eq!((mix.tracks[0].fader_db, mix.tracks[0].sends[0].db, mix.master.fader_db), (-4.0, -20.0, 0.0));
    let after = rendered(&mix, &files);
    assert_eq!(after.master[0].len(), before.master[0].len() + SR as usize / 4);
    let thr = |r: &Rendered| r.reports[0].1["slots"][1]["did"]["gain_reduction"]["max_db"].as_f64().unwrap();
    assert!(thr(&after) < thr(&before), "thr -12 must reduce less than thr -30: {} {}", thr(&after), thr(&before));
    for (key, value, part) in [("v.send.nowhere", "0", "no send"), ("x.fader", "0", "no track"), ("v.fader", "loud", "not a number"), ("master.pan", "3", "master has"), ("fader", "3", "expected")] {
        let e = mix.set(key, value, base).err().unwrap_or_else(|| panic!("{key} accepted"));
        assert!(e.contains(part), "{key}: '{e}'");
    }
    // a wrong chain override fails when the chain is built
    mix.set("v.comp.warp", "9", base).unwrap();
    assert!(plan(&mix, FACTORY).err().unwrap().contains("warp"));
}

#[test]
fn a_render_is_deterministic_and_a_muted_track_is_silent() {
    let voice = bursts(220.0, 0.6, 1.0);
    let bed = tone(1000.0, 0.1, 1.0);
    let files = [("v.wav", vec![voice.clone()]), ("b.wav", vec![bed.clone()])];
    let text = "track v file=v.wav pan=30\ncomp thr=-30 ratio=4\nsend room -6\ntrack b file=b.wav\ntrack room\nreverb decay=1 mix=100\nmaster\nlimiter gain=4 ceiling=-1";
    let (a, b) = (rendered(&mix_of(text), &files), rendered(&mix_of(text), &files));
    assert!(a.master == b.master && a.pre == b.pre);
    assert!(a.master[0] != a.master[1], "a panned track and a reverb: the sides differ");
    let muted = rendered(&mix_of(&text.replace("track v file=v.wav pan=30", "track v file=v.wav pan=30 mute=on")), &files);
    let only_bed = rendered(&mix_of("track b file=b.wav\nmaster\nlimiter gain=4 ceiling=-1"), &files);
    assert!(muted.master == only_bed.master, "a muted track still reaches the master or its sends");
    assert_eq!(muted.reports[0].1["muted"], true);
}

/// The number of tracks processed side by side changes nothing: not the audio, not the reports,
/// not their order (a muted track in the middle included). And muting the longest file does not
/// shorten the mix.
#[test]
fn the_thread_count_and_a_muted_track_change_nothing_else() {
    let mut files: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
    let mut text = String::from("tail 0.1\n");
    for k in 0..7 {
        let name = format!("t{k}");
        files.push((format!("{name}.wav"), vec![bursts(150.0 + 70.0 * k as f64, 0.3, 0.6 + 0.1 * k as f64)]));
        text.push_str(&format!("track {name} file={name}.wav pan={} out=bus{}\ncomp thr=-30 ratio=3\nsend room -{k}\n", 20 * k as i32 - 60, if k == 3 { " mute=on" } else { "" }));
    }
    text.push_str("track bus fader=-2\ncomp style=clean thr=-24 ratio=2\ntrack room\nreverb decay=0.8 mix=100\nmaster\nlimiter gain=3 ceiling=-1\nsave t5 bus\n");
    let files: Vec<(&str, Vec<Vec<f32>>)> = files.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let mix = mix_of(&text);
    let map: HashMap<String, Vec<Vec<f32>>> = files.iter().map(|(k, v)| (format!("/files/{k}"), v.clone())).collect();
    let with = |mix: &Mix, threads: usize| render_with_threads(mix, FACTORY, &mut |p| map.get(p.to_str().unwrap()).map(|ch| Audio { sr: SR, ch: ch.clone() }).ok_or_else(|| "no file".to_string()), threads).unwrap();
    let one = with(&mix, 1);
    for threads in [2, 3, 8] {
        let r = with(&mix, threads);
        assert!(r.master == one.master && r.pre == one.pre, "{threads} threads: other audio than one thread");
        let names = |r: &Rendered| r.reports.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(&r), names(&one), "{threads} threads: the reports come in another order");
        assert_eq!(r.summary, one.summary);
    }
    let names: Vec<&str> = one.reports.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "bus", "room", "master"]);
    assert_eq!(one.reports[3].1["muted"], true);
    // `save`: the tracks' own outputs, after fader and pan
    assert_eq!(one.tracks.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["t5", "bus"]);
    assert!(one.tracks[0].1[0] != one.tracks[0].1[1], "t5 is panned");
    // the longest file is t6's: muted, the mix keeps its length (and its rate)
    let mut muted = mix.clone();
    muted.set("t6.mute", "on", Path::new("/files")).unwrap();
    assert_eq!(with(&muted, 2).master[0].len(), one.master[0].len());
}

/// A key send in front of the fader (`pre`), and a keyed compressor behind a module with
/// latency: the key still lines up with the signal.
#[test]
fn a_pre_fader_key_and_latency_in_front_of_the_listener() {
    let voice = bursts(220.0, 0.5, 2.0);
    let bed = tone(1000.0, 0.1, 2.0);
    let files = [("voice.wav", vec![voice.clone()]), ("bed.wav", vec![bed.clone()])];
    let comp = "comp style=clean thr=-30 ratio=4 knee=0 attack=5 release=80 key=ext";
    let plain = rendered(&mix_of(&format!("track voice file=voice.wav fader=-40 out=none\nsend bed 0 pre key\ntrack bed file=bed.wav\n{comp}")), &files);
    // pre: the fader of the voice (-40) does not reach the key
    let post = rendered(&mix_of(&format!("track voice file=voice.wav out=none\nsend bed 0 key\ntrack bed file=bed.wav\n{comp}")), &files);
    assert!(plain.master == post.master, "a pre-fader key send must not see the fader");
    // a neutral limiter with 5 ms of look-ahead in front of the comp: a pure delay the mix takes
    // out again, so nothing may change, which needs the key delayed by the same 5 ms
    let late = rendered(&mix_of(&format!("track voice file=voice.wav out=none\nsend bed 0 key\ntrack bed file=bed.wav\nlimiter gain=0 ceiling=0 lookahead=5\n{comp}")), &files);
    assert!(late.master == post.master, "latency in front of a keyed module moved its key against the signal");
    // overrides tell a send from a key send to the same track
    let mut mix = mix_of(&format!("track voice file=voice.wav\nsend bed -6\nsend bed 0 key\ntrack bed file=bed.wav\n{comp}"));
    let base = Path::new("/files");
    mix.set("voice.send.bed", "-12", base).unwrap();
    mix.set("voice.key.bed", "-3", base).unwrap();
    assert_eq!(mix.tracks[0].sends.iter().map(|s| s.db).collect::<Vec<_>>(), [-12.0, -3.0]);
    assert!(mix.set("voice.send.bed", "200", base).err().unwrap().contains("outside"));
    assert!(mix.set("bed.key.voice", "0", base).err().unwrap().contains("no key send"));
    // a wrong `out` given as an override is caught by the plan too
    mix.set("voice.out", "nowhere_at_all", base).unwrap();
    assert!(plan(&mix, FACTORY).err().unwrap().contains("no such track"));
}
