//! VCAs: a fader with no audio that scales its members' faders and post-fader sends.
use pult_mix::{parse, plan, render_with_threads, Audio, Mix, Rendered};
use pult_registry::FACTORY;
use std::path::Path;

const SR: u32 = 48_000;

fn read(text: &str) -> Result<Mix, String> {
    parse(text, &(FACTORY.ids)(), Path::new("/f"), &|_| Err("no chain files here".into()))
}

fn voice(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f64 / SR as f64;
            let f = 150.0 + 40.0 * seed as f64;
            let gate = if (i / 6000 + seed as usize) % 4 == 0 { 0.1 } else { 1.0 };
            (gate * (0.3 * (std::f64::consts::TAU * f * t).sin() + 0.08 * (std::f64::consts::TAU * 4.3 * f * t).sin())) as f32
        })
        .collect()
}

fn render(mix: &Mix, threads: usize) -> Rendered {
    render_with_threads(
        mix,
        FACTORY,
        &mut |p| {
            let seed = p.file_name().unwrap().to_str().unwrap().as_bytes()[0] as u32 - b'a' as u32;
            Ok(Audio { sr: SR, ch: vec![voice(seed, 24_000)] })
        },
        threads,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

fn saved<'a>(r: &'a Rendered, name: &str) -> &'a Vec<Vec<f32>> {
    &r.tracks.iter().find(|t| t.0 == name).unwrap_or_else(|| panic!("{name} not saved")).1
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    let worst = a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs())).fold(0f32, f32::max);
    assert!(worst < 2e-7, "{what}: differs by {worst:e}");
    assert!(a.iter().flatten().any(|v| v.abs() > 0.01), "{what}: silent");
}

fn gain_of(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let e = |x: &[Vec<f32>]| x.iter().flatten().map(|&v| (v as f64).powi(2)).sum::<f64>();
    10.0 * (e(a) / e(b)).log10()
}

/// A VCA at -6 dB is the member's fader 6 dB lower: its output and its post-fader sends move, its
/// pre-fader sends do not. Two VCAs add in dB. A bus can follow a VCA too.
#[test]
fn a_vca_is_its_members_faders() {
    let session = |lead: &str, vcas: &str| {
        read(&format!(
            "tail 0.1
            track a file=a.wav pan=-30 {lead}
              send wet -10
              send dry -4 pre
            track b file=b.wav out=bus {}
            track bus fader=1.5 {}
              send wet -8
            track wet out=none
            track dry out=none
            {vcas}
            save a wet dry bus",
            if vcas.contains("vca v") { "vca=v" } else { "" },
            if vcas.contains("vca w") { "vca=w" } else { "" }
        ))
        .unwrap()
    };
    // a follows v (-6) and w (-2.5): as if its fader were -3 - 8.5; b follows v; the bus follows w
    let with = render(&session("fader=-3 vca=v,w", "vca v fader=-6\nvca w fader=-2.5"), 2);
    let by_hand = read(
        "tail 0.1
        track a file=a.wav pan=-30 fader=-11.5
          send wet -10
          send dry -4 pre
        track b file=b.wav out=bus fader=-6
        track bus fader=-1
          send wet -8
        track wet out=none
        track dry out=none
        save a wet dry bus",
    )
    .unwrap();
    let by_hand = render(&by_hand, 2);
    for name in ["a", "wet", "dry", "bus"] {
        same(saved(&with, name), saved(&by_hand, name), name);
    }
    same(&with.master, &by_hand.master, "master");
    // the pre-fader send saw neither the fader nor the VCAs
    let plain = render(&session("fader=-3", ""), 2);
    same(saved(&with, "dry"), saved(&plain, "dry"), "pre-fader send");
    assert!((gain_of(saved(&with, "a"), saved(&plain, "a")) + 8.5).abs() < 1e-6);
    // the report and the plan say who follows what
    assert_eq!(with.summary["vcas"][0]["members"], serde_json::json!(["a", "b"]));
    assert_eq!(with.summary["vcas"][1]["members"], serde_json::json!(["a", "bus"]));
    let a = &with.reports.iter().find(|r| r.0 == "a").unwrap().1["mix"];
    assert_eq!(a["vca"], serde_json::json!(["v", "w"]));
    assert!((a["scale_db"].as_f64().unwrap() + 8.5).abs() < 1e-9, "{a}");
    let p = plan(&session("fader=-3 vca=v,w", "vca v fader=-6\nvca w fader=-2.5"), FACTORY).unwrap();
    assert_eq!(p["vcas"][0]["fader_db"], -6.0);
    assert_eq!(p["tracks"][0]["vca"], serde_json::json!(["v", "w"]));
    // a VCA at -150 is silence; a muted VCA member is silent as before
    let off = render(&session("fader=-3 vca=v", "vca v fader=-150"), 2);
    assert!(saved(&off, "a").iter().flatten().all(|&v| v == 0.0) && saved(&off, "wet").iter().flatten().all(|&v| v == 0.0));
    same(saved(&off, "dry"), saved(&plain, "dry"), "pre-fader send of a silenced VCA member");
}

/// `auto fader` on a VCA: the member follows the curve on top of its own fader (dB add), its
/// post-fader send too; `--set <vca>.fader` changes a static VCA; a track's vca can be overridden.
#[test]
fn a_vca_automates_and_takes_overrides() {
    let auto = read(
        "track a file=a.wav fader=-3 vca=v
          send wet -6
        track wet
        vca v
          auto fader 0.1:0 0.4:-12",
    )
    .unwrap();
    let by_hand = read(
        "track a file=a.wav
          auto fader 0.1:-3 0.4:-15
          send wet -6
        track wet",
    )
    .unwrap();
    same(&render(&auto, 1).master, &render(&by_hand, 3).master, "VCA curve == member curve shifted by the member's fader");
    let base = Path::new("/f");
    let mut m = auto.clone();
    assert!(m.set("v.fader", "-3", base).unwrap_err().contains("automated"));
    let mut m2 = read("track a file=a.wav fader=-3 vca=v\nvca v fader=0").unwrap();
    m2.set("v.fader", "-4", base).unwrap();
    assert!(m2.set("v.pan", "3", base).unwrap_err().contains("fader only"));
    assert!(m2.set("v.fader", "30", base).unwrap_err().contains("outside"));
    let plain = read("track a file=a.wav fader=-7").unwrap();
    same(&render(&m2, 1).master, &render(&plain, 1).master, "--set v.fader");
    m2.set("a.vca", "none", base).unwrap();
    let unity = read("track a file=a.wav fader=-3").unwrap();
    assert_eq!(render(&m2, 1).master, render(&unity, 1).master, "--set a.vca=none");
    m.set("a.vca", "nowhere", base).unwrap();
    assert!(plan(&m, FACTORY).unwrap_err().contains("no `vca nowhere`"));
}

#[test]
fn vca_mistakes_are_named() {
    let bad = |text: &str, part: &str| {
        let e = read(text).and_then(|m| plan(&m, FACTORY).map(|_| ())).err().unwrap_or_else(|| panic!("accepted:\n{text}"));
        assert!(e.contains(part), "'{e}' does not mention '{part}'");
    };
    bad("track a file=a.wav vca=v", "no `vca v`");
    bad("track a file=a.wav vca=v,v\nvca v", "twice");
    bad("vca v\ncomp thr=-20", "a VCA has no audio");
    bad("vca v\nsend a 0\ntrack a file=a.wav", "a VCA has no audio");
    bad("vca v pan=3", "fader=<dB> only");
    bad("vca v fader=40", "outside");
    bad("vca v\nauto pan 0:3", "fader only");
    bad("vca v\nauto fader 0:30", "outside");
    bad("track v file=a.wav\nvca v", "two tracks or VCAs");
    bad("vca v\ntrack V file=a.wav", "two tracks or VCAs");
    bad("vca master", "cannot be a track's name");
    bad("vca comp", "cannot be a track's name");
    bad("track a file=a.wav\nvca v\nauto fader 0:0\nauto fader 1:0", "duplicate");
}

/// The example at the end of `pult help mix` parses and plans (chain files stubbed).
#[test]
fn the_manuals_example_parses() {
    let example = pult_mix::HELP.split("Example:\n").nth(1).unwrap();
    let mix = parse(example, &(FACTORY.ids)(), Path::new("/f"), &|_| Ok("comp style=clean thr=-24 ratio=3\n".into())).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(mix.vcas[0].name, "vox");
    assert_eq!((mix.blends[0].a.as_str(), mix.blends[0].b.as_str(), mix.blends[0].value), ("lead", "dbl", 30.0));
    plan(&mix, FACTORY).unwrap();
}
