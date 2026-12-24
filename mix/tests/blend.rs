//! `blend`: one value between two tracks, the loudness of their sum held.
use pult_mix::{parse, plan, render_with_threads, Audio, Mix, Rendered};
use pult_registry::FACTORY;
use std::path::Path;

const SR: u32 = 48_000;
const N: usize = SR as usize * 3;

fn read(text: &str) -> Result<Mix, String> {
    parse(text, &(FACTORY.ids)(), Path::new("/f"), &|_| Err("no chain files here".into()))
}

fn noise(seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..N)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // a slow level contour, as a phrase has
            let contour = 0.6 + 0.4 * (i as f64 / SR as f64 * 2.1).sin();
            (((s >> 33) as f64 / (1u64 << 31) as f64 - 1.0) * 0.15 * contour) as f32
        })
        .collect()
}

/// Files: x.wav and y.wav are independent noises; z.wav is x 3 dB louder (the same performance).
fn render(mix: &Mix, threads: usize) -> Rendered {
    render_with_threads(
        mix,
        FACTORY,
        &mut |p| {
            let ch = match p.file_name().unwrap().to_str().unwrap() {
                "x.wav" => noise(1),
                "y.wav" => noise(2),
                "z.wav" => noise(1).iter().map(|v| v * 1.4125).collect(),
                "d.wav" => vec![0.001; N],
                other => return Err(format!("no file {other}")),
            };
            Ok(Audio { sr: SR, ch: vec![ch] })
        },
        threads,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

fn lufs(x: &[Vec<f32>]) -> f64 {
    pult_dsp::lufs::integrated(x, SR as f64)
}

/// Correlated (z = x + 3 dB, processed on its own chain) and uncorrelated (y) partners: from 0 to
/// 100 the pair's sum stays within 0.1 LU of the line between its ends (flat when the ends are
/// matched by their faders), where a linear or an equal-power law alone would miss by ~3 dB.
#[test]
fn the_pair_stays_at_its_loudness_from_0_to_100() {
    for (other, fader, chain) in [("y.wav", "0", ""), ("z.wav", "-3", "eq b1: on=on shape=highshelf freq=3000 gain=2"), ("z.wav", "0", "")] {
        let mut levels = Vec::new();
        for v in [0.0, 10.0, 25.0, 33.3, 50.0, 70.0, 90.0, 100.0] {
            let mix = read(&format!(
                "track a file=x.wav pan=-10
                track b file={other} fader={fader}
                  {chain}
                blend ab a b {v}
                stem pair a b"
            ))
            .unwrap();
            let r = render(&mix, 2);
            levels.push((v, lufs(&r.stems[0].1), r.summary["blends"][0].clone()));
        }
        let (l0, l100) = (levels[0].1, levels.last().unwrap().1);
        for (v, l, page) in &levels {
            let want = l0 + v / 100.0 * (l100 - l0);
            assert!((l - want).abs() < 0.1, "{other} fader {fader} {chain}: at {v} {l:.3} LUFS, the line says {want:.3}\n{page}");
        }
        let page = &levels[3].2;
        let rho = page["rho"].as_f64().unwrap();
        if other == "y.wav" {
            assert!(rho.abs() < 0.1, "independent noises: rho {rho}");
        } else {
            assert!(rho > 0.9, "the same noise: rho {rho}");
        }
        // the ends are the tracks alone: 0 = b silent, 100 = a silent
        assert_eq!(levels[0].2["gain_b_db"], -150.0);
        assert_eq!(levels[0].2["gain_a_db"], 0.0);
        assert_eq!(levels.last().unwrap().2["gain_a_db"], -150.0);
        if fader == "-3" && chain.is_empty() {
            assert!((l100 - l0).abs() < 0.1, "matched ends");
        }
    }
}

/// At 0 the mix is track a alone, bit for bit (b adds nothing, not even rounding).
#[test]
fn the_ends_are_the_tracks_alone() {
    let r = render(&read("track a file=x.wav fader=-2\ntrack b file=y.wav\nblend ab a b 0").unwrap(), 1);
    let alone = render(&read("track a file=x.wav fader=-2\ntrack b file=y.wav mute=on").unwrap(), 1);
    assert!(r.master == alone.master);
    let r = render(&read("track a file=x.wav fader=-2\ntrack b file=y.wav\nblend ab a b 100").unwrap(), 1);
    let alone = render(&read("track a file=x.wav mute=on\ntrack b file=y.wav").unwrap(), 1);
    assert!(r.master == alone.master);
}

/// `auto blend.<name>`: a sweep 0 -> 100 glides (no sample steps), keeps the short-term loudness
/// of an uncorrelated pair within 0.5 LU, and the blend moves post-fader sends with the fader
/// while a pre-fader send stays.
#[test]
fn an_automated_blend_glides_and_moves_post_fader_sends() {
    let mix = read(
        "track a file=x.wav
          send post 0
          send pre 0 pre
        track b file=y.wav
        track post out=none
        track pre out=none
        blend ab a b 0
        auto blend.ab 0.5:0 2.5:100
        stem pair a b
        save post pre",
    )
    .unwrap();
    let r = render(&mix, 2);
    let pair = &r.stems[0].1;
    let window = SR as usize / 2;
    let mut short = Vec::new();
    for k in 0..(N / window) {
        let part: Vec<Vec<f32>> = pair.iter().map(|c| c[k * window..(k + 1) * window].to_vec()).collect();
        short.push(lufs(&part));
    }
    let spread = short.iter().cloned().fold(f64::MIN, f64::max) - short.iter().cloned().fold(f64::MAX, f64::min);
    let still = render(&read("track a file=x.wav\nstem s a").unwrap(), 1);
    let mut still_short = Vec::new();
    for k in 0..(N / window) {
        let part: Vec<Vec<f32>> = still.stems[0].1.iter().map(|c| c[k * window..(k + 1) * window].to_vec()).collect();
        still_short.push(lufs(&part));
    }
    let contour = still_short.iter().cloned().fold(f64::MIN, f64::max) - still_short.iter().cloned().fold(f64::MAX, f64::min);
    // the noises' own contour moves the short-term level; the sweep adds less than 0.5 LU to it
    assert!(spread - contour < 0.5, "short-term spread {spread:.2} LU against {contour:.2} of one noise alone");
    // a's post-fader send follows a's side of the blend: full at 0, silent at 100
    let post = &r.tracks[0].1;
    let pre = &r.tracks[1].1;
    let rms = |x: &[f32]| (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
    assert!(rms(&post[0][..SR as usize / 2]) > 0.05);
    assert!(rms(&post[0][N - SR as usize / 4..]) == 0.0);
    assert!((rms(&pre[0][N - SR as usize / 4..]) / rms(&r.tracks[1].1[0][..SR as usize / 4]) - 1.0).abs() < 0.5, "the pre-fader send does not follow the blend");
    // the sweep glides: on a constant at -60 dBFS (silent to the loudness meter: equal power) the
    // post-fader send is exactly 0.001 cos(x pi/2) of the curve's x at every sample
    let dc = read(
        "track a file=d.wav
          send post 0
        track b file=d.wav
        track post out=none
        blend ab a b 0
        auto blend.ab 0.5:0 2.5:100
        save post",
    )
    .unwrap();
    let r = render(&dc, 1);
    for (i, &v) in r.tracks[0].1[0].iter().enumerate() {
        let x = ((i as f64 / SR as f64 - 0.5) / 2.0).clamp(0.0, 1.0);
        let want = 0.001f32 as f64 * if x >= 1.0 { 0.0 } else { (x * std::f64::consts::FRAC_PI_2).cos() };
        assert!((v as f64 - want).abs() < 1e-10, "sample {i}: {v} want {want}");
    }
    assert!(r.summary["blends"][0]["fallback"].as_str().unwrap().contains("silent"));
    // --set on an automated blend is refused; a static one takes it
    let mut m = mix.clone();
    assert!(m.set("blend.ab", "30", Path::new("/f")).unwrap_err().contains("automated"));
    let mut m = read("track a file=x.wav\ntrack b file=y.wav\nblend ab a b 0").unwrap();
    m.set("blend.ab", "100", Path::new("/f")).unwrap();
    assert!(m.set("blend.ab", "101", Path::new("/f")).unwrap_err().contains("outside"));
    assert!(m.set("blend.nope", "1", Path::new("/f")).unwrap_err().contains("no blend"));
    let alone = render(&read("track a file=x.wav mute=on\ntrack b file=y.wav").unwrap(), 1);
    assert!(render(&m, 1).master == alone.master);
}

/// A blend between a file track and a bus (fed by a third track): the two run at different depths
/// of the routing, yet the result does not depend on the number of threads; a muted partner
/// leaves equal power and a note.
#[test]
fn a_blend_across_routing_levels_and_a_muted_partner() {
    let text = "track a file=x.wav
        track c file=y.wav out=bus
        track d file=z.wav out=room
          send room -6
        track bus fader=-1
          comp style=clean thr=-30 ratio=2
        track room
          reverb decay=0.5 mix=100
        blend ab a bus 40
        stem all a bus room";
    let mix = read(text).unwrap();
    let one = render(&mix, 1);
    for threads in [2, 3, 8] {
        let r = render(&mix, threads);
        assert!(r.master == one.master, "{threads} threads");
        assert_eq!(r.summary, one.summary);
    }
    // the bus (y through a comp at -1 dB) is not as loud as a: said, with the fader that matches
    // (the mono fold's notes come last: the room here is fed by `out=`, wide, so flagged)
    let notes: Vec<&str> = one.summary["notes"].as_array().unwrap().iter().filter_map(|n| n.as_str()).filter(|n| !n.contains("in mono than in stereo")).collect();
    assert!(notes.len() == 1 && notes[0].contains("bus.fader="), "{notes:?}");
    let muted = render(&read(&text.replace("track c file=y.wav out=bus", "track c file=y.wav out=bus mute=on").replace("track bus fader=-1", "track bus fader=-1 mute=on")).unwrap(), 2);
    let page = &muted.summary["blends"][0];
    assert!(page["fallback"].as_str().unwrap().contains("bus is muted"), "{page}");
    let g = page["gain_a_db"].as_f64().unwrap();
    assert!((g - 20.0 * (40f64 * std::f64::consts::FRAC_PI_2 / 100.0).cos().log10()).abs() < 1e-3, "{g}");
    assert!(muted.summary["notes"][0].as_str().unwrap().contains("blend ab"));
}

#[test]
fn blend_mistakes_are_named() {
    let bad = |text: &str, part: &str| {
        let e = read(text).and_then(|m| plan(&m, FACTORY).map(|_| ())).err().unwrap_or_else(|| panic!("accepted:\n{text}"));
        assert!(e.contains(part), "'{e}' does not mention '{part}'");
    };
    let two = "track a file=x.wav\ntrack b file=y.wav\n";
    bad(&format!("{two}blend ab a b"), "blend <name>");
    bad(&format!("{two}blend ab a b 120"), "outside 0..100");
    bad(&format!("{two}blend ab a c 20"), "no track 'c'");
    bad(&format!("{two}blend ab a a 20"), "itself");
    bad(&format!("{two}blend ab a b 20\nblend cd b a 30"), "already in blend ab");
    bad(&format!("{two}blend ab a b 20\nblend ab a b 30"), "cannot be this blend's name");
    bad("track a file=x.wav out=b\ntrack b\nblend ab a b 20", "feeds track b");
    bad("track a file=x.wav\n  send c 0\ntrack c out=b\ntrack b\nblend ab b a 20", "feeds track b");
    bad(&format!("{two}blend ab a b 20\nauto blend.ab 0:0 1:120"), "outside 0..100");
    bad(&format!("{two}auto blend.ab 0:0 1:20\nblend ab a b 20"), "no blend 'ab' above");
    bad(&format!("{two}blend ab a b 20\nauto blend.ab 0:0\nauto blend.ab 1:0"), "duplicate");
    bad("track a file=x.wav\n  auto fader 0:0 1:-3\ntrack b file=y.wav\nblend ab a b 20", "auto fader");
    bad("track a file=x.wav\ntrack b file=y.wav\n  auto pan 0:0 1:-3\nblend ab a b 20", "auto pan");
    bad(&format!("{two}blend ab a b 20\ncomp thr=-20"), "belongs to a track");
    bad("track blend file=x.wav", "cannot be a track's name");
    // two blends that feed each other's partners: no order runs both pairs together
    bad(
        "track a1 file=x.wav out=b2\ntrack b1 file=y.wav\ntrack a2 file=y.wav out=b1\ntrack b2\nblend one a1 b1 50\nblend two a2 b2 50",
        "feed each other",
    );
}
