//! A session without `vca` or `blend` renders bit-exact as before those were added (the hashes
//! were taken on main 5c4c317, before the VCA / blend code): faders, pans, pre and post sends,
//! key sends, buses, automation of fader / pan / send / a module value, a master chain.
use pult_mix::{parse, render_with_threads, Audio};
use pult_registry::FACTORY;
use std::path::Path;

fn fnv(data: &[Vec<f32>]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for c in data {
        for v in c {
            for b in v.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

const SESSION: &str = "tail 0.2
track lead file=a.wav fader=-3.5 pan=-20 out=vbus
  comp style=clean thr=-24 ratio=3
  send plate -9
  send echo -14 pre
  send beat -6 key
  auto pan 0.1:-20 0.4:30
track dbl file=b.wav fader=-7 pan=60 out=vbus
  send plate -12
  auto send.plate 0:-12 0.5:-20
track beat file=c.wav fader=-9
  comp style=clean key=ext thr=-30 ratio=4
  auto fader 0:-9 0.3:-12 0.6:-9
track vbus fader=2.5
  eq b1: on=on shape=lowcut freq=120 slope=24
  auto eq.b1.freq 0:120 0.5:200
track plate fader=-6
  reverb decay=0.9 mix=100
track echo fader=-10
  delay left=120 right=180 wet=0 feedback=20
master fader=-1
  limiter gain=3 ceiling=-1
stem vox vbus plate echo
stem beat beat
";

fn signal(seed: u32, n: usize) -> Vec<f32> {
    // a deterministic voice-like signal: a few partials in bursts
    (0..n)
        .map(|i| {
            let t = i as f64 / 48000.0;
            let gate = if (i / 7000 + seed as usize) % 3 == 0 { 0.2 } else { 1.0 };
            let f = 140.0 + 37.0 * seed as f64;
            (gate * (0.3 * (std::f64::consts::TAU * f * t).sin() + 0.1 * (std::f64::consts::TAU * 3.1 * f * t).sin() + 0.05 * (std::f64::consts::TAU * 11.3 * f * t).sin())) as f32
        })
        .collect()
}

#[test]
fn sessions_without_vca_or_blend_render_as_before() {
    let mix = parse(SESSION, &(FACTORY.ids)(), Path::new("/f"), &|_| unreachable!()).unwrap();
    let r = render_with_threads(
        &mix,
        FACTORY,
        &mut |p| {
            let seed = match p.file_name().unwrap().to_str().unwrap() {
                "a.wav" => 1,
                "b.wav" => 2,
                _ => 3,
            };
            Ok(Audio { sr: 48000, ch: vec![signal(seed, 36000)] })
        },
        2,
    )
    .unwrap();
    let got = [fnv(&r.master), fnv(&r.pre), fnv(&r.stems[0].1), fnv(&r.stems[1].1)];
    println!("{got:#x?}");
    assert_eq!(got, EXPECTED);
}

const EXPECTED: [u64; 4] = [0x5db8cc8ba204cfda, 0x9d7c34052fbbfaa9, 0x6e7b528b28f9235c, 0x1a76d21178f88b35];
