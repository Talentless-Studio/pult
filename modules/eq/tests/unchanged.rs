//! Settings saved before the band hold (`bN.hold`, 2026-12-16) must render bit for bit as they
//! did: the hashes below were taken on the tree before the hold existed (main 5c4c317, arm64 macOS libm). A hash that
//! moves means an existing chain or session sounds different now.
use pult_eq::Eq;
use pult_core::Module;
use pult_testkit::{apply, run_keyed, set_defaults, signal};
use std::f64::consts::PI;

const SR: f64 = 48000.0;

/// FNV-1a over the bits of every sample, channel after channel.
fn hash(out: &[Vec<f32>]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for ch in out {
        for v in ch {
            for b in v.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

/// The programme signal plus a decaying 55 Hz hit every 0.75 s (the low bands get work too).
fn input(channels: usize) -> Vec<Vec<f32>> {
    let x = signal::programme(SR, 3.0, -6.0);
    let x: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = i as f64 / SR;
            let u = t % 0.75;
            s + (0.4 * (-u / 0.25).exp() * (2.0 * PI * 55.0 * u).sin()) as f32
        })
        .collect();
    let mut v = vec![x.clone()];
    if channels == 2 {
        v.push(x.iter().rev().map(|s| s * 0.6).collect());
    }
    v
}

fn key() -> Vec<Vec<f32>> {
    let k = signal::programme(SR, 3.37, -1.0);
    let k: Vec<f32> = k[(0.37 * SR) as usize..].to_vec();
    vec![k.clone(), k.iter().map(|s| s * 0.8).collect()]
}

fn render(settings: &[(&str, &str)], channels: usize, keyed: bool) -> u64 {
    let mut m = Eq::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(SR, channels);
    let x = input(channels);
    let k: Vec<Vec<f32>> = key().into_iter().take(channels).collect();
    hash(&run_keyed(&mut m, &x, if keyed { Some(&k) } else { None }, &[256, 1000, 64]))
}

#[test]
fn settings_from_before_the_band_hold_render_bit_exact() {
    #[rustfmt::skip]
    let cases: &[(&str, &[(&str, &str)], usize, bool, u64)] = &[
        ("defaults", &[], 2, false, 0x500199046b19ce2d),
        ("voice chain", &[("b1.on", "1"), ("b1.shape", "lowcut"), ("b1.freq", "80"), ("b1.slope", "24"),
            ("b2.on", "1"), ("b2.freq", "120"), ("b2.dyn", "1"), ("b2.range", "-4"),
            ("b6.on", "1"), ("b6.shape", "highshelf"), ("b6.freq", "4500"), ("b6.gain", "2")], 1, false, 0x998799a76a6d7392),
        ("manual bells", &[("b1.on", "1"), ("b1.freq", "60"), ("b1.dyn", "1"), ("b1.range", "-6"), ("b1.auto", "0"), ("b1.thr", "-30"), ("b1.attack", "20"), ("b1.release", "400"),
            ("b2.on", "1"), ("b2.freq", "3000"), ("b2.q", "2"), ("b2.dyn", "1"), ("b2.range", "-5"), ("b2.auto", "0"), ("b2.thr", "-45"), ("b2.attack", "0.5"), ("b2.release", "50")], 2, false, 0x186f7db4aec5ebf9),
        ("dynamic shelves", &[("b1.on", "1"), ("b1.shape", "lowshelf"), ("b1.freq", "100"), ("b1.gain", "-1"), ("b1.dyn", "1"), ("b1.range", "-6"), ("b1.auto", "0"), ("b1.thr", "-25"),
            ("b8.on", "1"), ("b8.shape", "highshelf"), ("b8.freq", "8000"), ("b8.dyn", "1"), ("b8.range", "3")], 2, false, 0x759e64b774e9a60d),
        ("keyed mid", &[("b1.on", "1"), ("b1.freq", "2600"), ("b1.q", "0.8"), ("b1.dyn", "1"), ("b1.range", "-3"), ("b1.auto", "0"), ("b1.thr", "-20"), ("b1.key", "ext"), ("b1.place", "mid"),
            ("b2.on", "1"), ("b2.freq", "450"), ("b2.dyn", "1"), ("b2.range", "-2"), ("b2.auto", "0"), ("b2.thr", "-20"), ("b2.key", "ext"), ("b2.place", "mid")], 2, true, 0x3a4a6faa045b2a8f),
        ("placements", &[("b1.on", "1"), ("b1.shape", "lowcut"), ("b1.freq", "150"), ("b1.place", "side"),
            ("b3.on", "1"), ("b3.freq", "300"), ("b3.gain", "-3"), ("b3.place", "left"), ("b3.dyn", "1"), ("b3.range", "-4")], 2, false, 0x6b44259754fce5ca),
    ];
    let mut bad = Vec::new();
    for (name, set, ch, keyed, want) in cases {
        let got = render(set, *ch, *keyed);
        if got != *want {
            bad.push(format!("{name}: 0x{got:016x} (pinned 0x{want:016x})"));
        }
    }
    assert!(bad.is_empty(), "renders moved:\n{}", bad.join("\n"));
}
