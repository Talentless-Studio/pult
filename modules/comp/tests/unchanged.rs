//! Settings saved before the detector filter (`sc_lo` / `sc_hi`, 2026-12-16) must render bit for bit
//! as they did: the hashes below were taken on the tree before the filter existed (main 5c4c317, arm64 macOS libm).
//! A hash that moves means an existing chain or session sounds different now.
use pult_comp::Comp;
use pult_core::Module;
use pult_testkit::{apply, run_keyed, set_defaults, signal};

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

fn input(channels: usize) -> Vec<Vec<f32>> {
    let x = signal::programme(SR, 3.0, -3.0);
    let mut v = vec![x.clone()];
    if channels == 2 {
        // a different right channel: the link and the per-channel paths matter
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
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, settings);
    m.prepare(SR, channels);
    let x = input(channels);
    let k = key();
    let k: Vec<Vec<f32>> = k.into_iter().take(channels).collect();
    hash(&run_keyed(&mut m, &x, if keyed { Some(&k) } else { None }, &[256, 1000, 64]))
}

#[test]
fn settings_from_before_the_detector_filter_render_bit_exact() {
    #[rustfmt::skip]
    let cases: &[(&str, &[(&str, &str)], usize, bool, u64)] = &[
        ("defaults", &[], 2, false, 0xad1994de06215b99),
        ("main chain", &[("thr", "-22"), ("ratio", "2"), ("knee", "18"), ("attack", "20"), ("release", "250"), ("autogain", "on")], 1, false, 0x3edf2b51e3fb61a3),
        ("opto heavy", &[("thr", "-32"), ("ratio", "3")], 2, false, 0xa8e5bdb64748489a),
        ("vocal", &[("style", "vocal"), ("thr", "-26")], 2, false, 0x883539bbb9457260),
        ("clean", &[("style", "clean"), ("thr", "-30"), ("ratio", "4"), ("knee", "6"), ("attack", "5"), ("release", "100")], 2, false, 0x67d7b24b9ec729f2),
        ("fet chain", &[("style", "fet"), ("thr", "-21.77"), ("ratio", "5.89"), ("knee", "4.71"), ("attack", "0.42"), ("release", "880.8"), ("makeup", "-2.02")], 2, false, 0x65ccbefe857dbce3),
        ("la2a chain", &[("style", "la2a"), ("thr", "-34.74"), ("ratio", "4.01"), ("knee", "6.52"), ("makeup", "8.4")], 2, false, 0x97780712d73186d2),
        ("mix link", &[("thr", "-32"), ("ratio", "4"), ("mix", "60"), ("link", "50")], 2, false, 0x9ca203c507182c64),
        ("key ext", &[("thr", "-30"), ("ratio", "4"), ("key", "ext")], 2, true, 0xb50a45e15eef2ca6),
        ("key ext missing", &[("thr", "-30"), ("ratio", "4"), ("key", "ext")], 2, false, 0x8cf9d3d0a8fcbb08),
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
