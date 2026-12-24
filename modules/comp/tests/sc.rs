//! The detector filter (`sc_lo` / `sc_hi`) against Pro-C 2's side chain low / high cut: the filter
//! table (audition impulse responses, tools/scprobe.py), what the detector hears through it (tone
//! readings), the key, off = bit-exact, changes without a click. Reference numbers: Pro-C 2 renders
//! of 2026-12-16 (NOTES.md, "Detector filter").
use pult_comp::{sc, Comp};
use pult_core::Module;
use pult_testkit::{apply, run, run_keyed, set_defaults, signal};
use std::f64::consts::PI;

/// Pro-C 2's magnitude (dB) at the given frequencies: (high cut?, f0, slope, rate, points).
/// `scprobe.py table` of its audition IRs at 48 / 44.1 / 96 kHz.
#[rustfmt::skip]
const PRO_C: &[(bool, f64, usize, f64, &[(f64, f64)])] = &[
    (true, 10000.0, 24, 48000.0, &[(2500.0, 0.001), (5000.0, -0.018), (7100.0, -0.272), (10000.0, -3.010), (14100.0, -12.601), (20000.0, -26.002)]),
    (true, 1000.0, 24, 48000.0, &[(250.0, -0.000), (500.0, -0.017), (710.0, -0.272), (1000.0, -3.010), (1410.0, -12.206), (2000.0, -24.099), (4000.0, -48.169)]),
    (true, 15000.0, 12, 48000.0, &[(3750.0, -0.017), (7500.0, -0.263), (10650.0, -0.958), (15000.0, -3.010), (21150.0, -7.644)]),
    (true, 15000.0, 24, 48000.0, &[(3750.0, 0.003), (7500.0, -0.023), (10650.0, -0.260), (15000.0, -3.010), (21150.0, -13.094)]),
    (true, 15000.0, 48, 48000.0, &[(3750.0, 0.006), (7500.0, -0.006), (10650.0, 0.001), (15000.0, -3.010), (21150.0, -26.180)]),
    (true, 5000.0, 12, 48000.0, &[(1250.0, -0.017), (2500.0, -0.263), (3550.0, -0.983), (5000.0, -3.010), (7050.0, -6.958), (10000.0, -12.381), (20000.0, -25.158)]),
    (true, 5000.0, 18, 48000.0, &[(1250.0, -0.001), (2500.0, -0.067), (3550.0, -0.523), (5000.0, -3.009), (7050.0, -9.481), (10000.0, -18.189), (20000.0, -37.024)]),
    (true, 5000.0, 24, 48000.0, &[(1250.0, -0.000), (2500.0, -0.017), (3550.0, -0.272), (5000.0, -3.010), (7050.0, -12.229), (10000.0, -24.255), (20000.0, -50.279)]),
    (true, 5000.0, 30, 48000.0, &[(1250.0, 0.000), (2500.0, -0.004), (3550.0, -0.139), (5000.0, -3.009), (7050.0, -15.079), (10000.0, -30.244), (20000.0, -62.161)]),
    (true, 5000.0, 36, 48000.0, &[(1250.0, 0.000), (2500.0, -0.001), (3550.0, -0.071), (5000.0, -3.010), (7050.0, -18.011), (10000.0, -36.360), (20000.0, -75.420)]),
    (true, 5000.0, 48, 48000.0, &[(1250.0, 0.000), (2500.0, -0.000), (3550.0, -0.018), (5000.0, -3.010), (7050.0, -23.941), (10000.0, -48.479), (20000.0, -100.559)]),
    (true, 5000.0, 6, 48000.0, &[(1250.0, -0.263), (2500.0, -0.969), (3550.0, -1.773), (5000.0, -3.009), (7050.0, -4.748), (10000.0, -6.961), (20000.0, -12.120)]),
    (true, 5000.0, 72, 48000.0, &[(1250.0, 0.000), (2500.0, -0.000), (3550.0, -0.002), (5000.0, -3.010), (7050.0, -35.886), (10000.0, -72.719), (20000.0, -150.808)]),
    (true, 5000.0, 96, 48000.0, &[(1250.0, 0.000), (2500.0, -0.000), (3550.0, -0.001), (5000.0, -3.010), (7050.0, -47.846), (10000.0, -96.955), (20000.0, -167.952)]),
    (false, 10000.0, 24, 48000.0, &[(2500.0, -48.183), (5000.0, -24.184), (7100.0, -12.243), (10000.0, -3.003), (14100.0, -0.032), (20000.0, 0.492)]),
    (false, 1000.0, 12, 48000.0, &[(250.0, -24.100), (500.0, -12.305), (710.0, -6.933), (1000.0, -3.010), (1410.0, -0.980), (2000.0, -0.263), (4000.0, -0.017)]),
    (false, 1000.0, 24, 48000.0, &[(250.0, -48.166), (500.0, -24.101), (710.0, -12.172), (1000.0, -3.010), (1410.0, -0.269), (2000.0, -0.014), (4000.0, 0.005)]),
    (false, 1000.0, 48, 48000.0, &[(250.0, -96.332), (500.0, -48.167), (710.0, -23.818), (1000.0, -3.010), (1410.0, -0.017), (2000.0, 0.004), (4000.0, 0.009)]),
    (false, 100.0, 12, 48000.0, &[(25.0, -24.100), (50.0, -12.305), (71.0, -6.933), (100.0, -3.010), (141.0, -0.980), (200.0, -0.263), (400.0, -0.017)]),
    (false, 100.0, 18, 48000.0, &[(25.0, -36.125), (50.0, -18.130), (71.0, -9.448), (100.0, -3.011), (141.0, -0.520), (200.0, -0.067), (400.0, -0.001)]),
    (false, 100.0, 24, 48000.0, &[(25.0, -48.166), (50.0, -24.100), (71.0, -12.172), (100.0, -3.011), (141.0, -0.269), (200.0, -0.017), (400.0, -0.000)]),
    (false, 100.0, 30, 48000.0, &[(25.0, -60.207), (50.0, -30.108), (71.0, -15.014), (100.0, -3.011), (141.0, -0.138), (200.0, -0.004), (400.0, 0.000)]),
    (false, 100.0, 36, 48000.0, &[(25.0, -72.248), (50.0, -36.126), (71.0, -17.921), (100.0, -3.011), (141.0, -0.070), (200.0, -0.001), (400.0, 0.000)]),
    (false, 100.0, 48, 48000.0, &[(25.0, -96.328), (50.0, -48.166), (71.0, -23.818), (100.0, -3.011), (141.0, -0.018), (200.0, -0.000), (400.0, 0.000)]),
    (false, 100.0, 6, 48000.0, &[(25.0, -12.305), (50.0, -6.990), (71.0, -4.748), (100.0, -3.010), (141.0, -1.770), (200.0, -0.969), (400.0, -0.263)]),
    (false, 100.0, 72, 48000.0, &[(25.0, -143.156), (50.0, -72.249), (71.0, -35.701), (100.0, -3.011), (141.0, -0.001), (200.0, 0.000), (400.0, 0.000)]),
    (false, 100.0, 96, 48000.0, &[(25.0, -148.617), (50.0, -96.341), (71.0, -47.601), (100.0, -3.012), (141.0, -0.000), (200.0, 0.000), (400.0, 0.000)]),
    (false, 30.0, 24, 48000.0, &[(21.3, -12.171), (30.0, -3.010), (42.3, -0.269), (60.0, -0.017), (120.0, -0.000)]),
    (false, 5000.0, 24, 48000.0, &[(1250.0, -48.168), (2500.0, -24.118), (3550.0, -12.189), (5000.0, -3.009), (7050.0, -0.224), (10000.0, 0.083), (20000.0, 0.161)]),
    (true, 1000.0, 24, 44100.0, &[(250.0, -0.000), (500.0, -0.017), (710.0, -0.272), (1000.0, -3.010), (1410.0, -12.206), (2000.0, -24.099), (4000.0, -48.172)]),
    (true, 15000.0, 24, 44100.0, &[(3750.0, 0.004), (7500.0, -0.025), (10650.0, -0.281), (15000.0, -3.010)]),
    (true, 5000.0, 24, 44100.0, &[(1250.0, -0.000), (2500.0, -0.017), (3550.0, -0.272), (5000.0, -3.010), (7050.0, -12.239), (10000.0, -24.318)]),
    (false, 1000.0, 24, 44100.0, &[(250.0, -48.166), (500.0, -24.101), (710.0, -12.172), (1000.0, -3.010), (1410.0, -0.268), (2000.0, -0.014), (4000.0, 0.006)]),
    (false, 100.0, 24, 44100.0, &[(25.0, -48.166), (50.0, -24.100), (71.0, -12.172), (100.0, -3.011), (141.0, -0.269), (200.0, -0.017), (400.0, -0.000)]),
    (false, 5000.0, 24, 44100.0, &[(1250.0, -48.169), (2500.0, -24.122), (3550.0, -12.194), (5000.0, -3.010), (7050.0, -0.213), (10000.0, 0.106)]),
    (true, 1000.0, 24, 96000.0, &[(250.0, -0.000), (500.0, -0.017), (710.0, -0.272), (1000.0, -3.010), (1410.0, -12.206), (2000.0, -24.099), (4000.0, -48.164)]),
    (true, 15000.0, 24, 96000.0, &[(3750.0, 0.000), (7500.0, -0.017), (10650.0, -0.272), (15000.0, -3.010), (21150.0, -12.325), (30000.0, -24.874)]),
    (true, 5000.0, 24, 96000.0, &[(1250.0, -0.000), (2500.0, -0.017), (3550.0, -0.272), (5000.0, -3.010), (7050.0, -12.208), (10000.0, -24.109), (20000.0, -48.368)]),
    (false, 1000.0, 24, 96000.0, &[(250.0, -48.166), (500.0, -24.100), (710.0, -12.172), (1000.0, -3.011), (1410.0, -0.269), (2000.0, -0.016), (4000.0, 0.001)]),
    (false, 100.0, 24, 96000.0, &[(25.0, -48.166), (50.0, -24.100), (71.0, -12.172), (100.0, -3.011), (141.0, -0.270), (200.0, -0.017), (400.0, -0.000)]),
    (false, 5000.0, 24, 96000.0, &[(1250.0, -48.166), (2500.0, -24.103), (3550.0, -12.173), (5000.0, -3.008), (7050.0, -0.261), (10000.0, 0.002), (20000.0, 0.034)]),
];

/// How close ours is to each row (measured worst, NOTES.md): even slopes with the corner under a
/// twentieth of the rate are Pro-C 2's filter (0.03 dB); its corners higher up move off the
/// matched poles (0.16 dB at 0.1 sr, up to 2.4 dB at 15 kHz / 48 kHz, in the top octave only), and
/// its odd high cuts (6 / 18 / 30) have a second-order first section ours does not copy (1.0 dB).
fn tolerance(high: bool, f0: f64, slope: usize, sr: f64) -> f64 {
    if f0 > 0.1 * sr {
        2.6
    } else if f0 > 0.05 * sr {
        0.2
    } else if high && slope % 12 != 0 {
        1.2
    } else {
        0.04
    }
}

#[test]
fn the_filter_table_matches_pro_c_2() {
    let mut worst: Vec<String> = Vec::new();
    for &(high, f0, slope, sr, pts) in PRO_C {
        let c = sc::design(high, f0, slope, sr);
        let tol = tolerance(high, f0, slope, sr);
        let mut dmax = 0.0f64;
        for &(f, want) in pts {
            if want < -90.0 {
                continue; // under the IR's noise floor
            }
            dmax = dmax.max((c.magnitude_db(f, sr) - want).abs());
        }
        worst.push(format!("{} {f0} Hz {slope} dB/oct at {sr}: {dmax:.3} dB (allowed {tol})", if high { "high cut" } else { "low cut" }));
    }
    println!("{}", worst.join("\n"));
    for w in &worst {
        let (got, tol): (f64, f64) = {
            let v: Vec<&str> = w.split(": ").nth(1).unwrap().split(' ').collect();
            (v[0].parse().unwrap(), v[3].trim_end_matches(')').parse().unwrap())
        };
        assert!(got <= tol, "{w}");
    }
}

/// Both cuts on: Pro-C 2 with its side chain "Mid Auto" switched to Manual is the product of the
/// two (ours). With Auto (its default) a band narrower than about two octaves gets extra gain:
/// +1.8 dB nearly flat at 2000-5500 Hz (NOTES.md: +5.7 dB peak at 1000-2000, +19 dB at 1000-1000).
#[test]
fn a_band_is_the_two_cuts_as_pro_c_2s_manual_mode() {
    let manual = [(500.0, -48.165), (1000.0, -24.101), (1414.0, -12.310), (2000.0, -3.010), (3000.0, -0.195), (4000.0, -0.333), (5500.0, -2.995), (8000.0, -13.250), (12000.0, -27.433)];
    let auto = [(500.0, -46.557), (1000.0, -22.327), (1414.0, -10.506), (2000.0, -1.190), (3000.0, 1.632), (4000.0, 1.493), (5500.0, -1.175), (8000.0, -11.448), (12000.0, -25.675)];
    let sr = 48000.0;
    let (lo, hi) = (sc::design(false, 2000.0, 24, sr), sc::design(true, 5500.0, 24, sr));
    for ((f, m), (_, a)) in manual.into_iter().zip(auto) {
        let ours = lo.magnitude_db(f, sr) + hi.magnitude_db(f, sr);
        assert!((ours - m).abs() < 0.04, "band 2000-5500 at {f} Hz: ours {ours:.3}, Pro-C 2 (Manual) {m}");
        if (1000.0..=8000.0).contains(&f) {
            assert!((a - ours - 1.8).abs() < 0.1, "band at {f} Hz: Pro-C 2's Auto adds {:.2} dB", a - ours);
        }
    }
}

const SR: f64 = 48000.0;
const TONES: [f64; 12] = [50.0, 100.0, 200.0, 400.0, 700.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 8000.0, 12000.0];

/// scprobe.py's tones.wav: 1 s per tone at -10 dBFS, 0.3 s gaps, 0.5 s of silence at the end.
fn tones() -> Vec<f32> {
    let mut v = Vec::new();
    for f in TONES {
        let a = 10f64.powf(-10.0 / 20.0);
        v.extend((0..SR as usize).map(|i| (a * (2.0 * PI * f * i as f64 / SR).sin()) as f32));
        v.extend(std::iter::repeat_n(0.0f32, (0.3 * SR) as usize));
    }
    v.extend(std::iter::repeat_n(0.0f32, (0.5 * SR) as usize));
    v
}

/// Hann-windowed amplitude of `f` in v[a..b].
fn amp(v: &[f32], f: f64, a: usize, b: usize) -> f64 {
    let n = b - a;
    let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos();
        let t = i as f64 / SR;
        re += v[a + i] as f64 * w * (2.0 * PI * f * t).cos();
        im += v[a + i] as f64 * w * (2.0 * PI * f * t).sin();
        ws += w;
    }
    2.0 * (re * re + im * im).sqrt() / ws
}

/// Gain (dB) per tone, read as scprobe.py reads it.
fn tone_gains(x: &[f32], y: &[f32]) -> Vec<f64> {
    let (len, gap) = (SR as usize, (0.3 * SR) as usize);
    (0..TONES.len())
        .map(|k| {
            let s = k * (len + gap);
            let (a, b) = (s + len - (0.4 * SR) as usize, s + len - (0.02 * SR) as usize);
            20.0 * (amp(y, TONES[k], a, b) / amp(x, TONES[k], a, b)).log10()
        })
        .collect()
}

const PROBE: [(&str, &str); 7] = [("style", "clean"), ("knee", "0"), ("ratio", "4"), ("thr", "-40"), ("attack", "10"), ("release", "200"), ("autogain", "off")];

fn comp(settings: &[(&str, &str)]) -> Comp {
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, &PROBE);
    apply(&mut m, settings);
    m.prepare(SR, 1);
    m
}

#[test]
fn the_detector_hears_through_the_filter_as_pro_c_2s_does() {
    // Pro-C 2 Clean, knee 0, 4:1, threshold -40, attack 10, release 200, Expert mode: the gain of
    // each -10 dBFS tone. What the filter takes off a tone = (gain - gain unfiltered) / 0.75 (the
    // curve's slope at 4:1): compared with ours the same way, which cancels the styles' small
    // calibration difference. The band was rendered with Pro-C 2's Auto on (its default), which
    // adds 1.8 dB to a 2000-5500 band: ours is set 1.8 dB lower to match (HELP says so).
    #[rustfmt::skip]
    let pro_c: [(&str, &[(&str, &str)], [f64; 12]); 5] = [
        ("lc1000", &[("sc_lo", "1000")], [0.066, 0.067, 0.067, 0.066, -11.521, -18.639, -20.760, -20.887, -20.895, -20.891, -21.076, -20.963]),
        ("hc1000", &[("sc_hi", "1000")], [-20.855, -20.864, -20.867, -20.875, -20.713, -18.660, -10.342, -3.291, 0.065, 0.066, 0.063, 0.057]),
        ("lc100", &[("sc_lo", "100")], [-3.253, -18.643, -20.886, -20.904, -20.896, -20.890, -20.896, -20.870, -20.895, -20.898, -20.261, -20.502]),
        ("band 2000-5500", &[("sc_lo", "2000"), ("sc_hi", "5500"), ("thr", "-41.8")], [0.066, 0.067, 0.067, 0.067, 0.067, -4.505, -14.499, -19.994, -22.097, -21.014, -12.381, -1.748]),
        ("lc1000 12 dB", &[("sc_lo", "1000"), ("sc_lo_slope", "12")], [0.066, 0.067, -0.801, -9.021, -15.580, -18.640, -20.310, -20.697, -20.852, -20.882, -20.638, -20.779]),
    ];
    let none_pro_c = [-20.883, -20.891, -20.891, -20.891, -20.891, -20.887, -20.896, -20.893, -20.861, -20.886, -20.259, -20.502];
    let x = tones();
    let none = tone_gains(&x, &run(&mut comp(&[]), &[x.clone()], &[512])[0]);
    for (name, set, pc) in pro_c {
        let g = tone_gains(&x, &run(&mut comp(set), &[x.clone()], &[512])[0]);
        let mut line = format!("{name:15}");
        for k in 0..TONES.len() {
            let (theirs, ours) = ((pc[k] - none_pro_c[k]) / 0.75, (g[k] - none[k]) / 0.75);
            line += &format!(" {:>5}:{theirs:+6.1}/{ours:+6.1}", TONES[k]);
            // where Pro-C 2 compressed the tone (heard over the threshold) and under 5 kHz (above
            // it both detectors read sample peaks of a few samples per cycle)
            if pc[k] < -1.0 && TONES[k] <= 5000.0 {
                assert!((theirs - ours).abs() < 0.5, "{name} at {} Hz: the filter takes {theirs:.2} dB off in Pro-C 2, {ours:.2} in ours", TONES[k]);
            }
        }
        println!("{line}");
    }
}

#[test]
fn the_filter_acts_on_the_key_too() {
    // as Pro-C 2 (External side chain): a 1 kHz pilot at -50 dBFS under the threshold, the key a
    // 100 Hz tone then a 3 kHz tone at -10 dBFS. Pro-C 2, low cut 1000: the pilot gains +0.07 dB
    // while the key is 100 Hz, -20.92 while it is 3 kHz; high cut 1000: -20.90 / +0.06.
    let n = (3.4 * SR) as usize;
    let pilot: Vec<f32> = (0..n).map(|i| (10f64.powf(-2.5) * (2.0 * PI * 1000.0 * i as f64 / SR).sin()) as f32).collect();
    let a = 10f64.powf(-0.5);
    let key: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / SR;
            let f = if (0.2..1.6).contains(&t) { 100.0 } else if (1.8..3.2).contains(&t) { 3000.0 } else { return 0.0 };
            (a * (2.0 * PI * f * t).sin()) as f32
        })
        .collect();
    let read = |set: &[(&str, &str)]| {
        let mut m = comp(set);
        let y = run_keyed(&mut m, &[pilot.clone()], Some(&[key.clone()]), &[512]);
        let g = |a: f64, b: f64| {
            let (i, j) = ((a * SR) as usize, (b * SR) as usize);
            20.0 * (amp(&y[0], 1000.0, i, j) / amp(&pilot, 1000.0, i, j)).log10()
        };
        (g(1.0, 1.5), g(2.6, 3.1))
    };
    let (lo100, lo3k) = read(&[("key", "ext"), ("sc_lo", "1000")]);
    let (hi100, hi3k) = read(&[("key", "ext"), ("sc_hi", "1000")]);
    let (no100, no3k) = read(&[("key", "ext")]);
    assert!(lo100.abs() < 0.1 && lo3k < -19.0, "low cut 1000 on the key: {lo100:.2} / {lo3k:.2} dB");
    assert!(hi3k.abs() < 0.1 && hi100 < -19.0, "high cut 1000 on the key: {hi100:.2} / {hi3k:.2} dB");
    assert!(no100 < -19.0 && no3k < -19.0, "no filter: {no100:.2} / {no3k:.2} dB");
}

#[test]
fn off_is_bit_exact_whatever_the_slopes() {
    let x = vec![signal::programme(SR, 2.0, -3.0)];
    let base = [("thr", "-32"), ("ratio", "4")];
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, &base);
    m.prepare(SR, 1);
    let want = run(&mut m, &x, &[256]);
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, &base);
    apply(&mut m, &[("sc_lo", "10"), ("sc_hi", "20000"), ("sc_lo_slope", "96"), ("sc_hi_slope", "6")]);
    m.prepare(SR, 1);
    assert!(run(&mut m, &x, &[256]) == want, "the filter at its 'off' ends changed the render");
    assert!(m.report()["sc_db"].is_null());
    // and a filter switched on then off again before any audio leaves nothing behind
    let mut m = Comp::new();
    set_defaults(&mut m);
    apply(&mut m, &base);
    m.prepare(SR, 1);
    apply(&mut m, &[("sc_lo", "150"), ("sc_hi", "3000")]);
    apply(&mut m, &[("sc_lo", "10"), ("sc_hi", "20000")]);
    assert!(run(&mut m, &x, &[256]) == want, "on and off before the audio changed the render");
}

#[test]
fn filter_changes_while_compressing_do_not_click() {
    // the signal is DC at -10 dBFS (y / x = the gain, sample by sample), the KEY a loud 80 Hz tone
    // plus a 3 kHz tone 12 dB lower: switching a low cut in or out moves the level the detector
    // reads by ~12 dB. fet's detector follows within a fraction of a ms: without the crossfade the
    // gain would step.
    let n = (2.0 * SR) as usize;
    let at = SR as usize;
    let x = vec![10f32.powf(-0.5); n];
    let key: Vec<f32> = (0..n).map(|i| {
        let t = i as f64 / SR;
        (0.5 * (2.0 * PI * 80.0 * t).sin() + 0.125 * (2.0 * PI * 3000.0 * t).sin()) as f32
    }).collect();
    for style in ["opto", "clean", "fet"] {
        for (from, to) in [(("sc_lo", "10"), ("sc_lo", "1000")), (("sc_lo", "1000"), ("sc_lo", "10")), (("sc_lo", "1000"), ("sc_lo", "4000")), (("sc_lo", "160"), ("sc_lo_slope", "6")), (("sc_hi", "20000"), ("sc_hi", "50"))] {
            let mut m = comp(&[("style", style), ("key", "ext"), ("thr", "-30"), ("ratio", "4"), ("attack", "0.5"), ("release", "500"), from]);
            let k = vec![key.clone()];
            let mut y = x.clone();
            let mut pos = 0;
            while pos < n {
                // blocks end at the change
                let len = if pos < at { 256.min(at - pos) } else { 256.min(n - pos) };
                if pos == at {
                    apply(&mut m, &[to]);
                }
                let mut io = [&mut y[pos..pos + len]];
                m.process_keyed(&mut io, Some(&[&k[0][pos..pos + len]]));
                pos += len;
            }
            let g: Vec<f64> = y.iter().map(|v| 20.0 * (*v as f64 / x[0] as f64).log10()).collect();
            let jumps = |a: usize, b: usize| (a..b).map(|i| (g[i + 1] - g[i]).abs()).fold(0.0, f64::max);
            let jump = jumps(at - 2, at + (0.3 * SR) as usize);
            // fet follows each cycle of a loud 80 Hz key: its own ripple, before and after the change
            let steady = jumps(at - (0.3 * SR) as usize, at - 2).max(jumps(n - (0.3 * SR) as usize, n - 1));
            let moved = (g[n - 1] - g[at - 1]).abs();
            println!("{style:6} {from:?} -> {to:?}: moved {moved:.2} dB, largest step {jump:.3} dB (steady {steady:.3})");
            assert!(moved > 1.0, "{style} {from:?} -> {to:?}: the change has to do something ({moved:.2} dB)");
            assert!(jump < 0.15f64.max(1.25 * steady), "{style} {from:?} -> {to:?}: the gain jumps {jump:.3} dB in one sample (steady {steady:.3})");
        }
    }
}

#[test]
fn the_report_says_what_the_filter_took() {
    // the programme signal's energy is mostly under 1 kHz: a 1 kHz low cut takes most of it
    let x = vec![signal::programme(SR, 2.0, -3.0)];
    let mut m = comp(&[("sc_lo", "1000")]);
    run(&mut m, &x, &[256]);
    let d = m.report()["sc_db"].as_f64().unwrap();
    assert!(d < -6.0, "sc_db {d}");
    let mut m = comp(&[("sc_lo", "40")]);
    run(&mut m, &x, &[256]);
    let d = m.report()["sc_db"].as_f64().unwrap();
    assert!((-0.5..=0.0).contains(&d), "sc_db at 40 Hz {d}");
}
