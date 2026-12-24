use pult_core::Module;
use pult_multiband::Multiband;
use std::f64::consts::TAU;

fn setup(settings: &[(&str, f64)], channels: usize) -> Multiband {
    let mut m = Multiband::new();
    let specs = m.params();
    for &(id, v) in settings {
        let i = specs.iter().position(|s| s.id == id).unwrap();
        m.set(i, specs[i].quantize(v));
    }
    m.prepare(48000., channels);
    assert_eq!(m.latency(), 959);
    m
}
fn tone(hz: f64) -> Vec<f32> {
    (0..48000)
        .map(|i| (0.5 * (TAU * hz * i as f64 / 48000.).sin()) as f32)
        .collect()
}

#[test]
fn split_phase_and_modulation() {
    for (hz, id) in [(200., "low.gain"), (3000., "high.gain")] {
        let mut m = setup(&[(id, -6.)], 1);
        let x = tone(hz);
        let mut y = x.clone();
        m.process(&mut [&mut y]);
        let y = &y[24000 + m.latency()..43200 + m.latency()];
        let x = &x[24000..43200];
        let gain =
            y.iter().zip(x).map(|(&y, &x)| (y * x) as f64).sum::<f64>() / (x.len() as f64 * 0.125);
        let error = (y
            .iter()
            .zip(x)
            .map(|(&y, &x)| (y as f64 - gain * x as f64).powi(2))
            .sum::<f64>()
            / (x.len() as f64 * 0.125))
            .sqrt();
        eprintln!("{hz} Hz: gain {gain}, residual {} dB", 20. * error.log10());
        assert!((gain - 0.75).abs() < 0.015);
        assert!(error < 0.002);
    }
}

#[test]
fn all_bands_detect_selectively_and_preserve_stereo() {
    for (hz, name) in [(50., "low"), (1000., "mid"), (10000., "high")] {
        let mut m = setup(
            &[("low.range", 3.), ("mid.range", 3.), ("high.range", 3.)],
            2,
        );
        let mut l = tone(hz);
        let mut r: Vec<_> = l.iter().map(|v| -0.25 * v).collect();
        m.process(&mut [&mut l, &mut r]);
        assert!(r.iter().zip(&l).all(|(&r, &l)| (r + 0.25 * l).abs() < 1e-7));
        let report = m.report();
        for band in ["low", "mid", "high"] {
            let reduction = report[band]["mean_db"].as_f64().unwrap();
            if band == name {
                assert!((2.85..=3.).contains(&reduction), "{report}");
            } else {
                assert!(reduction < 0.1, "{report}");
            }
        }
    }
}

#[test]
fn impulse_ringing_is_bounded() {
    let mut m = setup(&[("mid.gain", -3.)], 1);
    for phase in [0, 60, 120, 180] {
        m.reset();
        let mut x = vec![0.; 5000];
        x[1200 + phase] = 1.;
        m.process(&mut [&mut x]);
        let center = 1200 + phase + m.latency();
        assert!(x[center] > 0.94);
        x[center] = 0.;
        let peak = x.iter().map(|v| v.abs()).fold(0., f32::max);
        eprintln!("phase {phase}: sidelobe {} dB", 20. * peak.log10());
        assert!(peak < 0.05);
        assert!(x[..center - 960]
            .iter()
            .chain(&x[center + 960..])
            .all(|&x| x == 0.));
    }
}

#[test]
fn moving_crossovers_leave_equal_gains_alone() {
    let mut m = setup(
        &[("low.gain", -3.), ("mid.gain", -3.), ("high.gain", -3.)],
        1,
    );
    let x = tone(285.);
    let mut y = x.clone();
    for (i, block) in y.chunks_mut(473).enumerate() {
        m.set(0, if i % 2 == 0 { 80. } else { 800. });
        m.set(1, if i % 2 == 0 { 16000. } else { 1200. });
        m.process(&mut [block]);
    }
    let gain = 10f32.powf(-3. / 20.);
    for (&input, &output) in x.iter().zip(&y[m.latency()..]) {
        assert!((gain * input - output).abs() < 1e-7);
    }
}

#[test]
fn histogram_cannot_exceed_measured_cut() {
    let mut m = setup(
        &[("mid.thr", -40.), ("mid.range", 3.), ("mid.attack", 1.)],
        1,
    );
    m.process(&mut [&mut tone(1000.)]);
    let report = m.report();
    let mid = &report["mid"];
    assert_eq!(mid["max_db"], 3.);
    for field in ["median_db", "p95_db"] {
        assert!(mid[field].as_f64().unwrap() <= 3.);
    }
}
