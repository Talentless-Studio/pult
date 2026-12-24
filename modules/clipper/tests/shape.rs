use pult_core::Module;
use std::f64::consts::TAU;

fn tone() -> Vec<f32> {
    (0..5280)
        .map(|i| (0.8 * (TAU * 7. * i as f64 / 48.).sin()) as f32)
        .collect()
}

// 7 kHz at 48 kHz. Only 7 and 21 kHz are in-band harmonics. Sum all remaining bins.
fn alias_db(samples: &[f32]) -> f64 {
    let magnitude = |k: f64| {
        let (mut a, mut b) = (0., 0.);
        for (i, &x) in samples[480..].iter().enumerate() {
            let (s, c) = (TAU * k * i as f64 / 48.).sin_cos();
            a += x as f64 * s;
            b += x as f64 * c;
        }
        a.hypot(b)
    };
    let residual = (1..24)
        .filter(|&k| k != 7 && k != 21)
        .map(|k| magnitude(k as f64).powi(2))
        .sum::<f64>();
    10. * (residual / magnitude(7.).powi(2)).log10()
}
fn render(soft: f64) -> Vec<f32> {
    let mut m = pult_clipper::Clipper::new();
    m.set(1, -6.);
    m.set(2, soft);
    m.prepare(48000., 1);
    let mut x = tone();
    m.process(&mut [&mut x]);
    assert_eq!(m.latency(), 55);
    assert!(x.iter().all(|s| s.abs() <= 10f32.powf(-0.3)));
    x
}

#[test]
fn ceiling_and_folding() {
    let limit = 10f32.powf(-0.3);
    let direct = alias_db(
        &tone()
            .into_iter()
            .map(|x| x.clamp(-limit, limit))
            .collect::<Vec<_>>(),
    );
    let hard = alias_db(&render(0.));
    let soft = alias_db(&render(100.));
    println!("direct {direct}, hard {hard}, soft {soft}");
    assert!(hard < direct - 3.);
    assert!(soft < hard - 10.);
}

#[test]
fn static_curve_and_high_rate_alignment() {
    for (soft, expected) in [
        (0., 1.),
        (50., 0.5 + 0.5 * 1f64.tanh()),
        (100., 1f64.tanh()),
    ] {
        let mut m = pult_clipper::Clipper::new();
        m.set(2, soft);
        m.prepare(96000., 1);
        assert_eq!(m.latency(), 110);
        let mut x = vec![1.; 1024];
        m.process(&mut [&mut x]);
        assert!((x[900] as f64 - expected).abs() < 1e-4);
    }
}
