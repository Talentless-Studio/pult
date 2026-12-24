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
fn render(style: usize, mix: f64) -> Vec<f32> {
    let mut m = pult_distortion::Distortion::new();
    m.set(0, 12.);
    m.set(1, mix);
    m.set(3, style as f64);
    m.prepare(48000., 1);
    let mut x = tone();
    m.process(&mut [&mut x]);
    assert_eq!(m.latency(), 55);
    x
}

#[test]
fn blend_and_folding() {
    let dry = render(0, 0.);
    for style in 0..3 {
        let wet = render(style, 100.);
        let half = render(style, 50.);
        for i in 0..wet.len() {
            assert!((half[i] - 0.5 * (dry[i] + wet[i])).abs() < 1e-6);
        }
        let direct = alias_db(
            &tone()
                .into_iter()
                .map(|x| {
                    let x = x * 10f32.powf(0.6);
                    match style {
                        0 => x.tanh(),
                        1 => (x * (x * x + 0.0004).powf(-0.12)).tanh(),
                        _ => x.sin(),
                    }
                })
                .collect::<Vec<_>>(),
        );
        let alias = alias_db(&wet);
        println!("{style} direct {direct}, wet {alias}");
        assert!(alias < direct - 15.);
    }
}
