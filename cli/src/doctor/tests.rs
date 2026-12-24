use super::*;

fn noise(sr: usize) -> Vec<f32> {
    let mut seed = 1u32;
    (0..sr)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) / i32::MAX as f32 * 0.2
        })
        .collect()
}
fn scan(ch: Vec<Vec<f32>>, sr: usize) -> Vec<Value> {
    diagnose(&Audio { ch, sr: sr as u32 })["findings"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn stereo_and_clipping() {
    let sr = 48000;
    let mut x = noise(sr);
    x.extend(noise(sr));
    let mut y = x.clone();
    for v in &mut y[sr..] {
        *v = -*v;
    }
    let f = scan(vec![x.clone(), y], sr);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0]["kind"], "mono_cancellation");
    assert_eq!(f[0]["start_s"], 1.);
    assert_eq!(f[0]["metrics"]["loss_db"], 160.);
    assert_eq!(f[0]["confidence"], "high");
    x[sr - 2..sr + 3].fill(-0.89);
    x[sr + 10] = 1.1;
    let f = scan(vec![x], sr);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0]["metrics"]["flat_runs"], 1);
    assert_eq!(f[0]["metrics"]["first_frame"], sr - 2);
    assert_eq!(f[0]["metrics"]["over_samples"], 1);
}

#[test]
fn sustained_note_silence_and_ring_over_noise() {
    for sr in [44100, 48000, 96000] {
        let tone: Vec<_> = (0..sr)
            .map(|i| 0.1 * (std::f64::consts::TAU * 2000. * i as f64 / sr as f64).sin() as f32)
            .collect();
        assert!(scan(vec![tone.clone()], sr).is_empty());
        assert!(scan(vec![vec![0.; sr]], sr).is_empty());
        let mut x = noise(sr);
        // Add sharp peaks to keep the control dynamic.
        for v in x.iter_mut().step_by(sr / 5) {
            *v = 0.7;
        }
        assert!(scan(vec![x.clone()], sr).is_empty());
        for (v, t) in x.iter_mut().zip(tone) {
            *v += t;
        }
        let f = scan(vec![x], sr);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0]["kind"], "possible_resonance");
        assert_eq!(f[0]["metrics"]["hz"], 2000.);
    }
}

#[test]
fn dense_limited_texture_and_dynamic_control() {
    let sr = 48000;
    let x = noise(sr);
    let limited = x.iter().map(|x| 0.3 * (x * 20.).tanh()).collect();
    let f = scan(vec![limited], sr);
    assert_eq!(f.len(), 1);
    assert_eq!(f[0]["kind"], "possible_overcompression");
    assert_eq!(f[0]["confidence"], "low");
    let dynamic = x
        .iter()
        .enumerate()
        .map(|(i, x)| x * (i as f32 / sr as f32))
        .collect();
    assert!(scan(vec![dynamic], sr).is_empty());
}

#[test]
fn breakbeat_with_and_without_attack() {
    let sr = 48000;
    for flattened in [false, true] {
        let mut x = noise(sr);
        for (i, v) in x.iter_mut().enumerate() {
            let ms = i / 48 % 250;
            *v *= match ms {
                50..=69 if !flattened => 3.,
                50..=149 => 1.,
                _ => 0.1,
            };
        }
        let f = scan(vec![x], sr);
        assert_eq!(f.len(), flattened as usize);
        if flattened {
            assert_eq!(f[0]["kind"], "possible_attack_loss");
            assert_eq!(f[0]["metrics"]["flat_onsets"], 4);
        }
    }
}
