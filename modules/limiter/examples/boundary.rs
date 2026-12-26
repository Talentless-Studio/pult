//! A block-size check with a deliberately broken host for comparison.
//! cargo run --locked --release -p pult-limiter --example boundary
use pult_core::Module;
use pult_limiter::Limiter;
use pult_testkit::{apply, set_defaults};

const SPLIT: usize = 480;

fn render(input: &[f32], block: usize, reset_between_blocks: bool) -> (Vec<f32>, usize) {
    let mut limiter = Limiter::new();
    set_defaults(&mut limiter);
    apply(&mut limiter, &[("gain", "12"), ("ceiling", "-1")]);
    limiter.prepare(48_000.0, 1);
    let mut output = input.to_vec();
    for (n, samples) in output.chunks_mut(block).enumerate() {
        if reset_between_blocks && n != 0 {
            // Negative control. A host should preserve the limiter's state between callbacks.
            limiter.reset();
        }
        limiter.process(&mut [samples]);
    }
    (output, limiter.latency())
}

fn differences(reference: &[f32], other: &[f32]) -> Vec<usize> {
    assert_eq!(reference.len(), other.len());
    reference
        .iter()
        .zip(other)
        .enumerate()
        .filter_map(|(index, (a, b))| (a != b).then_some(index))
        .collect()
}

fn report(block: &str, diff: &[usize]) {
    let first = diff
        .first()
        .map_or_else(|| "-".to_owned(), usize::to_string);
    println!("{block:>5}     {:>15}    {first}", diff.len());
}

fn compare_blocks() {
    // The impulse arrives in the last sample of the first 10 ms block.
    let mut input = vec![0.0; 4 * SPLIT + 17];
    input[SPLIT - 1] = 0.75;
    let (reference, delay) = render(&input, input.len(), false);
    assert!(reference.iter().all(|sample| sample.is_finite()));
    assert!(reference.iter().any(|sample| sample.abs() > 0.1));

    println!("48 kHz mono, impulse at sample {} (zero-based)", SPLIT - 1);
    println!("Reported delay is {delay} samples");
    println!("block     changed samples    first difference");
    for block in [1, 64, SPLIT, 1024] {
        let (output, _) = render(&input, block, false);
        let diff = differences(&reference, &output);
        report(&block.to_string(), &diff);
        assert!(
            diff.is_empty(),
            "a normal block boundary changed the output"
        );
    }

    let (broken, _) = render(&input, SPLIT, true);
    let diff = differences(&reference, &broken);
    report("reset", &diff);
    assert_eq!(
        diff,
        [SPLIT - 1 + delay],
        "the delayed impulse should be missing"
    );
    assert_eq!(broken[diff[0]], 0.0);
}

fn main() {
    compare_blocks();
}

#[test]
fn an_impulse_survives_reblocking_but_not_a_reset() {
    compare_blocks();
}
