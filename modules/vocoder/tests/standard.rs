//! The shared module contract. Identical channels give identical output (the noise generator and
//! the tracker are per channel with the same seed), so the default dual-mono check holds.
pult_testkit::standard_tests! {
    module: pult_vocoder::Vocoder::new(),
    // mix 0: the dry signal only, bit-exact
    neutral: [("mix", "0")],
    // a saw chord carrier, consonant noise, part of the carrier's tone kept, formant moved
    active: [("key", "chord"), ("root", "a"), ("octave", "2"), ("chord", "minor"), ("bands", "20"), ("noise", "80"), ("flatten", "70"), ("formant", "-2"), ("mix", "70")],
}
