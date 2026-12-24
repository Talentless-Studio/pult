//! The shared module contract. The reverb treats the channels differently on purpose (two
//! uncorrelated tails), so `dual_mono: false`; with one channel it gives the left tail (tested in
//! tests/reverb.rs).
pult_testkit::standard_tests! {
    module: pult_reverb::Reverb::new(),
    neutral: [("mix", "0")],
    active: [("mix", "40"), ("decay", "1.2"), ("distance", "20"), ("bright", "-40"), ("lowcut", "120"), ("highcut", "9000"), ("duck", "6")],
    dual_mono: false,
}
