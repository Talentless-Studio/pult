pult_testkit::standard_tests! {
    module: pult_transient::Transient::new(),
    // nothing to shape, unity output: a pure pass-through (bit-exact)
    neutral: [("attack", "0"), ("sustain", "0"), ("gain", "0"), ("mix", "100")],
    // punchier hits and shorter tails: works on every onset of the test programme
    active: [("attack", "8"), ("sustain", "-10")],
}
