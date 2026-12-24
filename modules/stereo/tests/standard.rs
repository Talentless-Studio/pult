pult_testkit::standard_tests! {
    module: pult_stereo::Stereo::new(),
    // the defaults: the matrix is [[1, 0], [0, 1]] and nothing else runs
    neutral: [("mid", "0"), ("side", "0"), ("width", "100")],
    // every stage at work: gains, width, the side cut, balance (listen stays stereo)
    active: [("mid", "-2"), ("side", "3"), ("width", "130"), ("side_cut", "150"), ("balance", "10")],
    // the two channels differ on purpose (balance, the side is their difference)
    dual_mono: false,
}
