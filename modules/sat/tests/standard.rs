pult_testkit::standard_tests! {
    module: pult_sat::Sat::new(),
    // mix 0: the dry signal, delayed by the oversampler's latency, untouched
    neutral: [("mix", "0")],
    // tube at Saturn's 50 %, all wet: saturating most of the programme
    active: [("style", "tube"), ("drive", "11.6"), ("mix", "100"), ("wet", "0")],
}
