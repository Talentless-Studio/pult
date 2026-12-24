pult_testkit::standard_tests! {
    module: pult_limiter::Limiter::new(),
    // unity gain, ceiling at full scale: below 0 dBTP nothing may change
    neutral: [("gain", "0"), ("ceiling", "0")],
    // 12 dB into a -1 dBTP ceiling: limiting most of the programme
    active: [("gain", "12"), ("ceiling", "-1")],
}
