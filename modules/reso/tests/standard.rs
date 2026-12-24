pult_testkit::standard_tests! {
    module: pult_reso::Reso::new(),
    // mix 0: the untouched signal, delayed by the latency
    neutral: [("mix", "0")],
    // clearly at work on the programme signal
    active: [("depth", "8")],
}
