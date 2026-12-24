pult_testkit::standard_tests! {
    module: pult_excite::Excite::new(),
    // mix at its minimum: the dry signal, delayed by the latency, untouched
    neutral: [("mix", "-60")],
    // the Aphex at AX Mix 6 with 6 dB more drive: +5 dB at the top, harmonics clearly there
    active: [("mix", "-3.46"), ("drive", "6")],
}
