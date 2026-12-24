pult_testkit::standard_tests! {
    module: pult_eq::Eq::new(),
    // every band off (the default): nothing may change
    neutral: [("out", "0")],
    // the main vocal chain: low cut, a dynamic bell on the boom (auto threshold), a presence shelf
    active: [
        ("b1.on", "1"), ("b1.shape", "lowcut"), ("b1.freq", "80"), ("b1.slope", "24"),
        ("b2.on", "1"), ("b2.freq", "120"), ("b2.dyn", "1"), ("b2.range", "-6"),
        ("b6.on", "1"), ("b6.shape", "highshelf"), ("b6.freq", "4500"), ("b6.gain", "3"),
    ],
}
