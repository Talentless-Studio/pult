// The module contract with a band hold on (the voice chain's dynamic bell held 300 ms, a low
// shelf on the boom held 150 ms): block size, rates, reset, allocation, report.
pult_testkit::standard_tests! {
    module: pult_eq::Eq::new(),
    neutral: [("out", "0")],
    active: [
        ("b1.on", "1"), ("b1.shape", "lowcut"), ("b1.freq", "80"), ("b1.slope", "24"),
        ("b2.on", "1"), ("b2.freq", "120"), ("b2.dyn", "1"), ("b2.range", "-6"), ("b2.hold", "300"),
        ("b3.on", "1"), ("b3.shape", "lowshelf"), ("b3.freq", "200"), ("b3.dyn", "1"), ("b3.range", "-4"), ("b3.auto", "0"), ("b3.thr", "-30"), ("b3.hold", "150"),
    ],
}
