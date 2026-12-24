// The module contract with the detector filter on: a band (low cut 150 Hz, high cut 5500 Hz at
// odd and steep slopes) on the opto style, linked stereo.
pult_testkit::standard_tests! {
    module: pult_comp::Comp::new(),
    neutral: [("ratio", "1"), ("makeup", "0"), ("sc_lo", "150"), ("sc_hi", "5500")],
    active: [("thr", "-30"), ("ratio", "4"), ("attack", "5"), ("release", "120"), ("sc_lo", "150"), ("sc_lo_slope", "18"), ("sc_hi", "5500"), ("sc_hi_slope", "96")],
}
