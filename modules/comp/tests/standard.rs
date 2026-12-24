pult_testkit::standard_tests! {
    module: pult_comp::Comp::new(),
    // ratio 1 (the curve is flat), no make-up: nothing may change
    neutral: [("ratio", "1"), ("makeup", "0")],
    // the main chain's opto setting 10 dB lower: several dB of compression on the programme
    active: [("thr", "-32"), ("ratio", "4")],
}
