pult_testkit::standard_tests! {
    module: pult_shift::Shift::new(),
    // pitch 0 and formant 0: every grain lands on its own mark, the output is the delayed input
    neutral: [("pitch", "0"), ("formant", "0")],
    // a fifth up with the formant moved down: both the grain rate and the grain reading work
    active: [("pitch", "7"), ("formant", "-3")],
}
