pult_testkit::standard_tests! {
    module: pult_delay::Delay::new(),
    // wet off, dry on: exactly the input
    neutral: [("wet", "-60"), ("dry", "on")],
    // two lines with feedback, cross feedback, filters and half width: every path works
    active: [("left", "95"), ("right", "125"), ("feedback", "30"), ("cross", "20"), ("width", "50"), ("hp", "300"), ("lp", "5000"), ("wet", "-6")],
    // the lines have different times on purpose
    dual_mono: false,
}
