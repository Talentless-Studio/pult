pult_testkit::standard_tests! {
    module: pult_chorus::Chorus::new(),
    // mix 0: exactly the dry
    neutral: [("mix", "0")],
    // three voices, a fast deep swing, feedback, part width, more wet than dry: every path works
    active: [("voices", "3"), ("rate", "1.5"), ("depth", "3"), ("delay", "10"), ("feedback", "40"), ("width", "70"), ("mix", "60")],
    // the two sides' voices move differently on purpose (width)
    dual_mono: false,
}
