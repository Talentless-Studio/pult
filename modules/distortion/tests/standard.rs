pult_testkit::standard_tests! {
    module: pult_distortion::Distortion::new(),
    neutral: [("drive", "0")],
    active: [("drive", "15"), ("mix", "40"), ("style", "grit")],
}
