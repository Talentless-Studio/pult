pult_testkit::standard_tests! {
    module: pult_clipper::Clipper::new(),
    neutral: [("drive", "0")],
    active: [("drive", "9"), ("ceiling", "-3"), ("soft", "35")],
}
