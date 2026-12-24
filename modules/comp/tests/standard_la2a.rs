// The module contract at the la2a style's settings (the CLA-2A chain setting a little hotter).
pult_testkit::standard_tests! {
    module: pult_comp::Comp::new(),
    neutral: [("ratio", "1"), ("makeup", "0")],
    active: [("style", "la2a"), ("thr", "-40"), ("ratio", "4"), ("knee", "6.5"), ("makeup", "8.4")],
}
