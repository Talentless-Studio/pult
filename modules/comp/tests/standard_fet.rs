// The module contract at the fet style's settings (the CLA-76 chain setting a little hotter).
// Neutral stays opto at ratio 1: fet and la2a colour the signal on purpose.
pult_testkit::standard_tests! {
    module: pult_comp::Comp::new(),
    neutral: [("ratio", "1"), ("makeup", "0")],
    active: [("style", "fet"), ("thr", "-30"), ("ratio", "5.9"), ("knee", "4.7"), ("attack", "0.5"), ("release", "500"), ("makeup", "-2")],
}
