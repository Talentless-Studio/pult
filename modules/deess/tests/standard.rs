pult_testkit::standard_tests! {
    module: pult_deess::Deess::new(),
    // range 0: nothing may change (the split sums back to the input bit for bit)
    neutral: [("range", "0")],
    // a low threshold and a band that takes in the programme's 5 kHz bursts
    active: [("thr", "-40"), ("range", "12"), ("lo", "4000")],
}
