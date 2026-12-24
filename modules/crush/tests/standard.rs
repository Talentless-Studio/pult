pult_testkit::standard_tests! {
    module: pult_crush::Crush::new(),
    // rate and bits at the top of their ranges: off (the defaults)
    neutral: [("rate", "48000"), ("bits", "24")],
    // a hold at 4 kHz, 8 bits, the low-pass an octave above the rate, part dry
    active: [("rate", "4000"), ("bits", "8"), ("smooth", "60"), ("mix", "70")],
}
