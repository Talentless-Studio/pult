pult_testkit::standard_tests! {
    module: pult_gate::Gate::new(),
    // no range: nothing may change, whatever the detector does
    neutral: [("range", "0")],
    // a gate high in the programme: closes in its pauses and quiet syllable edges, 12 dB deep
    active: [("thr", "-20"), ("range", "12")],
}
