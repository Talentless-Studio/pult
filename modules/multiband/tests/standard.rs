pult_testkit::standard_tests! {
 module: pult_multiband::Multiband::new(),
 neutral: [("lower","710"),("upper","1800")],
 active: [("low.range","3"),("mid.range","6"),("high.gain","-2"),("mid.thr","-32")],
}
