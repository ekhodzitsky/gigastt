use super::*;

#[test]
fn test_qualified_profile_and_original_compiler_flags() {
    let source = crate::test_support::root().join("crates/gigastt-core/src/inference/v4/frontend");
    let profile = Profile::load(&source).unwrap();
    assert_eq!(profile.wheel.bytes, 195270338);
    assert_eq!(
        profile.wheel.sha256,
        "8b4b731a5652258d84e10dd9c28d68d391e5a81a97a482348f602649837611da"
    );
    assert_eq!(
        profile.shim.sha256,
        "fb2adc8509ba1a614566d1b42278cd61f389b99b8c28eb6a13dd7857cd37409e"
    );
    let directory = Path::new("runtime");
    let args = arguments(&source, directory, &profile);
    assert_eq!(args[0], "-std=c11");
    assert_eq!(
        args[8],
        "-Wl,-z,defs,-z,now,--no-as-needed,--disable-new-dtags,--build-id=none,-soname,libgigastt_v4_mkl.so"
    );
    assert_eq!(args[9], "-Wl,-rpath,$ORIGIN");
    for (arg, pin) in args[12..24].iter().zip(&profile.libraries) {
        assert_eq!(arg, &OsString::from(format!("-l:{}", pin.file)));
    }
    assert_eq!(
        args[24..28],
        ["-lm", "-ldl", "-pthread", "-o"].map(OsString::from)
    );
    assert_eq!(
        args[28],
        directory.join(&profile.shim.file).into_os_string()
    );
}
