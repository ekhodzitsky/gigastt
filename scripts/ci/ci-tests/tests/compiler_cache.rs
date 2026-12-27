//! Exercise the real CI wrapper with fake compiler and cache executables.
use gigastt_ci_tests::support::{executable, read};
use std::process::Command;

fn router() -> impl Fn(&str, &str, &str, &str) -> String {
    let temp = tempfile::tempdir().unwrap();
    let script = read("scripts/ci/with-registry-cache.sh");
    let wrapper = script.split_once("<<'WRAPPER'\n").unwrap().1;
    executable(
        &temp.path().join("registry-rustc"),
        wrapper.split_once("\nWRAPPER").unwrap().0,
    );
    executable(
        &temp.path().join("sccache"),
        "#!/bin/bash\nprintf 'cache:%s:%s' \"$SCCACHE_BASEDIRS\" \"$SCCACHE_BASEDIRS_VERBATIM_ENV_DEPS\"",
    );
    move |package, version, directory, out| {
        let result = Command::new(temp.path().join("registry-rustc"))
            .env_remove("SCCACHE_BASEDIRS")
            .env_remove("SCCACHE_BASEDIRS_VERBATIM_ENV_DEPS")
            .env("CARGO_HOME", "/cargo")
            .env("CARGO_PKG_NAME", package)
            .env("CARGO_PKG_VERSION", version)
            .env("CARGO_MANIFEST_DIR", directory)
            .env("OUT_DIR", out)
            .args(["printf", "direct"])
            .output()
            .unwrap();
        assert!(result.status.success());
        String::from_utf8(result.stdout).unwrap()
    }
}

#[test]
fn test_generated_sources_only_normalize_reviewed_registry_build_roots() {
    let route = router();
    for (name, version) in [
        ("tract-linalg", "0.23.8"),
        ("serde", "1.0.230"),
        ("serde_core", "1.0.230"),
        ("serde_json", "1.0.157"),
        ("thiserror", "2.0.21"),
    ] {
        let directory = format!("/cargo/registry/src/index/{name}-{version}");
        let out = format!("/role/sha/release/build/{name}-123/out");
        assert_eq!(
            route(name, version, &directory, &out),
            "cache:/role/sha:CARGO_MANIFEST_DIR,CARGO_MANIFEST_PATH"
        );
        assert_eq!(route(name, "9.0.0", &directory, &out), "cache::");
        assert_eq!(route(name, version, &directory, ""), "cache::");
        assert_eq!(route(name, version, "/project", &out), "direct");
    }
}

#[test]
fn test_unreviewed_native_builds_keep_exact_paths() {
    let route = router();
    let out = "/role/sha/release/build/ort-sys-123/out";
    assert_eq!(
        route(
            "ort-sys",
            "2.0.0-rc.15",
            "/cargo/registry/src/index/ort-sys",
            out
        ),
        "cache::"
    );
    assert_eq!(route("gigastt-core", "2.24.0", "/project", out), "direct");
}
