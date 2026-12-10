//! Deterministic hosted software identity components and privacy-safe failures.

use gigastt_identity_tools::{
    ProofError,
    commands::python_json,
    software::{cache_action_identity, cgroup_lineage, cgroup_quota_chain, verify_link_rows},
    stage,
};
use serde_json::json;
use std::{fs, path::Path};

#[test]
fn test_root_only_absent_cpu_max() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let leaf = root.join("system.slice/service");
    fs::create_dir_all(&leaf).unwrap();
    fs::write(leaf.join("cpu.max"), "max 100000\n").unwrap();
    fs::write(leaf.parent().unwrap().join("cpu.max"), "400000 100000\n").unwrap();
    assert_eq!(
        cgroup_quota_chain(&leaf, &root).unwrap(),
        ["max 100000", "400000 100000", "root-unlimited"]
    );
    fs::remove_file(leaf.parent().unwrap().join("cpu.max")).unwrap();
    assert!(cgroup_quota_chain(&leaf, &root).is_err());
    fs::write(leaf.parent().unwrap().join("cpu.max"), "invalid 100000").unwrap();
    assert!(cgroup_quota_chain(&leaf, &root).is_err());
}

#[test]
fn test_cpu_root_must_be_verified_cgroup2_mount() {
    let mount = "123 12 0:42 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n";
    let cgroup = "0::/system.slice/service\n";
    let root = Path::new("/sys/fs/cgroup");
    for invalid in [
        mount.replace("cgroup2", "cgroup"),
        mount.replace("0:42 / /sys/fs", "0:42 /container /sys/fs"),
        format!(
            "{mount}{}",
            mount.replace("/sys/fs/cgroup ", "/sys/fs/cgroup/system.slice ")
        ),
    ] {
        assert!(cgroup_lineage(&invalid, cgroup, root).is_err());
    }
    assert_eq!(
        cgroup_lineage(mount, cgroup, root).unwrap(),
        root.join("system.slice/service")
    );
    assert!(cgroup_lineage(mount, "1:cpu:/something\n", root).is_err());
}

#[test]
fn test_stage_error_does_not_include_source_path() {
    let error = stage::<()>(
        "native input",
        Err(std::io::Error::new(std::io::ErrorKind::NotFound, "private/source/path").into()),
    )
    .unwrap_err();
    assert_eq!(
        error,
        ProofError::Mismatch("native input unavailable (FileNotFoundError)".to_owned())
    );
}

#[cfg(unix)]
#[test]
fn test_cache_action_identity_requires_exact_extracted_source() {
    let temp = tempfile::tempdir().unwrap();
    let workspace = temp.path().join("repo/repo");
    fs::create_dir_all(&workspace).unwrap();
    let runner_temp = temp.path().join("_temp");
    fs::create_dir(&runner_temp).unwrap();
    let source = temp.path().join("_actions/Swatinem/rust-cache/v2");
    fs::create_dir_all(source.join("dist")).unwrap();
    fs::write(source.join("action.yml"), "runs: reviewed").unwrap();
    let program = source.join("dist/main.js");
    fs::write(&program, "first").unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(source.join("dist"), fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(source.join("action.yml"), fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o644)).unwrap();
    let initial = cache_action_identity(&workspace, &runner_temp).unwrap();
    // Python reference fixture hash is over the canonical sorted metadata records.
    assert_eq!(
        initial,
        "6b3e4d38e0411a26464daec720ad95cd1b5568376aa767a343621148bde0e1f7"
    );
    fs::write(&program, "second").unwrap();
    assert_ne!(
        initial,
        cache_action_identity(&workspace, &runner_temp).unwrap()
    );
    fs::remove_file(&program).unwrap();
    std::os::unix::fs::symlink(source.join("action.yml"), &program).unwrap();
    assert!(cache_action_identity(&workspace, &runner_temp).is_err());
    fs::remove_file(&program).unwrap();
    fs::remove_file(source.join("action.yml")).unwrap();
    assert!(cache_action_identity(&workspace, &runner_temp).is_err());
}

#[test]
fn test_link_receipts_must_attest_exact_native_path() {
    let row = json!({"reason":"build-script-executed",
        "package_id":"registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15",
        "linked_paths":["native=/checked/cache"],"linked_libs":["stdc++","static=onnxruntime"]});
    let path = Path::new("/checked/cache/libonnxruntime.a");
    verify_link_rows(&row.to_string(), path).unwrap();
    let mut invalid = row.clone();
    invalid["linked_paths"] = json!(["native=/other"]);
    assert!(verify_link_rows(&invalid.to_string(), path).is_err());
    assert!(verify_link_rows(&format!("{row}\n{row}"), path).is_err());
}

#[test]
fn test_python_json_encoding_for_hashes() {
    let value = json!({"text":"é😀\u{7f} \"quote\" \\", "a":[1,true,"x:y,z"]});
    assert_eq!(
        python_json(&value, true).unwrap(),
        r#"{"a":[1,true,"x:y,z"],"text":"\u00e9\ud83d\ude00\u007f \"quote\" \\"}"#
    );
    assert_eq!(
        python_json(&value, false).unwrap(),
        r#"{"a": [1, true, "x:y,z"], "text": "\u00e9\ud83d\ude00\u007f \"quote\" \\"}"#
    );
}

#[test]
fn test_cargo_injected_environment_requires_physical_path() {
    let mut context = gigastt_identity_tools::commands::Context::current().unwrap();
    context.environment.clear();
    for (key, value) in [
        ("GITHUB_ACTIONS", "true"),
        ("RUNNER_OS", "Linux"),
        ("RUNNER_ARCH", "X64"),
        ("ImageOS", "ubuntu24"),
        ("ImageVersion", "version"),
        ("CARGO", "/path/to/cargo"),
    ] {
        context.environment.insert(key.to_owned(), value.to_owned());
    }
    let error = gigastt_identity_tools::software::software_identity(
        &context,
        gigastt_identity_tools::Role::Bench,
        false,
    )
    .unwrap_err();
    assert_eq!(
        error,
        ProofError::Mismatch("hosted environment: custom build environment".to_owned())
    );
}
