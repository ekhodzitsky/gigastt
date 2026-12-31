//! Exact compiler environment, injected source and Cargo artifact identity.
use super::*;

#[test]
fn test_compiler_runtime_flags_precedence_and_delimiter() {
    let archive = Path::new("/xcode/runtime/libclang_rt.osx.a");
    let suffix = "\x1f-C\x1flink-arg=/xcode/runtime/libclang_rt.osx.a";
    assert_eq!(
        encoded_flags(Some("-C\x1fopt-level=3"), "-D warnings", archive).unwrap(),
        format!("-C\x1fopt-level=3{suffix}")
    );
    assert_eq!(
        encoded_flags(Some(""), "-D warnings", archive).unwrap(),
        &suffix[1..]
    );
    assert_eq!(
        encoded_flags(None, "-D warnings", archive).unwrap(),
        format!("-D\x1fwarnings{suffix}")
    );
    assert!(encoded_flags(None, "", Path::new("/bad\npath")).is_err());
}

fn fixture_artifact(tree: &Path, root: &Path) -> Value {
    json!({"reason":"compiler-artifact","manifest_path":tree.join(MANIFEST),
        "target":{"src_path":tree.join(LIB_SOURCE)},"executable":root.join("test"),
        "profile":{"test":true},"fresh":false})
}

#[test]
fn test_gate_passes_compiler_runtime_to_both_revisions() {
    let root = Path::new("/repo");
    let flags = encoded_flags(None, "", Path::new("/Xcode SDK/libclang_rt.osx.a")).unwrap();
    for arm in ["base", "candidate"] {
        let tree = root.join(arm);
        let command = build_command(&BuildSpec {
            root,
            tree: &tree,
            temp: root,
            output: root,
            arm,
            revision: "fixture",
            harness: b"harness",
            mode: BuildMode::Gate { flags: &flags },
        });
        assert_eq!(command.get_current_dir(), Some(root));
        assert!(command.get_envs().any(|(key, value)| {
            key == "CARGO_ENCODED_RUSTFLAGS" && value == Some(flags.as_ref())
        }));
    }
}

#[test]
fn test_matching_fresh_pilot_artifact_and_exact_overlay() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let tree = root.join("detached");
    let bridge = tree.join(BRIDGE);
    fs::create_dir_all(bridge.parent().unwrap()).unwrap();
    fs::write(&bridge, b"bridge").unwrap();
    fs::write(tree.join(MANIFEST), b"manifest").unwrap();
    fs::write(tree.join(LIB_SOURCE), b"library").unwrap();
    let spec = BuildSpec {
        root: &root,
        tree: &tree,
        temp: &root,
        output: &root,
        arm: "base",
        revision: "fixture",
        harness: b"harness",
        mode: BuildMode::Pilot {
            flags: "-C\x1fopt-level=3",
        },
    };
    inject(&spec).unwrap();
    let (name, overlay) = spec.mode.overlay();
    assert_eq!(
        fs::read_to_string(bridge).unwrap(),
        format!("bridge{overlay}")
    );
    assert_eq!(
        fs::read(tree.join(BRIDGE).with_file_name(name)).unwrap(),
        b"harness"
    );
    assert!(inject(&spec).is_err());
    assert_artifact_checks(&spec, &tree, &root);
}

fn assert_artifact_checks(spec: &BuildSpec<'_>, tree: &Path, root: &Path) {
    let mut artifact = fixture_artifact(tree, root);

    assert_eq!(check_artifact(spec, &[artifact.clone()]).unwrap(), artifact);
    artifact["fresh"] = json!(true);
    assert!(check_artifact(spec, &[artifact.clone()]).is_err());
    artifact["fresh"] = json!(false);
    artifact["target"]["src_path"] = json!(root.join("wrong.rs"));
    assert!(check_artifact(spec, &[artifact]).is_err());
}
