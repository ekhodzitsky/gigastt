use super::sources_hash;
use std::fs;

#[test]
fn test_sources_hash_binds_workspace_and_nested_tool_sources() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let workspace = root.path().join("scripts");
    fs::create_dir_all(workspace.join("benchmarks/quality-tools/src/stitch"))?;
    let files = [
        ("Cargo.lock", "lock"),
        ("Cargo.toml", "workspace"),
        ("benchmarks/quality-tools/Cargo.toml", "package"),
        ("benchmarks/quality-tools/src/lib.rs", "library"),
        ("benchmarks/quality-tools/src/stitch/mod.rs", "nested"),
    ];
    for (path, contents) in files.iter().rev() {
        fs::write(workspace.join(path), contents)?;
    }
    // Independent SHA-256 of sorted workspace paths, NUL, lowercase file hashes and LF.
    let original = sources_hash(root.path())?;
    assert_eq!(
        original,
        "5a35ff364006e89857dd30cf1f89f0d037d5079600d1b41b554f4043695ccb6b"
    );
    for (path, contents) in files {
        fs::write(workspace.join(path), "changed")?;
        assert_ne!(sources_hash(root.path())?, original, "{path}");
        fs::write(workspace.join(path), contents)?;
    }
    fs::remove_file(workspace.join("Cargo.lock"))?;
    assert!(sources_hash(root.path()).is_err());
    Ok(())
}
