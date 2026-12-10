//! Cache keys bind only to RNNT pins; invalid caches invoke the pinned downloader.
use super::*;

fn fixture() -> (tempfile::TempDir, Pins) {
    let root = tempfile::tempdir().unwrap();
    let pins = (0..4)
        .map(|i| (format!("model{i}"), crate::hex(&Sha256::digest([i]))))
        .collect();
    (root, pins)
}

fn fill(path: &Path, pins: &Pins) -> Result<()> {
    fs::create_dir_all(path)?;
    for (i, name) in pins.keys().enumerate() {
        fs::write(path.join(name), [i as u8])?;
    }
    Ok(())
}

#[test]
fn valid_and_partial_cache_paths() {
    let (root, pins) = fixture();
    let models = root.path().join("models");
    assert!(provision_with(&models, &pins, |_| Ok(())).is_err());
    provision_with(&models, &pins, |path| fill(path, &pins)).unwrap();
    provision_with(&models, &pins, |_| {
        panic!("valid cache should not download")
    })
    .unwrap();
    fs::write(models.join("model0"), b"corrupt").unwrap();
    assert!(provision_with(&models, &pins, |_| Ok(())).is_err());
    fs::write(models.join("model0"), [0]).unwrap();
    fs::write(models.join("manifest.toml"), b"").unwrap();
    assert!(
        provision_with(&models, &pins, |_| anyhow::bail!(
            "legacy validator rejected manifest"
        ))
        .is_err()
    );
}

#[test]
fn cache_key_changes_with_pins() {
    let (_, mut pins) = fixture();
    let original = cache_key(&pins).unwrap();
    pins.insert("model0".into(), "0".repeat(64));
    assert_ne!(cache_key(&pins).unwrap(), original);
}

#[test]
fn workflow_cache_is_exact_and_pins_are_valid() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let pins =
        pins(&root.join("scripts/benchmarks/asr-tools/asr-performance-assets.json")).unwrap();
    let workflow = fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap();
    let block = workflow
        .split("      - name: Cache pinned recognition bundle")
        .nth(1)
        .unwrap()
        .split("      - name:")
        .next()
        .unwrap();
    let paths = block
        .split("path: |")
        .nth(1)
        .unwrap()
        .split("key:")
        .next()
        .unwrap();
    let actual: std::collections::BTreeSet<_> =
        paths.split_whitespace().map(str::to_owned).collect();
    let expected = pins
        .keys()
        .map(|name| format!("~/.gigastt/models/{name}"))
        .collect();
    assert_eq!(actual, expected);
    assert!(block.contains("steps.recognition-models.outputs.cache_key"));
    assert!(!block.contains("restore-keys:"));
}

#[test]
fn invalid_pins_fail_and_manifest_symlinks_are_present() {
    let (root, original) = fixture();
    let path = root.path().join("assets.json");
    let mut data = original.clone();
    data.insert("../outside".into(), "0".repeat(64));
    fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({"models":{"rnnt":data}})).unwrap(),
    )
    .unwrap();
    assert!(pins(&path).is_err());
    fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({"models":{"rnnt":original}})).unwrap(),
    )
    .unwrap();
    assert_eq!(pins(&path).unwrap(), original);
    #[cfg(unix)]
    {
        let models = root.path().join("models");
        fill(&models, &original).unwrap();
        std::os::unix::fs::symlink("missing", models.join("manifest.toml")).unwrap();
        assert!(check_cache(&models, &original).is_err());
    }
}
