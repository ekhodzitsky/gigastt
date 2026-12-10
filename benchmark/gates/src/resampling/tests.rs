//! The isolated crate uses the current exact production and probe source.
use super::*;

#[test]
fn copies_sources_without_touching_product_manifest() {
    let fixture = tempfile::tempdir().unwrap();
    let root = fixture.path().join("checkout");
    let probe = root.join("benchmark/gates/probes/resampling_length_probe.rs");
    let production = root.join("crates/gigastt-core/src/inference/audio/resample.rs");
    for path in [&probe, &production] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, path.file_name().unwrap().as_encoded_bytes()).unwrap();
    }
    let product = root.join("Cargo.toml");
    fs::write(&product, "unchanged").unwrap();
    let cache = fixture.path().join("cache");
    let manifest = prepare(&root, &cache).unwrap();
    assert_eq!(fs::read_to_string(product).unwrap(), "unchanged");
    assert_eq!(fs::read_to_string(manifest).unwrap(), MANIFEST);
    assert_eq!(
        fs::read(cache.join("src/main.rs")).unwrap(),
        fs::read(probe).unwrap()
    );
    assert_eq!(
        fs::read(cache.join("src/production.rs")).unwrap(),
        fs::read(production).unwrap()
    );
}
