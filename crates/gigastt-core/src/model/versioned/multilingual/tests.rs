use super::*;

#[test]
fn external_index_rejects_duplicate_paths_unsafe_paths_and_wrong_totals() {
    let hash = "a".repeat(64);
    let item = format!(r#"{{"bytes":4,"sha256":"{hash}"}}"#);
    let parse = |value: &str, count, bytes| {
        parse_external_index(value.as_bytes(), count, bytes, BTreeSet::new())
    };
    assert!(parse(&format!(r#"{{"a":{item}}}"#), 1, 4).is_ok());
    assert!(parse(&format!(r#"{{"a":{item},"a":{item}}}"#), 1, 4).is_err());
    assert!(parse(&format!(r#"{{"a":{item},"A":{item}}}"#), 2, 8).is_err());
    assert!(parse(&format!(r#"{{"../a":{item}}}"#), 1, 4).is_err());
    assert!(parse(&format!(r#"{{"a":{item}}}"#), 1, 8).is_err());
}

#[test]
fn verified_reader_rejects_mutation_and_links() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let path = dir.path().join("tensor");
    let mut hash = Sha256::new();
    hash.update(b"ABCD");
    let expected = FilePin {
        bytes: 4,
        sha256: hex_lower(&hash.finalize()),
    };
    std::fs::write(&path, b"ABCD").expect("fixture bytes");
    assert_eq!(
        read_checked(&path, &expected).expect("qualified bytes"),
        b"ABCD"
    );
    std::fs::write(&path, b"ABCE").expect("mutate fixture");
    assert!(read_checked(&path, &expected).is_err());
    #[cfg(unix)]
    {
        let target = dir.path().join("real");
        std::fs::write(&target, b"ABCD").expect("fixture target");
        std::fs::remove_file(&path).expect("replace fixture");
        std::os::unix::fs::symlink(target, &path).expect("fixture link");
        assert!(read_checked(&path, &expected).is_err());
    }
}

fn fixture_manifest() -> String {
    let mut manifest = format!(
        r#"
schema_version = 1
family = "gigaam_multilingual_v2"
head = "rnnt"
styles = ["raw", "e2e"]
mode = "full_context"
precision = "fp32"
provider = "cpu"
abi = "{ABI}"
[provenance]
source_repository = "{SOURCE_REPOSITORY}"
source_revision = "{SOURCE_REVISION}"
model_repository = "{MODEL_REPOSITORY}"
model_revision = "{MODEL_REVISION}"
checkpoint_sha256 = "{CHECKPOINT_SHA256}"
license = "MIT"
[encoder_external_index]
file = "index.json"
bytes = {INDEX_BYTES}
sha256 = "{INDEX_SHA256}"
"#
    );
    for pin in PINS {
        let role = pin.role.as_str();
        manifest.push_str(&format!(
            "\n[artifacts.{role}]\nfile = \"{role}.bin\"\nbytes = {}\nsha256 = \"{}\"\n",
            pin.bytes, pin.sha256,
        ));
    }
    manifest
}

#[test]
fn multilingual_manifest_rejects_v4_and_rejects_misdeclared_index() {
    let manifest = fixture_manifest();
    let descriptor = MultilingualV2PackDescriptor::parse(&manifest).unwrap();
    assert_eq!(descriptor.family, PackFamily::GigaamMultilingualV2);
    assert!(VersionedPackDescriptor::parse(&manifest).is_err());
    for (from, to) in [
        ("gigaam_multilingual_v2", "gigaam_v4"),
        ("full_context", "streaming"),
        ("raw_tokenizer.bin", "e2e_tokenizer.bin"),
        ("index.json", "../index.json"),
        (INDEX_SHA256, PINS[0].sha256),
    ] {
        assert!(MultilingualV2PackDescriptor::parse(&manifest.replace(from, to)).is_err());
    }
}

#[test]
#[ignore = "requires exact local pack, only hashes files; no sessions or inference"]
fn test_multilingual_pack_exact_local_artifacts() {
    let dir = std::env::var_os("GIGASTT_MULTILINGUAL_PACK_TEST_DIR").expect("qualified pack dir");
    let pack =
        QualifiedMultilingualV2Pack::load(Path::new(&dir)).expect("qualified local pack bytes");
    assert_eq!(pack.external_initializer_count(), 501);
    assert_eq!(pack.identity().len(), 64);
    assert_eq!(pack.descriptor().abi, ABI);
    assert!(QualifiedV4Pack::load(Path::new(&dir)).is_err());
}

#[test]
fn test_missing_multilingual_file_pack_root_diagnostic() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let error = QualifiedMultilingualV2Pack::load(&dir.path().join("absent"))
        .expect_err("missing pack must fail before loading");
    assert_eq!(
        error.to_string(),
        "Multilingual-v2 file pack root is unavailable"
    );
    assert_eq!(
        error
            .downcast_ref::<std::io::Error>()
            .expect("underlying I/O error")
            .kind(),
        std::io::ErrorKind::NotFound
    );
}
