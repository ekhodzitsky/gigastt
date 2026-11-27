use super::{super::VersionedPackDescriptor, *};

fn manifest() -> String {
    let mut s = format!(
        "schema_version=1\nfamily='gigaam_v4'\nhead='ctc'\nstyles=['raw','e2e']\nmode='full_context'\nprecision='fp32'\nprovider='cpu'\nabi='v4_ctc_split_v1'\n[provenance]\nsource_repository='{SOURCE_REPOSITORY}'\nsource_revision='{SOURCE_REVISION}'\nmodel_repository='{MODEL_REPOSITORY}'\nmodel_revision='{MODEL_REVISION}'\ncheckpoint_sha256='{CHECKPOINT_SHA256}'\nlicense='MIT'\n"
    );
    use std::fmt::Write;
    for (role, bytes, digest) in PINS {
        let key = role.as_str();
        write!(
            s,
            "[artifacts.{key}]\nfile='{key}.bin'\nbytes={bytes}\nsha256='{digest}'\n"
        )
        .unwrap();
    }
    s
}

#[test]
fn test_ctc_profile_strictly_separates_rnnt_streaming_and_precision() {
    let good = manifest();
    assert!(VersionedPackDescriptor::parse(&good).is_err());
    let ctc = CtcPackDescriptor::parse(&good).unwrap();
    for (from, to) in [
        ("head='ctc'", "head='rnnt'"),
        ("full_context", "streaming"),
        ("precision='fp32'", "precision='int8'"),
        ("v4_ctc_split_v1", "v4_rnnt_split_v1"),
        ("['raw','e2e']", "['raw','raw']"),
        ("[artifacts.raw_ctc]", "[artifacts.raw_decoder]"),
        ("config.bin", "../config.bin"),
        ("config.bin", "encoder.bin"),
        (MODEL_REVISION, SOURCE_REVISION),
    ] {
        assert!(
            CtcPackDescriptor::parse(&good.replace(from, to)).is_err(),
            "{from}"
        );
    }
    let swapped = good.replace(PINS[1].2, PINS[2].2);
    let dir = tempfile::tempdir().unwrap();
    assert!(
        format!(
            "{:#}",
            CtcPackDescriptor::parse(&swapped)
                .unwrap()
                .validate_in_dir(dir.path())
                .unwrap_err()
        )
        .contains("not qualified")
    );
    assert!(ctc.validate_in_dir(dir.path()).is_err());
}

#[test]
fn test_ctc_vocab_literal_space_and_class_geometry() {
    assert_eq!(ctc_classes(TranscriptStyle::Raw), 61);
    assert_eq!(ctc_classes(TranscriptStyle::E2e), 146);
    let entries = vec![" ".to_owned(), "a".to_owned(), "!".to_owned()];
    assert_eq!(parse_vocabulary(&entries, 4).unwrap(), [' ', 'a', '!']);
    for bad in ["", "  ", "\t", "\n", "a", "▁а"] {
        let mut invalid = entries.clone();
        invalid[2] = bad.into();
        assert!(parse_vocabulary(&invalid, 4).is_err());
    }
    assert!(parse_vocabulary(&entries, 5).is_err());
}

#[test]
fn test_ctc_artifact_rechecks_loaded_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let mut descriptor = CtcPackDescriptor::parse(&manifest()).unwrap();
    let item = descriptor
        .artifacts
        .get_mut(&CtcArtifactRole::Config)
        .unwrap();
    item.bytes = 3;
    let mut hash = Sha256::new();
    hash.update(b"abc");
    item.sha256 = hex_lower(&hash.finalize());
    let path = dir.path().join(&item.file);
    std::fs::write(&path, b"abc").unwrap();
    let pack = QualifiedV4CtcPack {
        identity: descriptor.content_identity(),
        descriptor,
        dir: dir.path().into(),
    };
    assert_eq!(pack.read(CtcArtifactRole::Config).unwrap(), b"abc");
    std::fs::write(path, b"xyz").unwrap();
    assert!(pack.read(CtcArtifactRole::Config).is_err());
}
