use super::*;

fn descriptor() -> String {
    let mut text = format!(
        "schema_version=1\nfamily=\"gigaam_v4\"\nhead=\"ctc\"\nstyles=[\"raw\",\"e2e\"]\nmode=\"streaming\"\nprecision=\"fp32\"\nprovider=\"cpu\"\nabi=\"v4_ctc_streaming_split_v1\"\nfuture_context_ms=[160,320,640]\nleft_context_frames=32\nstate_schema=\"v4_zapformer_cache_v1\"\n[provenance]\nsource_repository=\"{SOURCE_REPOSITORY}\"\nsource_revision=\"{SOURCE_REVISION}\"\nmodel_repository=\"{MODEL_REPOSITORY}\"\nmodel_revision=\"5b81216afa29c8b5a1a3e64c424c8416e18c1e5b\"\ncheckpoint_sha256=\"f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed\"\nlicense=\"MIT\"\n"
    );
    for (role, size, hash) in PINS {
        let role = role.as_str();
        text.push_str(&format!(
            "[artifacts.{role}]\nfile=\"{role}.bin\"\nbytes={size}\nsha256=\"{hash}\"\n"
        ));
    }
    text
}
#[test]
fn test_v4_ctc_streaming_descriptor_rejects_wrong_profile_and_role_pins() {
    let text = descriptor();
    let d = CtcStreamingPackDescriptor::parse(&text).unwrap();
    assert_eq!(d.content_identity().len(), 64);
    for (old, new) in [
        ("head=\"ctc\"", "head=\"rnnt\""),
        ("mode=\"streaming\"", "mode=\"full_context\""),
        ("provider=\"cpu\"", "provider=\"cuda\""),
        ("160,320,640", "160,240,640"),
        ("raw_ctc.bin", "../raw_ctc.bin"),
        ("raw_ctc.bin", "e2e_ctc.bin"),
        (PINS[2].2, PINS[3].2),
    ] {
        assert!(
            CtcStreamingPackDescriptor::parse(&text.replace(old, new)).is_err(),
            "accepted {new}"
        );
    }
    let temp = tempfile::tempdir().unwrap();
    assert!(d.validate_in_dir(temp.path()).is_err());
}

#[test]
fn test_v4_ctc_streaming_vocabulary_geometry() {
    for style in [TranscriptStyle::Raw, TranscriptStyle::E2e] {
        let chars = vocabulary(style);
        assert_eq!(chars.len() + 1, ctc_classes(style));
        assert_eq!(chars[0], ' ');
        assert_eq!(
            chars.iter().copied().collect::<BTreeSet<_>>().len(),
            chars.len()
        );
    }
}

#[test]
#[ignore = "requires exact local independently qualified CTC packs"]
fn test_v4_ctc_streaming_pack_exact_and_file_vocabulary() {
    let stream = PathBuf::from(std::env::var("GIGASTT_V4_CTC_STREAMING_PACK").unwrap());
    let file = PathBuf::from(std::env::var("GIGASTT_V4_CTC_PACK").unwrap());
    let stream = QualifiedV4CtcStreamingPack::load(&stream).unwrap();
    let file = super::super::QualifiedV4CtcPack::load(&file).unwrap();
    assert_ne!(stream.identity(), file.identity());
    for style in [TranscriptStyle::Raw, TranscriptStyle::E2e] {
        assert_eq!(
            stream.vocabulary(style).unwrap(),
            file.vocabulary(style).unwrap()
        );
    }
}
