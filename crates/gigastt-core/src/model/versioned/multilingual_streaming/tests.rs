use super::*;

const EXAMPLE: &str =
    include_str!("../../../../../../models/templates/gigaam-multilingual-v2-streaming.toml");

#[test]
fn test_multilingual_streaming_descriptor_rejects_family_role_mode_and_index_conflicts() {
    let p = MultilingualStreamingPackDescriptor::parse(EXAMPLE).unwrap();
    assert_eq!(p.artifacts.len(), 11);
    for (a, b) in [
        ("gigaam_multilingual_v2\"", "gigaam_v4\""),
        ("mode = \"streaming\"", "mode = \"full_context\""),
        ("[160, 320, 640]", "[320]"),
        (
            INDEX_SHA256,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ),
        ("[artifacts.step]", "[artifacts.other]"),
        (
            "file = \"multilingual_v2_rnnt_dynamic_raw_tokenizer.model\"",
            "file = \"../tokenizer.model\"",
        ),
    ] {
        let changed = EXAMPLE.replacen(a, b, 1);
        assert_ne!(changed, EXAMPLE);
        assert!(
            MultilingualStreamingPackDescriptor::parse(&changed).is_err(),
            "accepted {a} -> {b}"
        );
    }
    assert!(MultilingualV2PackDescriptor::parse(EXAMPLE).is_err());
    assert!(StreamingPackDescriptor::parse(EXAMPLE).is_err());
    assert!(VersionedPackDescriptor::parse(EXAMPLE).is_err());
}

#[test]
fn test_multilingual_stream_abi_distinct_language_and_cache_roles() {
    let (i, o) = multilingual_streaming_graph_specs(Role::Step).unwrap();
    assert_eq!((i.len(), o.len()), (106, 104));
    assert_eq!(i[5].name, "language_vector");
    assert_eq!(i[5].shape, &[1, 32]);
    assert_eq!(MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES.len(), 4);
    assert_eq!(MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES.len(), 100);
    for (input, shape) in i[6..].iter().zip(MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES) {
        assert!(
            input
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&dim| dim as i64)),
            "{}",
            input.name
        );
    }
    let (_, raw) = multilingual_streaming_graph_specs(Role::RawJoint).unwrap();
    let (_, e2e) = multilingual_streaming_graph_specs(Role::E2eJoint).unwrap();
    assert_eq!(raw[0].shape[3], 2027);
    assert_eq!(e2e[0].shape[3], 4027);
}

#[test]
#[ignore = "requires exact local independently qualified Multilingual-v2 streaming pack; no inference"]
fn test_multilingual_streaming_exact_local_pack() {
    let path = std::env::var_os("GIGASTT_MULTILINGUAL_STREAMING_TEST_PACK")
        .expect("set the exact local streaming pack");
    let pack = QualifiedMultilingualStreamingPack::load(&PathBuf::from(path)).unwrap();
    assert_eq!(pack.external_initializer_count(), 532);
    assert_eq!(pack.descriptor().abi, ABI);
}

#[test]
fn test_missing_multilingual_native_pack_root_diagnostic() {
    let dir = tempfile::tempdir().expect("fixture directory");
    let error = QualifiedMultilingualStreamingPack::load(&dir.path().join("absent"))
        .expect_err("missing pack must fail before loading");
    assert_eq!(
        error.to_string(),
        "Multilingual-v2 native streaming pack root is unavailable"
    );
    assert_eq!(
        error
            .downcast_ref::<std::io::Error>()
            .expect("underlying I/O error")
            .kind(),
        std::io::ErrorKind::NotFound
    );
}
