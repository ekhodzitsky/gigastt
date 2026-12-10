//! Compile and exercise the exact product installer adapter on the host.
extern crate gigastt_model_pack_tools as gigastt;

const RNNT_PACK: &str = "gigaam-v4-rnnt-fp32-cpu-v1";
const CTC_PACK: &str = "gigaam-v4-ctc-fp32-cpu-v1";
const MULTILINGUAL_FILE_PACK: &str = "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1";
const MULTILINGUAL_NATIVE_PACK: &str = "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1";
const VAD_PACK: &str = "gigaam-v4-vad-fp32-cpu-v1";

#[path = "../../../../crates/gigastt/src/v4_pack/native_install.rs"]
mod native_install;

#[test]
fn product_adapter_refuses_missing_archive_without_publishing() {
    let temp = tempfile::tempdir().unwrap();
    let destination = temp.path().join("pack");
    let missing = temp.path().join("missing.tar.gz");
    assert!(native_install::install(&destination, RNNT_PACK, Some(&missing), None).is_err());
    assert!(!destination.exists());
}

#[test]
fn product_pack_pins_match_selected_release_indices() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("models/v4-release-manifest.json")).unwrap(),
    )
    .unwrap();
    for pack in [
        CTC_PACK,
        MULTILINGUAL_FILE_PACK,
        MULTILINGUAL_NATIVE_PACK,
        VAD_PACK,
    ] {
        let row = manifest["bundles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == pack)
            .unwrap();
        let (sha256, signature) = native_install::supplemental_index_pin(pack).unwrap();
        assert_eq!(sha256, row["index"]["sha256"]);
        assert_eq!(
            signature,
            std::fs::read(
                root.join("crates/gigastt/installer")
                    .join(format!("{pack}-index.json.minisig"))
            )
            .unwrap()
        );
    }
    assert!(native_install::supplemental_index_pin("unknown").is_err());
}
