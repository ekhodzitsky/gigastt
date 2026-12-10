//! Pure combined-release contract and sequencing regression suite.

mod release_fixture;

use gigastt_model_pack_tools::{
    catalogue::canonical_json,
    digest::digest,
    release::{
        Credentials, DraftGuard, Manifest, PublishRequest, ReleaseRequest, ReleaseSource,
        application_asset_names, check_draft, local_application_assets, publish_stage, strict_json,
        validate_manifest, verify_stage,
    },
};
use release_fixture::*;
use serde_json::{Value, json};
use std::{cell::RefCell, fs, path::Path, rc::Rc};

fn validate(
    value: &Value,
    benchmark: &[u8],
    tag: &str,
) -> anyhow::Result<gigastt_model_pack_tools::release::Pins> {
    let manifest: Manifest = strict_json(&canonical_json(value)?)?;
    validate_manifest(&root(), &manifest, benchmark, tag)
}

#[test]
fn test_exact_fixed_five_bundles_and_public_receipt() {
    let (value, benchmark) = fixture();
    assert_eq!(validate(&value, &benchmark, TAG).unwrap().len(), 12);
    assert!(validate(&value, &benchmark, "v2.23.1").is_err());
    for altered in invalid_manifests(&value) {
        assert!(validate(&altered, &benchmark, TAG).is_err());
    }
    let mut bad = benchmark.clone();
    bad.push(b'\n');
    assert!(validate(&value, &bad, TAG).is_err());
}

fn invalid_manifests(value: &Value) -> Vec<Value> {
    let mut alterations = Vec::new();
    let mut missing = value.clone();
    missing["bundles"].as_array_mut().unwrap().pop();
    alterations.push(missing);
    let mut mixed = value.clone();
    mixed["bundles"][2]["id"] = value["bundles"][1]["id"].clone();
    alterations.push(mixed);
    let mut foreign = value.clone();
    foreign["bundles"][1]["volumes"][0]["name"] = json!("unexpected-model.tar.gz");
    alterations.push(foreign);
    let mut sha = value.clone();
    sha["bundles"][1]["trusted_plan_sha256"] = json!("0".repeat(64));
    alterations.push(sha);
    let mut reordered = value.clone();
    reordered["bundles"][1]["volumes"]
        .as_array_mut()
        .unwrap()
        .reverse();
    alterations.push(reordered);
    alterations
}

#[test]
fn test_complete_report_not_misrepresented_as_no_failure() {
    let (mut value, benchmark) = fixture();
    let mut receipt: Value = strict_json(&benchmark).unwrap();
    receipt["valid_attempt_records"] = json!(2);
    let raw = canonical_json(&receipt).unwrap();
    value["benchmark"]["report_sha256"] = json!(digest(&raw));
    assert!(validate(&value, &raw, TAG).is_err());
}

#[test]
fn test_exact_draft_digest_size_and_identity() {
    let source = source();
    let (draft, assets) = draft(&source.pins);
    let guard = DraftGuard {
        tag: TAG,
        prior: None,
        draft_id: None,
    };
    let prior = check_draft(&draft, &assets, &source.pins, &guard).unwrap();
    assert_eq!(prior.len(), 12);
    for altered in invalid_assets(&assets) {
        assert!(check_draft(&draft, &altered, &source.pins, &guard).is_err());
    }
    let mut published = draft.clone();
    published.draft = false;
    assert!(check_draft(&published, &assets, &source.pins, &guard).is_err());
    let wrong = DraftGuard {
        tag: "v2.23.1",
        prior: None,
        draft_id: None,
    };
    assert!(check_draft(&draft, &assets, &source.pins, &wrong).is_err());
    let mut replacement = assets.clone();
    replacement[0].id = 88;
    let guard = DraftGuard {
        tag: TAG,
        prior: Some(&prior),
        draft_id: Some(42),
    };
    assert!(check_draft(&draft, &replacement, &source.pins, &guard).is_err());
}

fn invalid_assets(
    assets: &[gigastt_model_pack_tools::release::AssetObject],
) -> Vec<Vec<gigastt_model_pack_tools::release::AssetObject>> {
    let mut changes = vec![assets[..assets.len() - 1].to_vec()];
    let mut duplicate = assets.to_vec();
    duplicate.push(assets[0].clone());
    changes.push(duplicate);
    let mut size = assets.to_vec();
    size[0].size = 999;
    changes.push(size);
    let mut digest = assets.to_vec();
    digest[0].digest = None;
    changes.push(digest);
    let mut state = assets.to_vec();
    state[0].state = "new".into();
    changes.push(state);
    changes
}

#[test]
fn test_strict_json_rejects_duplicate_fields_and_nonfinite_values() {
    for raw in [
        b"{\"schema\":1,\"schema\":1}".as_slice(),
        b"{\"nested\":{\"x\":1,\"x\":2}}",
        b"{\"value\":NaN}",
    ] {
        assert!(strict_json::<Value>(raw).is_err());
    }
}

#[test]
fn test_exact_application_asset_set() {
    let expected = application_asset_names(TAG);
    assert!(expected.contains("gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz"));
    assert!(expected.contains("gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz.minisig"));
    assert!(!expected.contains("gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz.sha256.minisig"));
    let temp = tempfile::tempdir().unwrap();
    application_fixture(temp.path());
    assert!(
        local_application_assets(temp.path(), TAG)
            .unwrap()
            .keys()
            .eq(expected.iter())
    );
    fs::write(temp.path().join("surprise.txt"), b"x").unwrap();
    assert!(local_application_assets(temp.path(), TAG).is_err());
}

#[test]
fn test_required_signing_secret_has_no_fallback() {
    assert!(Credentials::new("".into(), "".into()).is_err());
    assert!(Credentials::new(" ".into(), "placeholder".into()).is_err());
    assert!(Credentials::new("fixture".into(), "".into()).is_ok());
}

#[test]
fn test_real_source_matches_current_pinned_metadata_without_network() {
    let source = ReleaseSource::read(&root(), TAG).unwrap();
    assert_eq!(source.pins.len(), 12);
}

#[test]
fn test_verify_and_complete_publish_or_fail_closed() {
    for fail in [false, true] {
        verify_and_publish(fail);
    }
}

fn verify_and_publish(fail: bool) {
    let source = source();
    let temp = tempfile::tempdir().unwrap();
    let dist = temp.path().join("dist");
    fs::create_dir(&dist).unwrap();
    application_fixture(&dist);
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut fake = FakeDraft::new(&source.pins, fail, events.clone());
    let mut checks = MockChecks::new(events.clone());
    let receipt = temp.path().join("receipt.json");
    let hash = digest(&source.raw);
    let request = ReleaseRequest {
        tag: TAG,
        commit: COMMIT,
        manifest_sha256: &hash,
        receipt: &receipt,
    };
    verify_stage(&mut fake, &mut checks, &source, &request).unwrap();
    assert!(fake.uploads.is_empty());
    let signing = Credentials::new("synthetic-only".into(), "".into()).unwrap();
    let request = PublishRequest {
        common: request,
        dist: &dist,
        signing: &signing,
    };
    let result = publish_stage(&mut fake, &mut checks, &source, &request);
    assert_eq!(result.is_err(), fail);
    assert_publish_result(&fake, &checks, &events, fail);
}

fn assert_publish_result(fake: &FakeDraft, checks: &MockChecks, events: &Events, fail: bool) {
    if fail {
        assert!(!fake.published && fake.release.draft);
    } else {
        assert!(fake.published && !fake.release.draft);
        assert_eq!(checks.signed.len(), 15);
        assert_eq!(
            fake.assets.len(),
            12 + 18 + application_asset_names(TAG).len()
        );
        let events = events.borrow();
        assert_eq!(
            events
                .iter()
                .take_while(|event| event.starts_with("sign:"))
                .count(),
            15
        );
        assert_eq!(events.last().unwrap(), "publish");
    }
}

#[test]
fn test_no_signature_or_manifest_has_no_draft_mutation() {
    let source = source();
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut fake = FakeDraft::new(&source.pins, false, events.clone());
    assert!(Credentials::new("".into(), "".into()).is_err());
    let signing = Credentials::new("synthetic-only".into(), "".into()).unwrap();
    let request = PublishRequest {
        common: ReleaseRequest {
            tag: TAG,
            commit: COMMIT,
            manifest_sha256: &"b".repeat(64),
            receipt: Path::new("absent"),
        },
        dist: Path::new("absent"),
        signing: &signing,
    };
    assert!(publish_stage(&mut fake, &mut MockChecks::new(events), &source, &request).is_err());
    assert!(!fake.published && fake.uploads.is_empty());
}

#[test]
fn test_workflow_gate_never_exposes_partial_combined_release() {
    let text = fs::read_to_string(root().join(".github/workflows/release.yml")).unwrap();
    for expected in [
        "needs: [resolve-release, build, verify-v4-models]",
        "needs.verify-v4-models.result == 'success'",
        "if: needs.resolve-release.outputs.combined_v4 != 'true'\n        uses: softprops/action-gh-release",
        "needs.publish.result == 'success'",
        "always() && !cancelled()",
        "trap 'shred -u minisign.key 2>/dev/null || rm -f minisign.key' EXIT",
        "[ \"$V4_ENABLED\" = true ] && [ \"$TARGET\" = x86_64-unknown-linux-gnu ]",
        "needs.resolve-release.outputs.v4_enabled == 'true' && matrix.target == 'x86_64-unknown-linux-gnu'",
        "--bin check-v4-release-binary -- --archive",
    ] {
        assert!(text.contains(expected), "{expected}");
    }
    let verify = text
        .split_once("  verify-v4-models:")
        .unwrap()
        .1
        .split_once("  build:")
        .unwrap()
        .0;
    assert!(verify.contains("contents: write"));
    assert!(verify.contains("persist-credentials: false"));
    assert!(verify.contains("CARGO_TARGET_DIR: scripts/models/model-pack-tools/target"));
    assert!(!verify.contains("MINISIGN_SECRET_KEY"));
}

#[test]
fn test_signing_step_does_not_compile_with_secrets() {
    let text = fs::read_to_string(root().join(".github/workflows/release.yml")).unwrap();
    let signing = text
        .split_once("      - name: Sign exact model assets and publish complete combined draft")
        .unwrap()
        .1
        .split_once("\n  # Publishes container")
        .unwrap()
        .0;
    assert!(signing.contains("MINISIGN_SECRET_KEY"));
    assert!(
        signing.contains("scripts/models/model-pack-tools/target/debug/release-v4-models publish")
    );
    assert!(!signing.contains("cargo run") && !signing.contains("cargo build"));
    let build = text
        .split_once("      - name: Build native model release publisher")
        .unwrap()
        .1
        .split_once("      - name: Sign exact model assets")
        .unwrap()
        .0;
    assert!(build.contains("cargo build"));
    assert!(build.contains("CARGO_TARGET_DIR: scripts/models/model-pack-tools/target"));
    assert!(!build.contains("MINISIGN_SECRET_KEY") && !build.contains("GH_TOKEN"));
}
