//! Network-free verification of index-first volume selection.

use super::*;
use crate::model_pack::{
    archive::{METADATA_RESERVE, RAW_VOLUME_CAP},
    filesystem::Signature,
    supplemental::{PlanMetadata, make_plan},
};
use std::cell::RefCell;

fn fixture(root: &Path) -> (Plan, PathBuf, String) {
    let source = root.join("model.bin");
    let data = b"fixture model";
    fs::write(&source, data).unwrap();
    let mut runtime = BTreeMap::new();
    let name = "file/model.bin".to_owned();
    runtime.insert(
        name.clone(),
        Payload::pinned(data.len() as u64, &digest(data)).unwrap(),
    );
    let plan = make_plan(
        "fixture-v1",
        runtime,
        PlanMetadata {
            provenance: b"{}".to_vec(),
            license: b"fixture license".to_vec(),
        },
        RAW_VOLUME_CAP - METADATA_RESERVE,
    )
    .unwrap();
    let index = build_bundle(
        &plan,
        &Sources::from([(name, source)]),
        &root.join("archives"),
    )
    .unwrap();
    let hash = digest(&fs::read(&index).unwrap());
    (plan, index, hash)
}

fn mock_fetch(
    source_destination: (&Path, &Path),
    seen: &RefCell<Vec<String>>,
    request: (&reqwest::Url, &Path, u64),
) -> Result<()> {
    let (source, destination) = source_destination;
    let (requested, output, cap) = request;
    let name = requested
        .path_segments()
        .and_then(|mut parts| parts.next_back())
        .context("missing download name")?;
    seen.borrow_mut().push(name.to_owned());
    assert_eq!(output.parent().and_then(Path::parent), destination.parent());
    let bytes = fs::read(source.join(name))?;
    assert!(bytes.len() as u64 <= cap);
    fs::write(output, bytes)?;
    Ok(())
}

#[test]
fn test_download_requests_only_bound_volume_names_after_verified_index() {
    let temp = tempfile::tempdir().unwrap();
    let (plan, index, hash) = fixture(temp.path());
    let destination = temp.path().join("installed");
    let seen = RefCell::new(Vec::new());
    let pin = Verification {
        sha256: &hash,
        signature: None,
    };
    let request = DownloadRequest {
        url: "https://example.invalid/release/index.json",
        destination: &destination,
        pin: &pin,
    };
    let source = index.parent().unwrap();
    download_with_fetch(&plan, request, |url, out, cap| {
        mock_fetch((source, &destination), &seen, (url, out, cap))
    })
    .unwrap();
    let mut expected = vec!["index.json".to_owned()];
    expected.extend(plan.volumes.iter().map(|volume| volume.name.clone()));
    assert_eq!(*seen.borrow(), expected);
    assert_eq!(
        fs::read(destination.join("file/model.bin")).unwrap(),
        b"fixture model"
    );
}

#[test]
fn test_unverified_index_cannot_trigger_volume_requests() {
    let temp = tempfile::tempdir().unwrap();
    let (plan, index, hash) = fixture(temp.path());
    let destination = temp.path().join("never");
    let seen = RefCell::new(Vec::new());
    let signature = Signature {
        signature: temp.path().join("missing.sig"),
        public_key: temp.path().join("missing.pub"),
    };
    let wrong = "0".repeat(64);
    for pin in [
        Verification {
            sha256: &wrong,
            signature: None,
        },
        Verification {
            sha256: &hash,
            signature: Some(&signature),
        },
    ] {
        seen.borrow_mut().clear();
        let request = DownloadRequest {
            url: "https://example.invalid/release/index.json",
            destination: &destination,
            pin: &pin,
        };
        let source = index.parent().unwrap();
        assert!(
            download_with_fetch(&plan, request, |url, out, cap| {
                mock_fetch((source, &destination), &seen, (url, out, cap))
            })
            .is_err()
        );
        assert!(seen.borrow().len() <= 1);
        assert!(!destination.exists());
    }
}
