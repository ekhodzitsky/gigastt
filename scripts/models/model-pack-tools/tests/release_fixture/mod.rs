//! Synthetic release source and API contracts; no external signing or network.

use anyhow::{Result, ensure};
use gigastt_model_pack_tools::{
    catalogue::canonical_json,
    digest::digest,
    release::{
        AssetIdentity, AssetObject, AssetPin, Bundle, CHECKED_CLOSURE, Closures, Draft, DraftApi,
        Identities, Pins, RNNT, ReleaseChecks, ReleaseRequest, ReleaseSource, SUPPLEMENTAL,
        SigningTask, application_asset_names, file_pin, strict_json, validate_manifest,
    },
    rnnt::{CATALOGUE_NAME, qualified_plan},
    supplemental::catalogue_plan,
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    fs,
    path::{Path, PathBuf},
    rc::Rc,
};

pub const TAG: &str = "v2.23.0";
pub const COMMIT: &str = "cccccccccccccccccccccccccccccccccccccccc";

pub fn root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest.join("fixture-root");
    if fixture.is_dir() {
        fixture
    } else {
        manifest.join("../../..")
    }
}

pub fn pin(name: &str) -> AssetPin {
    AssetPin {
        name: name.to_owned(),
        bytes: 1,
        sha256: digest(b"x"),
    }
}

pub fn fixture() -> (Value, Vec<u8>) {
    let benchmark = json!({
        "schema":1, "status":"COMPLETE_FROZEN_MATRIX_REPORT",
        "matrix_sha256":"a".repeat(64), "private_report_sha256":"b".repeat(64),
        "planned_actual_requests":3,"valid_attempt_records":3,"successful_requests":2,
        "failed_requests":1,"technical_rows_with_issues":1,
        "precision_scope":"v4_fp32_only_legacy_int8_comparison",
    });
    let receipt = canonical_json(&benchmark).unwrap();
    let root = root();
    let installer = root.join("crates/gigastt/installer");
    let plan = qualified_plan(&installer.join(CATALOGUE_NAME)).unwrap();
    let mut bundles = vec![json!({
        "id": RNNT, "catalogue_sha256":file_pin(&root.join("models").join(CATALOGUE_NAME)).unwrap().sha256,
        "archive":pin(&plan.archive),
    })];
    for name in SUPPLEMENTAL {
        let plan = catalogue_plan(name, &installer.join("gigaam-v4-supplemental-fp32-v1")).unwrap();
        let volumes: Vec<_> = plan
            .volumes
            .iter()
            .map(|volume| pin(&volume.name))
            .collect();
        bundles.push(
            json!({"id":name,"trusted_plan_sha256":plan.trusted_plan_sha256,
            "index":pin(&format!("{name}-index.json")), "volumes":volumes}),
        );
    }
    let manifest = json!({"schema":1,"application_tag":TAG,
        "benchmark":{"status":"complete","matrix_sha256":"a".repeat(64),"report_sha256":digest(&receipt)},
        "bundles":bundles});
    (manifest, receipt)
}

pub fn source() -> ReleaseSource {
    let (value, benchmark) = fixture();
    let raw = canonical_json(&value).unwrap();
    let manifest = strict_json(&raw).unwrap();
    let root = root();
    let pins = validate_manifest(&root, &manifest, &benchmark, TAG).unwrap();
    ReleaseSource {
        root,
        manifest,
        raw,
        benchmark,
        pins,
    }
}

pub fn draft(pins: &Pins) -> (Draft, Vec<AssetObject>) {
    let release = Draft {
        id: 42,
        tag_name: TAG.into(),
        draft: true,
    };
    let assets = pins
        .values()
        .enumerate()
        .map(|(i, pin)| asset(i as u64 + 1, pin))
        .collect();
    (release, assets)
}

fn asset(id: u64, pin: &AssetPin) -> AssetObject {
    AssetObject {
        id,
        name: pin.name.clone(),
        state: "uploaded".into(),
        size: pin.bytes,
        digest: Some(format!("sha256:{}", pin.sha256)),
    }
}

pub type Events = Rc<RefCell<Vec<String>>>;

pub struct FakeDraft {
    pub release: Draft,
    pub assets: Vec<AssetObject>,
    pub fail_upload: bool,
    pub uploads: Vec<String>,
    pub published: bool,
    pub events: Events,
}

impl FakeDraft {
    pub fn new(pins: &Pins, fail_upload: bool, events: Events) -> Self {
        let (release, assets) = draft(pins);
        Self {
            release,
            assets,
            fail_upload,
            uploads: Vec::new(),
            published: false,
            events,
        }
    }
}

impl DraftApi for FakeDraft {
    fn remote_tag(&mut self, commit: &str) -> Result<()> {
        ensure!(commit == COMMIT, "changed mock source");
        Ok(())
    }

    fn get(&mut self) -> Result<(Draft, Vec<AssetObject>)> {
        Ok((self.release.clone(), self.assets.clone()))
    }

    fn download(&mut self, asset: &AssetIdentity, path: &Path) -> Result<()> {
        ensure!(asset.sha256 == digest(b"x"), "mock unknown download");
        fs::write(path, b"x")?;
        Ok(())
    }

    fn upload(&mut self, release_id: u64, path: &Path, pin: &AssetPin) -> Result<u64> {
        ensure!(
            release_id == 42
                && self.release.draft
                && self.assets.iter().all(|asset| asset.name != pin.name),
            "mock clobber or wrong/published draft"
        );
        ensure!(!self.fail_upload, "mock upload interrupted");
        assert_eq!(file_pin(path)?, *pin);
        let id = self.assets.iter().map(|asset| asset.id).max().unwrap() + 1;
        self.assets.push(asset(id, pin));
        self.uploads.push(pin.name.clone());
        self.events
            .borrow_mut()
            .push(format!("upload:{}", pin.name));
        Ok(id)
    }

    fn publish(&mut self, release_id: u64, prerelease: bool) -> Result<()> {
        assert_eq!(release_id, 42);
        assert!(!prerelease && self.release.draft);
        self.release.draft = false;
        self.published = true;
        self.events.borrow_mut().push("publish".into());
        Ok(())
    }
}

pub struct MockChecks {
    pub signed: Vec<String>,
    pub events: Events,
}

impl MockChecks {
    pub fn new(events: Events) -> Self {
        Self {
            signed: Vec::new(),
            events,
        }
    }
}

impl ReleaseChecks for MockChecks {
    fn verify_source(
        &mut self,
        source: &ReleaseSource,
        request: &ReleaseRequest<'_>,
    ) -> Result<()> {
        ensure!(
            request.commit == COMMIT && request.manifest_sha256 == digest(&source.raw),
            "mock invalid source"
        );
        Ok(())
    }

    fn verify_model_closure(
        &mut self,
        _github: &mut dyn DraftApi,
        source: &ReleaseSource,
        _assets: &Identities,
    ) -> Result<Closures> {
        Ok(source
            .manifest
            .bundles
            .iter()
            .map(|bundle: &Bundle| (bundle.id().to_owned(), CHECKED_CLOSURE.into()))
            .collect())
    }

    fn verify_application_signatures(
        &mut self,
        _source: &ReleaseSource,
        _dist: &Path,
        _assets: &Pins,
    ) -> Result<()> {
        Ok(())
    }

    fn sign_file(&mut self, _source: &ReleaseSource, task: SigningTask<'_>) -> Result<()> {
        let name = task.path.file_name().unwrap().to_str().unwrap();
        self.signed.push(name.to_owned());
        self.events.borrow_mut().push(format!("sign:{name}"));
        fs::write(task.destination, b"synthetic-detached-fixture")?;
        Ok(())
    }
}

pub fn application_fixture(root: &Path) {
    let names = application_asset_names(TAG);
    for name in &names {
        fs::write(root.join(name), b"x").unwrap();
    }
    let mut rows = String::new();
    for name in &names {
        if name.ends_with(".tar.gz") || name.ends_with(".deb") {
            let row = format!("{}  {name}\n", digest(b"x"));
            fs::write(root.join(format!("{name}.sha256")), &row).unwrap();
            rows.push_str(&row);
        }
    }
    fs::write(root.join("SHA256SUMS.txt"), rows).unwrap();
}
