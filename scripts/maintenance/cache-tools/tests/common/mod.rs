//! Synthetic local evidence for read-only scan tests.
use gigastt_cache_tools::{InventoryOptions, Limits, Manifest, Worktrees, inventory};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tempfile::TempDir;

pub const MARKER: &[u8] = b"Signature: 8a477f597d28d172789f06886806bc55\n";
pub const REVISION: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

pub struct Fixture {
    _temp: TempDir,
    pub root: PathBuf,
    pub owner: PathBuf,
    pub other_owner: PathBuf,
    pub external: PathBuf,
    pub target: PathBuf,
    pub receipt: PathBuf,
    pub proc: PathBuf,
    pub mountinfo: PathBuf,
    pub worktrees: Worktrees,
    pub manifest: Value,
}

pub fn reference(path: &Path) -> Value {
    let hash: String = Sha256::digest(fs::read(path).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    json!({"path":path,"sha256":hash})
}

fn manifest(target: &Path, owner: &Path, external: &Path, receipt: &Path) -> Value {
    let receipt_ref = reference(receipt);
    json!({"schema":1,"external_roots":[external],"targets":[{
        "directory":target,"owners":[{"worktree":owner,"revision":REVISION}],
        "phase":"completed","consumer_state":"none_known",
        "ownership_receipt":receipt_ref,"proof_receipts":[receipt_ref],
        "restore_receipt":receipt_ref,"retained_paths":[]
    }]})
}

impl Fixture {
    pub fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let owner = root.join("worktree");
        let other_owner = root.join("other-worktree");
        let external = root.join("external");
        let target = external.join("target");
        let proc = root.join("proc");
        for dir in [&owner, &other_owner, &target, &proc.join("self")] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(target.join("CACHEDIR.TAG"), MARKER).unwrap();
        fs::write(target.join("object.o"), b"build-only").unwrap();
        let receipt = root.join("proof.json");
        fs::write(&receipt, "synthetic evidence").unwrap();
        fs::write(proc.join("locks"), "").unwrap();
        let mountinfo = proc.join("self/mountinfo");
        fs::write(&mountinfo, "1 0 0:1 / / rw - tmpfs tmpfs rw\n").unwrap();
        let worktrees = [
            (owner.clone(), Some(REVISION.into())),
            (other_owner.clone(), Some(REVISION.into())),
        ]
        .into_iter()
        .collect();
        let manifest = manifest(&target, &owner, &external, &receipt);
        Self {
            _temp: temp,
            root,
            owner,
            other_owner,
            external,
            target,
            receipt,
            proc,
            mountinfo,
            worktrees,
            manifest,
        }
    }

    pub fn row(&mut self) -> &mut Value {
        &mut self.manifest["targets"][0]
    }

    pub fn report_with(&self, local: bool, limits: Limits) -> Value {
        let manifest: Manifest = serde_json::from_value(self.manifest.clone()).unwrap();
        inventory(
            &manifest,
            &self.worktrees,
            &self.proc,
            InventoryOptions { limits, local },
        )
        .unwrap()
    }
    pub fn report(&self, local: bool) -> Value {
        self.report_with(local, Limits::default())
    }
    pub fn row_report(&self) -> Value {
        self.report(false)["targets"][0].clone()
    }
    pub fn reason(&self, reason: &str) {
        assert_reason(&self.row_report(), reason);
    }

    pub fn process(&self, pid: &str) -> PathBuf {
        let path = self.proc.join(pid);
        fs::create_dir_all(&path).unwrap();
        path
    }
}

pub fn assert_reason(row: &Value, expected: &str) {
    assert!(
        row["reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item == expected),
        "missing {expected}: {row}"
    );
}
