use gigastt_notice_tools::repository_root;
use std::{
    fs,
    path::{Path, PathBuf},
};
use tempfile::TempDir;

pub const PAYLOAD: [(&str, &str); 5] = [
    (
        "notices/opura-0.2.14/LICENSE",
        "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
    ),
    (
        "notices/opura-0.2.14/THIRD_PARTY_NOTICES.md",
        "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
    ),
    (
        "notices/syom-0.10.3/LICENSE",
        "a708941648b86e87f6952dd0c3c95d68cfdb3eded139b6e7ac2a3fc822a815c4",
    ),
    (
        "notices/syom-0.10.3/NOTICE",
        "805cbd0fec63300eae0ae840b9b2d901b864582d78365b69579a469c406982aa",
    ),
    (
        "notices/unlace-0.2.5/LICENSE",
        "6fe69a291ac51ce0bd3e3db5bdac713a2546071508a7ee6eb012397c83587f3a",
    ),
];

pub struct Fixture {
    _temp: TempDir,
    pub root: PathBuf,
    pub _serial: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Fixture {
    pub fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("source");
        fs::create_dir(&root).unwrap();
        let source = repository_root();
        fs::copy(source.join("Cargo.lock"), root.join("Cargo.lock")).unwrap();
        for (relative, _) in PAYLOAD {
            let target = root.join("packaging").join(relative);
            fs::create_dir_all(target.parent().unwrap()).unwrap();
            fs::copy(source.join("packaging").join(relative), target).unwrap();
        }
        Self {
            _temp: temp,
            root,
            _serial: None,
        }
    }

    pub fn source(&self, path: &str) -> PathBuf {
        self.root.join("packaging").join(path)
    }
}

pub fn original_digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn assert_notices(root: &Path) {
    for (name, digest) in PAYLOAD {
        assert_eq!(
            original_digest(&fs::read(root.join(name)).unwrap()),
            digest,
            "{name}"
        );
    }
}
