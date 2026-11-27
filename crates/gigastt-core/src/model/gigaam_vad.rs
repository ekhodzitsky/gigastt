//! Local exact authenticated author GigaAM VAD graph; not a legacy variant.

use std::{fs::OpenOptions, io::Read, os::unix::fs::OpenOptionsExt, path::Path};

use anyhow::{Context, Result, ensure};

use crate::sha256::{Sha256, hex_lower};

const BYTES: u64 = 8_052_754;
const SHA256: &str = "d5ac0e5a2382f66ad8a9a104afe17ec3e19312d3e2a3b57596fffef20f699e16";

pub(crate) struct VerifiedGigaamVadGraph(Vec<u8>);

impl VerifiedGigaamVadGraph {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let original = std::fs::symlink_metadata(path).context("locate local GigaAM VAD model")?;
        ensure!(
            original.is_file() && original.len() == BYTES,
            "GigaAM VAD requires the qualified ONNX regular file"
        );
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .context("open local GigaAM VAD model")?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && meta.len() == BYTES,
            "GigaAM VAD requires the qualified ONNX regular file"
        );
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(BYTES as usize + 1)?;
        file.take(BYTES + 1).read_to_end(&mut bytes)?;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        ensure!(
            bytes.len() as u64 == BYTES && hex_lower(&hasher.finalize()) == SHA256,
            "GigaAM VAD graph differs from the qualified CPU FP32 file"
        );
        Ok(Self(bytes))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gigaam_vad_rejects_missing_wrong_and_symlink_graph() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("vad.onnx");
        assert!(VerifiedGigaamVadGraph::read(&path).is_err());
        std::fs::write(&path, b"unqualified").unwrap();
        assert!(VerifiedGigaamVadGraph::read(&path).is_err());
        let same_size = d.path().join("same-size.onnx");
        std::fs::File::create(&same_size)
            .unwrap()
            .set_len(BYTES)
            .unwrap();
        assert!(VerifiedGigaamVadGraph::read(&same_size).is_err());
        let link = d.path().join("link.onnx");
        std::os::unix::fs::symlink(&same_size, &link).unwrap();
        assert!(VerifiedGigaamVadGraph::read(&link).is_err());
    }
}
