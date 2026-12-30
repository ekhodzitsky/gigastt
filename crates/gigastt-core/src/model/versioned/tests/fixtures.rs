use super::*;
pub(super) fn document(pins: &[ArtifactPin<'_>]) -> String {
    let mut text = format!(
        r#"schema_version = 1
family = "gigaam_v4"
head = "rnnt"
styles = ["raw", "e2e"]
mode = "full_context"
precision = "fp32"
provider = "cpu"
abi = "v4_rnnt_split_v1"
external_data = []

[provenance]
source_repository = "{SOURCE_REPOSITORY}"
source_revision = "{SOURCE_REVISION}"
model_repository = "{MODEL_REPOSITORY}"
model_revision = "{MODEL_REVISION}"
checkpoint_sha256 = "{CHECKPOINT_SHA256}"
license = "MIT"
"#
    );
    for pin in pins {
        text.push_str(&format!(
            "\n[artifacts.{}]\nfile = \"{}.bin\"\nbytes = {}\nsha256 = \"{}\"\n",
            pin.role.as_str(),
            pin.role.as_str(),
            pin.bytes,
            pin.sha256,
        ));
    }
    text
}

pub(super) fn fake_artifacts(dir: &Path) -> Vec<(ArtifactRole, u64, String)> {
    V4_SPLIT_PINS
        .iter()
        .enumerate()
        .map(|(i, pin)| {
            let path = dir.join(format!("{}.bin", pin.role.as_str()));
            let bytes = format!("unique test artifact {i}");
            fs::write(&path, bytes.as_bytes()).unwrap();
            let sha256 = crate::model::download::hash_file_sha256(&path).unwrap();
            (pin.role, bytes.len() as u64, sha256)
        })
        .collect()
}

pub(super) fn test_pins(artifacts: &[(ArtifactRole, u64, String)]) -> Vec<ArtifactPin<'_>> {
    artifacts
        .iter()
        .map(|(role, bytes, sha256)| ArtifactPin {
            role: *role,
            bytes: *bytes,
            sha256,
        })
        .collect()
}

pub(super) fn qualified_pack(dir: &Path) -> QualifiedV4Pack {
    let artifacts = fake_artifacts(dir);
    let pins = test_pins(&artifacts);
    VersionedPackDescriptor::parse(&document(&pins))
        .unwrap()
        .validate_with_pins(dir, &pins)
        .unwrap()
}
