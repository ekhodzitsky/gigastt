//! Application checksum verification must complete before signature calls.

use super::*;

fn fixture_files(root: &Path) {
    let names = application_asset_names("v2.23.0");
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

#[test]
fn test_exact_application_checksums_before_signature_verification() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fixture_files(root);
    let pins = local_application_assets(root, "v2.23.0").unwrap();
    let mut calls = 0;
    verify_application_with(root, &pins, |_, _| {
        calls += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, 12);
    fs::write(root.join("SHA256SUMS.txt"), "missing\n").unwrap();
    let error = verify_application_with(root, &pins, |_, _| {
        panic!("signature called before checksums")
    });
    assert!(error.is_err());
}
