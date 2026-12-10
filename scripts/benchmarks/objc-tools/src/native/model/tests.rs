//! Pinned model extraction accepts ordinary data and rejects external links.
use super::*;
use tar::{Builder, EntryType, Header};

fn write_archive(path: &Path, link: Option<&str>) {
    let mut builder = Builder::new(File::create(path).unwrap());
    let bytes = b"fixture model";
    let mut header = Header::new_gnu();
    header.set_size(bytes.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    builder
        .append_data(
            &mut header,
            format!("{MODEL}/Manifest.json"),
            bytes.as_slice(),
        )
        .unwrap();
    if let Some(link) = link {
        let mut header = Header::new_gnu();
        header.set_entry_type(EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        header.set_cksum();
        builder
            .append_link(&mut header, format!("{MODEL}/link"), link)
            .unwrap();
    }
    builder.finish().unwrap();
}

#[test]
fn test_regular_model_data_and_internal_link() {
    let temp = tempfile::tempdir().unwrap();
    let archive = temp.path().join("model.tar");
    write_archive(&archive, Some("Manifest.json"));
    let destination = temp.path().join("extracted");
    extract(&archive, &destination).unwrap();
    assert_eq!(
        fs::read(destination.join(MODEL).join("Manifest.json")).unwrap(),
        b"fixture model"
    );
}

#[test]
fn test_external_model_archive_link_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let archive = temp.path().join("model.tar");
    write_archive(&archive, Some("../../outside"));
    assert!(extract(&archive, &temp.path().join("extracted")).is_err());
}
