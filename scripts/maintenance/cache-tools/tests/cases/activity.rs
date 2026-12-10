//! Synthetic Linux activity snapshots, without reading process arguments.

use super::common::{Fixture, assert_reason};
use gigastt_cache_tools::Limits;
use std::{
    fs,
    os::unix::fs::{MetadataExt, symlink},
};

#[test]
fn test_process_fd_and_inode_lock_activity() {
    let fixture = Fixture::new();
    let process = fixture.process("123");
    symlink(&fixture.root, process.join("cwd")).unwrap();
    symlink(&fixture.receipt, process.join("exe")).unwrap();
    fs::write(process.join("cmdline"), "PRIVATE_ARG").unwrap();
    fs::create_dir(process.join("fd")).unwrap();
    symlink(fixture.target.join("object.o"), process.join("fd/3")).unwrap();
    fixture.reason("live_process_consumer");
    assert!(!fixture.report(true).to_string().contains("PRIVATE_ARG"));
    fs::remove_file(process.join("fd/3")).unwrap();
    let st = fixture.target.join("object.o").metadata().unwrap();
    #[cfg(target_os = "linux")]
    let dev = st.dev();
    #[cfg(not(target_os = "linux"))]
    let dev = st.dev() as rustix::fs::Dev;
    fs::write(
        fixture.proc.join("locks"),
        format!(
            "1: FLOCK ADVISORY WRITE 123 {:x}:{:x}:{} 0 EOF\n",
            rustix::fs::major(dev),
            rustix::fs::minor(dev),
            st.ino()
        ),
    )
    .unwrap();
    fixture.reason("live_inode_lock");
}

#[test]
fn test_missing_process_or_lock_data_is_ineligible() {
    let fixture = Fixture::new();
    fs::remove_file(fixture.proc.join("locks")).unwrap();
    fixture.reason("lock_scan_uncertain");
    fs::write(fixture.proc.join("locks"), "").unwrap();
    fixture.process("123");
    fixture.reason("process_scan_uncertain");
}

#[test]
fn test_fd_budget_and_unknown_marker() {
    let fixture = Fixture::new();
    let process = fixture.process("123");
    symlink(&fixture.owner, process.join("cwd")).unwrap();
    symlink(&fixture.receipt, process.join("exe")).unwrap();
    fs::create_dir(process.join("fd")).unwrap();
    for i in 0..2 {
        symlink(&fixture.receipt, process.join(format!("fd/{i}"))).unwrap();
    }
    let report = fixture.report_with(
        false,
        Limits {
            max_fds_per_process: 1,
            ..Limits::default()
        },
    );
    assert_reason(&report["targets"][0], "live_process_consumer");
    assert_reason(&report["targets"][0], "process_scan_uncertain");
    fs::write(fixture.target.join("CACHEDIR.TAG"), b"not a cache marker").unwrap();
    fixture.reason("cargo_cache_marker_missing_or_invalid");
}

#[test]
fn test_same_device_mount_boundaries_never_descend() {
    let fixture = Fixture::new();
    let mounted = fixture.target.join("mounted directory");
    fs::create_dir(&mounted).unwrap();
    fs::write(mounted.join("unrelated"), b"unrelated").unwrap();
    assert_eq!(
        mounted.metadata().unwrap().dev(),
        fixture.target.metadata().unwrap().dev()
    );
    let original = fs::read_to_string(&fixture.mountinfo).unwrap();
    let escaped = mounted.to_str().unwrap().replace(' ', r"\040");
    fs::write(
        &fixture.mountinfo,
        format!("{original}2 1 0:1 /source {escaped} rw - tmpfs tmpfs rw\n"),
    )
    .unwrap();
    let row = fixture.row_report();
    assert_reason(&row, "target_contains_mount_boundary");
    assert_eq!(row["target_scan_complete"], false);
    assert_eq!(row["entries_observed"], 3);
    let root = fixture.target.to_str().unwrap().replace(' ', r"\040");
    fs::write(
        &fixture.mountinfo,
        format!("{original}3 1 0:1 /source {root} rw - tmpfs tmpfs rw\n"),
    )
    .unwrap();
    let row = fixture.row_report();
    assert_reason(&row, "target_mount_boundary");
    assert_eq!(row["entries_observed"], 0);
    fs::write(
        &fixture.mountinfo,
        format!("{original}4 1 0:1 /source {root}/CACHEDIR.TAG rw - tmpfs tmpfs rw\n"),
    )
    .unwrap();
    let row = fixture.row_report();
    assert_reason(&row, "target_contains_mount_boundary");
    assert_eq!(row["entries_observed"], 0);
}

#[test]
fn test_missing_or_malformed_mountinfo_disallows_traversal() {
    let fixture = Fixture::new();
    for content in [
        "",
        "bad record",
        "1 0 0:1 / /bad\\999 rw - tmpfs tmpfs rw\n",
    ] {
        fs::write(&fixture.mountinfo, content).unwrap();
        fixture.reason("mount_scan_uncertain");
        assert_eq!(fixture.row_report()["entries_observed"], 0);
    }
    fs::remove_file(&fixture.mountinfo).unwrap();
    fixture.reason("mount_scan_uncertain");
    assert_eq!(fixture.row_report()["entries_observed"], 0);
}
