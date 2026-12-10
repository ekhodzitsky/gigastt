use gigastt_docs_tools::links::check_links;
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

fn repository() -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    let status = Command::new("git")
        .args(["init", "-q"])
        .arg(directory.path())
        .status()
        .unwrap();
    assert!(status.success());
    directory
}

fn write(root: &Path, name: &str, text: &str) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

#[test]
fn test_workspace_readmes_and_agent_guides_are_checked() {
    let directory = repository();
    let root = directory.path();
    for name in [
        "README.md",
        "AGENTS.md",
        "crates/core/README.md",
        "sdks/js/README.md",
        "benchmark/results/report.md",
        "packaging/offline/README-OFFLINE.md",
    ] {
        write(root, name, "[Missing guide](missing.md)\n");
    }
    write(root, ".gitignore", "private/\n");
    write(root, "private/notes.md", "[Missing](missing.md)\n");
    let errors = check_links(root).unwrap();
    assert_eq!(errors.len(), 6, "{errors:?}");
    assert!(errors.iter().all(|error| !error.contains("private/")));
}

#[test]
fn test_missing_anchor_fails_but_valid_relative_guide_passes() {
    let directory = repository();
    let root = directory.path();
    write(
        root,
        "README.md",
        "[Guide](guide.md#setup)\n[Bad](guide.md#gone)\n",
    );
    write(root, "guide.md", "# Setup\n");
    let errors = check_links(root).unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("#gone"));
}

#[test]
fn test_escaped_unicode_paths_local_anchors_and_fenced_headings() {
    let directory = repository();
    let root = directory.path();
    write(
        root,
        "README.md",
        "# Start_Here\n[Self](#start_here)\n[Unicode](<guide%20name.md#тест-setup>)\n[Code](guide%20name.md#fake)\n[External](https://example.com/path.md#gone)\n",
    );
    write(
        root,
        "guide name.md",
        "# Тест [Setup](README.md)\n```\n# Fake\n```\n",
    );
    let errors = check_links(root).unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("#fake"));
}

#[test]
fn test_tracked_ignored_files_are_checked_and_deleted_skipped() {
    let directory = repository();
    let root = directory.path();
    write(root, "tracked.md", "[Missing](missing.md)");
    write(root, "deleted.md", "[Missing](missing.md)");
    let status = Command::new("git")
        .args(["add", "tracked.md", "deleted.md"])
        .current_dir(root)
        .status()
        .unwrap();
    assert!(status.success());
    write(root, ".gitignore", "tracked.md\n");
    fs::remove_file(root.join("deleted.md")).unwrap();
    let errors = check_links(root).unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("tracked.md"));
}
