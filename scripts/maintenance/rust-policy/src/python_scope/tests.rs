//! The inventory gate rejects new, stale and unjustified Python paths.
use super::*;

const HEADER: &str = "original\tcurrent\tlines\tdecision\tfamily\treason\n";

#[test]
fn reviewed_sources_are_the_only_allowed_python_paths() {
    let inventory = format!(
        "{HEADER}a.py\tbenchmark/research/a.py\t1\tretain\tresearch-ml\tNeeds ML framework\nbenchmark/harness/tests/client.py\tbenchmark/harness/tests/client.py\t1\tretain\tcross-asr\tIndependent Python client\n"
    );
    let paths = [
        "benchmark/research/a.py",
        "benchmark/harness/tests/client.py",
    ]
    .map(str::to_owned);
    assert!(validate(&inventory, paths.clone()).is_empty());
    assert_eq!(validate(&inventory, ["unreviewed.py".into()]).len(), 3);
    assert_eq!(validate(&inventory, [paths[0].clone()]).len(), 1);
}

#[test]
fn migrated_and_invalid_scope_rows_are_checked() {
    let migrated = format!("{HEADER}a.py\t-\t1\tmigrated\tpackaging\tPorted\n");
    assert!(validate(&migrated, Vec::new()).is_empty());
    assert_eq!(validate(&migrated, ["a.py".into()]).len(), 1);
    let invalid = format!(
        "{HEADER}scripts/new.py\tscripts/new.py\t1\tretain\tresearch-ml\tNeeds ML framework\n"
    );
    assert_eq!(validate(&invalid, ["scripts/new.py".into()]).len(), 1);
}
