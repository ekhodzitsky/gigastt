use super::validate;

fn paths(count: usize) -> Vec<String> {
    (0..count)
        .map(|index| format!("scripts/package/file-{index}.rs"))
        .collect()
}

#[test]
fn test_directory_limit_accepts_twenty_entries() {
    assert!(validate(&paths(20)).is_empty());
}

#[test]
fn test_directory_limit_rejects_twenty_one_entries() {
    let failures = validate(&paths(21));
    assert_eq!(failures.len(), 1);
    assert!(failures[0].contains("scripts/package"));
}

#[test]
fn test_directory_limit_counts_immediate_subdirectories_once() {
    let paths = vec![
        "benchmark/results/2026/one.json".to_owned(),
        "benchmark/results/2026/two.json".to_owned(),
        "benchmark/results/2025/one.json".to_owned(),
    ];
    assert!(validate(&paths).is_empty());
}

#[test]
fn test_directory_limit_ignores_other_trees() {
    let paths: Vec<String> = paths(21)
        .into_iter()
        .map(|path| path.replace("scripts/", "crates/"))
        .collect();
    assert!(validate(&paths).is_empty());
}
