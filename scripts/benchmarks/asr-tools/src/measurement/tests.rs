//! Single-head measurements must never leave a full report or a stale success.
use super::report::Report;
use crate::{Config, HEADS, SIDES, exactly_keys, read_json, repository_root};

#[test]
fn test_report_initialization_writes_exact_requested_head_inventory() {
    let root = repository_root().unwrap();
    let config = Config::load(&root).unwrap();
    let dir = tempfile::tempdir().unwrap();
    for head in [Some(HEADS[0]), Some(HEADS[1]), None] {
        let report = Report::new(&config, dir.path(), head).unwrap();
        let data = read_json(&report.path).unwrap();
        assert_eq!(data.get("selected_head").map(|v| v.as_str().unwrap()), head);
        let expected = head.as_slice();
        let expected = if head.is_some() { expected } else { &HEADS };
        assert!(exactly_keys(&data["heads"], expected));
        assert_eq!(data["assets"], config.assets);
        assert!(data.get("inputs_verified").is_none());
        for &name in expected {
            assert!(exactly_keys(&data["heads"][name], &SIDES));
            for side in SIDES {
                assert!(data["heads"][name][side].as_array().unwrap().is_empty());
            }
        }
    }
}
