//! Historical Criterion validation and tokenizer order controls.
use gigastt_performance_tools::criterion::{check_criterion, check_tokenizer_order};
use serde_json::json;
use std::{fs, path::Path};

struct Fixture {
    directory: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let fixture = Self {
            directory: tempfile::tempdir().unwrap(),
        };
        fixture.write(
            "mel/main/estimates.json",
            json!({"mean":{"point_estimate":100.0}}),
        );
        fixture.write(
            "mel/new/estimates.json",
            json!({"mean":{"point_estimate":101.0}}),
        );
        fixture.change("mel", 0.0, 0.03);
        fixture
    }

    fn root(&self) -> &Path {
        self.directory.path()
    }

    fn write(&self, relative: &str, value: serde_json::Value) {
        let path = self.root().join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, value.to_string()).unwrap();
    }

    fn change(&self, benchmark: &str, lower: f64, upper: f64) {
        self.write(
            &format!("{benchmark}/change/estimates.json"),
            json!({"mean":{"confidence_interval":{
            "lower_bound":lower,"upper_bound":upper}}}),
        );
    }

    fn order_interval(&self, pair: &str, lower: f64, upper: f64) {
        let root = format!("order-check/{pair}/tokenizer_decode/decode_64_ids");
        for version in ["main", "new"] {
            self.write(
                &format!("{root}/{version}/estimates.json"),
                json!({"mean":{"point_estimate":100.0}}),
            );
        }
        self.change(&root, lower, upper);
    }
}

#[test]
fn test_normal_and_regression_threshold() {
    let fixture = Fixture::new();
    assert_eq!(check_criterion(fixture.root()).unwrap(), 1);
    fixture.change("mel", 0.05, 0.08);
    assert_eq!(check_criterion(fixture.root()).unwrap(), 1);
    fixture.change("mel", 0.050001, 0.08);
    assert!(
        check_criterion(fixture.root())
            .unwrap_err()
            .to_string()
            .contains("regressions")
    );
}

#[test]
fn test_invalid_and_missing_measurements() {
    let fixture = Fixture::new();
    for version in ["main", "new", "change"] {
        let path = fixture.root().join(format!("mel/{version}/estimates.json"));
        let data = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(check_criterion(fixture.root()).is_err());
        fs::write(path, data).unwrap();
    }
    for value in ["NaN", "Infinity", "-1.0", "0.0", "true"] {
        let path = fixture.root().join("mel/new/estimates.json");
        fs::write(path, format!("{{\"mean\":{{\"point_estimate\":{value}}}}}")).unwrap();
        assert!(check_criterion(fixture.root()).is_err(), "{value}");
    }
}

#[test]
fn test_missing_empty_unpaired_and_invalid_interval() {
    let fixture = Fixture::new();
    assert!(check_criterion(&fixture.root().join("absent")).is_err());
    for (lower, upper) in [(-1.0, 0.1), (0.1, 0.01)] {
        fixture.change("mel", lower, upper);
        assert!(check_criterion(fixture.root()).is_err());
    }
    let path = fixture.root().join("mel/change/estimates.json");
    fs::write(
        path,
        r#"{"mean":{"confidence_interval":{"lower_bound":NaN,"upper_bound":0.03}}}"#,
    )
    .unwrap();
    assert!(check_criterion(fixture.root()).is_err());
    fixture.change("mel", 0.0, 0.03);
    fixture.write(
        "speaker/new/estimates.json",
        json!({"mean":{"point_estimate":1.0}}),
    );
    assert!(check_criterion(fixture.root()).is_err());
}

#[test]
fn test_order_requires_complete_stable_control_and_reverse_inversion() {
    let fixture = Fixture::new();
    fixture.order_interval("reverse", -0.03, 0.01);
    assert!(check_tokenizer_order(fixture.root()).is_err());
    fixture.order_interval("control", -0.05, 0.05);
    check_tokenizer_order(fixture.root()).unwrap();
    fixture.order_interval("control", -0.0587, -0.0458);
    assert!(
        check_tokenizer_order(fixture.root())
            .unwrap_err()
            .to_string()
            .contains("unstable")
    );
    fixture.order_interval("control", -0.01, 0.01);
    fixture.order_interval("reverse", -0.07, -0.06);
    assert!(
        check_tokenizer_order(fixture.root())
            .unwrap_err()
            .to_string()
            .contains("regression")
    );
    fixture.order_interval("reverse", 0.06, 0.08);
    check_tokenizer_order(fixture.root()).unwrap();
}

#[test]
fn test_order_results_cannot_replace_main_gate() {
    let fixture = Fixture::new();
    fixture.order_interval("reverse", -0.1, -0.08);
    fixture.order_interval("control", -0.01, 0.01);
    assert_eq!(check_criterion(fixture.root()).unwrap(), 1);
    fixture.change("mel", 0.06, 0.08);
    assert!(check_criterion(fixture.root()).is_err());
}
