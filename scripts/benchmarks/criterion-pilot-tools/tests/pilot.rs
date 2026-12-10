//! Model-free diagnostic outcome, fixed schedule and raw provenance tests.

use gigastt_criterion_pilot_tools::{
    CASES, assess, binary_hash, read_json, read_measurement, run_with, validated_binaries,
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

#[test]
fn test_known_regression() {
    assert_eq!(
        assess(&[(100.0, 100.0); 7], &[(100.0, 110.0); 7]).unwrap()["outcome"],
        "regression"
    );
}

#[test]
fn test_noise_is_not_pass_or_regression() {
    let mut control = [(100.0, 100.0); 7];
    control[0].1 = 109.0;
    assert_eq!(
        assess(&control, &[(100.0, 110.0); 7]).unwrap()["outcome"],
        "unstable_control"
    );
    let mut comparison = [(100.0, 100.0); 7];
    comparison[0].1 = 107.0;
    assert_eq!(
        assess(&[(100.0, 100.0); 7], &comparison).unwrap()["outcome"],
        "inconclusive"
    );
}

#[test]
fn test_complete_stable_control() {
    let controls = [
        (100.0, 96.0),
        (100.0, 104.0),
        (100.0, 96.0),
        (100.0, 104.0),
        (100.0, 96.0),
        (100.0, 104.0),
        (100.0, 100.0),
    ];
    let result = assess(&controls, &[(100.0, 103.0); 7]).unwrap();
    assert_eq!(result["outcome"], "within_limit");
    assert_eq!(result["aa"]["median_ratio"], 1.0);
    assert_eq!(result["aa"]["median_interval"], json!([0.96, 1.04]));
}

#[test]
fn test_missing_control_or_invalid_sample() {
    for control in [
        vec![],
        vec![(100.0, 100.0); 6],
        vec![(100.0, f64::NAN); 7],
        vec![(0.0, 100.0); 7],
    ] {
        assert!(assess(&control, &[(100.0, 100.0); 7]).is_err());
    }
}

#[test]
fn test_raw_sample_required() {
    let temp = tempfile::tempdir().unwrap();
    let baseline = temp.path().join("case/main");
    fs::create_dir_all(&baseline).unwrap();
    fs::write(
        baseline.join("estimates.json"),
        json!({"mean":{"point_estimate":3}}).to_string(),
    )
    .unwrap();
    assert!(read_measurement(temp.path(), "case").is_err());
    fs::write(
        baseline.join("sample.json"),
        json!({"iters":vec![1;10],"times":vec![3;10]}).to_string(),
    )
    .unwrap();
    assert_eq!(read_measurement(temp.path(), "case").unwrap(), 3);
    fs::write(
        baseline.join("sample.json"),
        json!({"iters":vec![1;9],"times":vec![3;10]}).to_string(),
    )
    .unwrap();
    assert!(read_measurement(temp.path(), "case").is_err());
    fs::write(
        baseline.join("sample.json"),
        json!({"iters":vec![true;10],"times":vec![3;10]}).to_string(),
    )
    .unwrap();
    assert!(read_measurement(temp.path(), "case").is_err());
}

struct Fixture {
    _temp: tempfile::TempDir,
    root: PathBuf,
    source: PathBuf,
    provenance: Value,
}

impl Fixture {
    fn new() -> Self {
        let _temp = tempfile::tempdir().unwrap();
        let root = _temp.path().canonicalize().unwrap();
        let mut provenance = json!({});
        for side in ["base", "candidate"] {
            let target = root.join(side);
            fs::create_dir(&target).unwrap();
            let mut artifacts = Vec::new();
            for (name, _) in CASES {
                let binary = target.join(name);
                fs::write(&binary, format!("{side}{name}")).unwrap();
                artifacts.push(json!({"target":name,"kind":["bench"],"path":binary,"sha256":binary_hash(&binary).unwrap()}));
            }
            provenance[side] = json!({"target_dir":target,"executables":artifacts});
        }
        let source = root.join("gate/build-provenance.json");
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        fs::write(&source, provenance.to_string()).unwrap();
        Self {
            _temp,
            root,
            source,
            provenance,
        }
    }
}

fn assert_schedule(report: &Value) {
    assert_eq!(report["complete"], true);
    for case in report["cases"].as_object().unwrap().values() {
        assert_eq!(case["outcome"], "within_limit");
        for (i, block) in case["measurements"].as_array().unwrap().iter().enumerate() {
            assert_eq!(block["index"], i / 2);
            assert_eq!(
                block["order"],
                if (i / 2).is_multiple_of(2) {
                    json!(["a", "b"])
                } else {
                    json!(["b", "a"])
                }
            );
            assert_eq!(block["mode"], ["aa", "ab"][(i / 2 + i) % 2]);
            assert_eq!(
                block["arms"]["a"]["binary_sha256"] == block["arms"]["b"]["binary_sha256"],
                block["mode"] == "aa"
            );
        }
    }
}

#[test]
fn test_fixed_schedule_and_executable_identities() {
    let f = Fixture::new();
    let output = f.root.join("pilot");
    let mut calls = 0;
    run_with(&f.source, &output, &f.root, |binary, _, _, _| {
        calls += 1;
        Ok(json!({"mean_ns":100,"binary_sha256":binary.sha256}))
    })
    .unwrap();
    assert_eq!(calls, 4 * 7 * 2 * 2);
    let report = read_json(&output.join("report.json")).unwrap();
    assert_schedule(&report);
    assert_eq!(
        read_json(&output.join("build-provenance.json")).unwrap(),
        f.provenance
    );
    let path = f.provenance["base"]["executables"][0]["path"]
        .as_str()
        .unwrap();
    fs::write(path, "changed").unwrap();
    assert!(
        validated_binaries(&f.provenance)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch")
    );
}

#[test]
fn test_cannot_contaminate_gate_directory() {
    let temp = tempfile::tempdir().unwrap();
    let result = run_with(
        &temp.path().join("build-provenance.json"),
        &temp.path().join("pilot"),
        temp.path(),
        |_, _, _, _| panic!("must not measure"),
    );
    assert!(result.unwrap_err().to_string().contains("separate"));
}

#[test]
fn test_failure_keeps_incomplete_raw_report() {
    let f = Fixture::new();
    let output = f.root.join("pilot");
    let mut calls = 0;
    let result = run_with(&f.source, &output, &f.root, |binary, _, _, _| {
        calls += 1;
        if calls == 2 {
            anyhow::bail!("failed sample");
        }
        Ok(json!({"mean_ns":100,"binary_sha256":binary.sha256}))
    });
    assert!(result.is_err());
    let report = read_json(&output.join("report.json")).unwrap();
    assert_eq!(report["complete"], false);
    assert_eq!(
        report["cases"][CASES[0].1[0]]["measurements"][0]["arms"]["a"]["mean_ns"],
        100
    );
}
