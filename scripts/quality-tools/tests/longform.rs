use gigastt_quality_tools::{
    longform::{self, CompareOptions, ResidualOptions},
    prepare::Manifest,
    read_json, write_json,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

#[test]
fn test_resource_guard_requires_dedicated_service() {
    assert!(longform::validate_limits("/user.slice/benchmark.service", "100000").is_ok());
    for (group, limit) in [
        ("/user.slice/benchmark.service", "max"),
        ("/user.slice/app-orca.service", "100"),
        ("/user.slice/app.scope", "100"),
    ] {
        assert!(longform::validate_limits(group, limit).is_err());
    }
}

#[test]
fn test_quiet_boundary_uses_quietest_region_or_midpoint() {
    let loud = i16::MAX.to_le_bytes().repeat(32000);
    assert_eq!(longform::quiet_boundary(&loud), 1.0);
    let silence = vec![0; 64000];
    assert_eq!(longform::quiet_boundary(&silence), 1.0);
    let mut mixed = loud.clone();
    mixed[8000..11200].fill(0);
    assert!((longform::quiet_boundary(&mixed) - 0.3).abs() < 1e-9);
    assert_eq!(longform::quiet_boundary(&silence[..4800]), 1.0);
}

fn report(path: &Path, changed: bool) -> Vec<Value> {
    fs::create_dir(path).unwrap();
    write_json(
        &path.join("metadata.json"),
        &json!({"manifest_sha256":"pin"}),
    )
    .unwrap();
    let mut rows = Vec::new();
    for shift in [0, 3, 22] {
        let id = format!("sample-rnnt-{shift}-serial");
        let different = changed && shift == 3;
        let text = if different { "one other" } else { "one two" };
        let row = json!({"id":id,"head":"rnnt","sample":"sample","shift":shift,"mode":"serial",
            "reference_words":2,"sdi":if different{[1,0,0]}else{[0,0,0]},
            "text":text,"wall_seconds":2.0,"audio_seconds":10.0+shift as f64,"peak_rss_kib":100});
        write_json(
            &path.join(format!("{id}.json")),
            &json!({"words":[{"word":text}]}),
        )
        .unwrap();
        rows.push(row);
    }
    write_json(&path.join("results.json"), &rows).unwrap();
    rows
}

#[test]
fn test_geometry_compare_preserves_regression_evidence() {
    let temp = tempfile::tempdir().unwrap();
    let baseline = temp.path().join("base");
    let candidate = temp.path().join("candidate");
    report(&baseline, false);
    report(&candidate, true);
    let options = CompareOptions {
        baseline,
        candidate: candidate.clone(),
        subset: false,
    };
    assert!(longform::compare(&options).unwrap());
    let summary: Value = read_json(&candidate.join("comparison.json")).unwrap();
    assert_eq!(summary["rnnt/serial"]["candidate_sdi"], json!([1, 0, 0]));
    assert_eq!(
        summary["rnnt/serial"]["changed"].as_array().unwrap().len(),
        1
    );
    let disagreements: Vec<Value> = read_json(&candidate.join("shift-disagreement.json")).unwrap();
    assert_eq!(disagreements.len(), 4);
    assert_eq!(disagreements[2]["sdi_vs_unshifted"], json!([1, 0, 0]));
}

#[test]
fn test_geometry_compare_rejects_manifest_and_case_mismatch() {
    let temp = tempfile::tempdir().unwrap();
    let baseline = temp.path().join("base");
    let candidate = temp.path().join("candidate");
    report(&baseline, false);
    let mut rows = report(&candidate, false);
    let options = CompareOptions {
        baseline,
        candidate: candidate.clone(),
        subset: false,
    };
    rows.pop();
    write_json(&candidate.join("results.json"), &rows).unwrap();
    assert!(longform::compare(&options).is_err());
    let options = CompareOptions {
        subset: true,
        ..options
    };
    assert!(!longform::compare(&options).unwrap());
    write_json(
        &candidate.join("metadata.json"),
        &json!({"manifest_sha256":"other"}),
    )
    .unwrap();
    assert!(longform::compare(&options).is_err());
}

#[test]
fn test_residual_disagreements_keep_reference_verdicts() {
    let temp = tempfile::tempdir().unwrap();
    let output = temp.path().join("residual.json");
    let manifest: Manifest = serde_json::from_value(
        json!({"samples":[{"id":"sample","file":"x","sha256":"x","reference":"one two"}]}),
    )
    .unwrap();
    for head in ["rnnt", "e2e_rnnt", "ml_ctc"] {
        for shift in [0, 3, 22] {
            let words = json!([{"word":"one","start":shift as f64+0.1,"end":shift as f64+0.2,"confidence":0.99},
                {"word":if shift==3{"other"}else{"two"},"start":shift as f64+0.3,"end":shift as f64+0.4,"confidence":0.9}]);
            write_json(
                &temp
                    .path()
                    .join(format!("sample-{head}-{shift}-serial.json")),
                &json!({"words":words}),
            )
            .unwrap();
        }
    }
    let options = ResidualOptions {
        run: temp.path().to_owned(),
        windows: None,
        sample: "sample".to_owned(),
        output: output.clone(),
    };
    longform::residuals(&options, &manifest).unwrap();
    let result: Value = read_json(&output).unwrap();
    let row = &result["heads"]["rnnt"]["disagreements"]["3"]["items"][0];
    assert_eq!(row["op"], "sub");
    assert_eq!(row["shift0"]["vs_reference"], json!(["eq", "two"]));
    assert_eq!(row["shifted"]["vs_reference"], json!(["sub", "two"]));
    assert_eq!(
        result["heads"]["rnnt"]["sdi_vs_reference"]["3"],
        json!([1, 0, 0])
    );
}
