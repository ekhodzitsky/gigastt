use gigastt_quality_tools::{
    digest,
    short::{check, evidence_digest},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tempfile::TempDir;

struct Fixture {
    _directory: TempDir,
    manifest: PathBuf,
    release: Value,
    report: Value,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let manifest = directory.path().join("manifest.json");
        fs::write(
            &manifest,
            serde_json::to_vec(&json!({"samples":[
                {"filename":"a.wav","reference":"one two"},
                {"filename":"empty.wav","reference":""}
            ]}))
            .unwrap(),
        )
        .unwrap();
        let release = json!({"heads":{"rnnt":{
            "baseline_encoder_sha256":"a".repeat(64),"candidate_encoder_sha256":"b".repeat(64),
            "source_files":{"v3_rnnt_encoder.onnx":"c".repeat(64),"v3_vocab.txt":"d".repeat(64)}
        }}});
        let sample = json!({"file":"a.wav","text":"one two","errors":0,"reference_words":2,"raw_errors":0,"raw_reference_words":2});
        let result = json!({"errors":0,"reference_words":2,"wer":0,"raw_errors":0,"raw_reference_words":2,"raw_wer":0,"details":[sample]});
        let report = initial_report(&manifest, result);
        Self {
            _directory: directory,
            manifest,
            release,
            report,
        }
    }

    fn check(&self) -> anyhow::Result<Vec<String>> {
        check(&self.report, &self.manifest, &self.release)
    }

    fn regress(&mut self) {
        let candidate = &mut self.report["results"]["rnnt"]["candidate"];
        candidate["errors"] = json!(1);
        candidate["raw_errors"] = json!(1);
        candidate["wer"] = json!(0.5);
        candidate["raw_wer"] = json!(0.5);
        candidate["details"][0]["text"] = json!("one other");
        candidate["details"][0]["errors"] = json!(1);
        candidate["details"][0]["raw_errors"] = json!(1);
    }

    fn approve(&mut self) {
        self.regress();
        self.release["short_form_transition"]["rnnt"] = json!({
            "evidence_sha256":evidence_digest(&self.report,"rnnt").unwrap(),
            "baseline_errors":0,"max_candidate_errors":1,
        });
    }
}

fn initial_report(manifest: &Path, result: Value) -> Value {
    json!({"schema":1,"wer_unit":"fraction","samples":1,"nominal_samples":2,
        "skipped_empty_references":1,"manifest_sha256":digest(manifest).unwrap(),
        "audio_sha256":{"a.wav":"e".repeat(64)},"models":{"rnnt":{
            "baseline":{"files":{"v3_rnnt_encoder_int8.onnx":"a".repeat(64),"v3_vocab.txt":"d".repeat(64)}},
            "candidate":{"files":{"v3_rnnt_encoder_int8.onnx":"b".repeat(64),"v3_vocab.txt":"d".repeat(64)}}
        }},"results":{"rnnt":{"baseline":result.clone(),"candidate":result}}})
}

#[test]
fn test_identical_transcripts_pass() {
    assert!(Fixture::new().check().unwrap().is_empty());
}

#[test]
fn test_short_form_regression_blocks_publication() {
    let mut f = Fixture::new();
    f.regress();
    assert_eq!(
        f.check().unwrap(),
        ["rnnt: Golos word errors increased from 0 to 1"]
    );
}

#[test]
fn test_report_cannot_hide_transcript_errors() {
    let mut f = Fixture::new();
    f.report["results"]["rnnt"]["candidate"]["details"][0]["text"] = json!("one other");
    assert!(f.check().is_err());
}

#[test]
fn test_explicit_approval_accepts_only_measured_transcripts_and_models() {
    let mut f = Fixture::new();
    f.approve();
    assert!(f.check().unwrap().is_empty());
    f.report["results"]["rnnt"]["candidate"]["wall_seconds"] = json!(123);
    assert!(f.check().unwrap().is_empty());
    f.report["results"]["rnnt"]["candidate"]["details"][0]["text"] = json!("one different");
    assert!(!f.check().unwrap().is_empty());
}

#[test]
fn test_approval_does_not_follow_a_future_recipe_change() {
    let mut f = Fixture::new();
    f.approve();
    f.release["heads"]["rnnt"]["candidate_encoder_sha256"] = json!("f".repeat(64));
    f.report["models"]["rnnt"]["candidate"]["files"]["v3_rnnt_encoder_int8.onnx"] =
        json!("f".repeat(64));
    assert!(!f.check().unwrap().is_empty());
}

#[test]
fn test_approval_does_not_exceed_explicit_error_budget() {
    let mut f = Fixture::new();
    f.approve();
    f.release["short_form_transition"]["rnnt"]["max_candidate_errors"] = json!(0);
    assert!(!f.check().unwrap().is_empty());
}

#[test]
fn test_approval_does_not_cover_different_audio() {
    let mut f = Fixture::new();
    f.approve();
    f.report["audio_sha256"]["a.wav"] = json!("f".repeat(64));
    assert!(!f.check().unwrap().is_empty());
}

#[test]
fn test_unmeasured_model_or_companion_is_rejected() {
    for name in ["v3_rnnt_encoder_int8.onnx", "v3_vocab.txt"] {
        let mut f = Fixture::new();
        f.report["models"]["rnnt"]["candidate"]["files"][name] = json!("f".repeat(64));
        assert!(f.check().is_err());
    }
}

#[test]
fn test_incomplete_or_changed_corpus_is_rejected() {
    for mutation in 0..4 {
        let mut f = Fixture::new();
        match mutation {
            0 => f.report["results"]["rnnt"]["candidate"]["details"] = json!([]),
            1 => f.report["audio_sha256"] = json!({}),
            2 => f.report["manifest_sha256"] = json!("f".repeat(64)),
            _ => f.report["results"]["rnnt"]["candidate"]["wer"] = Value::Null,
        }
        assert!(f.check().is_err(), "{mutation}");
    }
}
