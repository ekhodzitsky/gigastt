use gigastt_quality_tools::{
    digest_bytes,
    resources::{self, Options},
    write_json,
};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn prepare_samples(root: &Path) -> Vec<Value> {
    let mut expected = Vec::new();
    for language in ["ru", "en", "kk", "ky", "uz"] {
        for condition in ["original", "alaw", "mulaw"] {
            let (folder, manifest) = if condition == "original" {
                (
                    "multilingual_1000_20261001",
                    format!("{language}_manifest.json"),
                )
            } else {
                (
                    "multilingual_telephony_20261001",
                    format!("{language}_{condition}_manifest.json"),
                )
            };
            let directory = root
                .join("benchmark/results/multilingual")
                .join(folder)
                .join("manifests");
            fs::create_dir_all(&directory).unwrap();
            let id = format!("{language}-{condition}");
            let filename = format!("{id}.wav");
            let payload = id.as_bytes();
            fs::write(directory.join(&filename), payload).unwrap();
            let checksum = digest_bytes(payload);
            let row = json!({"path":filename,"sha256":checksum,"duration_s":3.2,"id":id});
            write_json(
                &directory.join(manifest),
                &json!({"samples":[row,{"bad":"not selected"}]}),
            )
            .unwrap();
            expected.push(json!({"sha256":checksum,"duration_s":3.2,"id":id,"language":language,"condition":condition}));
        }
    }
    expected
}

#[test]
fn test_fixed_first_recording_selection_and_model_identity() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let expected = prepare_samples(root);
    let inputs = resources::samples(root).unwrap();
    assert_eq!(inputs.len(), 15);
    assert_eq!(
        inputs
            .iter()
            .map(|row| row.identity.clone())
            .collect::<Vec<_>>(),
        expected
    );
    let options = options(root);
    let identity = resources::identity(&options, &inputs).unwrap();
    assert_eq!(identity["samples"], json!(expected));
    assert_eq!(
        identity["models"]["baseline"]["encoder.onnx"]["sha256"],
        digest_bytes(b"weights")
    );
    assert_eq!(identity["models"]["baseline"]["encoder.onnx"]["bytes"], 7);
    assert!(
        identity["models"]["baseline"]
            .get("unrelated.log")
            .is_none()
    );
    assert!(!options.output.exists() && !options.cache.exists());
}

fn options(root: &Path) -> Options {
    let binary = root.join("binary");
    fs::write(&binary, b"bin").unwrap();
    let baseline = root.join("baseline");
    let candidate = root.join("candidate");
    for model in [&baseline, &candidate] {
        fs::create_dir(model).unwrap();
        fs::write(model.join("encoder.onnx"), b"weights").unwrap();
        fs::write(model.join("unrelated.log"), b"ignore").unwrap();
    }
    Options {
        binary,
        baseline_model_dir: baseline,
        candidate_model_dir: candidate,
        output: root.join("report.json"),
        cache: root.join("cache"),
        dry_run: true,
    }
}

#[test]
fn test_mismatched_audio_sha_is_rejected() {
    let temp = tempfile::tempdir().unwrap();
    prepare_samples(temp.path());
    fs::write(
        temp.path().join(
            "benchmark/results/multilingual/multilingual_1000_20261001/manifests/ru-original.wav",
        ),
        b"bad",
    )
    .unwrap();
    assert!(resources::samples(temp.path()).is_err());
}

#[test]
fn test_linux_proc_fields_and_sampled_peaks() {
    let text = "Name:\ttest\nVmRSS:\t111 kB\nVmHWM:\t222 kB\nPss:\t101 kB\nother: 8";
    let fields = resources::fields("status", text).unwrap();
    assert_eq!(
        Value::Object(fields),
        json!({"status_VmRSS_kib":111,"status_VmHWM_kib":222,"status_Pss_kib":101})
    );
    let before = json!({"cpu_s":1.0,"status_VmRSS_kib":123});
    let samples = [
        json!({"cpu_s":2.0,"status_VmRSS_kib":128}),
        json!({"cpu_s":1.5,"status_VmRSS_kib":144}),
    ];
    assert_eq!(
        resources::peaks(&before, &samples).unwrap(),
        json!({"cpu_s":2.0,"status_VmRSS_kib":144})
    );
    assert_eq!(resources::peaks(&before, &[]).unwrap(), json!({}));
    assert!(resources::peaks(&before, &[json!({"cpu_s":2.0})]).is_err());
}
