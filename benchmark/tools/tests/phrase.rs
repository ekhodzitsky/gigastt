//! Regression coverage for exact windows, text/timestamp alignment and privacy.
use gigastt_benchmark_tools::{
    phrase::{
        alignment::{self, Word},
        extract,
    },
    wav,
};
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output},
};

#[test]
fn test_exact_interior_positions_and_tail_rejection() {
    assert_eq!(
        alignment::window_starts(&[823.5, 1087.8, 1172.7], 32_652_800).unwrap(),
        [814, 1078, 1166]
    );
    assert_eq!(
        alignment::window_starts(&[23., 24., 23.], 1_600_000).unwrap(),
        [22]
    );
    for positions in [
        vec![],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![-1.],
        vec![99.],
        vec![1.; 9],
    ] {
        assert!(alignment::window_starts(&positions, 1_600_000).is_err());
    }
}

#[test]
fn test_extract_preserves_nonzero_pcm_offset() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source.wav");
    let output = temp.path().join("windows");
    let pcm: Vec<u8> = (0..100 * 16000)
        .flat_map(|i| ((i % 32749) as i16).to_le_bytes())
        .collect();
    wav::write_mono_pcm16(&source, 16000, &pcm).unwrap();
    let windows = extract::extract(&source, &output, &[23.]).unwrap();
    assert_eq!(windows.len(), 1);
    assert_eq!((windows[0].start, windows[0].end), (22, 46));
    assert_eq!(
        wav::read(&output.join(&windows[0].file)).unwrap().data,
        pcm[22 * 32000..46 * 32000]
    );
    assert!(extract::extract(&source, &output, &[23.]).is_err());
}

#[test]
fn test_wrong_audio_format_before_output_creation() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source.wav");
    let output = temp.path().join("windows");
    wav::write_mono_pcm16(&source, 8000, &vec![0; 64000]).unwrap();
    assert!(extract::extract(&source, &output, &[0.]).is_err());
    assert!(!output.exists());
}

#[test]
fn test_timestamp_shift_separate_from_text_changes() {
    let local = [Word {
        text: "Привет,",
        start: 2.0,
    }];
    let shifted = [Word {
        text: "привет",
        start: 25.0,
    }];
    let aligned = alignment::compare(&shifted, &local, 22).unwrap();
    assert_eq!(aligned["text_opcodes"], json!([]));
    assert_eq!(aligned["local_starts_without_full_start"], json!([24.0]));
    let different = [Word {
        text: "пока",
        start: 24.0,
    }];
    let result = alignment::compare(&different, &local, 22).unwrap();
    assert_eq!(result["text_opcodes"][0]["operation"], "replace");
    assert_eq!(result["local_starts_without_full_start"], json!([]));
}

#[test]
fn test_unicode_full_casefold_and_matching_ties() {
    let local = [Word {
        text: "Straße",
        start: 2.0,
    }];
    let full = [Word {
        text: "STRASSE",
        start: 24.0,
    }];
    assert_eq!(
        alignment::compare(&full, &local, 22).unwrap()["local_tokens"],
        json!(["strasse"])
    );
    let local: [Word; 4] = ["a", "b", "a", "c"].map(|text| Word { text, start: 2.0 });
    let full: [Word; 5] = ["a", "a", "b", "d", "c"].map(|text| Word { text, start: 24.0 });
    let result = alignment::compare(&full, &local, 22).unwrap();
    assert_eq!(
        result["text_opcodes"],
        json!([
            {"operation":"insert","local_tokens":[],"full_tokens":["a"]},
            {"operation":"replace","local_tokens":["a"],"full_tokens":["d"]}
        ])
    );
}

#[test]
fn test_invalid_word_times_fail_closed() {
    for response in [
        json!({}),
        json!([]),
        json!({"words":[{"word":"x","start":2,"end":1}]}),
        json!({"words":[{"word":"x","start":true,"end":1}]}),
        json!({"words":[{"word":"x","start":null,"end":1}]}),
        json!({"words":[{"word":"x","start":2,"end":3},{"word":"y","start":1,"end":2}]}),
    ] {
        assert!(alignment::validate_words(&response).is_err());
    }
}

struct Fixture {
    _temp: tempfile::TempDir,
    root: PathBuf,
    audio: PathBuf,
    models: PathBuf,
    binary: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let audio = root.join("private-meeting.wav");
        wav::write_mono_pcm16(&audio, 16000, &vec![0; 100 * 32000]).unwrap();
        let models = root.join("source-models");
        fs::create_dir(&models).unwrap();
        for suffix in [
            "encoder_int8.onnx",
            "decoder.onnx",
            "joint.onnx",
            "vocab.txt",
        ] {
            fs::write(
                models.join(format!("v3_e2e_rnnt_{suffix}")),
                b"model fixture",
            )
            .unwrap();
        }
        let binary = root.join("fake-gigastt");
        Self {
            _temp: temp,
            root,
            audio,
            models,
            binary,
        }
    }

    fn script(&self, script: &str) {
        fs::write(&self.binary, script).unwrap();
        fs::set_permissions(&self.binary, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn run(&self, output: &Path, timeout: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_phrase-loss-diagnostic"))
            .args(["--audio"])
            .arg(&self.audio)
            .args(["--model-dir"])
            .arg(&self.models)
            .args(["--binary"])
            .arg(&self.binary)
            .args(["--output"])
            .arg(output)
            .args(["--at", "23", "--timeout", timeout])
            .env("GIGASTT_VAD", "true")
            .env("RUST_LOG", "debug")
            .output()
            .unwrap()
    }
}

const MOCK: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo 'fixture binary'; exit 0; fi
if env | grep -q '^GIGASTT_'; then exit 7; fi
if [ -n "${RUST_LOG+x}" ]; then exit 8; fi
offline=no
while [ "$#" -gt 0 ]; do
 case "$1" in
 --offline) offline=yes; shift ;;
 --output) out="$2"; shift 2 ;;
 --punctuation|--itn) [ "$2" = "off" ] || exit 9; shift 2 ;;
 --file-window-concurrency) [ "$2" = 1 ] || exit 10; shift 2 ;;
 *) shift ;;
 esac
done
[ "$offline" = yes ] || exit 11
case "${out##*/}" in full-*) start=24 ;; *) start=2 ;; esac
printf '{"text":"PRIVATE","words":[{"word":"PRIVATE","start":%s,"end":%s.5}]}' "$start" "$start" > "$out"
echo 'execution provider bound execution_provider="cpu"'
case "${out##*/}" in
full-cold.json) echo 'loading source model and refreshing optimized graph cache' ;;
*) echo 'loaded fresh optimized graph cache' ;;
esac
"#;

#[test]
fn test_private_runner_summary_and_existing_output_rejection() {
    let fixture = Fixture::new();
    fixture.script(MOCK);
    let output = fixture.root.join("result");
    let result = fixture.run(&output, "10");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let summary = fs::read_to_string(output.join("summary.json")).unwrap();
    assert!(!summary.contains("PRIVATE"));
    assert!(!summary.contains(fixture.root.to_str().unwrap()));
    let summary: Value = serde_json::from_str(&summary).unwrap();
    assert_eq!(
        summary["windows"][0]["comparisons"]["full-warm"]["text_equal"],
        true
    );
    assert_eq!(summary["complete"], true);
    assert_eq!(summary["ground_truth_available"], false);
    assert_eq!(output.metadata().unwrap().permissions().mode() & 0o077, 0);
    assert!(!fixture.run(&output, "10").status.success());
}

#[test]
fn test_runner_timeout_and_unconfirmed_cache_do_not_complete() {
    let fixture = Fixture::new();
    fixture.script(
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo fixture; exit 0; fi\nexec sleep 30\n",
    );
    let slow = fixture.root.join("slow");
    assert!(!fixture.run(&slow, "0.05").status.success());
    assert!(!slow.join("full-cold.json").exists());
    assert!(!slow.join("summary.json").exists());
    for (name, script) in [
        (
            "no-cache",
            MOCK.replace("loaded fresh optimized graph cache", "missing graph cache"),
        ),
        (
            "fallback",
            MOCK.replace(
                "execution provider bound execution_provider=\"cpu\"",
                "falling back to CPU execution provider",
            ),
        ),
    ] {
        fixture.script(&script);
        let output = fixture.root.join(name);
        assert!(!fixture.run(&output, "10").status.success());
        assert!(!output.join("summary.json").exists());
    }
}
