use gigastt_quality_tools::{
    read_json,
    stitch::{Warmup, casing, delta, wait_ready, warmup_pair},
};
use serde_json::{Value, json};
use std::time::Duration;

fn response(word: &str) -> Value {
    json!({"text":word,"words":[{"word":word,"start":0.1}]})
}

#[test]
fn test_lexical_changes_fail_unconditionally() {
    let error = delta(&response("да"), &response("нет")).unwrap_err();
    assert!(error.to_string().contains("lexical/punctuation change"));
}

#[test]
fn test_timing_warmups_compare_arms_and_preserve_failed_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let base = response("да");
    let candidate = response("нет");
    let bodies = [base, candidate];
    let result = warmup_pair(
        Warmup {
            output: dir.path(),
            head: "rnnt",
            sample: "sample",
        },
        b"audio",
        |i, _| Ok((bodies[i].clone(), 1.0)),
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("lexical/punctuation change")
    );
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn test_timing_warmups_record_allowed_case_changes() {
    let dir = tempfile::tempdir().unwrap();
    let bodies = [response("Да"), response("да")];
    let expected = warmup_pair(
        Warmup {
            output: dir.path(),
            head: "rnnt",
            sample: "sample",
        },
        b"audio",
        |i, _| Ok((bodies[i].clone(), 1.0)),
    )
    .unwrap();
    assert_eq!(expected, bodies);
    let changes: Value = read_json(&dir.path().join("warmup-rnnt-sample-changes.json")).unwrap();
    assert_eq!(changes[0]["candidate"], "да");
}

#[test]
fn test_startup_waits_for_model_readiness() {
    let mut probes = 0;
    let mut sleeps = Vec::new();
    wait_ready(
        || Ok(false),
        || {
            probes += 1;
            probes == 2
        },
        |delay| sleeps.push(delay),
        Duration::from_secs(120),
    )
    .unwrap();
    assert_eq!(probes, 2);
    assert_eq!(sleeps, [Duration::from_millis(50)]);
}

#[test]
fn test_insertion_does_not_shift_capitalization() {
    let result = casing("Мы приехали в Москву.", "Мы уже приехали в москву.").unwrap();
    assert_eq!(result["aligned_words"], 4);
    assert_eq!(result["initial_case_errors"], 1);
    assert_eq!(result["capitalization_tp_fp_fn"], json!([1, 0, 1]));
    assert_eq!(
        result["case_sensitive_sdi"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .sum::<u64>(),
        2
    );
}

#[test]
fn test_capitalization_false_positive() {
    let result = casing("Он сказал и ушёл.", "Он сказал И ушёл.").unwrap();
    assert_eq!(result["initial_case_errors"], 1);
    assert_eq!(result["capitalization_tp_fp_fn"], json!([1, 1, 0]));
}

#[test]
fn test_lexical_substitution_is_not_a_case_error() {
    let result = casing("Мы встретили Ивана.", "Мы встретили петра.").unwrap();
    assert_eq!(result["aligned_words"], 2);
    assert_eq!(result["initial_case_errors"], 0);
    assert_eq!(
        result["case_sensitive_sdi"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .sum::<u64>(),
        1
    );
}

#[test]
fn test_delta_accepts_only_case_and_preserves_context() {
    let a = json!({"text":"И","duration":1,"words":[{"word":"И","start":0.1,"end":0.2}]});
    let mut b = json!({"text":"и","duration":1,"words":[{"word":"и","start":0.1,"end":0.2}]});
    let changes = delta(&a, &b).unwrap();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0]["context"], "И");
    b["words"][0]["end"] = json!(0.3);
    assert!(delta(&a, &b).unwrap_err().to_string().contains("metadata"));
}

#[test]
fn test_delta_rejects_punctuation_change() {
    assert!(
        delta(&response("Да."), &response("Да!"))
            .unwrap_err()
            .to_string()
            .contains("punctuation")
    );
}

#[test]
fn test_casing_matches_frozen_python_oracle_vectors() {
    let vectors: Vec<Value> = serde_json::from_str(include_str!("casing.json")).unwrap();
    for vector in vectors {
        let reference = vector["reference"].as_str().unwrap();
        let hypothesis = vector["hypothesis"].as_str().unwrap();
        assert_eq!(
            casing(reference, hypothesis).unwrap(),
            vector["expected"],
            "{reference:?} / {hypothesis:?}"
        );
    }
}

#[test]
fn test_http_measurement_sends_exact_wave_and_reads_json() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let worker = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let (headers, body) = read_http_request(&mut stream);
        assert!(headers.starts_with("POST /v1/transcribe HTTP/1.1\r\n"));
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("content-type: audio/wav")
        );
        assert!(headers.to_ascii_lowercase().contains("connection: close"));
        assert_eq!(body, b"wav bytes");
        let response = b"{\"text\":\"ok\"}";
        use std::io::Write;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response.len()
        )
        .unwrap();
        stream.write_all(response).unwrap();
    });
    let (response, elapsed) = gigastt_quality_tools::stitch::request(port, b"wav bytes").unwrap();
    assert_eq!(response, json!({"text":"ok"}));
    assert!(elapsed >= 0.0 && elapsed.is_finite());
    worker.join().unwrap();
}

fn read_http_request(stream: &mut std::net::TcpStream) -> (String, Vec<u8>) {
    use std::io::{BufRead, BufReader, Read};
    let mut reader = BufReader::new(stream);
    let mut headers = String::new();
    let mut length = None;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = Some(value.trim().parse().unwrap());
        }
        headers.push_str(&line);
    }
    let mut body = vec![0; length.unwrap()];
    reader.read_exact(&mut body).unwrap();
    (headers, body)
}
