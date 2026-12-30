use super::*;
use axum::http::header;
use gigastt_core::inference::{TranscribeResult, WordInfo};

fn sample_result() -> TranscribeResult {
    TranscribeResult {
        text: "привет мир".into(),
        words: vec![
            WordInfo::new("привет", 0.0, 0.5, 0.98, None),
            WordInfo::new("мир", 1.6, 2.0, 0.97, None),
        ],
        duration_s: 2.0,
        confidence: Some(0.975),
    }
}

#[test]
fn test_response_format_parse() {
    assert_eq!(
        OpenAIResponseFormat::parse("json").unwrap(),
        OpenAIResponseFormat::Json
    );
    assert_eq!(
        OpenAIResponseFormat::parse("TEXT").unwrap(),
        OpenAIResponseFormat::Text
    );
    assert_eq!(
        OpenAIResponseFormat::parse("verbose_json").unwrap(),
        OpenAIResponseFormat::VerboseJson
    );
    assert!(OpenAIResponseFormat::parse("docx").is_err());
}

#[test]
fn test_normalize_language() {
    assert_eq!(normalize_language("Russian"), "ru");
    assert_eq!(normalize_language("en-US"), "en");
    assert_eq!(normalize_language(""), "ru");
    assert_eq!(normalize_language("kk"), "kk");
    assert_eq!(normalize_language("pt-BR"), "pt-br");
}

#[test]
fn test_apply_form_fields_and_finalize() {
    let mut opts = OpenAITranscriptionOptions::default();
    apply_openai_form_field(&mut opts, "model", b"whisper-1").unwrap();
    apply_openai_form_field(&mut opts, "language", b"Russian").unwrap();
    apply_openai_form_field(&mut opts, "response_format", b"verbose_json").unwrap();
    apply_openai_form_field(&mut opts, "timestamp_granularities[]", b"word").unwrap();
    apply_openai_form_field(&mut opts, "prompt", b"ignored").unwrap();
    apply_openai_form_field(&mut opts, "temperature", b"0").unwrap();
    finalize_openai_options(&mut opts).unwrap();

    assert_eq!(opts.model.as_deref(), Some("whisper-1"));
    assert_eq!(opts.language.as_deref(), Some("Russian"));
    assert_eq!(opts.response_format, OpenAIResponseFormat::VerboseJson);
    assert!(opts.include_words);
    // word-only request must not force segments on.
    assert!(!opts.include_segments);
}

#[test]
fn test_finalize_defaults_segments_for_verbose() {
    let mut opts = OpenAITranscriptionOptions {
        response_format: OpenAIResponseFormat::VerboseJson,
        ..Default::default()
    };
    finalize_openai_options(&mut opts).unwrap();
    assert!(opts.include_segments);
    assert!(!opts.include_words);
}

#[test]
fn test_stream_flag_and_incompatible_format() {
    let mut opts = OpenAITranscriptionOptions::default();
    apply_openai_form_field(&mut opts, "stream", b"true").unwrap();
    assert!(opts.stream);
    finalize_openai_options(&mut opts).unwrap();

    let mut opts = OpenAITranscriptionOptions {
        stream: true,
        response_format: OpenAIResponseFormat::Srt,
        ..Default::default()
    };
    let err = finalize_openai_options(&mut opts).unwrap_err();
    assert!(err.contains("stream=true"));
}

#[test]
fn test_stream_assembler_grows_and_finalizes() {
    let mut a = OpenAIStreamAssembler::new();
    assert_eq!(a.push_segment("привет", false).as_deref(), Some("привет"));
    assert_eq!(a.push_segment("привет мир", false).as_deref(), Some(" мир"));
    assert_eq!(a.push_segment("привет мир", true).as_deref(), None);
    assert_eq!(a.text(), "привет мир");
    // Second utterance
    assert_eq!(
        a.push_segment("как дела", true).as_deref(),
        Some(" как дела")
    );
    assert_eq!(a.text(), "привет мир как дела");
}

#[test]
fn test_sse_payloads() {
    let long = "привет 🌍".repeat(4096);
    for (input, escaped) in [
        ("", ""),
        (" hi", " hi"),
        ("hello", "hello"),
        ("猫 \"a\"\\b\n\t", r#"猫 \"a\"\\b\n\t"#),
        (long.as_str(), long.as_str()),
    ] {
        assert_eq!(
            sse_delta_payload(input),
            format!(r#"{{"type":"transcript.text.delta","delta":"{escaped}"}}"#)
        );
        assert_eq!(
            sse_done_payload(input),
            format!(r#"{{"type":"transcript.text.done","text":"{escaped}"}}"#)
        );
    }
}

#[test]
fn test_invalid_response_format_field() {
    let mut opts = OpenAITranscriptionOptions::default();
    let err = apply_openai_form_field(&mut opts, "response_format", b"pdf").unwrap_err();
    assert!(err.contains("response_format"));
}

#[test]
fn test_json_response_is_text_only() {
    let resp = OpenAIJsonResponse {
        text: "привет".into(),
    };
    let v = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["text"], "привет");
    assert_eq!(v.as_object().unwrap().len(), 1);
}

#[test]
fn test_verbose_default_has_segments_no_words() {
    let result = sample_result();
    let mut opts = OpenAITranscriptionOptions {
        response_format: OpenAIResponseFormat::VerboseJson,
        language: Some("ru".into()),
        ..Default::default()
    };
    finalize_openai_options(&mut opts).unwrap();
    let v = serde_json::to_value(build_verbose_response(&result, &opts)).unwrap();
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["language"], "ru");
    assert_eq!(v["duration"], 2.0);
    assert_eq!(v["text"], "привет мир");
    assert!(v["segments"].is_array());
    // Two words with a long pause → two segments.
    assert_eq!(v["segments"].as_array().unwrap().len(), 2);
    assert!(v.get("words").is_none());
    // Whisper-shaped segment fields present.
    assert_eq!(v["segments"][0]["id"], 0);
    assert!(
        v["segments"][0]["text"]
            .as_str()
            .unwrap()
            .contains("привет")
    );
}

#[test]
fn test_verbose_word_granularity() {
    let result = sample_result();
    let mut opts = OpenAITranscriptionOptions {
        response_format: OpenAIResponseFormat::VerboseJson,
        include_words: true,
        include_segments: false,
        language: Some("English".into()),
        ..Default::default()
    };
    finalize_openai_options(&mut opts).unwrap();
    let v = serde_json::to_value(build_verbose_response(&result, &opts)).unwrap();
    assert_eq!(v["language"], "en");
    assert!(v.get("segments").is_none());
    assert_eq!(v["words"].as_array().unwrap().len(), 2);
    assert_eq!(v["words"][0]["word"], "привет");
    assert_eq!(v["words"][0]["start"], 0.0);
    assert_eq!(v["words"][0]["end"], 0.5);
}

#[test]
fn test_verbose_both_granularities() {
    let result = sample_result();
    let mut opts = OpenAITranscriptionOptions {
        response_format: OpenAIResponseFormat::VerboseJson,
        include_words: true,
        include_segments: true,
        ..Default::default()
    };
    finalize_openai_options(&mut opts).unwrap();
    let v = serde_json::to_value(build_verbose_response(&result, &opts)).unwrap();
    assert!(v["segments"].is_array());
    assert!(v["words"].is_array());
}

#[test]
fn test_render_json_and_text_content_types() {
    let result = sample_result();
    let json_opts = OpenAITranscriptionOptions::default();
    let resp = render_openai_response(&result, &json_opts);
    assert_eq!(resp.status(), StatusCode::OK);

    let text_opts = OpenAITranscriptionOptions {
        response_format: OpenAIResponseFormat::Text,
        ..Default::default()
    };
    let resp = render_openai_response(&result, &text_opts);
    assert_eq!(resp.status(), StatusCode::OK);
    let ct = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(ct.starts_with("text/plain"), "got {ct}");
}

#[test]
fn test_render_srt_and_vtt() {
    let result = sample_result();
    for fmt in [OpenAIResponseFormat::Srt, OpenAIResponseFormat::Vtt] {
        let opts = OpenAITranscriptionOptions {
            response_format: fmt,
            ..Default::default()
        };
        let resp = render_openai_response(&result, &opts);
        assert_eq!(resp.status(), StatusCode::OK);
    }
}

/// Multipart helper shared by integration-style unit tests.
fn multipart_body(boundary: &str, fields: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, filename, value) in fields {
        let file = filename.map_or_else(String::new, |fname| {
            format!("; filename=\"{fname}\"\r\nContent-Type: application/octet-stream")
        });
        let head = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n"
        );
        body.extend_from_slice(head.as_bytes());
        body.extend_from_slice(value);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn test_parse_multipart_full_form() {
    let file_bytes = b"RIFF....fake-wav-payload";
    let resp = post_form(&[
        ("model", None, b"whisper-1"),
        ("language", None, b"ru"),
        ("response_format", None, b"verbose_json"),
        ("timestamp_granularities[]", None, b"word"),
        ("timestamp_granularities[]", None, b"segment"),
        ("unknown", None, b"response_format"),
        ("file", Some("clip.wav"), file_bytes),
    ])
    .await;
    assert_eq!(resp.status(), 200);
    let v: serde_json::Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    assert_eq!(v["file_len"], file_bytes.len());
    assert_eq!(v["model"], "whisper-1");
    assert_eq!(v["language"], "ru");
    assert_eq!(v["format"], "verbose_json");
    assert_eq!(v["words"], true);
    assert_eq!(v["segments"], true);
}

#[tokio::test]
async fn test_parse_multipart_missing_file() {
    assert_form_error(&[("model", None, b"whisper-1")], "missing_file").await;
}

async fn assert_form_error(fields: &[(&str, Option<&str>, &[u8])], code: &str) {
    let resp = post_form(fields).await;
    assert_eq!(resp.status(), 400);
    let v: serde_json::Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    assert_eq!(v["code"], code);
}

async fn parse_form(multipart: Multipart) -> Response {
    let req = match parse_openai_multipart(multipart, None).await {
        Ok(req) => req,
        Err(resp) => return *resp,
    };
    Json(serde_json::json!({
        "file_len": req.file.len(),
        "model": req.options.model,
        "language": req.options.language,
        "format": req.options.response_format.as_str(),
        "words": req.options.include_words,
        "segments": req.options.include_segments,
    }))
    .into_response()
}

async fn post_form(fields: &[(&str, Option<&str>, &[u8])]) -> reqwest::Response {
    let app = axum::Router::new().route("/t", axum::routing::post(parse_form));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let boundary = "----gigasttTestBoundary";
    let body = multipart_body(boundary, fields);
    reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/t"))
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn test_parse_multipart_invalid_format() {
    assert_form_error(
        &[
            ("response_format", None, b"pdf"),
            ("file", Some("a.wav"), b"x"),
        ],
        "invalid_response_format",
    )
    .await;
}

#[tokio::test]
async fn test_multipart_error_code_depends_on_field_not_value() {
    let bad = b"response_format";
    assert_form_error(&[("stream", None, bad)], "invalid_stream").await;
    for field in ["timestamp_granularities", "timestamp_granularities[]"] {
        assert_form_error(&[(field, None, bad)], "invalid_timestamp_granularity").await;
    }
    assert_form_error(
        &[("stream", None, b"true"), ("response_format", None, b"srt")],
        "invalid_stream_options",
    )
    .await;
}

#[tokio::test]
async fn test_parse_multipart_empty_file() {
    assert_form_error(&[("file", Some("empty.wav"), b"")], "empty_body").await;
}

#[tokio::test]
async fn test_only_bounded_uploads_wait_for_tail_after_invalid_option() {
    use axum::{RequestExt, body::Body, extract::Request};
    use futures_util::{FutureExt, StreamExt, stream};
    let limit = 4 * 1024 * 1024;
    for (upper, wait) in [(Some(limit), true), (Some(limit + 1), false), (None, false)] {
        let (send, tail) = tokio::sync::oneshot::channel::<Bytes>();
        let first = Bytes::from_static(
            b"--b\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\nbad\r\n--b\r\n",
        );
        let body = stream::iter([Ok(first)]).chain(stream::once(tail));
        let multipart = Request::post("/")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=b")
            .body(Body::from_stream(body))
            .unwrap()
            .extract::<Multipart, _>()
            .await
            .unwrap();
        let mut parsed = std::pin::pin!(parse_openai_multipart(multipart, upper));
        let initial = parsed.as_mut().now_or_never();
        assert_eq!(initial.is_none(), wait);
        let response = match initial {
            Some(result) => result,
            None => {
                send.send(Bytes::from_static(b"malformed")).unwrap();
                parsed.await
            }
        };
        let response = response.unwrap_err();
        assert_eq!(response.status(), 400);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let error: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["code"], "invalid_stream");
    }
}
