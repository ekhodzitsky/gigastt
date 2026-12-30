use super::*;

#[test]
fn test_explicit_v4_profile_cannot_fall_through_to_legacy() {
    for query in [
        "model_family=gigaam_v4",
        "model_precision=fp32",
        "transcript_style=raw",
        "model_head=rnnt",
        "variant=gigaam-v4-rnnt-e2e-fp32",
        "model=gigaam-v4-unqualified",
        "model=gigaam-v4-rnnt-raw-fp32&model=whisper-1",
        "model_family=gigaam_multilingual_v2",
        "language_hint=kk",
        "model=gigaam-multilingual-v2-rnnt-raw-fp32",
        "variant=gigaam-multilingual-v2-rnnt-e2e-fp32",
    ] {
        let uri = format!("/v1/transcribe?{query}").parse().unwrap();
        let axum::extract::Query(fields) =
            axum::extract::Query::<Vec<(String, String)>>::try_from_uri(&uri).unwrap();
        assert!(requests_v4(&fields), "{query}");
    }
    for query in [
        "variant=rnnt",
        "variant=ml_ctc",
        "variant=ml_ctc_large",
        "model=whisper-1",
        "unknown_legacy=ok",
        "format=json",
    ] {
        let uri = format!("/v1/transcribe?{query}").parse().unwrap();
        let axum::extract::Query(fields) =
            axum::extract::Query::<Vec<(String, String)>>::try_from_uri(&uri).unwrap();
        assert!(!requests_v4(&fields), "{query}");
    }
}

#[test]
fn test_protected_v1_router_builds_with_and_without_jobs() {
    // Both branches must construct: jobs routes are only registered when
    // the flag is on, and a panic here would be a boot-time outage.
    let _ = protected_v1_router(false, UploadAdmission::new(1, 30));
    let _ = protected_v1_router(true, UploadAdmission::new(1, 30));
}
