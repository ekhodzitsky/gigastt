use super::*;

fn words() -> Vec<Value> {
    EXPECTED
        .split_whitespace()
        .enumerate()
        .map(|(index, word)| {
            let start = index as f64 / 2.0;
            json!({"word":word,"start":start,"end":start+0.4})
        })
        .collect()
}

fn transcript() -> Value {
    json!({"text":EXPECTED,"words":words(),"duration":DURATION})
}

pub(super) fn ready(profile: Profile) -> Value {
    json!({"type":"ready","version":"1.4","sample_rate":RATE,"supported_rates":[RATE],
        "native_v4":{"model_family":"gigaam_v4","model_head":profile.head(),"model_precision":"fp32",
        "transcript_style":"raw","future_context_ms":320,"endpoint_mode":"manual","max_packet_bytes":PACKET_BYTES}})
}

pub(super) fn terminal() -> Value {
    let mut result = transcript();
    result["type"] = json!("final");
    result["is_final"] = json!(true);
    result["endpoint_reason"] = json!("stop");
    result["native_delta"] = json!({"samples":SAMPLES});
    result
}

#[test]
fn test_ready_contracts_for_both_profiles() {
    for profile in [Profile::Rnnt, Profile::Ctc] {
        let mut message = ready(profile);
        assert_eq!(
            check_ready(&message, profile).unwrap(),
            &message["native_v4"]
        );
        let query = if profile == Profile::Ctc {
            "&model_family=gigaam_v4&model_head=ctc"
        } else {
            ""
        };
        assert_eq!(profile.ws_query(), query);
        message["native_v4"]["model_head"] = json!(if profile == Profile::Ctc {
            "rnnt"
        } else {
            "ctc"
        });
        assert!(check_ready(&message, profile).is_err());
    }
    assert!(<Profile as ValueEnum>::from_str("mlv2", false).is_err());
}

#[test]
fn test_rest_rejects_bad_text_alignment_and_timing() {
    assert!(check_rest(&transcript()).is_ok());
    let mut bad = transcript();
    bad["text"] = json!("other words");
    assert!(check_rest(&bad).is_err());
    let mut bad = transcript();
    bad["words"][0]["word"] = json!("other");
    assert!(check_rest(&bad).is_err());
    let mut bad = transcript();
    bad["words"][1]["start"] = json!(0.1);
    assert!(check_rest(&bad).is_err());
    let mut bad = transcript();
    bad["words"][0]["end"] = json!(null);
    assert!(check_rest(&bad).is_err());
    let mut bad = transcript();
    bad["duration"] = json!(3.0);
    assert!(check_rest(&bad).is_err());
}

#[test]
fn test_stop_requires_one_final_and_normal_close() {
    let mut state = Termination::default();
    assert!(state.closed(Some(1000)).is_err());
    assert!(state.message(&json!({"type":"partial"})).is_ok());
    let mut bad = terminal();
    bad["native_delta"]["samples"] = json!(0);
    assert!(state.message(&bad).is_err());
    assert!(state.message(&terminal()).is_ok());
    assert!(state.message(&json!({"type":"partial"})).is_err());
    assert!(state.closed(Some(1000)).is_ok());
    assert!(state.closed(Some(1001)).is_err());
    assert!(state.closed(None).is_err());
}

#[test]
fn test_loopback_base_rejects_non_loopback_and_non_http() {
    assert!(transport::Loopback::new("http://127.0.0.1:9876").is_ok());
    for value in [
        "http://localhost:9876",
        "https://127.0.0.1:9876",
        "http://127.0.0.1:9876/other",
        "http://127.0.0.1:9876?foo=bar",
    ] {
        assert!(transport::Loopback::new(value).is_err());
    }
}

fn wav() -> Vec<u8> {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&((36 + SAMPLES * 2) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    for value in [1u16, 1] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(2 * RATE).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&((SAMPLES * 2) as u32).to_le_bytes());
    bytes.resize(bytes.len() + SAMPLES * 2, 0);
    bytes
}

#[test]
fn test_pcm_fixture_contract() {
    let mut bytes = wav();
    assert_eq!(wave::parse_pcm(&bytes).unwrap().len(), SAMPLES * 2);
    bytes[24..28].copy_from_slice(&8000u32.to_le_bytes());
    assert!(wave::parse_pcm(&bytes).is_err());
}

#[test]
fn test_real_pinned_golos_fixture() {
    let fixture = crate::test_support::root().join("crates/gigastt/tests/fixtures/golos_00.wav");
    let bytes = wave::read_fixture(&fixture).unwrap();
    assert_eq!(wave::parse_pcm(&bytes).unwrap().len(), SAMPLES * 2);
}
