//! Opt-in frozen streaming differential test. Only private side-loaded assets.
use super::WordStartAttribution::AuthorAlignment;
use super::*;
use crate::sha256::hex_lower as hex_digest;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

fn num(v: &Value) -> AnyResult<usize> {
    Ok(usize::try_from(v.as_u64().context("missing integer")?)?)
}
fn string(v: &Value) -> AnyResult<&str> {
    v.as_str().context("missing string")
}
fn array(v: &Value) -> AnyResult<&Vec<Value>> {
    v.as_array().context("missing array")
}
fn digest(bytes: &[u8]) -> String {
    hex_digest(Sha256::digest(bytes).as_slice())
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn float_values(bytes: &[u8]) -> AnyResult<Vec<f32>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    ensure!(remainder.is_empty(), "unaligned f32 data");
    let values = chunks
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite f32 data");
    Ok(values)
}
fn read_json(path: &Value, expected: &Value) -> AnyResult<Value> {
    let b = fs::read(string(path)?)?;
    ensure!(digest(&b) == string(expected)?, "JSON SHA mismatch");
    Ok(serde_json::from_slice(&b)?)
}
fn write_json(path: &Path, value: &Value) -> AnyResult<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn dims(v: &Value) -> AnyResult<Vec<usize>> {
    array(v)?.iter().map(num).collect()
}

mod archive;
mod case;
mod counts;
mod heads;
mod packet;
mod replay;
mod state;
mod suites;

use archive::Archive;
use case::*;
use counts::*;
use heads::*;
use packet::*;
use state::*;

#[test]
fn test_streaming_finished_noop_reference_uses_exact_profile_schema() {
    let old = json!({"row":{},"pass":true});
    let conditioned = json!({"row":{},"lanes":{"pt":{},"ort":{}},"pass_noop":true});
    assert!(reference_noop_pass(StreamProfile::V4, &old));
    assert!(reference_noop_pass(StreamProfile::Ctc, &old));
    assert!(!reference_noop_pass(StreamProfile::Ctc, &conditioned));
    assert!(!reference_noop_pass(StreamProfile::Multilingual, &old));
    assert!(!reference_noop_pass(StreamProfile::V4, &conditioned));
    assert!(reference_noop_pass(
        StreamProfile::Multilingual,
        &conditioned
    ));
    assert!(!reference_noop_pass(
        StreamProfile::Multilingual,
        &json!({"pass":true,"pass_noop":false})
    ));
    assert!(!reference_noop_pass(
        StreamProfile::Multilingual,
        &json!({"pass_noop":"true"})
    ));
}

#[test]
#[ignore = "requires exact local streaming pack, qualified MKL runtime and frozen private oracle"]
fn test_v4_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    suites::rnnt()
}

#[test]
#[ignore = "requires exact local conditioned streaming pack, qualified MKL runtime and frozen private oracle"]
fn test_multilingual_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    suites::multilingual()
}

#[test]
#[ignore = "model-free replay of exact archived actual finished states; no model or runtime assets"]
fn test_multilingual_finished_noops_from_archived_actual_states() -> AnyResult<()> {
    replay::finished()
}

#[test]
#[ignore = "requires exact local CTC streaming pack, MKL runtime and frozen private oracle"]
fn test_v4_ctc_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    suites::ctc()
}
