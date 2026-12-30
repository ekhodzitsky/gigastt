//! Fixed private native-vs-author regression; never part of the ordinary suite.

use super::{tests::bounded_close, *};
use crate::inference::v4::engine::oracle::{
    asset, digest, feature_numeric, numeric, read_floats, string, write_floats,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

fn path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("missing {name}"))
}

fn labels_from(labels: &Value, grid: V4FrameGrid) -> Result<Vec<usize>> {
    let bytes = fs::read(string(labels, "path")?)?;
    ensure!(
        digest(&bytes) == string(labels, "sha256")?,
        "label hash mismatch"
    );
    let (chunks, remainder) = bytes.as_chunks::<8>();
    ensure!(
        remainder.is_empty() && chunks.len() == grid.encoder_frames(),
        "invalid reference label geometry"
    );
    chunks
        .iter()
        .take(grid.valid_encoder_frames())
        .map(|x| usize::try_from(i64::from_le_bytes(*x)).map_err(Into::into))
        .collect()
}

fn group_matches((e, a): (&Value, &Value)) -> bool {
    e["text"] == a["text"]
        && e["token_indices"] == a["token_indices"]
        && [("start", 1e-9), ("end", 1e-9), ("confidence", 0.001)]
            .iter()
            .all(|(k, tol)| {
                a[*k]
                    .as_f64()
                    .is_some_and(|a| bounded_close(a, &e[*k], *tol))
            })
}

fn score_checks(
    out: &V4CtcTranscription,
    reference: &Value,
    groups: &[Value],
    author_confidence: Option<f32>,
) -> Result<(bool, bool, bool)> {
    let probs = reference["token_confidence"]
        .as_array()
        .context("missing expected token confidence")?;
    let words = reference["word_groups"]
        .as_array()
        .context("missing expected word groups")?;
    let aggregate = match author_confidence {
        Some(actual) => bounded_close(f64::from(actual), &reference["confidence"], 0.001),
        None => reference["confidence"].is_null(),
    };
    let scored = probs.len() == out.tokens.len()
        && probs
            .iter()
            .zip(&out.tokens)
            .all(|(e, a)| bounded_close(a.confidence, e, 0.001))
        && aggregate;
    let grouped = words.len() == groups.len() && words.iter().zip(groups).all(group_matches);
    let shift = out.grid.frame_shift_seconds();
    let time = bounded_close(out.duration_s, &reference["duration_s"], 1e-9)
        && bounded_close(shift, &reference["frame_shift_seconds"], 1e-9);
    Ok((scored, grouped, time))
}

fn author_groups(out: &V4CtcTranscription, frames: &[usize]) -> (Vec<Value>, Option<f32>) {
    let punctuation: Vec<_> = out.text.chars().map(is_unicode_punctuation).collect();
    assert_eq!(frames.len(), punctuation.len());
    super::super::tests::word_timing::author_word_report(
        &out.words,
        &out.word_spans,
        (frames, |i| !punctuation[i]),
        &out.grid,
    )
}

fn valid_words(out: &V4CtcTranscription) -> bool {
    out.confidence == aggregate_confidence(&out.words)
        && out.words.iter().all(|w| {
            w.speaker.is_none()
                && w.start >= 0.0
                && w.start < w.end
                && w.end <= out.duration_s + 1e-9
        })
}

fn head_output(
    out: &V4CtcTranscription,
    expected: &Value,
    arrays: &Value,
    dir: &Path,
) -> Result<Value> {
    let tokens: Vec<_> = out.tokens.iter().map(|t| t.id).collect();
    let frames: Vec<_> = out.tokens.iter().map(|t| t.frame).collect();
    let probabilities: Vec<_> = out.tokens.iter().map(|t| t.confidence).collect();
    let (groups, author_confidence) = author_groups(out, &frames);
    let style = out.style.as_str();
    let mut metrics = serde_json::Map::new();
    let mut pass = valid_words(out);
    for lane in ["author", "split"] {
        let reference = &expected[format!("{lane}_derived")];
        let labels = &arrays[format!("{style}_{lane}_labels")];
        let valid_labels = labels_from(labels, out.grid)?;
        let m = numeric(&out.log_probs, &arrays[format!("{style}_{lane}_log_probs")])?;
        let (scored, grouped, time) = score_checks(out, reference, &groups, author_confidence)?;
        let exact = out.labels == valid_labels
            && out.text == reference["text"]
            && json!(tokens) == reference["tokens"]
            && json!(frames) == reference["token_frames"];
        pass &= m["pass"] == true && exact && scored && grouped && time;
        metrics.insert(
            lane.into(),
            json!({"log_probs":m,"exact":exact,"scored":scored,"groups":grouped,"time":time}),
        );
    }

    let logits_path = dir.join(format!("{style}-log-probs.f32le"));
    let logits = write_floats(&logits_path, &out.log_probs)?;
    Ok(json!({"pass":pass,"metrics":metrics,"text":out.text,
        "tokens":tokens,"token_frames":frames,"token_confidence":probabilities,"words":groups,
        "confidence":author_confidence,"duration_s":out.duration_s,"labels":out.labels,"classes":crate::model::ctc_classes(out.style),"log_probs":logits}))
}

fn check_cases(cases: &[Value]) -> Result<()> {
    let ids = [
        "ru_short",
        "en_short",
        "ru_long",
        "en_long",
        "mixed_ru_en",
        "mixed_en_ru",
        "silence_320",
        "odd_16037",
        "explicit_padded_960_valid641",
    ];
    let actual = cases.iter().map(|c| c["fixture"]["id"].as_str());
    ensure!(actual.eq(ids.map(Some)), "unexpected case order");
    Ok(())
}

fn read_pcm(reference: &Value) -> Result<Vec<f32>> {
    let path = Path::new(string(reference, "pcm_path")?);
    read_floats(path, string(reference, "pcm_sha256")?)
}

fn check_case(engine: &V4CtcEngine, c: &Value, output: &Path) -> Result<Value> {
    let f = &c["fixture"];
    let a = &c["arrays"];
    let id = string(f, "id")?;
    let integer = |key| -> Result<usize> {
        let n = f[key].as_u64().with_context(|| format!("missing {key}"))?;
        Ok(usize::try_from(n)?)
    };
    let pcm = read_pcm(f)?;
    let logical = integer("logical_samples")?;
    ensure!(pcm.len() == integer("samples")? && logical <= pcm.len());
    let dest = output.join(id);
    fs::create_dir(&dest)?;
    let result = engine.transcribe_both(V4Pcm::padded(&pcm, logical), None)?;
    let grid = result.raw.grid;
    let geometry = grid == result.e2e.grid
        && grid.physical_samples() == pcm.len()
        && grid.valid_samples() == logical
        && grid.mel_frames() == integer("mel_frames")?
        && grid.valid_mel_frames() == integer("valid_mel_frames")?
        && grid.encoder_frames() == integer("encoded_physical_frames")?
        && grid.valid_encoder_frames() == integer("encoded_frames")?;
    let features = feature_numeric(&result.features, &asset(&a["features"])?)?;
    let tensor = result.encoded.view();
    let encoded = tensor.data().as_f32().context("native encoder type")?;
    let author_encoder = numeric(encoded, &a["author_encoded"])?;
    let split_encoder = numeric(encoded, &a["split_encoded"])?;
    let raw = head_output(&result.raw, &c["result"]["heads"]["raw"], a, &dest)?;
    let e2e = head_output(&result.e2e, &c["result"]["heads"]["e2e"], a, &dest)?;
    let checks = [&features, &author_encoder, &split_encoder, &raw, &e2e];
    let passed_case = geometry && checks.iter().all(|x| x["pass"] == true);
    let row = json!({"id":id,"pass":passed_case,"geometry":geometry,
            "features":features,"author_encoder":author_encoder,"split_encoder":split_encoder,
            "features_array":write_floats(&dest.join("features.f32le"),&result.features)?,
            "encoded_array":write_floats(&dest.join("encoded.f32le"),encoded)?,
            "raw":raw,"e2e":e2e});
    fs::write(dest.join("result.json"), serde_json::to_vec_pretty(&row)?)?;
    Ok(row)
}

#[test]
#[ignore = "requires explicit local MKL and exact v4 CTC pack plus frozen private oracle"]
fn test_v4_ctc_native_matches_frozen_author_and_split() -> Result<()> {
    let manifest = path("GIGASTT_V4_CTC_ORACLE")?;
    let output = path("GIGASTT_V4_CTC_OUTPUT")?;
    let pack = path("GIGASTT_V4_CTC_PACK")?;
    let runtime = path("GIGASTT_V4_CTC_MKL")?;
    let oracle: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    ensure!(oracle["status"] == "QUALIFIED_9_CASE_PORTABLE_CTC_ORACLE");
    let cases = oracle["cases"].as_array().context("missing cases")?;
    check_cases(cases)?;
    fs::create_dir(&output)?;
    let engine = V4CtcEngine::load(&pack, &runtime)?;
    let mut passed = true;
    let mut results = Vec::new();
    for c in cases {
        let row = check_case(&engine, c, &output)?;
        passed &= row["pass"] == true;
        results.push(row);
    }
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&json!({
            "pass":passed, "pack_identity":engine.pack_identity(), "cases":results,
            "counts":{"encoder":cases.len(),"raw_head":cases.len(),"e2e_head":cases.len()},
        }))?,
    )?;
    ensure!(passed, "one or more fixed native CTC cases failed");
    Ok(())
}

#[cfg(feature = "file-decode")]
fn check_input(id: &str, r: &Value) -> Result<Value> {
    let wav = Path::new(string(r, "wav")?);
    let bytes = fs::read(wav)?;
    ensure!(super::super::oracle::digest(&bytes) == string(r, "wav_sha256")?);
    let pcm = &r["pcm"];
    let expected = read_pcm(pcm)?;
    let by_path = super::super::file::decode_file(wav, None, None)?;
    let by_bytes = super::super::file::decode_bytes(bytes.into(), None, None)?;
    for native in [&by_path, &by_bytes] {
        ensure!(
            native
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())),
            "{id}: native decoder changed source PCM"
        );
    }
    Ok(
        json!({"id":id, "pcm_sha256":pcm["pcm_sha256"], "samples":expected.len(), "path_and_bytes_exact":true}),
    )
}

#[cfg(feature = "file-decode")]
#[test]
#[ignore = "requires explicit local route PCM inputs and CTC pack, no model execution"]
fn test_v4_ctc_native_route_input_bits() -> Result<()> {
    let input = path("GIGASTT_V4_CTC_ROUTE_ASSETS")?;
    let receipt = path("GIGASTT_V4_CTC_ROUTE_PCM_RESULT")?;
    let d: Value = serde_json::from_slice(&fs::read(input)?)?;
    ensure!(d["status"] == "PASS_MODEL_FREE_ASSEMBLY" && !receipt.exists());
    let pack = QualifiedV4CtcPack::load(Path::new(string(&d, "pack")?))?;
    let route_inputs = ["ru_short", "en_short", "mixed_ru_en"]
        .into_iter()
        .map(|id| check_input(id, &d["route_cases"][id]))
        .collect::<Result<Vec<_>>>()?;
    let vocabularies = [TranscriptStyle::Raw, TranscriptStyle::E2e]
        .into_iter()
        .map(|style| -> Result<Value> {
            let vocab = pack.vocabulary(style)?;
            Ok(json!({"style":style.as_str(),"classes":vocab.len()+1,"blank":vocab.len(),"space_is_zero":vocab.first()==Some(&' ')}))
        })
        .collect::<Result<Vec<_>>>()?;
    fs::write(
        receipt,
        serde_json::to_vec_pretty(
            &json!({"pass":true,"model_calls":0,"pack_identity":pack.identity(),
            "vocabularies":vocabularies,"route_inputs":route_inputs}),
        )?,
    )?;
    Ok(())
}
