//! Fixed private native-vs-author regression; never part of the ordinary suite.

use super::*;
use crate::inference::v4::engine::oracle::{
    asset, feature_numeric, numeric, read_floats, string, write_floats,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

fn bounded_close(actual: f64, expected: &Value, tolerance: f64) -> bool {
    expected
        .as_f64()
        .is_some_and(|e| (actual - e).abs() <= tolerance)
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
    let groups: Vec<_> = out
        .words
        .iter()
        .zip(&out.word_spans)
        .map(|(w, span)| {
            json!({
                "text": w.word, "start": w.start, "end": w.end, "confidence": w.confidence,
                "token_indices": span.clone().collect::<Vec<_>>(), "speaker": w.speaker,
            })
        })
        .collect();
    let style = out.style.as_str();
    let classes = crate::model::ctc_classes(out.style);
    let mut metrics = serde_json::Map::new();
    let mut pass = out.word_spans.len() == out.words.len()
        && out.words.iter().all(|w| {
            w.speaker.is_none()
                && w.start >= 0.0
                && w.start < w.end
                && w.end <= out.duration_s + 1e-9
        });
    for lane in ["author", "split"] {
        let reference = &expected[format!("{lane}_derived")];
        let labels = &arrays[format!("{style}_{lane}_labels")];
        let bytes = fs::read(string(labels, "path")?)?;
        ensure!(
            super::super::oracle::digest(&bytes) == string(labels, "sha256")?,
            "label hash mismatch"
        );
        let (chunks, remainder) = bytes.as_chunks::<8>();
        ensure!(
            remainder.is_empty() && chunks.len() == out.grid.encoder_frames(),
            "invalid reference label geometry"
        );
        let valid_labels = chunks
            .iter()
            .take(out.grid.valid_encoder_frames())
            .map(|x| usize::try_from(i64::from_le_bytes(*x)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let m = numeric(&out.log_probs, &arrays[format!("{style}_{lane}_log_probs")])?;
        let probs = reference["token_confidence"]
            .as_array()
            .context("missing expected token confidence")?;
        let words = reference["word_groups"]
            .as_array()
            .context("missing expected word groups")?;
        let aggregate = match out.confidence {
            Some(actual) => bounded_close(f64::from(actual), &reference["confidence"], 0.001),
            None => reference["confidence"].is_null(),
        };
        let exact = out.labels == valid_labels
            && out.text == reference["text"]
            && json!(tokens) == reference["tokens"]
            && json!(frames) == reference["token_frames"];
        let scored = probs.len() == probabilities.len()
            && probs
                .iter()
                .zip(&probabilities)
                .all(|(e, a)| bounded_close(*a, e, 0.001))
            && aggregate;
        let grouped = words.len() == groups.len()
            && words.iter().zip(&groups).all(|(e, a)| {
                e["text"] == a["text"]
                    && e["token_indices"] == a["token_indices"]
                    && [("start", 1e-9), ("end", 1e-9), ("confidence", 0.001)]
                        .iter()
                        .all(|(k, tol)| {
                            a[*k]
                                .as_f64()
                                .is_some_and(|a| bounded_close(a, &e[*k], *tol))
                        })
            });
        let time = bounded_close(out.duration_s, &reference["duration_s"], 1e-9)
            && bounded_close(
                out.grid.frame_shift_seconds(),
                &reference["frame_shift_seconds"],
                1e-9,
            );
        pass &= m["pass"] == true && exact && scored && grouped && time;
        metrics.insert(
            lane.into(),
            json!({"log_probs":m,"exact":exact,"scored":scored,"groups":grouped,"time":time}),
        );
    }
    let logits = write_floats(
        &dir.join(format!("{style}-log-probs.f32le")),
        &out.log_probs,
    )?;
    Ok(json!({"pass":pass,"metrics":metrics,"text":out.text,
        "tokens":tokens,"token_frames":frames,"token_confidence":probabilities,"words":groups,
        "confidence":out.confidence,"duration_s":out.duration_s,"labels":out.labels,"classes":classes,"log_probs":logits}))
}

#[test]
#[ignore = "requires explicit local MKL and exact v4 CTC pack plus frozen private oracle"]
fn test_v4_ctc_native_matches_frozen_author_and_split() -> Result<()> {
    let path = |name| -> Result<PathBuf> {
        Ok(std::env::var_os(name)
            .with_context(|| format!("missing {name}"))?
            .into())
    };
    let manifest = path("GIGASTT_V4_CTC_ORACLE")?;
    let output = path("GIGASTT_V4_CTC_OUTPUT")?;
    let pack = path("GIGASTT_V4_CTC_PACK")?;
    let runtime = path("GIGASTT_V4_CTC_MKL")?;
    let oracle: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    ensure!(oracle["status"] == "QUALIFIED_9_CASE_PORTABLE_CTC_ORACLE");
    let cases = oracle["cases"].as_array().context("missing cases")?;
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
    ensure!(
        cases
            .iter()
            .map(|c| c["fixture"]["id"].as_str())
            .eq(ids.iter().copied().map(Some)),
        "unexpected case order"
    );
    fs::create_dir(&output)?;
    let engine = V4CtcEngine::load(&pack, &runtime)?;
    let mut passed = true;
    let mut results = Vec::new();
    for c in cases {
        let f = &c["fixture"];
        let a = &c["arrays"];
        let id = string(f, "id")?;
        let integer = |key| -> Result<usize> {
            Ok(usize::try_from(
                f[key].as_u64().with_context(|| format!("missing {key}"))?,
            )?)
        };
        let pcm = read_floats(Path::new(string(f, "pcm_path")?), string(f, "pcm_sha256")?)?;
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
        let encoded = result
            .encoded
            .view()
            .data()
            .as_f32()
            .context("native encoder type")?;
        let author_encoder = numeric(encoded, &a["author_encoded"])?;
        let split_encoder = numeric(encoded, &a["split_encoded"])?;
        let raw = head_output(&result.raw, &c["result"]["heads"]["raw"], a, &dest)?;
        let e2e = head_output(&result.e2e, &c["result"]["heads"]["e2e"], a, &dest)?;
        let passed_case = geometry
            && [&features, &author_encoder, &split_encoder, &raw, &e2e]
                .iter()
                .all(|x| x["pass"] == true);
        passed &= passed_case;
        let row = json!({"id":id,"pass":passed_case,"geometry":geometry,
            "features":features,"author_encoder":author_encoder,"split_encoder":split_encoder,
            "features_array":write_floats(&dest.join("features.f32le"),&result.features)?,
            "encoded_array":write_floats(&dest.join("encoded.f32le"),encoded)?,
            "raw":raw,"e2e":e2e});
        fs::write(dest.join("result.json"), serde_json::to_vec_pretty(&row)?)?;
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
#[test]
#[ignore = "requires explicit local route PCM inputs and CTC pack, no model execution"]
fn test_v4_ctc_native_route_input_bits() -> Result<()> {
    let path = |name| -> Result<PathBuf> {
        Ok(std::env::var_os(name)
            .with_context(|| format!("missing {name}"))?
            .into())
    };
    let input = path("GIGASTT_V4_CTC_ROUTE_ASSETS")?;
    let receipt = path("GIGASTT_V4_CTC_ROUTE_PCM_RESULT")?;
    let d: Value = serde_json::from_slice(&fs::read(input)?)?;
    ensure!(d["status"] == "PASS_MODEL_FREE_ASSEMBLY" && !receipt.exists());
    let pack = QualifiedV4CtcPack::load(Path::new(string(&d, "pack")?))?;
    let mut route_inputs = Vec::new();
    for id in ["ru_short", "en_short", "mixed_ru_en"] {
        let r = &d["route_cases"][id];
        let wav = Path::new(string(r, "wav")?);
        let bytes = fs::read(wav)?;
        ensure!(super::super::oracle::digest(&bytes) == string(r, "wav_sha256")?);
        let pcm = &r["pcm"];
        let expected = read_floats(
            Path::new(string(pcm, "pcm_path")?),
            string(pcm, "pcm_sha256")?,
        )?;
        let by_path = super::super::file::decode_file(wav, None, None)?;
        let by_bytes = super::super::file::decode_bytes(bytes.into(), None, None)?;
        for native in [&by_path, &by_bytes] {
            ensure!(
                native.len() == expected.len()
                    && native
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{id}: native decoder changed source PCM"
            );
        }
        route_inputs.push(json!({"id":id, "pcm_sha256":pcm["pcm_sha256"], "samples":expected.len(), "path_and_bytes_exact":true}));
    }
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
