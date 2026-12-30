//! Private matched same-v4-RNNT partition diagnostic; never run by default.

use std::{fs, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::*;
use crate::inference::v4::{
    GIGAAM_VAD_MAX_INPUT_SAMPLES,
    engine::file::Input,
    vad::oracle::{local_env, local_json, local_pcm},
};

const CASES: [&str; 4] = ["true_net", "true_da", "golos_long", "composed_long"];
const ASR_CALL_CAP: usize = 12;

fn ranges(v: &Value) -> Result<Vec<Range<usize>>> {
    let tuples: Vec<[usize; 2]> =
        serde_json::from_value(v.clone()).context("invalid frozen source ranges")?;
    Ok(tuples.into_iter().map(|[a, b]| a..b).collect())
}

fn encode_ranges(value: &[Range<usize>]) -> Vec<[usize; 2]> {
    value.iter().map(|r| [r.start, r.end]).collect()
}

fn record_partition(
    engine: &V4Engine,
    pcm: &[f32],
    partition: Vec<Range<usize>>,
    forwards: &mut usize,
    evidence: &Path,
) -> Result<Value> {
    ensure!(
        *forwards + partition.len() <= ASR_CALL_CAP,
        "ASR budget would be exceeded"
    );
    fs::create_dir(evidence)?;
    let cancel = None;
    let _slot = engine.acquire(cancel)?;
    let mut parts = Vec::new();
    let started = Instant::now();
    let transcript = assemble(pcm, partition.iter().cloned(), cancel, |part| {
        *forwards += 1;
        eprintln!(
            "matched ASR request {}, partition {}",
            *forwards,
            parts.len()
        );
        let output = engine.transcribe_in_slot(V4Pcm::full(part), TranscriptStyle::Raw, cancel)?;
        let tokens: Vec<_> = output
            .tokens
            .iter()
            .map(|t| json!({"id":t.id,"frame":t.frame,"confidence":t.confidence}))
            .collect();
        let counts = json!({"predictor":output.trace.predictor_inputs.len(),"joiner":output.trace.joint_inputs.len(),
                          "scored_rows":output.trace.joint_inputs.len()*8});
        let native = TranscribeResult {
            text: output.text,
            words: output.words,
            duration_s: output.duration_s,
            confidence: output.confidence,
        };
        let data = json!({"physical_samples":part.len(),"mel_frames":output.grid.mel_frames(),
                          "encoder_frames":output.grid.encoder_frames(),"original_clip_result":&native,
                          "raw_tokens":tokens,"raw_stage_counts":counts});
        let serialized = serde_json::to_vec_pretty(&data)
            .context("serialize saved ASR region")
            .map_err(inference_error)?;
        fs::write(
            evidence.join(format!("region-{}.json", parts.len())),
            serialized,
        )
        .context("write saved ASR region")
        .map_err(inference_error)?;
        parts.push(data);
        Ok(native)
    })?;
    Ok(
        json!({"partitions":encode_ranges(&partition),"asr_calls":parts.len(),"parts":parts,
        "transcript":transcript,"elapsed_seconds":started.elapsed().as_secs_f64()}),
    )
}

#[test]
#[ignore = "private fixed same-model non-VAD/VAD partition diagnostic; exact bounded scope"]
fn test_gigaam_vad_same_pcm_rnnt_partition_qualification() -> Result<()> {
    let input = local_json(&local_env("GIGASTT_VAD_TEST_ORACLE")?)?;
    let native = local_json(&local_env("GIGASTT_VAD_TEST_NATIVERESULT")?)?;
    let plan = local_json(&local_env("GIGASTT_VAD_TEST_ASR_PLAN")?)?;
    let output = local_env("GIGASTT_VAD_TEST_OUTPUT")?;
    ensure!(
        native["pass"] == true && native["forwards"] == 17 && native["asr_calls"] == 0,
        "qualified native VAD phase is required"
    );
    let fixture = input["cases"]
        .as_array()
        .context("missing VAD source oracle")?;
    let results = native["cases"]
        .as_array()
        .context("missing native VAD results")?;
    let checks = plan["cases"]
        .as_array()
        .context("missing frozen ASR partition plan")?;
    ensure!(
        checks.len() == CASES.len()
            && checks.iter().zip(CASES).all(|(r, id)| r["id"] == id)
            && plan["max_asr_forwards"] == 12,
        "unexpected ASR controls"
    );
    let mut inputs = Vec::new();
    for (row, id) in checks.iter().zip(CASES) {
        let source = fixture
            .iter()
            .find(|r| r["id"] == id)
            .context("no source for fixed ASR case")?;
        let observed = results
            .iter()
            .find(|r| r["id"] == id)
            .context("no VAD result for fixed ASR case")?;
        let target = ranges(&row["vad_ranges"])?;
        let baseline = ranges(&row["baseline_ranges"])?;
        ensure!(
            observed["pass"] == true
                && encode_ranges(&target)
                    == ranges(&observed["segment_samples"])?
                        .into_iter()
                        .map(|r| [r.start, r.end])
                        .collect::<Vec<_>>(),
            "unexpected VAD plan for fixed ASR case"
        );
        ensure!(
            row["samples"] == source["samples"] && row["pcm_sha256"] == source["pcm"]["sha256"],
            "unexpected pinned ASR PCM identity"
        );
        let pcm = local_pcm(&source["pcm"])?;
        let wav = Path::new(source["wav"]["path"].as_str().context("missing WAVE")?);
        let limit = GIGAAM_VAD_MAX_INPUT_SAMPLES as f64 / RATE as f64;
        let decoded = Input::Path(wav).decode(None, limit, None)?;
        ensure!(
            pcm.iter()
                .map(|x| x.to_bits())
                .eq(decoded.iter().map(|x| x.to_bits())),
            "actual file decode preserves neither matching source bits nor length"
        );
        let mut past = 0;
        for range in &baseline {
            ensure!(
                range.start == past && range.len() <= MAX_SEGMENT_SAMPLES && range.end <= pcm.len(),
                "diagnostic baseline does not cover each original sample exactly"
            );
            past = range.end;
        }
        ensure!(past == pcm.len(), "diagnostic baseline misses EOF");
        inputs.push((id, pcm, baseline, target));
    }
    ensure!(
        inputs
            .iter()
            .map(|(_, _, a, b)| a.len() + b.len())
            .sum::<usize>()
            == ASR_CALL_CAP,
        "wrong frozen ASR call total"
    );
    fs::create_dir(&output)?;
    let start = Instant::now();
    let engine = V4Engine::load(
        &local_env("GIGASTT_VAD_TEST_ASR_PACK")?,
        &local_env("GIGASTT_V4_MKL_RUNTIME_DIR")?,
    )?;
    let startup = start.elapsed().as_secs_f64();
    let mut all = Vec::new();
    let mut calls = 0;
    for (id, pcm, baseline, vad) in inputs {
        let evidence = output.join(id);
        fs::create_dir(&evidence)?;
        let base = record_partition(
            &engine,
            &pcm,
            baseline,
            &mut calls,
            &evidence.join("baseline"),
        )?;
        fs::write(
            evidence.join("baseline.json"),
            serde_json::to_vec_pretty(&base)?,
        )?;
        let candidate =
            record_partition(&engine, &pcm, vad, &mut calls, &evidence.join("candidate"))?;
        let data = json!({"id":id,"baseline_fixed_non_vad":base,"gigaam_vad":candidate,
                        "source_samples":pcm.len(),"actual_file_pcm_bits_equal":true});
        fs::write(
            output.join(format!("{id}.json")),
            serde_json::to_vec_pretty(&data)?,
        )?;
        all.push(data);
    }
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&json!({
            "status":"COMPLETE_RAW_MATCHED_PARTITIONS_LEXICAL_GATE_PENDING","style":"raw",
            "asr_forward_calls":calls,"asr_greedy_trajectories":calls,"additional_vad_calls":0,"warmup":0,
            "startup_seconds":startup,"elapsed_seconds":start.elapsed().as_secs_f64(),"cases":all
        }))?,
    )?;
    ensure!(
        calls == ASR_CALL_CAP,
        "unexpected actual matched partition budget"
    );
    Ok(())
}
