//! Private matched same-v4-RNNT partition diagnostic; never run by default.

use std::{fs, path::Path, time::Instant};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::*;
use crate::inference::v4::{
    GIGAAM_VAD_MAX_INPUT_SAMPLES,
    engine::file::Input,
    vad::oracle::{local_env, local_json, local_pcm, write_json},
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

fn save_region(
    output: V4Transcription,
    samples: usize,
    path: &Path,
) -> Result<(Value, TranscribeResult), GigasttError> {
    let tokens: Vec<_> = output
        .tokens
        .iter()
        .map(|t| json!({"id":t.id,"frame":t.frame,"confidence":t.confidence}))
        .collect();
    let counts = json!({"predictor":output.trace.predictor_inputs.len(),"joiner":output.trace.joint_inputs.len(),
            "scored_rows":output.trace.joint_inputs.len()*8});
    let grid = output.grid;
    let native = segment_result(output);
    let data = json!({"physical_samples":samples,"mel_frames":grid.mel_frames(),
                    "encoder_frames":grid.encoder_frames(),"original_clip_result":&native,
                    "raw_tokens":tokens,"raw_stage_counts":counts});
    let serialized = serde_json::to_vec_pretty(&data)
        .context("serialize saved ASR region")
        .map_err(inference_error)?;
    fs::write(path, serialized)
        .context("write saved ASR region")
        .map_err(inference_error)?;
    Ok((data, native))
}

struct Recorder {
    engine: V4Engine,
    calls: usize,
}
impl Recorder {
    fn record_partition(
        &mut self,
        pcm: &[f32],
        partition: Vec<Range<usize>>,
        evidence: &Path,
    ) -> Result<Value> {
        ensure!(
            self.calls + partition.len() <= ASR_CALL_CAP,
            "ASR budget would be exceeded"
        );
        fs::create_dir(evidence)?;
        let cancel = None;
        let _slot = self.engine.acquire(cancel)?;
        let mut parts = Vec::new();
        let started = Instant::now();
        let transcript = assemble(pcm, partition.iter().cloned(), cancel, |part| {
            self.calls += 1;
            eprintln!(
                "matched ASR request {}, partition {}",
                self.calls,
                parts.len()
            );
            let output =
                self.engine
                    .transcribe_in_slot(V4Pcm::full(part), TranscriptStyle::Raw, cancel)?;
            let path = evidence.join(format!("region-{}.json", parts.len()));
            let (data, native) = save_region(output, part.len(), &path)?;
            parts.push(data);
            Ok(native)
        })?;
        Ok(
            json!({"partitions":encode_ranges(&partition),"asr_calls":parts.len(),"parts":parts,
        "transcript":transcript,"elapsed_seconds":started.elapsed().as_secs_f64()}),
        )
    }

    fn run(&mut self, case: Case, output: &Path) -> Result<Value> {
        let id = case.id;
        let pcm = case.pcm;
        let evidence = output.join(id);
        fs::create_dir(&evidence)?;
        let base = self.record_partition(&pcm, case.baseline, &evidence.join("baseline"))?;
        write_json(evidence.join("baseline.json"), &base)?;
        let candidate = self.record_partition(&pcm, case.vad, &evidence.join("candidate"))?;
        let data = json!({"id":id,"baseline_fixed_non_vad":base,"gigaam_vad":candidate,
                        "source_samples":pcm.len(),"actual_file_pcm_bits_equal":true});
        write_json(output.join(format!("{id}.json")), &data)?;
        Ok(data)
    }
}

struct Case {
    id: &'static str,
    pcm: Vec<f32>,
    baseline: Vec<Range<usize>>,
    vad: Vec<Range<usize>>,
}

fn check_baseline(baseline: &[Range<usize>], samples: usize) -> Result<()> {
    let mut past = 0;
    for range in baseline {
        ensure!(
            range.start == past && range.len() <= MAX_SEGMENT_SAMPLES && range.end <= samples,
            "diagnostic baseline does not cover each original sample exactly"
        );
        past = range.end;
    }
    ensure!(past == samples, "diagnostic baseline misses EOF");
    Ok(())
}

fn load_case(id: &'static str, row: &Value, fixture: &[Value], results: &[Value]) -> Result<Case> {
    let matches = |r: &&Value| r["id"] == id;
    let source = fixture
        .iter()
        .find(matches)
        .context("no source for fixed ASR case")?;
    let observed = results
        .iter()
        .find(matches)
        .context("no VAD result for fixed ASR case")?;
    let vad = ranges(&row["vad_ranges"])?;
    let baseline = ranges(&row["baseline_ranges"])?;
    ensure!(
        observed["pass"] == true && vad == ranges(&observed["segment_samples"])?,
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
    check_baseline(&baseline, pcm.len())?;
    Ok(Case {
        id,
        pcm,
        baseline,
        vad,
    })
}

fn cases<'a>(doc: &'a Value, msg: &'static str) -> Result<&'a [Value]> {
    doc["cases"].as_array().map(Vec::as_slice).context(msg)
}

fn load_cases(input: &Value, native: &Value, plan: &Value) -> Result<Vec<Case>> {
    ensure!(
        native["pass"] == true && native["forwards"] == 17 && native["asr_calls"] == 0,
        "qualified native VAD phase is required"
    );
    let fixture = cases(input, "missing VAD source oracle")?;
    let results = cases(native, "missing native VAD results")?;
    let checks = cases(plan, "missing frozen ASR partition plan")?;
    ensure!(
        checks.len() == CASES.len()
            && checks.iter().zip(CASES).all(|(r, id)| r["id"] == id)
            && plan["max_asr_forwards"] == 12,
        "unexpected ASR controls"
    );
    let inputs = checks
        .iter()
        .zip(CASES)
        .map(|(row, id)| load_case(id, row, fixture, results))
        .collect::<Result<Vec<_>>>()?;
    let calls: usize = inputs
        .iter()
        .map(|case| case.baseline.len() + case.vad.len())
        .sum();
    ensure!(calls == ASR_CALL_CAP, "wrong frozen ASR call total");
    Ok(inputs)
}

#[test]
#[ignore = "private fixed same-model non-VAD/VAD partition diagnostic; exact bounded scope"]
fn test_gigaam_vad_same_pcm_rnnt_partition_qualification() -> Result<()> {
    let input = local_json("GIGASTT_VAD_TEST_ORACLE")?;
    let native = local_json("GIGASTT_VAD_TEST_NATIVERESULT")?;
    let plan = local_json("GIGASTT_VAD_TEST_ASR_PLAN")?;
    let output = local_env("GIGASTT_VAD_TEST_OUTPUT")?;
    let inputs = load_cases(&input, &native, &plan)?;
    fs::create_dir(&output)?;
    let start = Instant::now();
    let engine = V4Engine::load(
        &local_env("GIGASTT_VAD_TEST_ASR_PACK")?,
        &local_env("GIGASTT_V4_MKL_RUNTIME_DIR")?,
    )?;
    let startup = start.elapsed().as_secs_f64();
    let mut recorder = Recorder { engine, calls: 0 };
    let mut all = Vec::new();
    for case in inputs {
        all.push(recorder.run(case, &output)?);
    }
    let calls = recorder.calls;
    write_json(
        output.join("result.json"),
        &json!({
            "status":"COMPLETE_RAW_MATCHED_PARTITIONS_LEXICAL_GATE_PENDING","style":"raw",
            "asr_forward_calls":calls,"asr_greedy_trajectories":calls,"additional_vad_calls":0,"warmup":0,
            "startup_seconds":startup,"elapsed_seconds":start.elapsed().as_secs_f64(),"cases":all
        }),
    )?;
    ensure!(
        calls == ASR_CALL_CAP,
        "unexpected actual matched partition budget"
    );
    Ok(())
}
