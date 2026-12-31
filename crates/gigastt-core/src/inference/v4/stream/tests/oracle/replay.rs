//! Rebuild archived, completed sessions and verify no further model calls.
use super::super::tests::finished_replay_engine;
use super::*;

fn saved_tensor(meta: &Value, path: &Path, key: &str) -> AnyResult<Tensor> {
    let a = &meta["arrays"][key];
    let shape = dims(&a["shape"])?;
    let mut raw = vec![0; num(&a["bytes"])?];
    ensure!(
        raw.len() == shape.iter().product::<usize>() * 4,
        "saved tensor geometry"
    );
    let mut file = File::open(path)?;
    let offset = a["offset"].as_u64().context("saved offset")?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut raw)?;
    ensure!(digest(&raw) == string(&a["sha256"])?, "saved tensor bytes");
    Ok(f32_tensor(&shape, float_values(&raw)?)?)
}
fn saved_values(meta: &Value, path: &Path, key: &str) -> AnyResult<Vec<f32>> {
    let TensorData::F32(data) = saved_tensor(meta, path, key)?.into_data() else {
        anyhow::bail!("saved f32 tensor required")
    };
    Ok(data)
}

fn saved_tokens(rows: &Value, state: &Value) -> AnyResult<Vec<V4Token>> {
    let mut tokens = Vec::new();
    for t in array(rows)? {
        let id = num(&t["id"])?;
        let frame = num(&t["frame"])?;
        let bits = t["confidence_bits"]
            .as_u64()
            .context("exact selected probability bits")?;
        let confidence = f64::from_bits(bits);
        tokens.push(V4Token {
            id,
            frame,
            confidence,
        });
    }
    ensure!(
        json!(token_ids(&tokens)) == state["tokens"] && json!(frames(&tokens)) == state["frames"],
        "saved token ID/time sequence differs"
    );
    Ok(tokens)
}

fn saved_head(
    meta: &Value,
    path: &Path,
    case: &Value,
    style: TranscriptStyle,
) -> AnyResult<HeadState> {
    let name = style.as_str();
    let blank = StreamProfile::Multilingual.blank(style);
    let s = &meta[name]["state"];
    let load = |suffix| saved_values(meta, path, &format!("{name}_state_{suffix}"));
    let prediction = if s["prediction_some"] == true {
        Some(decode::Prediction {
            values: load("prediction")?,
            h: load("next_h")?,
            c: load("next_c")?,
        })
    } else {
        None
    };

    let tokens = saved_tokens(&case["heads"][name]["tokens"], s)?;
    Ok(HeadState {
        decoder: StreamDecoder::Rnnt(GreedyState {
            label: expected_label(&s["previous"], blank)?,
            h: load("hidden_h")?,
            c: load("hidden_c")?,
            prediction,
            frame_offset: num(&s["frame_offset"])?,
        }),
        tokens,
        published: string(&s["published"])?.into(),
        published_words: num(&s["published_words"])?,
        evidence_confidence: None,
    })
}
fn saved_state(case: &Value) -> AnyResult<State> {
    let read = |key: &str| read_json(&case[key]["path"], &case[key]["sha256"]);
    let final_meta = read("final_meta")?;
    let acoustic = read("acoustic_meta")?;
    let path = Path::new(string(&case["final_meta"]["raw_path"])?);
    let cache_path = Path::new(string(&case["acoustic_meta"]["raw_path"])?);
    ensure!(
        final_meta["finished"] == true && final_meta["pass"] == true && acoustic["pass"] == true,
        "saved final/last acoustic packet must be qualified"
    );
    let caches = |prefix: &str, shapes: &[&[usize]]| -> AnyResult<Vec<Tensor>> {
        shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let value = saved_tensor(&acoustic, cache_path, &format!("{prefix}_{i}"))?;
                ensure!(value.shape().dims() == *shape, "saved physical cache shape");
                Ok(value)
            })
            .collect()
    };
    let head = |style| saved_head(&final_meta, path, case, style);
    Ok(State {
        samples: num(&final_meta["samples"])?,
        finished: true,
        acoustic: AcousticCache {
            wave: saved_values(&final_meta, path, "wave_after")?,
            pending: saved_values(&final_meta, path, "pending_after")?,
            position: num(&final_meta["encoded_frames"])?,
            cache_valid: num(&final_meta["cache_valid"])?,
            front: caches("front_state", MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES)?,
            layers: caches("cache_state", MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES)?,
        },
        raw: Some(head(TranscriptStyle::Raw)?),
        e2e: Some(head(TranscriptStyle::E2e)?),
    })
}

fn references(reference: &Value, original: &str) -> AnyResult<(Value, Value)> {
    let old = read_json(&reference["actual_path"], &reference["actual_sha256"])?;
    let expected = read_json(&reference["path"], &reference["sha256"])?;
    ensure!(
        old["pass"] == false
            && old["before"] == original
            && old["after"] == original
            && old["actual_calls"] == json!([0, 0, 0, 0, 0, 0, 0]),
        "original actual no-op evidence preserved"
    );
    Ok((old, expected))
}

fn restore(
    engine: &Arc<V4StreamingEngine>,
    case: &Value,
) -> AnyResult<(V4StreamingSession, String)> {
    let context = case_context(case)?;
    let hint = string(&case["language_hint"])?.parse()?;
    let language = Some((hint, AuthorAlignment));
    let mut session = engine.start_internal(context, V4StreamingStyles::Both, language)?;
    let state = saved_state(case)?;
    let original = fingerprint_state(&state);
    ensure!(
        original == string(&case["actual_final_fingerprint"])?,
        "exact archived state fingerprint differs"
    );
    session.state = Some(state);
    Ok((session, original))
}

fn replay_case(
    engine: &Arc<V4StreamingEngine>,
    counts: &PhysicalCounts,
    case: &Value,
    output: &Path,
) -> AnyResult<Vec<Value>> {
    let (mut session, original) = restore(engine, case)?;
    let pcm = case_pcm(case)?;
    let mut receipts = Vec::new();
    for (i, reference) in array(&case["finished_noops"])?.iter().enumerate() {
        let (old, expected) = references(reference, &original)?;
        let before = counts.snapshot();
        let row = (i != 0).then_some(&expected["row"]);
        let packet = after_finish(&mut session, &pcm, row, "same archived no-op packet PCM")?;
        let finished = session.state.as_ref().context("finished no-op state")?;
        let after = fingerprint_state(finished);
        let pass = reference_noop_pass(StreamProfile::Multilingual, &expected)
            && counts.delta(before) == [0; 7]
            && after == original
            && noop_response_valid(&packet, pcm.len());
        let receipt = json!({"case":case["id"],"index":i+1,"pass":pass,"reference_pass_noop":expected["pass_noop"],"original_actual_pass":old["pass"],"reconstructed_before":original,"after":after,"actual_calls":counts.delta(before),"finished":packet.finished,"samples":packet.samples,"encoded_frames":packet.encoded_frames,"raw_present":packet.raw.is_some(),"e2e_present":packet.e2e.is_some(),"raw_empty":packet.raw.as_ref().is_some_and(|d|d.text.is_empty()&&d.words.is_empty()&&d.tokens.is_empty()),"e2e_empty":packet.e2e.as_ref().is_some_and(|d|d.text.is_empty()&&d.words.is_empty()&&d.tokens.is_empty()),"new_mel_empty":packet.trace.new_mel.is_empty()});
        let name = format!("{}-noop-{}.json", case_output_name(case)?, i + 1);
        write_json(&output.join(name), &receipt)?;
        receipts.push(receipt);
        ensure!(
            pass && packet.encoded_frames == finished.acoustic.position
                && packet.raw.is_some()
                && packet.e2e.is_some(),
            "exact reconstructed finished response differs"
        );
    }
    Ok(receipts)
}

pub(super) fn finished() -> AnyResult<()> {
    let name = "GIGASTT_MULTILINGUAL_FINISHED_REPLAY";
    let manifest = suites::manifest(name)?;
    let output = PathBuf::from(std::env::var(format!("{name}_OUTPUT"))?);
    let cases = array(&manifest["cases"])?;
    ensure!(cases.len() == 10, "fixed exact finished-state inventory");
    fs::create_dir(&output)?;
    let counts = Arc::new(PhysicalCounts::default());
    let engine = Arc::new(instrument(finished_replay_engine(), &counts));
    let mut receipts = Vec::new();
    for case in cases {
        receipts.extend(replay_case(&engine, &counts, case, &output)?);
    }
    ensure!(
        receipts.len() == 20
            && counts.snapshot() == [0; 7]
            && engine.active.load(Ordering::Acquire) == 0,
        "fixed zero-call replay totals"
    );
    write_json(
        &output.join("completion.json"),
        &json!({"pass":true,"scope":"model-free exact reconstructed state and response only; original frozen neural run remains failed","actual_noop_calls":receipts.len(),"inference_calls":counts.snapshot(),"receipts":receipts}),
    )?;
    Ok(())
}
