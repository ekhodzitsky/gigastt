//! Preserve every raw shifted response and score only identical lexical content.
use super::{
    ARMS, Evidence, Job,
    metrics::{casing, delta},
    server::Server,
};
use crate::{
    alignment::edits,
    normalize,
    prepare::Sample,
    wav::{self, Wav},
    write_json,
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

pub(super) fn shifted_wav(path: &Path, shift: usize) -> Result<(Vec<u8>, f64)> {
    let wav = Wav::read(path)?;
    let count = shift
        .checked_mul(wav.layout.rate as usize)
        .and_then(|n| n.checked_mul(wav.layout.frame_bytes()))
        .context("shift size")?;
    let mut data = vec![0; count];
    data.extend_from_slice(&wav.data);
    Ok((
        wav::encode(&data, wav.layout)?,
        wav.seconds() + shift as f64,
    ))
}

pub(super) fn measure(
    job: &Job,
    head: &str,
    pair: &[Server; 2],
    evidence: &mut Evidence,
) -> Result<()> {
    for sample in &job.manifest.samples {
        for shift in [0, 3, 22] {
            let key = format!("{head}-{}-{shift}", sample.id);
            let (audio, seconds) = shifted_wav(&job.options.audio.join(&sample.file), shift)?;
            let mut bodies = [Value::Null, Value::Null];
            let order = if evidence.quality.len().is_multiple_of(2) {
                [0, 1]
            } else {
                [1, 0]
            };
            for index in order {
                bodies[index] = pair[index].request(&audio)?.0;
                write_json(
                    &job.output.join(format!("{key}-{}.json", ARMS[index])),
                    &bodies[index],
                )?;
            }
            let row = score_case(head, sample, &bodies, (shift, seconds))?;
            println!(
                "quality {key} case changes {}",
                row["changes"].as_array().context("changes")?.len()
            );
            evidence.quality.push(row);
            write_json(&job.output.join("quality.json"), &evidence.quality)?;
        }
    }
    Ok(())
}

fn score_case(
    head: &str,
    sample: &Sample,
    bodies: &[Value; 2],
    geometry: (usize, f64),
) -> Result<Value> {
    let (shift, seconds) = geometry;
    let reference = normalize::longform(&sample.reference);
    let mut row = json!({"id":format!("{head}-{}-{shift}",sample.id),"head":head,"sample":sample.id,
        "shift":shift,"audio_seconds":seconds,"reference_words":reference.len(),
        "changes":delta(&bodies[0],&bodies[1])?});
    for (index, arm) in ARMS.iter().enumerate() {
        let text = bodies[index]["text"].as_str().context("response text")?;
        row[*arm] = json!({"normalized_sdi":edits(&reference,&normalize::longform(text))});
        if sample.id.starts_with("podlodka-") {
            row[*arm]["casing"] = casing(&sample.reference, text)?;
        }
    }
    Ok(row)
}
