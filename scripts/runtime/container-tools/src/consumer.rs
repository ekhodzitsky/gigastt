//! Exact lexical, timing, capability and terminal Stop contracts for the pinned fixture.
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde_json::{Value, json};
use std::path::Path;

mod transport;
mod wave;

pub const EXPECTED: &str = "шестьдесят тысяч тенге сколько будет стоить";
pub const WAV_SHA256: &str = "500d2e88a1634ee766fec46f83cb903f3a1c276b2cedb36f11db800a1c4c14d0";
pub const SAMPLES: usize = 64000;
pub const RATE: u32 = 16000;
const PACKET_BYTES: usize = RATE as usize * 2 * 160 / 1000;
const DURATION: f64 = SAMPLES as f64 / RATE as f64;
const TOLERANCE: f64 = 2.0 / RATE as f64;
const PROTOCOL: &str = "gigastt-native-v4";

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum Profile {
    Rnnt,
    Ctc,
}

impl Profile {
    pub fn head(self) -> &'static str {
        match self {
            Self::Rnnt => "rnnt",
            Self::Ctc => "ctc",
        }
    }

    pub fn ws_query(self) -> &'static str {
        match self {
            Self::Rnnt => "",
            Self::Ctc => "&model_family=gigaam_v4&model_head=ctc",
        }
    }
}

/// Validate both lexical presentation and the aligned word sequence with finite monotonic times.
pub fn check_text_and_words(result: &Value) -> Result<()> {
    let text = result["text"].as_str().context("Missing transcript text")?;
    ensure!(
        text.split_whitespace().eq(EXPECTED.split_whitespace()),
        "unexpected lexical sequence"
    );
    let words = result["words"]
        .as_array()
        .context("Missing word alignment")?;
    ensure!(
        words.len() == EXPECTED.split_whitespace().count(),
        "word alignment differs"
    );
    let mut previous = 0.0;
    for (word, expected) in words.iter().zip(EXPECTED.split_whitespace()) {
        ensure!(word["word"] == expected, "word alignment differs");
        let start = word["start"].as_f64().context("Missing word start")?;
        let end = word["end"].as_f64().context("Missing word end")?;
        ensure!(
            start.is_finite() && end.is_finite(),
            "non-finite word timing"
        );
        ensure!(
            previous <= start && start <= end && end <= DURATION + TOLERANCE,
            "invalid word timing"
        );
        previous = end;
    }
    Ok(())
}

pub fn check_rest(result: &Value) -> Result<()> {
    check_text_and_words(result)?;
    let duration = result["duration"]
        .as_f64()
        .context("Missing REST duration")?;
    ensure!(
        duration.is_finite() && (duration - DURATION).abs() <= TOLERANCE,
        "incorrect REST duration"
    );
    Ok(())
}

/// Validate the RNNT/CTC native Ready dialect and return its capability object.
pub fn check_ready(ready: &Value, profile: Profile) -> Result<&Value> {
    ensure!(
        ready["type"] == "ready"
            && ready["version"] == "1.4"
            && ready["sample_rate"] == RATE
            && ready["supported_rates"] == json!([RATE]),
        "wrong Ready"
    );
    let capability = &ready["native_v4"];
    ensure!(
        capability["model_family"] == "gigaam_v4"
            && capability["model_head"] == profile.head()
            && capability["model_precision"] == "fp32"
            && capability["transcript_style"] == "raw"
            && capability["future_context_ms"] == 320
            && capability["endpoint_mode"] == "manual",
        "wrong native capability"
    );
    Ok(capability)
}

pub fn check_terminal(message: &Value) -> Result<()> {
    ensure!(
        message["type"] == "final"
            && message["is_final"] == true
            && message["endpoint_reason"] == "stop",
        "wrong terminal reason"
    );
    ensure!(
        message["native_delta"]["samples"] == SAMPLES as u64,
        "native sample count differs"
    );
    check_text_and_words(message)
}

/// Accept pre-terminal partial messages and exactly one valid terminal Final.
#[derive(Default)]
pub struct Termination {
    final_seen: bool,
}

impl Termination {
    pub fn message(&mut self, message: &Value) -> Result<()> {
        ensure!(!self.final_seen, "message after terminal Final");
        match message["type"].as_str() {
            Some("partial") => Ok(()),
            Some("final") => {
                check_terminal(message)?;
                self.final_seen = true;
                Ok(())
            }
            _ => anyhow::bail!("unexpected native message"),
        }
    }

    pub fn closed(&self, code: Option<u16>) -> Result<()> {
        ensure!(code == Some(1000), "unexpected close code");
        ensure!(self.final_seen, "closed without terminal Final");
        Ok(())
    }
}

pub fn run(base: &str, fixture: &Path, profile: Profile) -> Result<()> {
    let base = transport::Loopback::new(base)?;
    let wav = wave::read_fixture(fixture)?;
    let pcm = wave::parse_pcm(&wav)?;
    let client = transport::http_client()?;
    transport::wait_ready(&client, &base)?;
    let result = transport::transcribe(&client, &base, wav.clone())?;
    println!("REST {result}");
    check_rest(&result)?;
    transport::stream(&base, profile, pcm)?;
    println!(
        "Verified exact REST/WS lexical text, duration/sample count, and normal terminal Stop"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
