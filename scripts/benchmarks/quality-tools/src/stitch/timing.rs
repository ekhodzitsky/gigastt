//! Warmups compare quality first; timing retains every resource and response check.
use super::{ARMS, Evidence, Job, metrics::delta, quality::shifted_wav, server::Server, system};
use crate::{prepare::Sample, write_json};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub struct Warmup<'a> {
    pub output: &'a Path,
    pub head: &'a str,
    pub sample: &'a str,
}

pub fn warmup_pair(
    context: Warmup<'_>,
    audio: &[u8],
    mut request: impl FnMut(usize, &[u8]) -> Result<(Value, f64)>,
) -> Result<[Value; 2]> {
    let mut expected = [Value::Null, Value::Null];
    for (index, arm) in ARMS.iter().enumerate() {
        expected[index] = request(index, audio)?.0;
        let path = context.output.join(format!(
            "warmup-{}-{arm}-{}.json",
            context.head, context.sample
        ));
        write_json(&path, &expected[index])?;
    }
    let changes = delta(&expected[0], &expected[1])?;
    write_json(
        &context.output.join(format!(
            "warmup-{}-{}-changes.json",
            context.head, context.sample
        )),
        &changes,
    )?;
    Ok(expected)
}

pub(super) fn measure(
    job: &Job,
    head: &str,
    pair: &[Server; 2],
    evidence: &mut Evidence,
) -> Result<()> {
    for sample in job
        .manifest
        .samples
        .iter()
        .filter(|s| matches!(s.id.as_str(), "long_example" | "podlodka-306"))
    {
        let context = Warmup {
            output: &job.output,
            head,
            sample: &sample.id,
        };
        let (audio, seconds) = shifted_wav(&job.options.audio.join(&sample.file), 0)?;
        let expected = warmup_pair(context, &audio, |index, audio| pair[index].request(audio))?;
        let run = TimingRun {
            job,
            head,
            pair,
            sample,
            audio,
            seconds,
            expected,
        };
        for round in 0..job.options.rounds {
            let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
            for index in order {
                evidence.timings.push(run.measure(index, round)?);
                write_json(&job.output.join("timings.json"), &evidence.timings)?;
            }
            println!("timing {head} {} {round}", sample.id);
        }
    }
    Ok(())
}

struct TimingRun<'a> {
    job: &'a Job,
    head: &'a str,
    sample: &'a Sample,
    pair: &'a [Server; 2],
    audio: Vec<u8>,
    seconds: f64,
    expected: [Value; 2],
}

impl TimingRun<'_> {
    fn measure(&self, index: usize, round: usize) -> Result<Value> {
        let arm = ARMS[index];
        let process = &self.pair[index];
        let pid = process.pid()?;
        let before = system::cpu_seconds(pid)?;
        let (body, elapsed) = process.request(&self.audio)?;
        let usage = system::cpu_seconds(pid)? - before;
        if body != self.expected[index] {
            let path = self.job.output.join(format!(
                "nondeterministic-{}-{arm}-{}-{round}.json",
                self.head, self.sample.id
            ));
            write_json(&path, &body)?;
            anyhow::bail!("non-deterministic repeated transcription");
        }
        ensure!(self.seconds > 0.0, "invalid audio duration");
        let mut result = json!({"head":self.head,"sample":self.sample.id,"round":round,"arm":arm,
            "seconds":elapsed,"rtf":elapsed/self.seconds,"cpu_seconds":usage,
            "system_loadavg":system::loadavg()?,"audio_seconds":self.seconds});
        let rss = system::rss(pid)?;
        result["VmRSS"] = rss["VmRSS"].clone();
        result["VmHWM"] = rss["VmHWM"].clone();
        Ok(result)
    }
}
