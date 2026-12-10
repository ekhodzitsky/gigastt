//! Preserve Linux status/smaps keys and 200 ms sampled peak lower bounds.
use crate::stitch::system;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{fs, sync::mpsc, thread, time::Duration};

const KEYS: &[&str] = &[
    "VmRSS",
    "VmHWM",
    "Rss",
    "Pss",
    "Private_Clean",
    "Private_Dirty",
    "Swap",
];

pub fn fields(filename: &str, source: &str) -> Result<serde_json::Map<String, Value>> {
    let mut fields = serde_json::Map::new();
    for line in source.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if KEYS.contains(&key) {
            let amount: u64 = value
                .split_whitespace()
                .next()
                .context("missing memory value")?
                .parse()?;
            fields.insert(format!("{filename}_{key}_kib"), json!(amount));
        }
    }
    Ok(fields)
}

pub fn snapshot(pid: u32) -> Result<Value> {
    let mut fields = serde_json::Map::new();
    fields.insert("cpu_s".to_owned(), json!(system::cpu_seconds(pid)?));
    for filename in ["status", "smaps_rollup"] {
        let text = fs::read_to_string(format!("/proc/{pid}/{filename}"))?;
        fields.extend(self::fields(filename, &text)?);
    }
    Ok(Value::Object(fields))
}

pub struct Monitor {
    stop: Option<mpsc::Sender<()>>,
    thread: Option<thread::JoinHandle<Result<Vec<Value>>>>,
}

impl Monitor {
    pub fn start(pid: u32) -> Self {
        let (stop, receiver) = mpsc::channel();
        let thread = thread::spawn(move || {
            let mut measurements = Vec::new();
            loop {
                match snapshot(pid) {
                    Ok(value) => measurements.push(value),
                    Err(error) if process_gone(&error) => break,
                    Err(error) => return Err(error),
                }
                match receiver.recv_timeout(Duration::from_millis(200)) {
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    _ => break,
                }
            }
            Ok(measurements)
        });
        Self {
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    pub fn finish(&mut self) -> Result<Vec<Value>> {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        self.thread
            .take()
            .context("monitor missing")?
            .join()
            .map_err(|_| anyhow::anyhow!("monitor panicked"))?
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        if self.thread.is_some() {
            let _ = self.finish();
        }
    }
}

fn process_gone(error: &anyhow::Error) -> bool {
    error.downcast_ref::<std::io::Error>().is_some_and(|e| {
        e.kind() == std::io::ErrorKind::NotFound || e.raw_os_error() == Some(nix::libc::ESRCH)
    })
}

pub fn peaks(before: &Value, monitor: &[Value]) -> Result<Value> {
    if monitor.is_empty() {
        return Ok(json!({}));
    }
    let keys = before.as_object().context("resource snapshot")?;
    let mut result = json!({});
    for key in keys.keys() {
        let mut best: Option<&Value> = None;
        for sample in monitor {
            let value = &sample[key];
            let current = value.as_f64().context("missing sampled resource")?;
            if best.is_none_or(|old| old.as_f64().is_some_and(|n| current > n)) {
                best = Some(value);
            }
        }
        result[key] = best.context("missing sample")?.clone();
    }
    Ok(result)
}
