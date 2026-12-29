//! Run with cargo test --release -p gigastt --test job_status_allocations job_result_report -- --ignored --nocapture
//! Save stderr for raw rows in execution order. Each omission removes one matched
//! process across all modes. get and serialize are separate controls on the
//! same input. The handler includes its own lookup and encoding. Do not add timings.

use std::{collections::BTreeMap, env, process::Command};

const RUNS: usize = 4;
const FIELDS: &str = "get handler serialize headers total status cancel";
type Samples = BTreeMap<String, Vec<(usize, u64)>>;

fn record(samples: &mut Samples, run: usize, line: &str) {
    let row: Vec<_> = line.split(',').collect();
    assert_eq!(row.len(), 12, "{line}");
    let (size, mode) = (row[1], row[2]);
    eprintln!("RAW,{run},{line}");
    for (key, value) in FIELDS.split_whitespace().zip(&row[4..11]) {
        if mode == "solo" && matches!(key, "status" | "cancel") {
            continue;
        }
        let series = samples.entry(format!("{size},{mode},{key}")).or_default();
        assert_eq!(series.len() % 30, row[3].parse::<usize>().unwrap());
        series.push((run, value.parse().unwrap()));
    }
}

fn report(key: &str, samples: &[(usize, u64)], scope: &str, include: impl Fn(usize) -> bool) {
    let selected = samples.iter().filter(|s| include(s.0));
    let mut times: Vec<_> = selected.map(|s| s.1).collect();
    times.sort_unstable();
    let n = times.len();
    let percentile = |p: usize| times[(n * p).div_ceil(100) - 1];
    let (p50, p95) = (percentile(50), percentile(95));
    eprintln!("SUMMARY,{scope},{key},{n},{p50},{p95}");
}

#[test]
#[ignore = "multiple isolated loopback processes, no latency gate"]
fn benchmark_job_result_report() {
    let exe = env::current_exe().unwrap();
    let cpus = std::thread::available_parallelism().unwrap();
    let (os, arch) = (env::consts::OS, env::consts::ARCH);
    let profile = exe
        .ancestors()
        .filter_map(|p| p.file_name()?.to_str())
        .find(|s| matches!(*s, "release" | "debug"))
        .unwrap_or("custom");
    eprintln!("host={os}-{arch} cpus={cpus} profile={profile} executable={exe:?}");
    eprintln!(
        "RAW,run,RESULT,size,mode,iteration,get_ns,handler_ns,serialize_ns,headers_ns,total_ns,status_ns,cancel_ns,bytes"
    );
    let mut samples = Samples::new();
    for run in 1..=RUNS {
        let test = "benchmark_job_result_phases";
        let args = ["--ignored", "--exact", test, "--nocapture"];
        let child = Command::new(&exe).args(args).output().unwrap();
        let log = String::from_utf8(child.stderr).unwrap();
        assert!(child.status.success(), "{log}");
        for line in log.lines().filter(|s| s.starts_with("RESULT,")) {
            record(&mut samples, run, line);
        }
        assert_eq!(samples.len(), 3 * (7 + 7 + 5));
        assert!(samples.values().all(|v| v.len() == run * 30));
    }
    eprintln!("SUMMARY,scope,size,mode,stage,n,p50_ns,p95_ns");
    for (key, values) in samples {
        report(&key, &values, "pooled", |_| true);
        for n in 1..=RUNS {
            report(&key, &values, &format!("run-{n}"), |r| r == n);
            report(&key, &values, &format!("omit-{n}"), |r| r != n);
        }
    }
}
