//! Shard routing and local artifact checks without hosted runners.
use super::*;

#[test]
fn test_shard_requires_paired_output_and_excludes_shadow() {
    let args = ["compare", "--base", BASE, "--shard", "decode"];
    let paired = ["--tokenizer-paired-dir", "paired"];
    assert!(BenchmarkArgs::try_parse_from(args).is_err());
    let valid = args.into_iter().chain(paired);
    assert!(BenchmarkArgs::try_parse_from(valid.clone()).is_ok());
    let shadow = ["--tokenizer-shadow-dir", "shadow"];
    assert!(BenchmarkArgs::try_parse_from(valid.chain(shadow)).is_err());
    let unknown = ["compare", "--base", BASE, "--shard", "unknown"];
    assert!(BenchmarkArgs::try_parse_from(unknown.into_iter().chain(paired)).is_err());
}

#[test]
fn test_shard_builds_cover_every_retained_target_once() {
    let mut targets = BTreeSet::new();
    for (shard, expected) in [
        (Shard::Decode, vec!["decode"]),
        (Shard::Mel, vec!["mel", "file_scheduling"]),
        (Shard::Resample, vec!["resample", "raw_telephony"]),
        (Shard::Transcript, vec!["ctc_beam", "transcript_snapshot"]),
    ] {
        let selection = Some(shard.targets());
        let args =
            build_args_with(Path::new("source"), selection, &|_| Ok(legacy_names())).unwrap();
        let chosen: Vec<_> = args
            .windows(2)
            .filter(|pair| pair[0] == "--bench")
            .map(|pair| pair[1].as_str())
            .collect();
        assert_eq!(chosen, expected);
        for name in chosen {
            assert!(targets.insert(name.to_owned()));
        }
        let missing = build_args_with(Path::new("source"), selection, &|_| {
            let mut names = legacy_names();
            names.remove("tokenizer");
            Ok(names)
        });
        assert!(missing.is_err());
    }
    assert_eq!(targets, RETAINED_BENCHMARKS.map(str::to_owned).into());
    assert!(Shard::Tokenizer.targets().is_empty());
}

#[test]
fn test_ordinary_shard_requires_matching_exact_artifacts_and_skips_tokenizer() {
    let mut fixture = Fixture::new();
    let mut paths = fixture.paths(true, false);
    paths.shard = Some(Shard::Transcript);
    paths.prepare().unwrap();
    let sources = fixture.sources.each_ref().map(PathBuf::as_path);
    let plan = |records: &[BuildRecord; 2]| BenchmarkPlan::new(records, sources, &paths);
    assert!(plan(&fixture.records).is_err());
    for record in &mut fixture.records {
        record.executables.retain(|artifact| {
            matches!(artifact.target.as_str(), "ctc_beam" | "transcript_snapshot")
        });
    }
    let selected = plan(&fixture.records).unwrap();
    assert_eq!(selected.ordinary.len(), 2);
    assert!(selected.paired.is_none());
    assert!(fs::read_dir(&fixture.paired).unwrap().next().is_none());
    fixture.records[0].executables.pop();
    assert!(plan(&fixture.records).is_err());
    fixture.records[1].executables.pop();
    assert!(plan(&fixture.records).is_err());
}

#[test]
fn test_tokenizer_shard_creates_exact_role_directories_and_no_ordinary_report() {
    let fixture = Fixture::new();
    let mut paths = fixture.paths(true, false);
    paths.shard = Some(Shard::Tokenizer);
    paths.prepare().unwrap();
    let sources = fixture.sources.each_ref().map(PathBuf::as_path);
    let revisions = [BASE, CANDIDATE];
    let paired = tokenizer_plan(&fixture.root, sources, revisions, &fixture.paired).unwrap();
    assert_eq!(paired.output, fixture.paired);
    assert_eq!(paired.sources, fixture.sources);
    assert_eq!(paired.revisions, revisions);
    for (index, role) in ROLES.iter().enumerate() {
        let target = fixture
            .root
            .join("target/benchmark-builds")
            .join(role)
            .join(revisions[index]);
        assert_eq!(paired.targets[index], target);
        assert!(target.is_dir());
    }
    assert!(fs::read_dir(&fixture.reports).unwrap().next().is_none());
}

#[test]
fn test_decode_shard_uses_adjacent_pairs_only_for_criterion() {
    let mut fixture = Fixture::new();
    for record in &mut fixture.records {
        record
            .executables
            .retain(|artifact| Shard::Decode.targets().contains(&artifact.target.as_str()));
    }
    let mut paths = fixture.paths(true, false);
    paths.shard = Some(Shard::Decode);
    let sources = fixture.sources.each_ref().map(PathBuf::as_path);
    let plan = BenchmarkPlan::new(&fixture.records, sources, &paths).unwrap();
    assert_eq!(plan.ordinary.len(), 1);
    assert_eq!(plan.ordinary[0].scope, plan::Scope::ByCase);
}

#[cfg(unix)]
fn transcript_fixture(last_command: &str) -> (Fixture, MeasurementPaths) {
    use std::os::unix::fs::PermissionsExt;
    let mut fixture = Fixture::new();
    let mut paths = fixture.paths(true, false);
    paths.shard = Some(Shard::Transcript);
    paths.prepare().unwrap();
    for (index, record) in fixture.records.iter_mut().enumerate() {
        fs::create_dir(&fixture.sources[index]).unwrap();
        fs::create_dir_all(&record.target_dir).unwrap();
        record
            .executables
            .retain(|a| paths.targets().contains(&a.target.as_str()));
        for artifact in &mut record.executables {
            let path = &artifact.file.path;
            let command = if index == 1 && artifact.target == "transcript_snapshot" {
                last_command
            } else {
                "exit 0"
            };
            let script = format!("#!/bin/sh\necho {} >> runs\n{command}\n", artifact.target);
            fs::write(path, script).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
            artifact.file = build::executable_record(path, &record.target_dir).unwrap();
        }
    }
    (fixture, paths)
}

#[cfg(unix)]
#[test]
fn test_transcript_receipt_requires_both_probe_pairs_and_final_binary_hashes() {
    const TAMPER: &str = r#"echo '# changed' >> "$0"; exit 0"#;
    for command in ["exit 1", TAMPER, "exit 0"] {
        let (fixture, paths) = transcript_fixture(command);
        let sources = fixture.sources.each_ref().map(PathBuf::as_path);
        let receipt = paths.reports.join("transcript-runs.json");
        let result = measure_and_verify(&fixture.records, sources, &paths, &mut |plan| {
            plan.execute(&fixture.root)
        });
        for source in sources {
            assert_eq!(
                fs::read_to_string(source.join("runs")).unwrap(),
                "ctc_beam\ntranscript_snapshot\n"
            );
        }
        if command == "exit 0" {
            result.unwrap();
            let runs: Value = serde_json::from_slice(&fs::read(receipt).unwrap()).unwrap();
            assert_eq!(
                runs,
                json!({
                    "base": ["ctc_beam", "transcript_snapshot"],
                    "candidate": ["ctc_beam", "transcript_snapshot"]
                })
            );
        } else {
            let error = result.unwrap_err();
            if command == TAMPER {
                assert_eq!(
                    error.to_string(),
                    "benchmark executable changed after provenance capture"
                );
            }
            assert!(!receipt.exists());
        }
    }
}

#[cfg(unix)]
fn fake_decode(path: &Path, inventory: &str) {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let script = format!(
        r#"#!/bin/sh
if [ "$2" = "--list" ]; then
  printf '%s' '{inventory}'
else
  printf '%s %s %s\n' "$3" "$5" "$6" >> "$CRITERION_HOME/order"
fi
"#
    );
    fs::write(path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(unix)]
#[test]
fn test_decode_runs_each_baseline_immediately_before_its_candidate() {
    let fixture = Fixture::new();
    let plan = fixture.plan(false, false).unwrap();
    let pair = plan
        .ordinary
        .iter()
        .find(|pair| pair.first.ends_with("decode"))
        .unwrap();
    for dir in [&pair.reports, &pair.first_source, &pair.second_source] {
        fs::create_dir_all(dir).unwrap();
    }
    let names = "pcm: benchmark\ng722: benchmark\n";
    fake_decode(&pair.first, names);
    let order = pair.reports.join("order");
    for invalid in [
        "",
        "pcm: benchmark\n",
        "bad",
        "pcm: benchmark\npcm: benchmark\n",
    ] {
        fake_decode(&pair.second, invalid);
        assert!(pair.run_cases().is_err());
        assert!(!order.exists());
    }
    fake_decode(&pair.second, names);
    pair.run_cases().unwrap();
    assert_eq!(
        fs::read_to_string(order).unwrap(),
        "--save-baseline --exact pcm\n--baseline --exact pcm\n--save-baseline --exact g722\n--baseline --exact g722\n"
    );
}
