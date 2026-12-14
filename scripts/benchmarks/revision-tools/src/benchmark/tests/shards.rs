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
        (Shard::Decode, vec!["decode", "ctc_beam"]),
        (Shard::Mel, vec!["mel", "file_scheduling"]),
        (
            Shard::Resample,
            vec!["resample", "raw_telephony", "transcript_snapshot"],
        ),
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
    paths.shard = Some(Shard::Decode);
    paths.prepare().unwrap();
    let sources = fixture.sources.each_ref().map(PathBuf::as_path);
    let plan = |records: &[BuildRecord; 2]| BenchmarkPlan::new(records, sources, &paths);
    assert!(plan(&fixture.records).is_err());
    for record in &mut fixture.records {
        record
            .executables
            .retain(|artifact| matches!(artifact.target.as_str(), "ctc_beam" | "decode"));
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
        assert_warmup(&paired.warmup_command(index), sources[index], &target);
    }
    assert!(fs::read_dir(&fixture.reports).unwrap().next().is_none());
}

fn assert_warmup(command: &Command, source: &Path, target: &Path) {
    assert_eq!(command.get_current_dir(), Some(source));
    assert_eq!(command.get_program(), "cargo");
    let manifest = source.join("crates/gigastt-core/Cargo.toml");
    assert_eq!(
        command.get_args().collect::<Vec<_>>(),
        [
            "build",
            "--profile",
            "bench",
            "--locked",
            "--manifest-path",
            manifest.to_str().unwrap(),
            "--features",
            "__internals",
            "--bench",
            "ctc_beam",
            "--target-dir",
            target.to_str().unwrap()
        ]
    );
}
