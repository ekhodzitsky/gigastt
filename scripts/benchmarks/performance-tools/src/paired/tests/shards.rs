//! Check the partition of the frozen inventory independently of the job matrix.
use super::*;
use std::collections::BTreeSet;

const ORDINARY: [Shard; 3] = [Shard::Decode, Shard::Mel, Shard::Resample];

#[test]
fn test_shards_cover_all_non_tokenizer_cases_and_targets_once() {
    let mut cases = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for shard in ORDINARY {
        for case in shard.cases() {
            assert!(cases.insert(case));
        }
        for &name in shard.targets() {
            assert!(targets.insert(name));
        }
    }
    assert_eq!(cases, BTreeSet::from(NON_TOKENIZER_CASES));
    assert!(targets.insert("tokenizer"));
    assert_eq!(targets, BTreeSet::from(BENCHMARK_TARGETS));
    assert!(Shard::Tokenizer.cases().next().is_none());
    assert!(Shard::Tokenizer.targets().is_empty());
}

fn fixture(shard: Shard) -> Fixture {
    let fixture = Fixture::new();
    for case in NON_TOKENIZER_CASES {
        if !shard.cases().any(|name| case == name) {
            fs::remove_dir_all(fixture.root.join(case)).unwrap();
        }
    }
    let mut records = fixture.read_provenance();
    for side in ["base", "candidate"] {
        executables(&mut records[side]).retain(|artifact| {
            shard
                .targets()
                .contains(&artifact["target"].as_str().unwrap())
        });
    }
    fixture.write_provenance(&records);
    fixture
}

fn verify(fixture: &Fixture, shard: Shard) -> Result<usize> {
    check_shard_with(
        &fixture.comparison(true),
        shard,
        |revision| Ok(revision.to_owned()),
        never_called,
    )
}

#[test]
fn test_shard_rejects_missing_case_mixed_reports_and_regressions() {
    for (shard, count) in ORDINARY.into_iter().zip([6, 4, 2]) {
        let fixture = fixture(shard);
        assert_eq!(verify(&fixture, shard).unwrap(), count);
        let case = shard.cases().next().unwrap();
        fs::remove_dir_all(fixture.root.join(case)).unwrap();
        assert!(verify(&fixture, shard).is_err());
        fixture.write_comparison(case, 0.051);
        assert!(verify(&fixture, shard).is_err());
        fixture.write_comparison(case, 0.05);
        assert_eq!(verify(&fixture, shard).unwrap(), count);
        fixture.write_comparison("unassigned/test", 0.01);
        assert!(verify(&fixture, shard).is_err());
    }
}

#[test]
fn test_shard_rechecks_both_immutable_builds_and_binary_bytes() {
    let fixture = fixture(Shard::Decode);
    let records = fixture.read_provenance();
    for side in ["base", "candidate"] {
        for changed in [
            "missing",
            "extra-bench",
            "duplicate",
            "aliased-path",
            "wrong-kind",
        ] {
            let mut data = records.clone();
            tamper_artifact(&mut data, side, changed);
            fixture.write_provenance(&data);
            assert!(verify(&fixture, Shard::Decode).is_err(), "{side} {changed}");
        }
        for field in ["tracked_diff_sha256", "source_tree", "source_revision"] {
            let mut data = records.clone();
            data[side][field] = json!("foreign");
            fixture.write_provenance(&data);
            assert!(verify(&fixture, Shard::Decode).is_err(), "{side} {field}");
        }
        fixture.write_provenance(&records);
        let path = records[side]["executables"][0]["path"].as_str().unwrap();
        let original = fs::read(path).unwrap();
        fs::write(path, "changed").unwrap();
        assert!(verify(&fixture, Shard::Decode).is_err());
        fs::write(path, original).unwrap();
    }
}

#[test]
fn test_tokenizer_shard_requires_original_validator_and_separate_reports() {
    let fixture = Fixture::new();
    let run = |validator: fn(&Path, [&str; 2]) -> Result<()>| {
        check_shard_with(
            &fixture.comparison(true),
            Shard::Tokenizer,
            |_| panic!("unexpected ordinary provenance"),
            validator,
        )
    };
    assert!(run(never_called).is_err());
    fs::remove_dir_all(&fixture.root).unwrap();
    fs::create_dir(&fixture.root).unwrap();
    assert_eq!(run(accepted).unwrap(), 2);
    assert!(run(|_, _| anyhow::bail!("invalid paired controls")).is_err());
}
