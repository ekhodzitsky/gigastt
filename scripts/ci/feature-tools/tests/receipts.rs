//! Validate precise native coverage, receipt identity and rejection of malformed artifacts.

use gigastt_feature_tools::{proof, shards::*};
use std::collections::BTreeMap;
use std::fs;

const RAW: [&str; 7] = [
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features",
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features --features a",
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features --features b",
    "cargo check --locked --manifest-path app/Cargo.toml",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features --features x",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features --features y",
];

fn raw_inventory() -> Vec<String> {
    RAW.iter().map(|text| (*text).to_owned()).collect()
}

fn manifests() -> proof::Manifests {
    BTreeMap::from([
        ("modules/core/Cargo.toml".to_owned(), "core-new".to_owned()),
        ("app/Cargo.toml".to_owned(), "app-new".to_owned()),
    ])
}

fn plan() -> Plan {
    parse_inventory(&raw_inventory(), &manifests()).unwrap()
}

fn scope() -> Scope {
    Scope {
        repo_id: 7,
        head: "a".repeat(40),
        tree: "b".repeat(40),
        run: 10,
        attempt: 2,
    }
}

fn toolchain() -> Toolchain {
    Toolchain {
        rustc: "rustc vV".to_owned(),
        cargo: "cargo version".to_owned(),
        hack: "cargo-hack version".to_owned(),
        hack_sha256: "c".repeat(64),
    }
}

fn progress_line(index: usize) -> String {
    let (mut command, name) = plan()[index - 1].clone();
    command.drain(3..5);
    format!(
        "info: running `{}` on {name} ({index}/7)",
        command.join(" ")
    )
}

fn receipt(partition: u32, mode: Mode) -> Receipt {
    let plan = plan();
    let indices = match partition {
        1 => vec![1, 2, 3],
        2 => vec![4, 5, 6],
        3 => vec![7],
        _ => panic!("bad partition"),
    };
    Receipt {
        scope: scope(),
        partition,
        mode,
        toolchain: toolchain(),
        inventory: inventory_identity(&plan).unwrap(),
        rows: indices
            .iter()
            .map(|index| (*index, plan[index - 1].0.clone()))
            .collect(),
        witnesses: expected_witnesses(mode, partition),
    }
}

fn fixtures(mode: Mode) -> BTreeMap<u32, Vec<u8>> {
    PARTITIONS
        .iter()
        .map(|part| (*part, encode(&receipt(*part, mode)).unwrap()))
        .collect()
}

fn mutate_first(apply: impl FnOnce(&mut Receipt)) -> BTreeMap<u32, Vec<u8>> {
    let mut packets = fixtures(Mode::Reduced);
    let mut first = receipt(1, Mode::Reduced);
    apply(&mut first);
    packets.insert(1, encode(&first).unwrap());
    packets
}

#[test]
fn test_dynamic_inventory_and_colored_progress() {
    assert_eq!(plan().len(), 7);
    let lines = vec![
        progress_line(1),
        "info: skipping unrelated".to_owned(),
        format!("\x1b[32m{}\x1b[0m", progress_line(2)),
    ];
    assert_eq!(
        progress_rows(&lines, &plan()).unwrap(),
        receipt(1, Mode::Reduced).rows[..2]
    );
    let mut raw = raw_inventory();
    raw.push(raw[0].clone());
    assert!(parse_inventory(&raw, &manifests()).is_err());
}

#[test]
fn test_wrong_manifest_or_tool() {
    for line in [
        "cargo check --locked --manifest-path missing/Cargo.toml",
        "cargo build --locked --manifest-path app/Cargo.toml",
        "cargo check --manifest-path app/Cargo.toml",
        "cargo check --locked --manifest-path app/Cargo.toml --manifest-path modules/core/Cargo.toml",
    ] {
        assert!(parse_inventory(&[line.to_owned()], &manifests()).is_err());
    }
}

#[test]
fn test_wrong_actual_commands() {
    for lines in [
        vec![progress_line(1), progress_line(1)],
        vec![progress_line(2), progress_line(1)],
        vec![progress_line(1).replace("core-new", "app-new")],
        vec![progress_line(2).replace("--features a", "--features b")],
        vec![progress_line(1).replace("/7)", "/8)")],
        vec!["only skipped output".to_owned()],
    ] {
        assert!(progress_rows(&lines, &plan()).is_err());
    }
}

#[test]
fn test_proof_success_uses_reduced_inventory() {
    let selected = select_with(Ok((vec!["original".to_owned()], raw_inventory())), |_| {
        panic!("unexpected fallback")
    })
    .unwrap();
    assert_eq!(selected, (Mode::Reduced, proof::REDUCED, raw_inventory()));
}

#[test]
fn test_proof_failure_preserves_native_request() {
    let selected = select_with(Err(anyhow::anyhow!("invalid proof")), |command| {
        assert_eq!(command, proof::ORIGINAL);
        Ok(raw_inventory())
    })
    .unwrap();
    assert_eq!(selected, (Mode::Original, proof::ORIGINAL, raw_inventory()));
}

#[test]
fn test_complete_both_modes_and_witnesses() {
    for (mode, witnesses) in [
        (Mode::Reduced, proof::witness_commands().len()),
        (Mode::Original, 0),
    ] {
        let result = aggregate(&fixtures(mode), &scope(), "success").unwrap();
        assert_eq!(result.count, 7);
        assert_eq!(result.witnesses, witnesses);
        assert_eq!(result.mode, mode);
    }
}

#[test]
fn test_non_success_or_missing_job() {
    for outcome in ["failure", "cancelled", "skipped", ""] {
        assert!(aggregate(&fixtures(Mode::Reduced), &scope(), outcome).is_err());
    }
    let mut packets = fixtures(Mode::Reduced);
    packets.remove(&3);
    assert!(aggregate(&packets, &scope(), "success").is_err());
}

#[test]
fn test_mixed_scope_mode_and_toolchain() {
    let mutations: [fn(&mut Receipt); 8] = [
        |r| r.mode = Mode::Original,
        |r| r.scope.attempt = 1,
        |r| r.scope.head = "d".repeat(40),
        |r| r.scope.tree = "d".repeat(40),
        |r| r.toolchain.hack = "different".to_owned(),
        |r| r.partition = 2,
        |r| r.scope.run = 11,
        |r| r.scope.repo_id = 8,
    ];
    for apply in mutations {
        assert!(aggregate(&mutate_first(apply), &scope(), "success").is_err());
    }
    let mut wrong = serde_json::to_value(receipt(1, Mode::Reduced)).unwrap();
    wrong["partition"] = serde_json::json!(true);
    let mut packets = fixtures(Mode::Reduced);
    packets.insert(1, encode(&wrong).unwrap());
    assert!(aggregate(&packets, &scope(), "success").is_err());
}

#[test]
fn test_incomplete_duplicate_and_tampered_matrix() {
    let mutations: [fn(&mut Receipt); 7] = [
        |r| {
            r.rows.pop();
        },
        |r| r.rows.push(r.rows[0].clone()),
        |r| r.rows[0].0 = 2,
        |r| r.rows[0].1.push("--release".to_owned()),
        |r| r.inventory.count = 8,
        |r| r.inventory.sha256 = "f".repeat(64),
        |r| {
            r.witnesses.pop();
        },
    ];
    for apply in mutations {
        assert!(aggregate(&mutate_first(apply), &scope(), "success").is_err());
    }
}

#[test]
fn test_wrong_witness_placement() {
    let mut second = receipt(2, Mode::Reduced);
    second.witnesses = proof::witness_commands();
    let mut packets = fixtures(Mode::Reduced);
    packets.insert(2, encode(&second).unwrap());
    assert!(aggregate(&packets, &scope(), "success").is_err());
}

#[test]
fn test_receipt_canonical_and_download_layout() {
    assert!(decode::<serde_json::Value>(b"{\"x\":1,\"x\":2}\n").is_err());
    assert_eq!(
        encode(&serde_json::json!({
            "z": {"b": "é😀\u{7f}", "a": [{"d": 4, "c": 3}]},
            "a": 1
        }))
        .unwrap(),
        b"{\"a\":1,\"z\":{\"a\":[{\"c\":3,\"d\":4}],\"b\":\"\\u00e9\\ud83d\\ude00\\u007f\"}}\n"
    );
    let root = tempfile::tempdir().unwrap();
    let scope = scope();
    let packets = fixtures(Mode::Reduced);
    for (part, body) in &packets {
        let dir = root.path().join(receipt_name(&scope, *part));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join(RECEIPT), body).unwrap();
    }
    assert_eq!(
        aggregate_directory(root.path(), &scope, "success").unwrap(),
        aggregate(&packets, &scope, "success").unwrap()
    );
    let first = root.path().join(receipt_name(&scope, 1));
    fs::write(first.join("extra"), b"").unwrap();
    assert!(aggregate_directory(root.path(), &scope, "success").is_err());
    fs::remove_file(first.join("extra")).unwrap();
    #[cfg(unix)]
    {
        fs::remove_file(first.join(RECEIPT)).unwrap();
        std::os::unix::fs::symlink(
            root.path().join(receipt_name(&scope, 2)).join(RECEIPT),
            first.join(RECEIPT),
        )
        .unwrap();
        assert!(aggregate_directory(root.path(), &scope, "success").is_err());
    }
}

#[test]
fn test_compiler_failure_is_fatal_no_receipt() {
    let mut calls = 0;
    let result = execute_checks(
        &proof::witness_commands(),
        |_| {
            calls += 1;
            Ok(())
        },
        || anyhow::bail!("compiler failed"),
    );
    assert!(result.is_err());
    assert_eq!(calls, proof::witness_commands().len());
}

#[test]
fn test_failed_witness_does_not_run_partition() {
    let result = execute_checks(
        &proof::witness_commands(),
        |_| anyhow::bail!("witness failed"),
        || panic!("unexpected partition"),
    );
    assert!(result.is_err());
}

#[test]
fn test_workflow_requires_exact_matrix_and_one_save_writer() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../.github/workflows/ci.yml");
    let workflow = fs::read_to_string(path).unwrap();
    let after_matrix = workflow.split_once("  hack-shards:\n").unwrap().1;
    let (matrix, after_final) = after_matrix.split_once("  hack:\n").unwrap();
    let final_job = after_final.split_once("  publish-dry-run:\n").unwrap().0;
    for text in [
        "partition: [1, 2, 3]",
        "fail-fast: false",
        "shared-key: ci",
        "github.ref == 'refs/heads/main' && matrix.partition == 1",
        "if-no-files-found: error",
    ] {
        assert!(matrix.contains(text), "{text}");
    }
    assert_eq!(matrix.matches("save-if:").count(), 1);
    for text in [
        "name: Feature Powerset\n",
        "needs: hack-shards",
        "always()",
        "MATRIX_RESULT: ${{ needs.hack-shards.result }}",
        "test \"$MATRIX_RESULT\" = success",
        "attempt-${{ github.run_attempt }}-*",
        "merge-multiple: false",
    ] {
        assert!(final_job.contains(text), "{text}");
    }
    assert!(!matrix.contains("continue-on-error"));
    assert!(!final_job.contains("continue-on-error"));
}
