//! Candidate classification; ambiguity always disqualifies a target.
use crate::{
    Worktrees,
    activity::{self, Processes},
    filesystem::{self, Identity, Inodes, Reasons, Stats},
    manifest::{Manifest, Row},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

mod scope;
use scope::{Proofs, Scope, owner_paths, ownership_reasons, prepare};

const CACHE_MARKER: &[u8] = b"Signature: 8a477f597d28d172789f06886806bc55";

#[derive(Clone, Copy)]
pub struct Limits {
    pub max_entries: usize,
    pub max_depth: usize,
    pub max_processes: usize,
    pub max_fds_per_process: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_entries: 50_000,
            max_depth: 32,
            max_processes: 1024,
            max_fds_per_process: 256,
        }
    }
}

impl Limits {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=1_000_000).contains(&self.max_entries)
                && (1..=16_384).contains(&self.max_processes)
                && (1..=4096).contains(&self.max_fds_per_process),
            "invalid scan budget"
        );
        Ok(())
    }
}

#[derive(Default)]
struct Observation {
    stats: Stats,
    inodes: Inodes,
    identity: Option<Identity>,
}

struct TargetReport {
    value: Value,
    inodes: Inodes,
    identity: Option<Identity>,
    reasons: Reasons,
}

struct Scanner<'a> {
    scope: Scope<'a>,
    limits: Limits,
    remaining: usize,
    local: bool,
}

fn valid_marker(path: &Path) -> bool {
    filesystem::regular_bytes(path, 4096).is_ok_and(|bytes| {
        bytes.split(|byte| *byte == b'\n' || *byte == b'\r').next() == Some(CACHE_MARKER)
    })
}

fn path_error(error: std::io::Error, reasons: &mut Reasons) {
    if error.kind() == std::io::ErrorKind::NotFound {
        reasons.insert("target_missing");
    } else {
        reasons.insert("target_scan_incomplete");
    }
}

impl Scanner<'_> {
    fn inspect(&mut self, index: usize, allowed: bool, reasons: &mut Reasons) -> Observation {
        let path = &self.scope.targets[index];
        let mut observed = Observation::default();
        let stat = match fs::symlink_metadata(path) {
            Ok(stat) => stat,
            Err(error) => {
                path_error(error, reasons);
                return observed;
            }
        };
        if stat.is_dir() {
            observed.identity = Some(filesystem::identity(&stat));
        }
        if !stat.is_dir() || !filesystem::canonical(path) {
            reasons.insert("target_path_not_canonical");
        } else if allowed && !self.scope.mount_uncertain {
            self.scan_allowed(index, reasons, &mut observed);
        }
        observed
    }

    fn scan_allowed(&mut self, index: usize, reasons: &mut Reasons, observed: &mut Observation) {
        let path = &self.scope.targets[index];
        let marker = path.join("CACHEDIR.TAG");
        if self.scope.mountpoints.contains(&marker) {
            reasons.insert("target_contains_mount_boundary");
            return;
        }
        if self
            .scope
            .mountpoints
            .contains(&self.scope.resolved_targets[index])
        {
            return;
        }
        if !valid_marker(&marker) {
            reasons.insert("cargo_cache_marker_missing_or_invalid");
            return;
        }
        self.scan_files(index, reasons, observed);
    }

    fn scan_files(&mut self, index: usize, reasons: &mut Reasons, observed: &mut Observation) {
        let path = &self.scope.targets[index];
        match filesystem::scan_target(path, self.remaining, &self.limits, &self.scope.mountpoints) {
            Ok((stats, inodes, extra)) => {
                self.remaining -= stats.entries_observed;
                observed.stats = stats;
                observed.inodes = inodes;
                reasons.extend(extra);
            }
            Err(_) => {
                reasons.insert("target_scan_incomplete");
            }
        }
        match fs::symlink_metadata(path) {
            Ok(after) if Some(filesystem::identity(&after)) != observed.identity => {
                reasons.insert("target_identity_uncertain");
            }
            Err(error) => path_error(error, reasons),
            _ => {}
        }
    }

    fn row(&mut self, index: usize) -> Result<TargetReport> {
        let row = &self.scope.rows[index];
        let mut reasons = Reasons::new();
        ownership_reasons(row, self.scope.worktrees, &mut reasons);
        self.scope.scope_reasons(index, row, &mut reasons);
        let proofs = self.scope.proofs(row, &mut reasons);
        let allowed = self.scope.allowed(index, &owner_paths(row));
        if !allowed {
            reasons.insert("target_outside_declared_scope");
        }
        let observed = self.inspect(index, allowed, &mut reasons);
        let value = row_value(index, row, &proofs, &observed)?;
        let value = if self.local {
            local_details(value, row, observed.identity)?
        } else {
            value
        };
        Ok(TargetReport {
            value,
            inodes: observed.inodes,
            identity: observed.identity,
            reasons,
        })
    }
}

fn row_value(index: usize, row: &Row, proofs: &Proofs, observed: &Observation) -> Result<Value> {
    let mut report = serde_json::to_value(&observed.stats)?;
    let fields = json!({
        "target":format!("target_{:03}",index+1),"owner_count":row.owners.len(),
        "owner_phase":row.phase,"declared_consumer_state":row.consumer_state,
        "ownership_receipt_verified":proofs.ownership,"proof_receipts_count":row.proof_receipts.len(),
        "proof_receipts_verified":proofs.verified,"restore_receipt_verified":proofs.restore
    });
    merge(&mut report, fields)?;
    Ok(report)
}

fn merge(value: &mut Value, extra: Value) -> Result<()> {
    let target = value.as_object_mut().context("invalid report")?;
    let extra = extra.as_object().context("invalid report fields")?;
    target.extend(
        extra
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    Ok(())
}

fn local_details(mut value: Value, row: &Row, identity: Option<Identity>) -> Result<Value> {
    merge(
        &mut value,
        json!({
            "directory":row.directory,"owners":row.owners,
            "ownership_receipt":row.ownership_receipt,"proof_receipts":row.proof_receipts,
            "restore_receipt":row.restore_receipt,"retained_paths":row.retained_paths,
            "observed_root_identity":identity.map(|(device,inode)|json!({"device":device,"inode":inode}))
        }),
    )?;
    Ok(value)
}

struct Activity {
    processes: Processes,
    locks: BTreeSet<usize>,
    lock_uncertain: bool,
}

fn observe_activity(
    rows: &[Row],
    reports: &[TargetReport],
    proc: &Path,
    limits: &Limits,
) -> Activity {
    if rows.is_empty() {
        return Activity {
            processes: Processes::default(),
            locks: BTreeSet::new(),
            lock_uncertain: false,
        };
    }
    let scopes: Vec<_> = rows
        .iter()
        .map(|row| {
            let mut paths = vec![PathBuf::from(&row.directory)];
            paths.extend(owner_paths(row));
            paths
        })
        .collect();
    let inode_sets: Vec<_> = reports.iter().map(|report| report.inodes.clone()).collect();
    let processes = activity::scan_processes(proc, &scopes, limits);
    let (locks, lock_uncertain) = activity::scan_locks(proc, &inode_sets);
    Activity {
        processes,
        locks,
        lock_uncertain,
    }
}

fn classify(reports: Vec<TargetReport>, activity: &Activity) -> Vec<Value> {
    let identities: Vec<_> = reports.iter().map(|report| report.identity).collect();
    reports
        .into_iter()
        .enumerate()
        .map(|(index, mut report)| {
            let reasons = &mut report.reasons;
            if report.identity.is_some()
                && identities
                    .iter()
                    .filter(|identity| **identity == report.identity)
                    .count()
                    > 1
            {
                reasons.insert("shared_target");
            }
            if activity.processes.consumers.contains(&index) {
                reasons.insert("live_process_consumer");
            }
            if activity.locks.contains(&index) {
                reasons.insert("live_inode_lock");
            }
            if activity.processes.uncertain {
                reasons.insert("process_scan_uncertain");
            }
            if activity.lock_uncertain {
                reasons.insert("lock_scan_uncertain");
            }
            report.value["reasons"] = json!(reasons);
            report.value["classification"] = json!(if reasons.is_empty() {
                "candidate_for_manual_review"
            } else {
                "ineligible"
            });
            report.value
        })
        .collect()
}

/// Produce a sanitized report by default; local details require an explicit flag.
pub fn inventory(
    manifest: &Manifest,
    worktrees: &Worktrees,
    proc: &Path,
    options: InventoryOptions,
) -> Result<Value> {
    manifest.validate()?;
    let scope = prepare(manifest, worktrees, proc);
    let mount_uncertain = scope.mount_uncertain;
    let limits = options.limits;
    let mut scanner = Scanner {
        scope,
        limits,
        remaining: limits.max_entries,
        local: options.local,
    };
    let reports: Vec<_> = (0..manifest.targets.len())
        .map(|index| scanner.row(index))
        .collect::<Result<_>>()?;
    let activity = observe_activity(&manifest.targets, &reports, proc, &limits);
    Ok(json!({
        "schema":1,"scope":if options.local {"private_local_details"} else {"sanitized_aggregate"},
        "read_only":true,"candidate_is_not_deletion_authorization":true,
        "process_observation_scope":"same_user_proc_directory_ownership_only_no_future_idle_guarantee",
        "activity_snapshot_performed":!manifest.targets.is_empty(),
        "same_user_processes_attempted":activity.processes.scanned,
        "process_scan_uncertain":activity.processes.uncertain,"lock_scan_uncertain":activity.lock_uncertain,
        "mount_scan_uncertain":mount_uncertain,"targets":classify(reports,&activity)
    }))
}

#[derive(Default)]
pub struct InventoryOptions {
    pub limits: Limits,
    pub local: bool,
}
