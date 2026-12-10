//! Registered owner, evidence and target scope qualification.
use crate::{
    Worktrees, activity,
    filesystem::{self, Reasons},
    manifest::{self, ConsumerState, Manifest, Phase, Receipt, Row},
};
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

#[derive(Default)]
struct AliasResolver {
    uncertain: bool,
}

impl AliasResolver {
    fn resolve(&mut self, path: &Path) -> PathBuf {
        match filesystem::resolve_non_strict(path) {
            Ok(path) => path,
            Err(_) => {
                self.uncertain = true;
                path.to_owned()
            }
        }
    }

    fn resolve_all(&mut self, paths: &[PathBuf]) -> Vec<PathBuf> {
        paths.iter().map(|path| self.resolve(path)).collect()
    }
}

pub(super) struct Scope<'a> {
    pub(super) rows: &'a [Row],
    pub(super) worktrees: &'a Worktrees,
    roots: Vec<PathBuf>,
    pub(super) targets: Vec<PathBuf>,
    pub(super) resolved_targets: Vec<PathBuf>,
    retained: Vec<PathBuf>,
    source_scopes: BTreeSet<PathBuf>,
    references: HashMap<Receipt, bool>,
    pub(super) mountpoints: BTreeSet<PathBuf>,
    pub(super) mount_uncertain: bool,
    alias_uncertain: bool,
}

fn retained_paths(rows: &[Row]) -> Vec<PathBuf> {
    let mut retained: Vec<_> = rows
        .iter()
        .flat_map(|row| row.retained_paths.iter().map(PathBuf::from))
        .collect();
    retained.extend(
        rows.iter()
            .flat_map(Row::references)
            .map(|reference| PathBuf::from(&reference.path)),
    );
    retained
}

fn registered_scopes(worktrees: &Worktrees, resolver: &mut AliasResolver) -> BTreeSet<PathBuf> {
    let mut scopes = BTreeSet::new();
    for path in worktrees.keys() {
        scopes.insert(path.clone());
        scopes.insert(resolver.resolve(path));
    }
    scopes
}

fn external_roots(manifest: &Manifest) -> Vec<PathBuf> {
    manifest
        .external_roots
        .iter()
        .map(PathBuf::from)
        .filter(|path| filesystem::canonical(path) && path.is_dir())
        .collect()
}

pub(super) fn prepare<'a>(
    manifest: &'a Manifest,
    worktrees: &'a Worktrees,
    proc: &Path,
) -> Scope<'a> {
    let rows = &manifest.targets;
    let roots = external_roots(manifest);
    let targets: Vec<_> = rows
        .iter()
        .map(|row| PathBuf::from(&row.directory))
        .collect();
    let mut retained = retained_paths(rows);
    let references = manifest::verify_references(rows.iter().flat_map(Row::references));
    let mut resolver = AliasResolver::default();
    let resolved_targets = resolver.resolve_all(&targets);
    retained.extend(resolver.resolve_all(&retained));
    let source_scopes = registered_scopes(worktrees, &mut resolver);
    let (mountpoints, mount_uncertain) = if rows.is_empty() {
        (BTreeSet::new(), false)
    } else {
        activity::scan_mountpoints(proc)
    };
    Scope {
        rows,
        worktrees,
        roots,
        targets,
        resolved_targets,
        retained,
        source_scopes,
        references,
        mountpoints,
        mount_uncertain,
        alias_uncertain: resolver.uncertain,
    }
}

pub(super) fn owner_paths(row: &Row) -> Vec<PathBuf> {
    row.owners
        .iter()
        .map(|owner| PathBuf::from(&owner.worktree))
        .collect()
}

pub(super) fn ownership_reasons(row: &Row, worktrees: &Worktrees, reasons: &mut Reasons) {
    if row.owners.is_empty() {
        reasons.insert("ownership_unknown");
    }
    for owner in &row.owners {
        match worktrees.get(Path::new(&owner.worktree)) {
            None => {
                reasons.insert("unregistered_owner");
            }
            Some(None) => {
                reasons.insert("owner_registration_unusable");
            }
            Some(Some(revision)) if revision != &owner.revision => {
                reasons.insert("owner_revision_mismatch");
            }
            _ => {}
        }
    }
    match row.phase {
        Phase::Completed => {}
        Phase::Active => {
            reasons.insert("owner_active");
        }
        Phase::Unknown => {
            reasons.insert("owner_phase_unknown");
        }
    }
    match row.consumer_state {
        ConsumerState::NoneKnown => {}
        ConsumerState::Active => {
            reasons.insert("declared_consumer_active");
        }
        ConsumerState::Unknown => {
            reasons.insert("declared_consumer_unknown");
        }
    }
}

pub(super) struct Proofs {
    pub(super) ownership: bool,
    pub(super) verified: usize,
    pub(super) restore: bool,
}

impl Scope<'_> {
    fn trusted(&self, owner: &Path) -> bool {
        self.worktrees.get(owner).is_some_and(Option::is_some)
    }

    pub(super) fn allowed(&self, index: usize, owners: &[PathBuf]) -> bool {
        let path = &self.targets[index];
        let resolved = &self.resolved_targets[index];
        let owner_default = owners
            .iter()
            .any(|owner| path == &owner.join("target") && self.trusted(owner))
            && !self
                .source_scopes
                .iter()
                .any(|owner| owner.starts_with(resolved));
        let external = path
            .parent()
            .is_some_and(|parent| self.roots.iter().any(|root| root == parent))
            && owners.iter().any(|owner| self.trusted(owner))
            && !self
                .source_scopes
                .iter()
                .any(|owner| filesystem::overlap(resolved, owner));
        owner_default || external
    }

    pub(super) fn scope_reasons(&self, index: usize, row: &Row, reasons: &mut Reasons) {
        let resolved = &self.resolved_targets[index];
        if row.owners.len() > 1
            || self
                .resolved_targets
                .iter()
                .filter(|other| *other == resolved)
                .count()
                > 1
        {
            reasons.insert("shared_target");
        }
        if self
            .resolved_targets
            .iter()
            .any(|other| other != resolved && filesystem::overlap(other, resolved))
        {
            reasons.insert("overlapping_targets");
        }
        if self.alias_uncertain {
            reasons.insert("path_alias_uncertainty");
        }
        self.retention_reasons(index, row, reasons);
        if self.mount_uncertain {
            reasons.insert("mount_scan_uncertain");
        } else if self.mountpoints.contains(resolved) {
            reasons.insert("target_mount_boundary");
        }
    }

    fn retention_reasons(&self, index: usize, row: &Row, reasons: &mut Reasons) {
        let path = &self.targets[index];
        let resolved = &self.resolved_targets[index];
        if self
            .retained
            .iter()
            .any(|item| filesystem::overlap(resolved, item) || filesystem::overlap(path, item))
        {
            reasons.insert("retained_path_overlap");
        }
        if !row
            .retained_paths
            .iter()
            .all(|path| filesystem::retained_path_verified(Path::new(path)))
        {
            reasons.insert("retained_path_unverified");
        }
    }

    fn verified(&self, reference: Option<&Receipt>) -> bool {
        reference
            .and_then(|reference| self.references.get(reference))
            .copied()
            .unwrap_or(false)
    }

    pub(super) fn proofs(&self, row: &Row, reasons: &mut Reasons) -> Proofs {
        let ownership = self.verified(row.ownership_receipt.as_ref());
        let verified = row
            .proof_receipts
            .iter()
            .filter(|reference| self.verified(Some(reference)))
            .count();
        let restore = self.verified(row.restore_receipt.as_ref());
        if !ownership {
            reasons.insert("ownership_receipt_unverified");
        }
        if row.proof_receipts.is_empty() || verified != row.proof_receipts.len() {
            reasons.insert("proof_receipts_unverified");
        }
        if !restore {
            reasons.insert("restore_receipt_unverified");
        }
        Proofs {
            ownership,
            verified,
            restore,
        }
    }
}
