//! Bound accepted Git ancestry and verify every reviewed source transition.

use crate::{
    MAX_ACCEPTED_ANCHORS, MAX_CANDIDATE_COMMITS, ProofError, Result, SELF, WORKFLOW,
    commands::{COMMAND_TIMEOUT, Context},
    hex_sha, require,
};

// Reviewed prose only. Executable inputs, API schemas and new paths always run.
const ALLOWED: &[&str] = &[
    "docs/README.md",
    "docs/api.md",
    "docs/architecture.md",
    "docs/cli.md",
    "docs/deployment.md",
    "docs/performance-regressions.md",
    "docs/rust-development.md",
    "docs/testing.md",
];

/// Require a nonempty diff consisting only of modifications to reviewed guides.
pub fn check_paths(changes: &[(&str, &str)]) -> Result<()> {
    require(!changes.is_empty(), "no distinct reviewed changes")?;
    require(
        changes
            .iter()
            .all(|(status, path)| *status == "M" && ALLOWED.contains(path)),
        "changed path outside the reviewed performance-independent set",
    )
}

fn check_transition(context: &Context, base: &str, head: &str) -> Result<()> {
    let bytes = context.command(
        &[
            "git",
            "diff",
            "--name-status",
            "--no-renames",
            "-z",
            base,
            head,
        ],
        COMMAND_TIMEOUT,
    )?;
    let raw = String::from_utf8(bytes)?;
    let parts: Vec<_> = raw.split('\0').collect();
    require(
        parts.last() == Some(&"") && (parts.len() - 1) % 2 == 0,
        "unexpected diff format",
    )?;
    let changes: Vec<_> = parts[..parts.len() - 1]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|row| (row[0], row[1]))
        .collect();
    check_paths(&changes)
}

fn accepted_merge(context: &Context, merge: &str) -> Result<(String, String)> {
    let row = context.git(&["rev-list", "--parents", "-n", "1", merge])?;
    let parents: Vec<_> = row.split_whitespace().collect();
    require(
        parents.len() == 3 && parents[0] == merge,
        "accepted baseline is not a two-parent merge",
    )?;
    let measured = parents[2];
    require(
        context.git(&["rev-parse", &format!("{merge}^{{tree}}")])?
            == context.git(&["rev-parse", &format!("{measured}^{{tree}}")])?,
        "accepted merge tree differs from measured head",
    )?;
    context.git(&["merge-base", "--is-ancestor", parents[1], measured])?;
    Ok((measured.to_owned(), parents[1].to_owned()))
}

fn check_policy_tree(context: &Context, base: &str, head: &str) -> Result<()> {
    let base_source = format!("{base}:{SELF}");
    let head_source = format!("{head}:{SELF}");
    require(
        context.git(&["cat-file", "-t", &base_source])? == "tree"
            && context.git(&["cat-file", "-t", &head_source])? == "tree"
            && context.git(&["rev-parse", &base_source])?
                == context.git(&["rev-parse", &head_source])?,
        "identity policy differs from accepted baseline",
    )?;
    require(
        context.command(
            &["git", "show", &format!("{base}:{WORKFLOW}")],
            COMMAND_TIMEOUT,
        )? == context.command(
            &["git", "show", &format!("{head}:{WORKFLOW}")],
            COMMAND_TIMEOUT,
        )?,
        "workflow differs",
    )
}

pub fn source_identity(context: &Context, base: &str, head: &str) -> Result<(String, String)> {
    require(
        hex_sha(base, 40) && hex_sha(head, 40) && base != head,
        "invalid exact revision identity",
    )?;
    require(
        context.git(&["rev-parse", "HEAD"])? == head,
        "candidate checkout differs",
    )?;
    require(
        context
            .git(&["status", "--porcelain", "--untracked-files=normal"])?
            .is_empty(),
        "checkout not clean",
    )?;
    check_policy_tree(context, base, head)?;
    check_linear_chain(context, base, head)?;
    accepted_merge(context, base)
}

fn check_linear_chain(context: &Context, base: &str, head: &str) -> Result<()> {
    let limit = format!("--max-count={}", MAX_CANDIDATE_COMMITS + 1);
    let raw = context.git(&["rev-list", "--first-parent", &limit, head])?;
    let chain: Vec<_> = raw.lines().collect();
    require(
        chain.first() == Some(&head) && chain.contains(&base),
        "accepted baseline not on bounded candidate first-parent chain",
    )?;
    let end = chain
        .iter()
        .position(|value| *value == base)
        .ok_or_else(crate::missing)?;
    for pair in chain[..=end].windows(2) {
        let (newer, older) = (pair[0], pair[1]);
        let parents = context.git(&["rev-list", "--parents", "-n", "1", newer])?;
        require(
            parents.split_whitespace().collect::<Vec<_>>() == [newer, older],
            "candidate history is not linear",
        )?;
        check_transition(context, older, newer)?;
    }
    Ok(())
}

/// Lazy traversal: older accepted anchors are inspected only after concrete misses.
pub struct AcceptedAnchors<'a> {
    context: &'a Context,
    base: String,
    measured: String,
    previous: String,
    count: usize,
}

impl<'a> AcceptedAnchors<'a> {
    pub fn new(context: &'a Context, base: &str, head: &str) -> Result<Self> {
        let (measured, previous) = source_identity(context, base, head)?;
        Ok(Self {
            context,
            base: base.to_owned(),
            measured,
            previous,
            count: 0,
        })
    }

    pub fn next_anchor(&mut self) -> Result<Option<(String, String)>> {
        if self.count >= MAX_ACCEPTED_ANCHORS {
            return Ok(None);
        }
        if self.count > 0 {
            let transition = check_transition(self.context, &self.previous, &self.base)
                .and_then(|_| check_linear_chain(self.context, &self.previous, &self.measured));
            match transition {
                Err(ProofError::Mismatch(_)) => {
                    self.count = MAX_ACCEPTED_ANCHORS;
                    return Ok(None);
                }
                Err(error) => return Err(error),
                Ok(()) => {}
            }
            self.base = self.previous.clone();
            (self.measured, self.previous) = accepted_merge(self.context, &self.base)?;
        }
        self.count += 1;
        Ok(Some((self.measured.clone(), self.previous.clone())))
    }
}
