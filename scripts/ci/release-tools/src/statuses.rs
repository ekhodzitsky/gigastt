//! Scope manual workflow outcome reporting to the actual protected jobs.
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

const QUICK: [(&str, &str); 3] = [
    ("fmt", "Format"),
    ("clippy", "Clippy"),
    ("unit-tests", "Unit Tests"),
];
const MODEL: [(&str, &str); 1] = [("model-smoke", "Model smoke")];
const PUBLICATION: [(&str, &str); 1] = [("public-content", "Public content")];

/// Return only the requested status contexts, failing closed on missing results.
pub fn updates(group: &str, needs: Option<&Value>) -> Result<Vec<(&'static str, &'static str)>> {
    let jobs: Vec<_> = match group {
        "ci" => QUICK.into_iter().chain(MODEL).collect(),
        "ci-quick" => QUICK.to_vec(),
        "ci-model" => MODEL.to_vec(),
        "publication" => PUBLICATION.to_vec(),
        _ => bail!("Unknown status group: {group}"),
    };
    let mut updates = Vec::with_capacity(jobs.len());
    for (job, context) in jobs {
        let state = match needs {
            None => "pending",
            Some(results) if succeeds(group, job, results) => "success",
            Some(_) => "failure",
        };
        updates.push((context, state));
    }
    Ok(updates)
}

fn succeeds(group: &str, job: &str, needs: &Value) -> bool {
    if matches!(group, "ci-quick" | "ci-model") && needs["status-start"]["result"] != "success" {
        return false;
    }
    needs[job]["result"] == "success"
}

/// Exact workflow identity, used in every status request.
pub struct Workflow {
    pub sha: String,
    pub repository: String,
    pub run_id: String,
    pub server: String,
}

impl Workflow {
    /// Resolve and validate identity before performing any status operation.
    pub fn from_env() -> Result<Self> {
        let workflow = Self {
            sha: std::env::var("GITHUB_SHA")?,
            repository: std::env::var("GITHUB_REPOSITORY")?,
            run_id: std::env::var("GITHUB_RUN_ID")?,
            server: std::env::var("GITHUB_SERVER_URL")?,
        };
        ensure!(
            crate::is_commit(&workflow.sha)
                && !workflow.run_id.is_empty()
                && workflow.run_id.bytes().all(|b| b.is_ascii_digit()),
            "Expected an exact GitHub commit SHA and numeric run ID"
        );
        Ok(workflow)
    }

    /// Build payload for the exact run and requested context.
    pub fn payload(&self, context: &str, state: &str) -> Value {
        json!({
            "context": context, "state": state, "description": format!("Manual workflow: {state}"),
            "target_url": format!("{}/{}/actions/runs/{}", self.server, self.repository, self.run_id),
        })
    }

    /// Forward each validated status to the GitHub CLI.
    pub fn report(&self, context: &str, state: &str) -> Result<()> {
        let endpoint = format!("repos/{}/statuses/{}", self.repository, self.sha);
        let mut child = Command::new("gh")
            .args(["api", "--method", "POST", &endpoint, "--input", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing status input"))?;
        stdin.write_all(serde_json::to_string(&self.payload(context, state))?.as_bytes())?;
        drop(stdin);
        ensure!(child.wait()?.success(), "GitHub status update failed");
        println!("{context}: {state}");
        Ok(())
    }
}
