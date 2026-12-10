//! Record both invocation and exact source under the SLSA workflow build type.
use super::{Combined, Source};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub struct Dispatch {
    pub server: String,
    pub repository: String,
    pub workflow_ref: String,
    pub git_ref: String,
    pub sha: String,
    pub run_id: String,
    pub run_attempt: String,
    pub repository_id: String,
    pub owner_id: String,
    pub runner_environment: String,
    pub event: String,
}

impl Dispatch {
    /// Capture complete invocation provenance from the GitHub environment.
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            server: std::env::var("GITHUB_SERVER_URL")?,
            repository: std::env::var("GITHUB_REPOSITORY")?,
            workflow_ref: std::env::var("GITHUB_WORKFLOW_REF")?,
            git_ref: std::env::var("GITHUB_REF")?,
            sha: std::env::var("GITHUB_SHA")?,
            run_id: std::env::var("GITHUB_RUN_ID")?,
            run_attempt: std::env::var("GITHUB_RUN_ATTEMPT")?,
            repository_id: std::env::var("GITHUB_REPOSITORY_ID")?,
            owner_id: std::env::var("GITHUB_REPOSITORY_OWNER_ID")?,
            runner_environment: std::env::var("RUNNER_ENVIRONMENT")?,
            event: std::env::var("GITHUB_EVENT_NAME")?,
        })
    }

    fn repository_url(&self) -> String {
        format!("{}/{}", self.server, self.repository)
    }

    /// Encode the predicate with exact workflow invocation and tag source identities.
    pub fn provenance(&self, source: &Source, combined: &Combined) -> Value {
        let repository = self.repository_url();
        let reference = format!("@{}", self.git_ref);
        let prefix = format!("{}/", self.repository);
        let workflow = self
            .workflow_ref
            .strip_suffix(&reference)
            .unwrap_or(&self.workflow_ref);
        let path = workflow.strip_prefix(&prefix).unwrap_or(workflow);
        let mut external =
            json!({"workflow": {"ref": self.git_ref, "repository": repository, "path": path}});
        if self.event == "workflow_dispatch" {
            external["inputs"] = json!({"tag": source.tag});
            if combined.combined_v4 {
                external["inputs"]["combined_v4"] = json!(true);
            }
        }
        json!({
            "buildDefinition": {
                "buildType": "https://actions.github.io/buildtypes/workflow/v1",
                "externalParameters": external,
                "internalParameters": {"github": {"event_name": self.event,
                    "repository_id": self.repository_id, "repository_owner_id": self.owner_id,
                    "runner_environment": self.runner_environment}},
                "resolvedDependencies": [
                    {"uri": format!("git+{repository}@{}", self.git_ref), "digest": {"gitCommit": self.sha}},
                    {"uri": format!("git+{repository}@refs/tags/{}", source.tag), "digest": {"gitCommit": source.commit}},
                ],
            },
            "runDetails": {"builder": {"id": format!("{}/{}", self.server, self.workflow_ref)},
                "metadata": {"invocationId": format!("{repository}/actions/runs/{}/attempts/{}", self.run_id, self.run_attempt)}},
        })
    }

    /// Metadata binds a publication to the exact source and optional v4 manifest.
    pub fn metadata(&self, source: &Source, combined: &Combined) -> Result<Value> {
        let mut metadata = json!({
            "schema": 1, "tag": source.tag, "commit": source.commit,
            "repository": self.repository,
            "run_id": self.run_id.parse::<u64>()?, "run_attempt": self.run_attempt.parse::<u64>()?,
        });
        if combined.v4_enabled {
            metadata["v4_enabled"] = json!(true);
        }
        if combined.combined_v4 {
            metadata["combined_v4"] = json!(true);
            metadata["v4_manifest_sha256"] = json!(combined.manifest_sha256);
        }
        Ok(metadata)
    }
}

/// Collect all validated outputs without publishing external state.
pub fn publication(
    source: &Source,
    combined: &Combined,
    invocation: &Dispatch,
) -> Result<Vec<(String, String)>> {
    ensure!(
        !combined.combined_v4 || invocation.event == "workflow_dispatch",
        "combined v4 publication requires manual dispatch"
    );
    let mut fields = source
        .fields()
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect::<Vec<_>>();
    fields.extend([
        ("combined_v4".into(), combined.combined_v4.to_string()),
        ("v4_enabled".into(), combined.v4_enabled.to_string()),
        ("manifest_sha256".into(), combined.manifest_sha256.clone()),
        (
            "prerelease".into(),
            source.version.contains('-').to_string(),
        ),
        (
            "predicate".into(),
            serde_json::to_string(&invocation.provenance(source, combined))?,
        ),
    ]);
    Ok(fields)
}
