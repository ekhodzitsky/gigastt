//! The bounded physical-anchor search; incomplete evidence always requires measurement.

use crate::{
    ANCHOR_SEARCH_SECONDS, Result, Role,
    api::{Api, positive_id},
    commands::Context,
    git::AcceptedAnchors,
    receipt::{Evidence, receipt, receipt_matches},
    require,
    software::software_identity,
    stage,
};
use serde_json::Value;
use std::time::{Duration, Instant};

/// Testable I/O boundary for the physical search; every production call has exact identity checks.
pub trait SearchBackend {
    fn next_anchor(&mut self) -> Result<Option<(String, String)>>;
    fn find_run(&mut self, measured: &str) -> Result<(Value, bool)>;
    fn load_receipt(&mut self, run: &Value) -> Result<Value>;
    fn software_identity(&mut self) -> Result<Value>;
    fn expected_receipt(&mut self, evidence: &Evidence, software: &Value) -> Result<Value>;
    fn verify_main(&mut self) -> Result<()>;
}

struct Search<'a> {
    api: Api<'a>,
    anchors: AcceptedAnchors<'a>,
    base: &'a str,
    role: Role,
}

impl SearchBackend for Search<'_> {
    fn next_anchor(&mut self) -> Result<Option<(String, String)>> {
        self.anchors.next_anchor()
    }
    fn find_run(&mut self, measured: &str) -> Result<(Value, bool)> {
        self.api.find_run(measured, self.role)
    }
    fn load_receipt(&mut self, run: &Value) -> Result<Value> {
        self.api.load_receipt(run, self.role)
    }
    fn software_identity(&mut self) -> Result<Value> {
        software_identity(self.api.context, self.role, false)
    }
    fn expected_receipt(&mut self, evidence: &Evidence, software: &Value) -> Result<Value> {
        receipt(self.api.context, self.role, evidence, software.clone())
    }
    fn verify_main(&mut self) -> Result<()> {
        self.api.verify_main(self.base)
    }
}

/// Never read skipped role receipts or search older runs after malformed/non-CPU evidence.
pub fn search_anchors(backend: &mut impl SearchBackend, role: Role) -> Result<()> {
    let mut software = None;
    while let Some((measured, measured_base)) = backend.next_anchor()? {
        let (run, physical) = backend.find_run(&measured)?;
        if !physical {
            continue;
        }
        let previous = backend.load_receipt(&run)?;
        if software.is_none() {
            software = Some(backend.software_identity()?);
        }
        let software = software.as_ref().ok_or_else(crate::missing)?;
        let evidence = Evidence {
            head: measured,
            base: measured_base,
            run: positive_id(&run["id"])?,
            attempt: positive_id(&run["run_attempt"])?,
        };
        let expected = backend.expected_receipt(&evidence, software)?;
        if receipt_matches(&previous, &expected, software)? {
            backend.verify_main()?;
            println!(
                "Performance input identity proven for {role}: physical run {} attempt {}.",
                evidence.run, evidence.attempt
            );
            return Ok(());
        }
    }
    require(
        false,
        "no matching accepted physical role receipt in bounded history",
    )
}

fn search(context: &Context, role: Role, base: &str) -> Result<()> {
    let repo = context.env("GITHUB_REPOSITORY")?;
    let head = context.env("GITHUB_SHA")?;
    let deadline = Some(Instant::now() + Duration::from_secs(ANCHOR_SEARCH_SECONDS));
    let api = Api {
        context,
        repo,
        deadline,
    };
    stage("accepted source", api.verify_main(base))?;
    let anchors = stage(
        "accepted physical anchor search",
        AcceptedAnchors::new(context, base, head),
    )?;
    let mut search = Search {
        api,
        anchors,
        base,
        role,
    };
    stage(
        "accepted physical anchor search",
        search_anchors(&mut search, role),
    )
}

/// Force disables reuse before any source, receipt, or GitHub lookup.
pub fn check(context: &Context, role: Role, base: &str, force: bool) -> Result<()> {
    require(!force, "explicit full or pilot run")?;
    search(context, role, base)
}
