//! Keep model release evidence synchronized with the runtime's current bundle.

use anyhow::{Result, ensure};
use regex::Regex;
use serde_json::Value;

/// Reject a missing or obsolete runtime download pin.
pub fn check(recipe: &Value, variant_source: &str) -> Result<()> {
    let pattern = Regex::new(r#"const PREQUANT_RELEASE_BASE:\s*&str\s*=\s*"([^"]+)""#)?;
    let pinned = pattern
        .captures(variant_source)
        .map(|matched| matched[1].to_owned());
    ensure!(
        pinned
            .as_deref()
            .is_some_and(|pin| recipe["baseline_release"] == pin),
        "model release baseline must match the current runtime download pin; update the comparison recipe and evidence before publishing a new candidate"
    );
    Ok(())
}
