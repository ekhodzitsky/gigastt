//! Verify Cargo metadata edges and the tracked sources participating in the narrow proof.

use super::{ALIASES, CORE, SERVER, source};
use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};

pub type Features = BTreeMap<String, BTreeMap<String, Vec<String>>>;
pub type Manifests = BTreeMap<String, String>;

#[derive(Deserialize)]
struct Metadata {
    workspace_members: BTreeSet<String>,
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    manifest_path: PathBuf,
    features: BTreeMap<String, Vec<String>>,
    dependencies: Vec<Dependency>,
    targets: Vec<Target>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
    target: Option<String>,
    optional: bool,
    rename: Option<String>,
    path: Option<PathBuf>,
    features: Vec<String>,
}

#[derive(Deserialize)]
struct Target {
    src_path: PathBuf,
    kind: Vec<String>,
    #[serde(rename = "required-features", default)]
    required_features: Vec<String>,
}

fn metadata() -> Result<Metadata> {
    let text = crate::output(&[
        "cargo",
        "metadata",
        "--locked",
        "--no-deps",
        "--format-version",
        "1",
    ])?;
    Ok(serde_json::from_str(&text)?)
}

fn relative(path: &Path, root: &Path) -> Result<String> {
    Ok(path
        .strip_prefix(root)?
        .to_str()
        .context("non-UTF8 workspace path")?
        .to_owned())
}

/// Map each actual workspace manifest to its native package name.
pub fn workspace_manifests() -> Result<Manifests> {
    let metadata = metadata()?;
    let root = env::current_dir()?;
    let mut names = BTreeMap::new();
    for package in &metadata.packages {
        if metadata.workspace_members.contains(&package.id) {
            let manifest = relative(&package.manifest_path, &root)?;
            ensure!(
                names.insert(manifest, package.name.clone()).is_none(),
                "duplicate workspace manifest"
            );
        }
    }
    ensure!(
        !names.is_empty() && names.len() == metadata.workspace_members.len(),
        "incomplete workspace manifest inventory"
    );
    Ok(names)
}

fn expected_aliases(manifest: &str) -> BTreeMap<String, Vec<String>> {
    if ![CORE, SERVER].contains(&manifest) {
        return BTreeMap::new();
    }
    ALIASES
        .iter()
        .map(|alias| {
            let edge = if manifest == CORE {
                "file-decode".to_owned()
            } else {
                format!("gigastt-core/{alias}")
            };
            ((*alias).to_owned(), vec![edge])
        })
        .collect()
}

fn alias_edge(edge: &str) -> bool {
    ALIASES
        .iter()
        .any(|alias| edge == *alias || edge.ends_with(&format!("/{alias}")))
}

fn check_edges(package: &Package, manifest: &str) -> Result<()> {
    let graph = &package.features;
    let expected = expected_aliases(manifest);
    let actual: BTreeMap<_, _> = graph
        .iter()
        .filter(|(key, _)| ALIASES.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    ensure!(actual == expected, "alias definitions changed: {manifest}");
    for (key, edges) in graph {
        for edge in edges {
            if alias_edge(edge) {
                ensure!(
                    expected
                        .get(key)
                        .is_some_and(|values| values.contains(edge)),
                    "unexpected alias edge: {manifest}: {key}"
                );
            }
        }
    }
    for dependency in &package.dependencies {
        ensure!(
            !dependency
                .features
                .iter()
                .any(|feature| ALIASES.contains(&feature.as_str())),
            "unexpected dependency feature: {manifest}"
        );
    }
    Ok(())
}

fn check_server_dependency(package: &Package, root: &Path) -> Result<()> {
    let expected_path = root.join(Path::new(CORE).parent().context("core directory")?);
    ensure!(
        package
            .dependencies
            .iter()
            .any(|dep| dep.name == "gigastt-core"
                && dep.kind.is_none()
                && dep.target.is_none()
                && !dep.optional
                && dep.rename.is_none()
                && dep.path.as_ref() == Some(&expected_path)
                && dep.features.iter().any(|feature| feature == "file-decode")),
        "server no longer unconditionally enables core file-decode"
    );
    Ok(())
}

fn check_targets(
    package: &Package,
    root: &Path,
    sources: &BTreeSet<String>,
    builds: &mut BTreeSet<String>,
) -> Result<()> {
    for target in &package.targets {
        let path = relative(&target.src_path, root)?;
        ensure!(
            sources.contains(&path) && !source::standalone_tool(&path),
            "unreviewed target source: {}",
            target.src_path.display()
        );
        ensure!(
            !target
                .required_features
                .iter()
                .any(|feature| ALIASES.contains(&feature.as_str())),
            "alias required by target: {}",
            package.manifest_path.display()
        );
        if target.kind.iter().any(|kind| kind == "custom-build") {
            builds.insert(path);
        }
    }
    Ok(())
}

fn check_manifest(package: &Package, manifest: &str, root: &Path) -> Result<()> {
    check_edges(package, manifest)?;
    if manifest == SERVER {
        check_server_dependency(package, root)?;
    }
    let raw = fs::read_to_string(manifest)?;
    let pattern = Regex::new(r"cfg[^\]]*feature[^\]]*(?:extended-aac|unlace)")?;
    ensure!(
        !pattern.is_match(&raw),
        "alias in target condition: {manifest}"
    );
    Ok(())
}

// These tests use include! to preserve exact test names. The same scan must
// cover the included Rust files independently, even behind a disabled cfg.
pub fn check_tracked(path: &str, mut text: String, sources: &BTreeSet<String>) -> Result<()> {
    let children: &[&str] = match path {
        "crates/gigastt-core/src/inference/diarization/model_tests.rs" => &["tests/model.rs"],
        "crates/gigastt-core/src/model/tests/download.rs" => &[
            "download/transfer.rs",
            "download/installs.rs",
            "download/packs.rs",
        ],
        _ => &[],
    };
    for child in children {
        let (dir, _) = path.rsplit_once('/').context("missing source directory")?;
        ensure!(
            sources.contains(&format!("{dir}/{child}")),
            "untracked include: {child}"
        );
        text = text.replace(&format!(r#"include!("{child}");"#), "");
    }
    source::check_source(path, text.as_bytes())
}

/// Inspect the workspace and reject unreviewed observers, targets or feature edges.
pub fn inspect_workspace() -> Result<Features> {
    let metadata = metadata()?;
    let root = env::current_dir()?;
    let sources: BTreeSet<_> = crate::output(&["git", "ls-files", "--", "*.rs"])?
        .lines()
        .map(str::to_owned)
        .collect();
    let mut features = Features::new();
    let mut builds = BTreeSet::new();
    for package in &metadata.packages {
        if !metadata.workspace_members.contains(&package.id) {
            continue;
        }
        let manifest = relative(&package.manifest_path, &root)?;
        check_manifest(package, &manifest, &root)?;
        check_targets(package, &root, &sources, &mut builds)?;
        features.insert(manifest, package.features.clone());
    }
    ensure!(
        features.contains_key(CORE) && features.contains_key(SERVER),
        "expected workspace packages missing"
    );
    let reviewed_builds = source::BUILD_SCRIPTS
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .collect();
    ensure!(
        builds == reviewed_builds,
        "workspace build script inventory changed"
    );
    for path in &sources {
        if !source::standalone_tool(path) {
            check_tracked(path, fs::read_to_string(path)?, &sources)?;
        }
    }
    Ok(features)
}
