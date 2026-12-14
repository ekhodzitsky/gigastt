//! Reproduce the measured software, model, native library and CPU identities.

mod cache;
mod cpu;
mod ort;

pub use cache::cache_action_identity;
pub use cpu::{cgroup_lineage, cgroup_quota_chain};
pub use ort::verify_link_rows;

use crate::{
    Result, Role,
    commands::{COMMAND_TIMEOUT, Context, digest, file_digest, python_json},
    require, stage,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

const SPEAKER_MODEL: &str = "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb";

fn custom_environment(key: &str) -> bool {
    [
        "RUSTC",
        "RUSTC_LINKER",
        "RUSTDOC",
        "CARGO",
        "RUSTUP_OVERRIDE_TOOLCHAIN",
    ]
    .contains(&key)
        || [
            "CARGO_PROFILE_",
            "CARGO_TARGET_",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "OPENSSL_",
            "ORT_",
            "CARGO_BUILD_",
            "CARGO_UNSTABLE_",
            "RUSTC_BOOTSTRAP",
        ]
        .iter()
        .any(|prefix| key.starts_with(prefix))
}

fn hosted_environment(context: &Context) -> Result<()> {
    let env = &context.environment;
    require(
        env.get("GITHUB_ACTIONS")
            .is_some_and(|value| value == "true")
            && env.get("RUNNER_OS").is_some_and(|value| value == "Linux")
            && env.get("RUNNER_ARCH").is_some_and(|value| value == "X64")
            && env.get("ImageOS").is_some_and(|value| !value.is_empty())
            && env
                .get("ImageVersion")
                .is_some_and(|value| !value.is_empty()),
        "unknown hosted runner image",
    )?;
    require(
        !env.keys().any(|key| custom_environment(key)),
        "custom build environment",
    )?;
    let cargo_home = env
        .get("CARGO_HOME")
        .map(PathBuf::from)
        .unwrap_or(context.home()?.join(".cargo"));
    require(context.temp.is_dir(), "unreviewed temporary directory")?;
    let mut roots = BTreeSet::from([cargo_home]);
    for start in [&context.root, &context.temp] {
        roots.extend(start.ancestors().map(|path| path.join(".cargo")));
    }
    for root in roots {
        require(
            !root.join("config").try_exists()? && !root.join("config.toml").try_exists()?,
            "unreviewed Cargo configuration",
        )?;
    }
    Ok(())
}

fn tools_identity(context: &Context) -> Result<Vec<[String; 2]>> {
    let tools: [&[&str]; 7] = [
        &["rustc", "-vV"],
        &["cargo", "-V"],
        &["cc", "--version"],
        &["ld", "--version"],
        &["protoc", "--version"],
        &["pkg-config", "--modversion", "openssl"],
        &["uname", "-mr"],
    ];
    let mut software = Vec::new();
    for tool in tools {
        let executable = if ["rustc", "cargo"].contains(&tool[0]) {
            let bytes = context.command(&["rustup", "which", tool[0]], COMMAND_TIMEOUT)?;
            let text = String::from_utf8(bytes)?.trim().to_owned();
            require(!text.is_empty(), "native tool unavailable")?;
            PathBuf::from(text)
        } else {
            context.which(tool[0])?
        };
        let executable = if executable.is_absolute() {
            executable
        } else {
            context.root.join(executable)
        };
        software.push([
            digest(&context.command(tool, COMMAND_TIMEOUT)?),
            file_digest(&executable)?,
        ]);
    }
    Ok(software)
}

fn packages_identity(context: &Context) -> Result<String> {
    let result = context.command(
        &["dpkg-query", "-W", "-f", "${binary:Package}\t${Version}\n"],
        COMMAND_TIMEOUT,
    )?;
    let text = String::from_utf8(result)?;
    let mut packages: Vec<_> = text.lines().collect();
    require(!packages.is_empty(), "empty native package inventory")?;
    packages.sort();
    Ok(digest(packages.join("\n").as_bytes()))
}

fn model_inputs(context: &Context, role: Role) -> Result<BTreeMap<String, String>> {
    let mut models = BTreeMap::new();
    if role == Role::Speaker {
        let path = context
            .home()?
            .join(".gigastt/models/wespeaker_resnet34.onnx");
        let actual = file_digest(&path)?;
        require(actual == SPEAKER_MODEL, "speaker model hash differs")?;
        models.insert("speaker".to_owned(), actual);
    }
    if matches!(role, Role::Asr | Role::Rnnt | Role::E2eRnnt) {
        let manifest: Value = serde_json::from_slice(&fs::read(
            context
                .root
                .join("scripts/benchmarks/asr-tools/asr-performance-assets.json"),
        )?)?;
        let heads = manifest["models"].as_object().ok_or_else(crate::missing)?;
        require(
            heads.len() == 2 && heads.contains_key("rnnt") && heads.contains_key("e2e_rnnt"),
            "ASR requires both pinned heads",
        )?;
        for (head, files) in heads {
            let files = files.as_object().ok_or_else(crate::missing)?;
            require(!files.is_empty(), "missing ASR model files")?;
            for (name, expected) in files {
                let path = context
                    .home()?
                    .join(".gigastt/asr-performance-models")
                    .join(head)
                    .join(name);
                let actual = file_digest(&path)?;
                require(*expected == actual, "ASR model hash differs")?;
                models.insert(format!("{head}/{name}"), actual);
            }
        }
    }
    Ok(models)
}

fn environment_identity(context: &Context) -> Result<String> {
    let relevant_keys = [
        "PATH",
        "RUSTUP_TOOLCHAIN",
        "CARGO_HOME",
        "CARGO_INCREMENTAL",
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "PKG_CONFIG_PATH",
        "LD_LIBRARY_PATH",
        "XDG_CACHE_HOME",
        "TMPDIR",
    ];
    let relevant: BTreeMap<_, _> = relevant_keys
        .iter()
        .filter_map(|key| context.environment.get(*key).map(|value| (*key, value)))
        .collect();
    Ok(digest(python_json(&json!(relevant), false)?.as_bytes()))
}

fn action_identity(context: &Context) -> Result<String> {
    cache_action_identity(
        Path::new(context.env("GITHUB_WORKSPACE")?),
        Path::new(context.env("RUNNER_TEMP")?),
    )
}

/// Observe software and visible hardware inputs; never claim scheduling equality.
pub fn software_identity(context: &Context, role: Role, record: bool) -> Result<Value> {
    stage("hosted environment", hosted_environment(context))?;
    let tools = stage("compiler and native tools", tools_identity(context))?;
    let packages = stage("native package inventory", packages_identity(context))?;
    let models = stage("model inputs", model_inputs(context, role))?;
    let (cpu, quota) = stage("CPU topology", cpu::cpu_identity())?;
    let native_ort = stage("native ORT input", ort::native_ort(context, role, record))?;
    let action = stage("cache action source", action_identity(context))?;
    Ok(json!({
        "image": [context.env("ImageOS")?, context.env("ImageVersion")?],
        "tools": tools, "packages": packages, "models": models,
        "native_ort": native_ort, "cache_action": action, "env": environment_identity(context)?,
        "cpu": cpu, "affinity": cpu::affinity()?, "quota": quota,
    }))
}
