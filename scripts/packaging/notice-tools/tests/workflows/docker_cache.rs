//! Record the actual Docker dependency-cache workspace and target isolation without building images.

use super::*;

const DOCKERFILES: [&str; 2] = ["Dockerfile", "Dockerfile.cuda"];
const BUILD: &str =
    "cargo build --release -p gigastt --locked --no-default-features --features production";

fn docker_source(file: &str) -> String {
    fs::read_to_string(repository_root().join("packaging/docker").join(file))
        .unwrap()
        .replace("\\\n", "")
}

fn prepare_cache(file: &str, directory: &Path) {
    for line in docker_source(file).lines() {
        if let Some(instruction) = line.strip_prefix("COPY ") {
            copy_cache_files(instruction, directory);
        } else if let Some((preparation, _)) =
            line.strip_prefix("RUN ").and_then(|s| s.split_once(BUILD))
        {
            let preparation = preparation
                .trim_end()
                .strip_suffix("&&")
                .expect("expected dependency-cache stub preparation");
            let result = Command::new("sh")
                .args(["-eu", "-c", preparation])
                .current_dir(directory)
                .output()
                .unwrap();
            assert_success(&result);
            return;
        }
    }
    panic!("Dockerfile has no dependency-cache build");
}

fn copy_cache_files(instruction: &str, directory: &Path) {
    let mut sources: Vec<_> = instruction.split_whitespace().collect();
    let destination = sources.pop().unwrap();
    assert!(
        !destination.starts_with('/') && (destination.ends_with('/') || destination.ends_with('.'))
    );
    let target = directory.join(destination);
    fs::create_dir_all(&target).unwrap();
    for source in sources {
        assert!(
            !source.starts_with("--"),
            "unexpected COPY option before dependency cache"
        );
        let original = repository_root().join(source);
        if original.is_dir() {
            copy_tree(&original, &target);
        } else {
            fs::copy(&original, target.join(original.file_name().unwrap())).unwrap();
        }
    }
}

fn metadata(directory: &Path) -> Output {
    Command::new("cargo")
        .args(["metadata", "--no-deps", "--locked", "--offline"])
        .arg("--format-version=1")
        .current_dir(directory)
        .output()
        .unwrap()
}

fn manifest(path: &Path) -> toml::Value {
    toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn missing_targets(directory: &Path, result: &Output) -> Vec<String> {
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let mut missing = Vec::new();
    for package in data["packages"].as_array().unwrap() {
        for target in package["targets"].as_array().unwrap() {
            let path = target["src_path"].as_str().unwrap();
            if !Path::new(path).is_file() {
                missing.push(path.to_owned());
            }
        }
    }
    let workspace = manifest(&directory.join("Cargo.toml"));
    missing.extend(missing_patches(directory, &workspace));
    for member in workspace["workspace"]["members"].as_array().unwrap() {
        let member = member.as_str().unwrap();
        missing.extend(missing_explicit_targets(directory, member));
    }
    missing
}

fn missing_patches(directory: &Path, workspace: &toml::Value) -> Vec<String> {
    let mut missing = Vec::new();
    if let Some(registries) = workspace.get("patch").and_then(toml::Value::as_table) {
        for patches in registries.values().filter_map(toml::Value::as_table) {
            for (name, patch) in patches {
                if let Some(path) = patch.get("path").and_then(toml::Value::as_str)
                    && !directory.join(path).join("Cargo.toml").is_file()
                {
                    missing.push(format!("patch {name}: {path}/Cargo.toml"));
                }
            }
        }
    }
    missing
}

fn missing_explicit_targets(directory: &Path, member: &str) -> Vec<String> {
    // Metadata silently omits certain missing explicit targets; inspect declarations too.
    let crate_root = directory.join(member);
    let manifest = manifest(&crate_root.join("Cargo.toml"));
    let package_name = manifest["package"]["name"].as_str().unwrap();
    let mut missing = Vec::new();
    for (kind, folder) in [
        ("bench", "benches"),
        ("test", "tests"),
        ("example", "examples"),
        ("bin", "src/bin"),
    ] {
        if let Some(targets) = manifest.get(kind).and_then(toml::Value::as_array) {
            for target in targets {
                if !explicit_target_exists(&crate_root, target, (kind, folder), package_name) {
                    missing.push(format!(
                        "{member}: {kind} {}",
                        target["name"].as_str().unwrap()
                    ));
                }
            }
        }
    }
    missing
}

fn explicit_target_exists(
    crate_root: &Path,
    target: &toml::Value,
    kind_folder: (&str, &str),
    package_name: &str,
) -> bool {
    if let Some(path) = target.get("path").and_then(toml::Value::as_str) {
        return crate_root.join(path).is_file();
    }
    let (kind, folder) = kind_folder;
    let name = target["name"].as_str().unwrap();
    let folder = crate_root.join(folder);
    folder.join(format!("{name}.rs")).is_file()
        || folder.join(name).join("main.rs").is_file()
        || (kind == "bin" && name == package_name && crate_root.join("src/main.rs").is_file())
}

#[test]
fn test_cpu_and_cuda_cache_manifests_parse() {
    for file in DOCKERFILES {
        let source = docker_source(file);
        let variant = if file.ends_with(".cuda") { ",cuda" } else { "" };
        let builds = if variant.is_empty() { 3 } else { 2 };
        assert_eq!(source.matches("cargo build --release").count(), builds);
        assert_eq!(source.matches(&format!("{BUILD}{variant} &&")).count(), 2);
        let temp = tempfile::tempdir().unwrap();
        prepare_cache(file, temp.path());
        let result = metadata(temp.path());
        assert_success(&result);
        assert!(missing_targets(temp.path(), &result).is_empty());
    }
}

#[test]
fn test_new_explicit_target_without_stub_is_detected() {
    use std::io::Write;
    for file in DOCKERFILES {
        let temp = tempfile::tempdir().unwrap();
        prepare_cache(file, temp.path());
        let manifest = temp.path().join("crates/gigastt-core/Cargo.toml");
        fs::OpenOptions::new()
            .append(true)
            .open(manifest)
            .unwrap()
            .write_all(b"\n[[bench]]\nname=\"future_cache_probe\"\nharness=false\n")
            .unwrap();
        let result = metadata(temp.path());
        if result.status.success() {
            assert!(
                missing_targets(temp.path(), &result)
                    .iter()
                    .any(|path| path.contains("future_cache_probe"))
            );
        } else {
            assert!(String::from_utf8_lossy(&result.stderr).contains("future_cache_probe"));
        }
    }
}

#[test]
fn test_release_selects_dockerfiles_from_tagged_source() {
    let workflow =
        fs::read_to_string(repository_root().join(".github/workflows/release.yml")).unwrap();
    let block = workflow
        .split_once("id: dockerfiles")
        .unwrap()
        .1
        .split_once("run: |\n")
        .unwrap()
        .1;
    let script = block
        .lines()
        .take_while(|line| line.starts_with("          "))
        .map(|line| line.trim_start_matches("          "))
        .collect::<Vec<_>>()
        .join("\n");
    for prefix in ["", "packaging/docker/"] {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("outputs");
        for file in DOCKERFILES {
            let path = temp.path().join(format!("{prefix}{file}"));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            File::create(path).unwrap();
        }
        let result = Command::new("bash")
            .args(["-e", "-c", &script])
            .current_dir(temp.path())
            .env("GITHUB_OUTPUT", &output)
            .output()
            .unwrap();
        assert_success(&result);
        assert_eq!(
            fs::read_to_string(output).unwrap(),
            format!("cpu={prefix}Dockerfile\ncuda={prefix}Dockerfile.cuda\n")
        );
    }
    assert!(workflow.contains("file: ${{ steps.dockerfiles.outputs.cpu }}"));
    assert!(workflow.contains("file: ${{ steps.dockerfiles.outputs.cuda }}"));
}

fn stages(source: &str) -> (BTreeMap<&str, Vec<&str>>, &str) {
    let mut stages = BTreeMap::new();
    let mut current = "";
    for line in source.lines() {
        if line.starts_with("FROM ") {
            current = line.split_whitespace().nth(3).unwrap_or("default");
            stages.insert(current, vec![line]);
        } else if !current.is_empty() && !line.is_empty() && !line.starts_with('#') {
            stages.get_mut(current).unwrap().push(line);
        }
    }
    (stages, current)
}

#[test]
fn test_v4_cpu_target_is_explicit_and_offline() {
    let source = docker_source("Dockerfile");
    let (stages, final_stage) = stages(&source);
    assert_eq!(final_stage, "default");
    let builder = &stages["v4-builder"];
    assert!(builder.contains(&"FROM builder AS v4-builder"));
    assert!(
        builder
            .iter()
            .any(|line| line.contains("dpkg --print-architecture")
                && line.contains("amd64")
                && line.contains(&format!("{BUILD},v4-mkl &&")))
    );
    let runtime = &stages["v4-cpu"];
    assert_v4_runtime(runtime);
    for line in runtime.iter().chain(builder) {
        assert!(!line.contains("model-fetcher") && !line.contains("gigastt download"));
    }
    assert!(stages["default"].contains(&"COPY --from=model-fetcher --chown=gigastt:gigastt /models/. /home/gigastt/.gigastt/models/"));
    assert!(stages["default"].contains(&"ENTRYPOINT [\"gigastt\"]"));
}

fn assert_v4_runtime(runtime: &[&str]) {
    for line in [
        "ENTRYPOINT [\"gigastt\", \"--offline\"]",
        "CMD [\"--help\"]",
        "USER gigastt",
    ] {
        assert!(runtime.contains(&line));
    }
    assert!(
        runtime
            .iter()
            .any(|line| line.starts_with("COPY --from=v4-builder /build/target/release/gigastt "))
    );
    assert!(
        runtime
            .iter()
            .any(|line| line.contains("opura-distribution/notices/"))
    );
    assert!(
        runtime
            .iter()
            .any(|line| line.contains("gigaam_v4_frontend.LICENSE"))
    );
}

#[test]
fn test_v4_bridge_compiler_uses_a_frozen_ubuntu_archive() {
    let source = docker_source("Dockerfile.v4-tools");
    assert!(source.contains("https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/"));
    assert!(source.contains("libc6-dev=2.43-2ubuntu2.7"));
    assert!(source.contains("gcc-15=15.2.0-16ubuntu1"));
    assert!(source.contains("binutils=2.46-3ubuntu2.1"));
}
