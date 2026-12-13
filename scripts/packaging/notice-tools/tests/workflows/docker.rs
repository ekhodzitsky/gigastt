use super::*;

#[test]
fn test_cpu_and_cuda_images_copy_verified_notice_files() {
    let root = repository_root();
    verify_context(&root);
    for name in ["Dockerfile", "Dockerfile.cuda"] {
        let fixture = workflow_fixture();
        let source = fs::read_to_string(root.join("packaging/docker").join(name)).unwrap();
        let source = source.replace("\\\n", "");
        let command = prepare_builder(&fixture.root, &source);
        assert_success(&run_workflow(&fixture.root, command, &[]));
        check_runtime_copy(&fixture.root, &source);
        invalid_source_checks(&fixture, || run_workflow(&fixture.root, command, &[]));
        invalid_pin_checks(&fixture, || run_workflow(&fixture.root, command, &[]));
    }
}

fn verify_context(root: &Path) {
    let context = fs::read_to_string(root.join(".dockerignore")).unwrap();
    for (name, _) in PAYLOAD {
        assert!(
            context
                .lines()
                .any(|line| line == format!("!packaging/{name}"))
        );
    }
    for source in [
        "!scripts/packaging/",
        "scripts/packaging/*",
        "!scripts/packaging/notice-tools/",
        "!scripts/packaging/notice-tools/Cargo.toml",
        "!scripts/packaging/notice-tools/Cargo.lock",
        "!scripts/packaging/notice-tools/src/",
    ] {
        assert!(context.lines().any(|line| line == source));
    }
}

fn prepare_builder<'a>(build: &Path, source: &'a str) -> &'a str {
    fs::remove_dir_all(build.join("scripts")).unwrap();
    fs::remove_dir_all(build.join("packaging")).unwrap();
    let lines = source.lines();
    for line in lines {
        if let Some(command) = line.strip_prefix("RUN ").filter(|line| {
            line.starts_with("cargo run") && line.contains("--bin stage-opura-notices")
        }) {
            return command;
        }
        if line.starts_with("COPY scripts/packaging/notice-tools/")
            || line.starts_with("COPY packaging/notices/")
        {
            copy_docker_line(build, line);
        }
    }
    panic!("missing decoder notice stage");
}

fn copy_docker_line(build: &Path, line: &str) {
    let mut fields: Vec<_> = line.split_whitespace().skip(1).collect();
    let target = build.join(fields.pop().unwrap());
    fs::create_dir_all(&target).unwrap();
    for source in fields {
        let source = repository_root().join(source);
        if source.is_dir() {
            copy_tree(&source, &target);
        } else {
            fs::copy(&source, target.join(source.file_name().unwrap())).unwrap();
        }
    }
}

fn check_runtime_copy(build: &Path, source: &str) {
    let runtime = source.rsplit("\nFROM ").next().unwrap();
    let copies: Vec<_> = runtime
        .lines()
        .filter(|line| line.starts_with("COPY --from=builder /build/") && line.contains("notices"))
        .collect();
    assert_eq!(copies.len(), 1);
    let fields: Vec<_> = copies[0].split_whitespace().collect();
    assert_eq!(fields[3], "/usr/local/share/doc/gigastt/notices/");
    let runtime_dir = build.join("runtime");
    copy_tree(
        &build.join(fields[2].trim_start_matches("/build/")),
        &runtime_dir.join("notices"),
    );
    common::assert_notices(&runtime_dir);
    for (name, _) in PAYLOAD {
        let directory = Path::new(name).parent().unwrap();
        let expected = PAYLOAD
            .iter()
            .filter(|(name, _)| Path::new(name).parent() == Some(directory))
            .count();
        assert_eq!(
            fs::read_dir(runtime_dir.join(directory)).unwrap().count(),
            expected
        );
    }
}
