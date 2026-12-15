use gigastt_docs_tools::{
    allowlist::{Allowlist, load},
    check_all,
    cli::CliCheck,
    routes, version, wire,
};
use std::{fs, path::Path, process::Command};
use tempfile::TempDir;

const CLI_PATH: &str = "crates/gigastt/src/main.rs";
const CLI: &str = r#"
const POOL: u32 = 2;
struct Cli {
    #[arg(long, env = "GIGASTT_MODE")]
    mode: String,
}
struct CommonArgs {
    #[arg(long, default_value_t = POOL)]
    pool_size: u32,
}
struct ServeArgs {
    #[command(flatten)]
    common_args: CommonArgs,
    #[arg(long = "custom", default_value = "auto")]
    other: String,
    #[arg(long, default_value_t = make_default())]
    expression: String,
}
enum Commands {
    Serve(ServeArgs),
    Transcribe {
        #[arg(long)]
        input_path: String,
    }
}
"#;
const CLI_MD: &str = "gigastt [OPTIONS]\n  --mode <MODE>\nGIGASTT_MODE\ngigastt serve [OPTIONS]\n  --pool-size [default: 2 = two]\n  --custom\n    [default: auto]\n  --expression [default: any]\ngigastt transcribe [OPTIONS]\n  --input-path\nGIGASTT_DOWNLOAD\n";
const FORMATS_API: &str = "WAV (PCM G.711 A-law / μ-law WAV with G.722 GSM 06.10 MP3 M4A OGG/Vorbis OGG/Opus WebM/Opus FLAC .ulaw .alaw .g722";
const FORMATS_CLI: &str = "Supports: WAV G.711 A-law/μ-law G.722 payloads GSM 06.10 MP3 M4A OGG/Vorbis OGG/Opus WebM/Opus FLAC .ulaw .alaw .g722";
const API_MD: &str = "### Error codes\n| `foo` | A code |\n## Other\n";
const MARKER: &str = "// docs-drift: codecs\n// wav\n// wav-g711\n// wav-g722\n// wav-gsm\n// mp3\n// m4a\n// ogg-vorbis\n// ogg-opus\n// webm-opus\n// flac\n// raw-pcmu\n// raw-pcma\n// raw-g722\n// docs-drift: end";
const AUDIO_PATH: &str = "crates/gigastt-core/src/inference/audio/decode.rs";
const WS_PATH: &str = "crates/gigastt/src/server/ws/sub/emission.rs";
const ROUTE_PATH: &str = "crates/gigastt/src/server/router.rs";

fn write(root: &Path, name: &str, text: &str) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn fixture() -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    assert!(
        Command::new("git")
            .args(["init", "-q"])
            .arg(root)
            .status()
            .unwrap()
            .success()
    );
    write_cli_sources(root);
    write(root, "docs/cli.md", &format!("{CLI_MD}\n{FORMATS_CLI}\n"));
    write(root, "docs/api.md", &format!("{API_MD}\n{FORMATS_API}\n"));
    write(root, "docs/asyncapi.yaml", "    enum:\n      - foo\n");
    write(root, AUDIO_PATH, MARKER);
    write(root, WS_PATH, "code: \"foo\"");
    write_routes(root);
    write(root, "Cargo.toml", "version = \"2.24.3\"");
    write(
        root,
        ".github/SECURITY.md",
        "| 2.24.x | Yes (current) |\n| 2.23.x | Yes (previous) |",
    );
    write(root, "README.md", "gigastt-core = \"2.24.1\"");
    write(root, "docs/architecture.md", "gigastt-core = \"2.24\"");
    directory
}

fn write_cli_sources(root: &Path) {
    write(root, CLI_PATH, CLI);
    for source in [
        "serve.rs",
        "serve/bind.rs",
        "transcribe_cmd.rs",
        "v4_cli.rs",
    ] {
        write(root, &format!("crates/gigastt/src/{source}"), "");
    }
    write(
        root,
        "crates/gigastt-core/src/model/download/fetch.rs",
        "env::var(\"GIGASTT_DOWNLOAD\")",
    );
}

fn write_routes(root: &Path) {
    let paths = [
        "/health",
        "/ready",
        "/v1/models",
        "/v1/transcribe",
        "/v1/transcribe/stream",
        "/v1/admin/reload",
        "/v1/jobs",
    ];
    let mut routes = String::new();
    let mut docs = String::from("paths:\n  /metrics:\n");
    for path in paths {
        routes.push_str(&format!(".route(\"{path}\")\n"));
        docs.push_str(&format!("  {path}:\n"));
    }
    docs.push_str("components:\n  description: Opus\n");
    write(root, ROUTE_PATH, &routes);
    write(root, "docs/openapi.yaml", &docs);
}

#[test]
fn test_all_ten_gates_accept_consistent_fixture() {
    let directory = fixture();
    let results = check_all(directory.path()).unwrap();
    assert_eq!(results.len(), 10);
    for result in results {
        assert!(
            result.failures.is_empty(),
            "{}: {:?}",
            result.name,
            result.failures
        );
    }
}

#[test]
fn test_all_ten_gates_reject_mutated_fixture() {
    let directory = fixture();
    let root = directory.path();
    let cli = CLI_MD
        .replace("[default: 2 = two]", "[default: 3]")
        .replace("--input-path", "--pool-size");
    write(
        root,
        "docs/cli.md",
        &format!("{cli}\n{FORMATS_CLI}\n--phantom\n"),
    );
    write(root, WS_PATH, "code: \"bar\"");
    write(root, AUDIO_PATH, &MARKER.replace("// wav-g711\n", ""));
    write(
        root,
        "docs/openapi.yaml",
        "paths:\n  /phantom:\ncomponents:\n  description: no codec\n",
    );
    write(
        root,
        "docs/asyncapi.yaml",
        "    enum:\n      - foo\nAudio duration: 10 minutes\n",
    );
    write(root, ".github/SECURITY.md", "| 2.25.x | Yes (current) |");
    write(
        root,
        "README.md",
        "gigastt-core = \"9.99\"\n[missing](gone.md)",
    );
    let results = check_all(root).unwrap();
    assert_eq!(results.len(), 10);
    for result in results {
        assert!(
            !result.failures.is_empty(),
            "{} did not reject mutation",
            result.name
        );
    }
}

#[test]
fn test_allowlist_requires_justification_and_applies_only_named_sections() {
    let directory = fixture();
    let root = directory.path();
    let path = root.join("allow");
    fs::write(&path, "[doc-flags-phantom-ok]\nphantom\n").unwrap();
    assert!(
        load(&path)
            .unwrap_err()
            .to_string()
            .contains("lacks a justification")
    );
    fs::write(&path, "outside # reason\n").unwrap();
    assert!(
        load(&path)
            .unwrap_err()
            .to_string()
            .contains("outside a [section]")
    );
    fs::write(&path, "[doc-flags-phantom-ok]\nphantom # example flag\n").unwrap();
    let cli = format!("{CLI_MD}\n{FORMATS_CLI}\n--phantom\n");
    write(root, "docs/cli.md", &cli);
    let check = CliCheck::read(root).unwrap();
    assert!(check.check_flags(&load(&path).unwrap()).is_empty());
    assert!(!check.check_sections(&load(&path).unwrap()).is_empty());
}

#[test]
fn test_duration_scopes_and_budget_exceptions() {
    let directory = fixture();
    let root = directory.path();
    write(
        root,
        "docs/openapi.yaml",
        "File duration: 30 seconds\nDiarization duration: 30 minutes\nSession limit: 15 minutes\nwhole-buffer audio cap: 10 hours\n",
    );
    let errors = routes::check_duration(root).unwrap();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("File duration"));
}

#[test]
fn test_missing_wire_markers_and_missing_version_fail() {
    let directory = fixture();
    let root = directory.path();
    write(root, AUDIO_PATH, "");
    assert_eq!(wire::check_formats(root).unwrap().len(), 1);
    write(root, "docs/api.md", "No table");
    assert!(wire::check_ws(root, &Allowlist::new()).is_err());
    write(root, "Cargo.toml", "no version");
    assert!(version::check_pins(root).is_err());
}

#[test]
fn test_v4_router_is_included_in_openapi_inventory() {
    let dir = fixture();
    let root = dir.path();
    let route_file = root.join(ROUTE_PATH);
    let v4 = root.join("crates/gigastt/src/server/http/v4/router.rs");
    fs::create_dir_all(v4.parent().unwrap()).unwrap();
    fs::rename(route_file, &v4).unwrap();
    assert!(routes::check_openapi(root).unwrap().is_empty());
    fs::write(v4, "").unwrap();
    assert!(!routes::check_openapi(root).unwrap().is_empty());
}

// Extract a block at its declared indentation without matching a sibling schema.
fn openapi_block<'a>(source: &'a str, header: &str) -> &'a str {
    let indent = header.len() - header.trim_start().len();
    let (_, body) = source.split_once(&format!("\n{header}:\n")).unwrap();
    let mut end = 0;
    for line in body.split_inclusive('\n') {
        if !line.trim().is_empty() && line.len() - line.trim_start().len() <= indent {
            break;
        }
        end += line.len();
    }
    &body[..end]
}

#[test]
fn test_openapi_discovery_profiles_keep_legacy_metadata_optional() {
    let spec = include_str!("../../../../docs/openapi.yaml");
    let capability = openapi_block(spec, "    NativeV4");
    assert!(capability.contains("        future_context_ms:"));
    for (route, schema) in [("/health", "HealthResponse"), ("/v1/models", "ModelInfo")] {
        let path = openapi_block(spec, &format!("  {route}"));
        let success = openapi_block(path, "        \"200\"");
        let reference = format!("$ref: \"#/components/schemas/{schema}\"");
        assert!(success.contains(&reference), "{route}");

        let body = openapi_block(spec, &format!("    {schema}"));
        let required = openapi_block(body, "      required");
        for key in ["head", "family", "streaming", "native_v4"] {
            let item = format!("- {key}");
            assert!(!required.lines().any(|line| line.trim() == item), "{route}");
        }
        check_choices(body);
        assert!(openapi_block(body, "        streaming").contains("type: boolean"));
        assert!(openapi_block(body, "        native_v4").contains("#/components/schemas/NativeV4"));
    }
}

fn check_choices(body: &str) {
    let variants = [
        "rnnt",
        "e2e_rnnt",
        "ml_ctc",
        "ml_ctc_large",
        "gigaam-v4-rnnt-raw-fp32",
        "gigaam-v4-rnnt-e2e-fp32",
        "gigaam-v4-ctc-raw-fp32",
        "gigaam-v4-ctc-e2e-fp32",
        "gigaam-multilingual-v2-rnnt-raw-fp32",
        "gigaam-multilingual-v2-rnnt-e2e-fp32",
    ];
    for (field, expected) in [
        ("variant", variants.as_slice()),
        ("head", &["rnnt", "ctc"]),
        ("family", &["gigaam_v4", "gigaam_multilingual_v2"]),
    ] {
        let property = openapi_block(body, &format!("        {field}"));
        let values = property
            .lines()
            .find_map(|line| line.trim().strip_prefix("enum: ["))
            .unwrap();
        let allowed: std::collections::BTreeSet<_> = values
            .strip_suffix(']')
            .unwrap()
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(allowed, expected.iter().copied().collect(), "{field}");
    }
}
