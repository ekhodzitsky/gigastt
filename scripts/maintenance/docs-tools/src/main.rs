//! CLI entry point for the documentation drift gate.
use gigastt_docs_tools::check_all;
use std::{env, path::Path, process::ExitCode};

const HELP: &str = "usage: gigastt-docs-tools [-h]\n\nDocs drift gate: check CLI flags, scoping and defaults, WebSocket codes,\naudio formats, relative links, OpenAPI paths, duration claims, supported\nversions and crate version pins.\n\noptions:\n  -h, --help  show this help message and exit";

fn main() -> ExitCode {
    let arguments: Vec<_> = env::args().skip(1).collect();
    if arguments.iter().take_while(|arg| *arg != "--").any(|arg| {
        arg.starts_with("-h") || matches!(arg.as_str(), "--help" | "--h" | "--he" | "--hel")
    }) {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    if !arguments.is_empty() {
        eprintln!("usage: gigastt-docs-tools [-h]");
        eprintln!(
            "gigastt-docs-tools: error: unrecognized arguments: {}",
            arguments.join(" ")
        );
        return ExitCode::from(2);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    match root
        .canonicalize()
        .map_err(anyhow::Error::from)
        .and_then(|root| check_all(&root))
    {
        Ok(checks) => report(checks),
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}

fn report(checks: Vec<gigastt_docs_tools::Check>) -> ExitCode {
    let (mut failed, mut total) = (0, 0);
    for check in checks {
        if check.failures.is_empty() {
            println!("PASS {}", check.name);
        } else {
            println!("FAIL {}", check.name);
            failed += 1;
            total += check.failures.len();
            for failure in check.failures {
                println!("  - {failure}");
            }
        }
    }
    if failed > 0 {
        eprintln!("\ndocs drift detected: {total} problem(s) in {failed} check(s)");
        ExitCode::FAILURE
    } else {
        println!("\nno docs drift detected");
        ExitCode::SUCCESS
    }
}
