//! Verify redaction and the exact accepted planning-label syntax.

use gigastt_publication_tools::Scanner;

fn internal(prefix: &str, number: &str) -> String {
    format!("{prefix}-{number}")
}

fn assert_private(scanner: &Scanner, text: &str) {
    assert!(
        !scanner.scan_text("metadata", text).unwrap().is_empty(),
        "{text}"
    );
}

#[test]
fn test_reject_identifiers_and_markdown_labels() {
    let scanner = Scanner::new().unwrap();
    for prefix in ["TASK", "TTX", "T", "V1", "SUS", "TODO", "DOC"] {
        for number in ["123", "1.2", "NN", "NNN", "XX", "XXX", "<>"] {
            let value = internal(prefix, number);
            assert_private(&scanner, &value);
            assert_private(&scanner, &value.to_lowercase());
            let errors = scanner.scan_text(&value, &value).unwrap();
            assert!(!errors.join("\n").contains(&value));
        }
    }
    assert_private(&scanner, &internal("TODO", "CUDA"));
    for (label, number) in [("task", "12"), ("Task", "0.1"), ("tasks", "1.4/2.2/2.3")] {
        assert_private(&scanner, &format!("{label} {number}"));
    }
    assert_private(&scanner, &["Part", "1", "item", "2"].join(" "));
    for (before, after) in [("**", "**"), ("`", "`"), ("(", ")")] {
        for number in [
            "74",
            "70/71",
            "1.2",
            "70 (rnnt-head-primary)",
            "72 — quantize-qoperator",
        ] {
            for label in ["task", "tasks"] {
                assert_private(&scanner, &format!("{label} {before}{number}{after}"));
            }
        }
    }
}

#[test]
fn test_allows_public_numbers_and_names() {
    let scanner = Scanner::new().unwrap();
    let text = "run 2 tasks; 12 concurrent tasks; task::spawn; PR #123; RUSTSEC-2026-0001; CUDA-12; TODO: enable CUDA";
    assert!(scanner.scan_text("source", text).unwrap().is_empty());
    let text = "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf\nFix #123; RFC 6716; release v1.0.0; model v3_rnnt\n";
    assert!(scanner.scan_text("source", text).unwrap().is_empty());
    for path in ["AGENTS.md", "CLAUDE.md", "docs/serena.md", "src/cursor.rs"] {
        assert!(
            scanner
                .check_file(path, b"Project documentation")
                .unwrap()
                .is_empty()
        );
    }
    let roadmap = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/held-out-datasets-roadmap.md");
    if roadmap.exists() {
        assert!(
            scanner
                .scan_text("source", &std::fs::read_to_string(roadmap).unwrap())
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn test_line_numbers_and_boundaries() {
    let scanner = Scanner::new().unwrap();
    let value = internal("TASK", "123");
    let text = format!("public\r\n{value}\u{2028}public\u{85}{value}");
    assert_eq!(
        scanner.scan_text("note", &text).unwrap(),
        [
            "note:2: internal planning identifier",
            "note:4: internal planning identifier"
        ]
    );
    for boundary in ["A", "_", "İ", "ı", "K", "ſ"] {
        assert!(
            scanner
                .scan_text("text", &format!("{boundary}{value}"))
                .unwrap()
                .is_empty()
        );
        assert!(
            scanner
                .scan_text("text", &format!("{value}{boundary}"))
                .unwrap()
                .is_empty()
        );
    }
    assert_private(&scanner, &format!("-{value}-"));
}

#[test]
fn test_binary_paths_checked_but_binary_data_ignored() {
    let scanner = Scanner::new().unwrap();
    let data = format!("{}\0", internal("TASK", "123"));
    assert!(
        scanner
            .check_file("public.bin", data.as_bytes())
            .unwrap()
            .is_empty()
    );
    assert!(
        !scanner
            .check_file(".gigastt/cache.bin", data.as_bytes())
            .unwrap()
            .is_empty()
    );
}
