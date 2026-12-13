use std::process::Command;

#[test]
fn test_help_and_invalid_arguments() {
    let binary = env!("CARGO_BIN_EXE_gigastt-docs-tools");
    let help = Command::new(binary).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Docs drift gate"));
    for arguments in [vec!["--unknown"], vec!["--"], vec!["--", "--help"]] {
        let output = Command::new(binary).args(arguments).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized arguments"));
    }
}
