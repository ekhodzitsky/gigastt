//! Diagnostic platform provenance using native uname and libc version information.

use std::process::Command;

fn text(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|result| result.status.success())
        .and_then(|result| String::from_utf8(result.stdout).ok())
        .unwrap_or_default()
        .trim()
        .to_owned()
}

fn clean(values: &[&str]) -> String {
    let mut platform = values
        .iter()
        .filter(|value| !value.is_empty())
        .map(|value| value.trim())
        .collect::<Vec<_>>()
        .join("-");
    platform = platform
        .replace(' ', "_")
        .replace(['/', '\\', ':', ';', '"', '(', ')'], "-")
        .replace("unknown", "");
    while platform.contains("--") {
        platform = platform.replace("--", "-");
    }
    platform.trim_end_matches('-').to_owned()
}

pub fn platform() -> String {
    let system = text("uname", &["-s"]);
    let release = text("uname", &["-r"]);
    let machine = text("uname", &["-m"]);
    let processor = text("uname", &["-p"]);
    let processor = if processor == machine {
        ""
    } else {
        processor.as_str()
    };
    if system == "Linux" {
        let libc = text("getconf", &["GNU_LIBC_VERSION"]).replace(' ', "");
        clean(&[&system, &release, &machine, processor, "with", &libc])
    } else if system == "Darwin" {
        let bits = format!("{}bit", usize::BITS);
        clean(&[&system, &release, &machine, processor, &bits, "Mach-O"])
    } else {
        clean(&[&system, &release, &machine, processor])
    }
}
