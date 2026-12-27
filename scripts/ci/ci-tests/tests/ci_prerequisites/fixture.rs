//! Temporary-shell fixture for provisioning. No system apt, curl or sudo.
use crate::support::root;
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub const ARCHIVE: &str = "https://archive.ubuntu.com/ubuntu";
pub const AZURE: &str = "https://azure.archive.ubuntu.com/ubuntu";
pub const RUNNER_MIRROR: &str = "http://azure.archive.ubuntu.com/ubuntu/ priority:1\n";

const INSTALLER: &str = include_str!("installer.sh");

pub fn inrelease(mirror: &str, suite: &str) -> String {
    format!("{mirror}/dists/{suite}/InRelease")
}

pub type Responses = BTreeMap<String, (i32, &'static str)>;

pub fn reachable(mirror: &str) -> Responses {
    ["resolute", "resolute-updates"]
        .into_iter()
        .map(|suite| (inrelease(mirror, suite), (0, "200")))
        .collect()
}

pub struct Options<'a> {
    pub fail_install: bool,
    pub fail_update: bool,
    pub mirror: Option<&'a str>,
    pub codename: &'a str,
    pub probes: Responses,
    pub fail_tool: Option<&'a str>,
    pub sources: Option<&'a str>,
    pub template: Option<&'a str>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            fail_install: false,
            fail_update: false,
            mirror: None,
            codename: "resolute",
            probes: Responses::new(),
            fail_tool: None,
            sources: None,
            template: None,
        }
    }
}

pub struct Run {
    pub code: i32,
    pub calls: Vec<String>,
    pub mirror: Option<String>,
    pub sources: Option<String>,
    pub probes: Vec<Vec<String>>,
    pub stderr: String,
}

impl Run {
    pub fn urls(&self) -> Vec<&str> {
        self.probes
            .iter()
            .map(|args| args.last().unwrap().as_str())
            .collect()
    }

    pub fn ok(&self) {
        assert_eq!(self.code, 0, "{}", self.stderr);
    }
}

pub fn run_installer(options: Options<'_>) -> Run {
    let directory = tempfile::tempdir().unwrap();
    let dir = directory.path();
    prepare_mocks(dir, &options);
    let mirror_file = dir.join("mirrors.txt");
    let sources_file = dir.join("sources.list");
    let result = installer_command(dir, &options).output().unwrap();
    Run {
        code: result.status.code().unwrap(),
        calls: read_lines(&dir.join("calls")),
        mirror: mirror_file
            .exists()
            .then(|| fs::read_to_string(mirror_file).unwrap()),
        sources: sources_file
            .exists()
            .then(|| fs::read_to_string(sources_file).unwrap()),
        probes: read_lines(&dir.join("probes"))
            .iter()
            .map(|line| {
                line.strip_suffix('\t')
                    .unwrap()
                    .split('\t')
                    .map(str::to_owned)
                    .collect()
            })
            .collect(),
        stderr: String::from_utf8(result.stderr).unwrap(),
    }
}

fn installer_command(dir: &Path, options: &Options<'_>) -> Command {
    let mirror_file = dir.join("mirrors.txt");
    let sources_file = dir.join("sources.list");
    let sources_template = dir.join("sources.template");
    let mut command = Command::new("bash");
    command
        .args(["-c", INSTALLER, "test"])
        .arg(root().join("scripts/ci/install-ci-prerequisites.sh"))
        .arg(&mirror_file)
        .arg(options.codename)
        .arg(&sources_file)
        .arg(&sources_template)
        .env("FAIL_TOOL", options.fail_tool.unwrap_or_default())
        .env("CALLS", dir.join("calls"))
        .env("FAIL_INSTALL", u8::from(options.fail_install).to_string())
        .env("FAIL_UPDATE", u8::from(options.fail_update).to_string())
        .env("PROBES", dir.join("probes"))
        .env("MIRROR_FILE", mirror_file)
        .env("SOURCES_FILE", sources_file)
        .env("SOURCES_TEMPLATE", sources_template)
        .env("PROBE_RESPONSES", dir.join("responses"));
    command
}

fn prepare_mocks(dir: &Path, options: &Options<'_>) {
    if let Some(mirror) = options.mirror {
        fs::write(dir.join("mirrors.txt"), mirror).unwrap();
    }
    if let Some(sources) = options.sources {
        fs::write(dir.join("sources.list"), sources).unwrap();
    }
    if let Some(template) = options.template {
        fs::write(dir.join("sources.template"), template).unwrap();
    }
    let responses: String = options
        .probes
        .iter()
        .map(|(url, (code, status))| format!("{url}\t{code}\t{status}\n"))
        .collect();
    fs::write(dir.join("responses"), responses).unwrap();
}

fn read_lines(path: &Path) -> Vec<String> {
    if !path.exists() {
        return Vec::new();
    }
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect()
}
