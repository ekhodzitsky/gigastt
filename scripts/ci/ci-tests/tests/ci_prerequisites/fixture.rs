//! Temporary-shell fixture for provisioning. No system apt, curl or sudo.
use crate::support::{executable, mock_path, root};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

pub const ARCHIVE: &str = "https://archive.ubuntu.com/ubuntu";
pub const AZURE: &str = "https://azure.archive.ubuntu.com/ubuntu";
pub const RUNNER_MIRROR: &str = "http://azure.archive.ubuntu.com/ubuntu/ priority:1\n";

const TIMEOUT: &str = r#"#!/bin/sh
echo "$*" >> "$CALLS"
case "$*" in
  *" update") [ "$FAIL_UPDATE" = 0 ] ;;
  *) if [ "$FAIL_INSTALL" = 1 ] && [ ! -f "$CALLS.failed" ]; then
       touch "$CALLS.failed"; exit 1
     fi ;;
esac
"#;

const CURL: &str = r#"#!/bin/sh
set -eu
for arg in "$@"; do
  printf '%s\t' "$arg" >> "$PROBES"
  url="$arg"
done
printf '\n' >> "$PROBES"
while IFS="$(printf '\t')" read -r key code status; do
  if [ "$key" = "$url" ]; then
    printf '%s' "$status"
    exit "$code"
  fi
done < "$PROBE_RESPONSES"
printf '000'
exit 28
"#;

// Exercise the actual supplied sed expression on only the fixture file.
// BSD sed and GNU sed differ in their -i switch; stdout plus atomic rename
// avoids coupling a model-free test to the host sed implementation.
const SUDO: &str = r#"#!/bin/sh
set -eu
test "$#" = 5
test "$1" = sed
test "$2" = -E
test "$3" = -i
test "$5" = "$MIRROR_FILE"
sed "$2" "$4" "$5" > "$MIRROR_FILE.tmp"
mv "$MIRROR_FILE.tmp" "$MIRROR_FILE"
"#;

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
        }
    }
}

pub struct Run {
    pub code: i32,
    pub calls: Vec<String>,
    pub mirror: Option<String>,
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
    let result = Command::new("bash")
        .args(["-c", "source \"$1\"; ci_main \"$2\" \"$3\"", "test"])
        .arg(root().join("scripts/ci/install-ci-prerequisites.sh"))
        .arg(&mirror_file)
        .arg(options.codename)
        .env("PATH", mock_path(dir))
        .env("CALLS", dir.join("calls"))
        .env("FAIL_INSTALL", u8::from(options.fail_install).to_string())
        .env("FAIL_UPDATE", u8::from(options.fail_update).to_string())
        .env("PROBES", dir.join("probes"))
        .env("MIRROR_FILE", dir.join("mirrors.txt"))
        .env("PROBE_RESPONSES", dir.join("responses"))
        .output()
        .unwrap();
    Run {
        code: result.status.code().unwrap(),
        calls: read_lines(&dir.join("calls")),
        mirror: mirror_file
            .exists()
            .then(|| fs::read_to_string(mirror_file).unwrap()),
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

fn prepare_mocks(dir: &Path, options: &Options<'_>) {
    if let Some(mirror) = options.mirror {
        fs::write(dir.join("mirrors.txt"), mirror).unwrap();
    }
    executable(&dir.join("timeout"), TIMEOUT);
    executable(&dir.join("curl"), CURL);
    executable(&dir.join("sudo"), SUDO);
    for tool in ["protoc", "pkg-config"] {
        let status = u8::from(options.fail_tool == Some(tool));
        executable(&dir.join(tool), &format!("#!/bin/sh\nexit {status}\n"));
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
