//! Timeout-bound subprocesses and deterministic Python-compatible JSON hashing.

use crate::{ProofError, Result, require};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    fmt::Write as _,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

pub const COMMAND_TIMEOUT: Duration = Duration::from_secs(45);

#[derive(Clone)]
pub struct Context {
    pub root: PathBuf,
    pub environment: BTreeMap<String, String>,
    pub temp: PathBuf,
}

impl Context {
    pub fn current() -> Result<Self> {
        let environment = env::vars_os()
            .map(|(key, value)| {
                let key = key
                    .into_string()
                    .map_err(|_| ProofError::Unavailable("ValueError"))?;
                let value = value
                    .into_string()
                    .map_err(|_| ProofError::Unavailable("ValueError"))?;
                Ok((key, value))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            root: env::current_dir()?,
            environment,
            temp: env::temp_dir(),
        })
    }

    pub fn env(&self, key: &str) -> Result<&str> {
        self.environment
            .get(key)
            .map(String::as_str)
            .ok_or_else(crate::missing)
    }

    pub fn home(&self) -> Result<PathBuf> {
        Ok(PathBuf::from(self.env("HOME")?))
    }

    pub fn raw(&self, args: &[&str], timeout: Duration) -> Result<(ExitStatus, Vec<u8>)> {
        let (program, tail) = args.split_first().ok_or_else(crate::missing)?;
        let mut file = tempfile::tempfile()?;
        let mut child = Command::new(program)
            .args(tail)
            .current_dir(&self.root)
            .env_clear()
            .envs(&self.environment)
            .stderr(Stdio::null())
            .stdout(file.try_clone()?)
            .spawn()?;
        let Some(status) = child.wait_timeout(timeout)? else {
            child.kill()?;
            child.wait()?;
            return Err(ProofError::Unavailable("TimeoutExpired"));
        };
        file.seek(SeekFrom::Start(0))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok((status, bytes))
    }

    pub fn command(&self, args: &[&str], timeout: Duration) -> Result<Vec<u8>> {
        let (status, bytes) = self.raw(args, timeout)?;
        if !status.success() {
            return Err(ProofError::Unavailable("CalledProcessError"));
        }
        Ok(bytes)
    }

    pub fn git(&self, args: &[&str]) -> Result<String> {
        let mut full = vec!["git"];
        full.extend_from_slice(args);
        Ok(String::from_utf8(self.command(&full, COMMAND_TIMEOUT)?)?
            .trim()
            .to_owned())
    }

    pub fn which(&self, program: &str) -> Result<PathBuf> {
        let paths = self.env("PATH")?;
        for directory in env::split_paths(paths) {
            let path = directory.join(program);
            let path = if path.is_absolute() {
                path
            } else {
                self.root.join(path)
            };
            if executable(&path) {
                return Ok(path);
            }
        }
        Err(ProofError::Mismatch("native tool unavailable".to_owned()))
    }
}

fn executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|data| data.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    true
}

pub fn search_timeout(deadline: Option<Instant>) -> Result<Duration> {
    match deadline {
        None => Ok(COMMAND_TIMEOUT),
        Some(deadline) => {
            let remaining = deadline.saturating_duration_since(Instant::now());
            require(
                !remaining.is_zero(),
                "physical anchor search time limit reached",
            )?;
            Ok(COMMAND_TIMEOUT.min(remaining))
        }
    }
}

pub fn digest(bytes: &[u8]) -> String {
    to_hex(&Sha256::digest(bytes))
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn file_digest(path: &Path) -> Result<String> {
    let mut stream = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 64 * 1024];
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(to_hex(&hash.finalize()))
}

/// Match json.dumps defaults exactly for the string/list/integer evidence fields.
pub fn python_json(value: &Value, compact: bool) -> Result<String> {
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    let raw = serde_json::to_string(&sorted)?;
    let mut encoded = String::new();
    let mut in_string = false;
    let mut escaped = false;
    for character in raw.chars() {
        if character >= '\u{7f}' {
            for unit in character.encode_utf16(&mut [0; 2]) {
                let _ = write!(encoded, "\\u{unit:04x}");
            }
        } else {
            encoded.push(character);
        }
        if !in_string && !compact && matches!(character, ',' | ':') {
            encoded.push(' ');
        }
        if character == '"' && !escaped {
            in_string = !in_string;
        }
        escaped = in_string && character == '\\' && !escaped;
    }
    Ok(encoded)
}
