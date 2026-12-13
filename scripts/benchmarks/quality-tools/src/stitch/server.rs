//! Local inference server lifecycle, strict readiness and bounded REST requests.
use anyhow::{Context, Result, ensure};
use nix::{
    sys::signal::{Signal, killpg},
    unistd::Pid,
};
use serde_json::Value;
use std::{
    env,
    fs::{self, File},
    os::unix::process::CommandExt,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

pub struct Server {
    process: Option<Child>,
    port: u16,
    pub command: Vec<String>,
    pub startup_seconds: f64,
}

pub fn wait_ready(
    mut poll: impl FnMut() -> Result<bool>,
    mut probe: impl FnMut() -> bool,
    mut sleep: impl FnMut(Duration),
    timeout: Duration,
) -> Result<()> {
    let begin = Instant::now();
    loop {
        ensure!(begin.elapsed() < timeout, "server startup timed out");
        ensure!(!poll()?, "server exited during startup");
        if probe() {
            return Ok(());
        }
        sleep(Duration::from_millis(50));
    }
}

pub fn start(binary: &Path, port: u16, head: &str, context: (&Path, &Path)) -> Result<Server> {
    let (models, log) = context;
    let command = server_command(binary, port, head, models)?;
    let begin = Instant::now();
    let mut server = Server::spawn(command, port, log)?;
    let client = client(1);
    wait_ready(
        || Ok(server.child()?.try_wait()?.is_some()),
        || {
            client
                .get(&format!("http://127.0.0.1:{port}/ready"))
                .call()
                .is_ok_and(|response| response.status().as_u16() == 200)
        },
        thread::sleep,
        Duration::from_secs(120),
    )?;
    server.startup_seconds = begin.elapsed().as_secs_f64();
    Ok(server)
}

fn server_command(binary: &Path, port: u16, head: &str, models: &Path) -> Result<Vec<String>> {
    Ok(vec![
        crate::measure::path_arg(binary)?,
        "serve".to_owned(),
        "--offline".to_owned(),
        "--model-dir".to_owned(),
        crate::measure::path_arg(models)?,
        "--model-variant".to_owned(),
        head.to_owned(),
        "--execution-provider".to_owned(),
        "cpu".to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "--pool-size".to_owned(),
        "1".to_owned(),
        "--encoder-intra-threads".to_owned(),
        "2".to_owned(),
        "--file-window-concurrency".to_owned(),
        "1".to_owned(),
        "--punctuation".to_owned(),
        "off".to_owned(),
        "--itn".to_owned(),
        "off".to_owned(),
    ])
}

fn client(seconds: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_idle_connections(0)
        .timeout_global(Some(Duration::from_secs(seconds)))
        .build()
        .into()
}

pub fn request(port: u16, audio: &[u8]) -> Result<(Value, f64)> {
    static HTTP: std::sync::LazyLock<ureq::Agent> = std::sync::LazyLock::new(|| client(120));
    let client = &*HTTP;
    let begin = Instant::now();
    let response = client
        .post(&format!("http://127.0.0.1:{port}/v1/transcribe"))
        .header("Content-Type", "audio/wav")
        .header("Connection", "close")
        .send(audio)?;
    let body = serde_json::from_reader(response.into_parts().1.into_reader())?;
    Ok((body, begin.elapsed().as_secs_f64()))
}

impl Server {
    pub(crate) fn spawn(command: Vec<String>, port: u16, log: &Path) -> Result<Self> {
        let file = File::create(log)?;
        let mut process = Command::new(command.first().context("missing binary")?);
        process
            .args(&command[1..])
            .stdout(Stdio::from(file.try_clone()?))
            .stderr(Stdio::from(file))
            .env("RUST_LOG", "warn")
            .process_group(0);
        for (name, _) in env::vars_os() {
            if name.to_string_lossy().starts_with("GIGASTT_") {
                process.env_remove(name);
            }
        }
        Ok(Self {
            process: Some(process.spawn()?),
            port,
            command,
            startup_seconds: 0.0,
        })
    }

    pub(crate) fn port(&self) -> u16 {
        self.port
    }
    pub(crate) fn exited(&mut self) -> Result<bool> {
        Ok(self.child()?.try_wait()?.is_some())
    }

    fn child(&mut self) -> Result<&mut Child> {
        self.process.as_mut().context("missing server")
    }
    pub fn pid(&self) -> Result<u32> {
        Ok(self.process.as_ref().context("missing server")?.id())
    }
    pub fn request(&self, audio: &[u8]) -> Result<(Value, f64)> {
        request(self.port, audio)
    }
    pub fn model_status(&self) -> Result<Value> {
        let response = client(10)
            .get(&format!("http://127.0.0.1:{}/v1/models", self.port))
            .call()?;
        Ok(serde_json::from_reader(
            response.into_parts().1.into_reader(),
        )?)
    }
    pub fn require_cache(log: &Path) -> Result<()> {
        ensure!(
            fs::read_to_string(log)?.contains("loaded fresh optimized graph cache"),
            "Both measured servers must load an existing optimized graph cache"
        );
        Ok(())
    }
    pub fn terminate(&mut self) -> Result<()> {
        let child = self.child()?;
        if child.try_wait()?.is_none() {
            killpg(Pid::from_raw(i32::try_from(child.id())?), Signal::SIGTERM)?;
        }
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        self.finish_timeout(15)
    }
    pub(crate) fn finish_timeout(&mut self, seconds: u64) -> Result<()> {
        let child = self.child()?;
        if child.wait_timeout(Duration::from_secs(seconds))?.is_none() {
            killpg(Pid::from_raw(i32::try_from(child.id())?), Signal::SIGKILL)?;
            child.wait()?;
        }
        self.process = None;
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if self.process.is_some() {
            let _ = self.terminate();
            let _ = self.finish();
        }
        if let Some(mut child) = self.process.take() {
            if let Ok(pid) = i32::try_from(child.id()) {
                let _ = killpg(Pid::from_raw(pid), Signal::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
